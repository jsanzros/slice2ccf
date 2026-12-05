"""Derived atlas volumes of the segmentation pipeline, built once from slice2ccf's Allen CCFv3 2017 cache.

Built into <dl dir> (default <atlas dir>/dl, or $SLICE2CCF_DL_DIR) on first use, by the rule that made the model's
training labels (same outputs, bit for bit):
    gen_labels_10um.npy   uint16 (AP, DV, ML): Allen compact index, with the pyramidal-layer voxels of CA1/CA2/CA3
                          moved to three extra labels (per coronal plane, Nissl smoothed sigma 10 um, Otsu inside
                          each CA field, pieces < 8 voxels dropped; the 2017 annotation has no CA layers)
    gen_labels_10um.tsv   one row per generation label (Allen id, acronym, class, flags)
    class_25um.npy        uint8 class per 25 um voxel (nearest 10 um generation label), for the segmentation search
Model weights live in <dl dir>/models/.
"""
import csv
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

from . import classes as C

log = logging.getLogger(__name__)
FILES = ('gen_labels_10um.npy', 'gen_labels_10um.tsv', 'class_25um.npy')


def dl_dir(atlas_dir):
    return Path(os.environ.get('SLICE2CCF_DL_DIR') or Path(atlas_dir) / 'dl')


def read_npy(path, rows=None):
    """Whole .npy (or the AP rows [lo, hi)) with large sequential reads instead of a memory map (memory-mapped
    page faults on network filesystems are very slow)."""
    path = Path(path)
    mm = np.load(path, mmap_mode='r')
    shape, dtype, offset = mm.shape, mm.dtype, int(mm.offset)
    assert mm.flags.c_contiguous
    del mm
    lo, hi = (0, shape[0]) if rows is None else rows
    row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
    out = np.empty((hi - lo,) + tuple(shape[1:]), dtype)
    buf = memoryview(out).cast('B')
    with open(path, 'rb', buffering=0) as fh:
        fh.seek(offset + lo * row_bytes)
        done, chunk = 0, 1 << 28
        while done < out.nbytes:
            n = fh.readinto(buf[done:done + chunk])
            if not n:
                raise IOError(f'short read from {path}')
            done += n
    return out


def load_ontology(atlas_dir):
    """id -> {acronym, name, parent, path (root..self), color}."""
    g = json.load(open(Path(atlas_dir) / 'raw' / 'structure_graph_1.json'))['msg'][0]
    out, stack = {}, [(g, ())]
    while stack:
        n, parent_path = stack.pop()
        path = parent_path + (n['id'],)
        out[n['id']] = {'id': n['id'], 'acronym': n['acronym'], 'name': n['name'],
                        'parent': n['parent_structure_id'], 'path': path, 'color': n['color_hex_triplet']}
        for ch in n['children']:
            stack.append((ch, path))
    return out


def build(atlas_dir, out_dir):
    """Build the derived volumes from slice2ccf's atlas cache (minutes; ~3 GB written)."""
    from skimage.filters import threshold_otsu
    from skimage.morphology import remove_small_objects
    t0 = time.time()
    atlas_dir, out_dir = Path(atlas_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    st = load_ontology(atlas_dir)
    lut = np.load(atlas_dir / 'cache' / 'annotation_10_lut.npy')
    rows = C.gen_label_table(lut, st)
    clut = C.class_lut(rows)
    acr2gen = {r['acronym']: r['gen'] for r in rows}
    idx = read_npy(atlas_dir / 'cache' / 'annotation_10_idx.npy')
    nis = read_npy(atlas_dir / 'cache' / 'nissl_10_norm.npy')
    fields = [(acr2gen[f], acr2gen[name]) for name, f in C.EXTRA_GEN]
    gen = idx.copy()
    ca_any = np.isin(np.arange(len(lut)), [f for f, _ in fields])
    for a in range(idx.shape[0]):
        pl = idx[a]
        if not ca_any[np.unique(pl)].any():
            continue
        v = ndi.gaussian_filter(nis[a], 1.0)
        for f, gk in fields:
            m = pl == f
            if int(m.sum()) < 30:
                continue
            thr = threshold_otsu(v[m])
            sp = remove_small_objects(m & (v > thr), 8)
            gen[a][sp] = gk
    del nis
    tmp = out_dir / 'gen_labels_10um.npy.part'
    with open(tmp, 'wb') as fh:
        np.save(fh, gen)
    ia = np.minimum(np.rint(np.arange(528) * 2.5).astype(int), gen.shape[0] - 1)
    idv = np.minimum(np.rint(np.arange(320) * 2.5).astype(int), gen.shape[1] - 1)
    iml = np.minimum(np.rint(np.arange(456) * 2.5).astype(int), gen.shape[2] - 1)
    np.save(out_dir / 'class_25um.npy', clut[gen[np.ix_(ia, idv, iml)]])
    counts = np.bincount(gen.ravel(), minlength=len(rows))
    with open(out_dir / 'gen_labels_10um.tsv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['gen', 'allen_id', 'acronym', 'cls', 'class_index', 'lumen', 'dense', 'fiber',
                                           'parent_gen', 'voxels_10um'], delimiter='\t')
        w.writeheader()
        for r in rows:
            w.writerow({**r, 'class_index': C.CID[r['cls']], 'parent_gen': r.get('parent_gen', ''),
                        'voxels_10um': int(counts[r['gen']])})
    tmp.rename(out_dir / 'gen_labels_10um.npy')
    log.info('segmentation atlas built in %s (%.0fs)', out_dir, time.time() - t0)


def ensure(atlas_dir):
    d = dl_dir(atlas_dir)
    if not all((d / f).exists() for f in FILES):
        log.info('building the segmentation atlas volumes in %s (once)', d)
        build(atlas_dir, d)
    return d


class DLAtlas:
    """Generation labels of the CCF at 10 um on `device` (int16), their class and Allen id."""

    def __init__(self, d, device):
        gen = read_npy(Path(d) / 'gen_labels_10um.npy')
        self.shape = gen.shape
        self.res = 10.0
        self.device = torch.device(device)
        self.gen = torch.from_numpy(gen.view(np.int16)).to(self.device)        # labels < 32768: same bits
        del gen
        rows = list(csv.DictReader(open(Path(d) / 'gen_labels_10um.tsv'), delimiter='\t'))
        self.n_gen = len(rows)
        self.clut = torch.tensor([int(r['class_index']) for r in rows], device=self.device, dtype=torch.long)
        self.lumen = torch.tensor([int(r['lumen']) for r in rows], device=self.device, dtype=torch.bool)
        self.acr = [r['acronym'] for r in rows]
        self.allen_id = torch.tensor([int(r['allen_id']) for r in rows], device=self.device, dtype=torch.long)

    def nearest(self, ia, idv, iml):
        """Generation label at voxel coordinates (float tensors, same shape); 0 outside the volume."""
        a, d, m = torch.round(ia).long(), torch.round(idv).long(), torch.round(iml).long()
        ok = (a >= 0) & (a < self.shape[0]) & (d >= 0) & (d < self.shape[1]) & (m >= 0) & (m < self.shape[2])
        flat = (a.clamp(0, self.shape[0] - 1) * self.shape[1] + d.clamp(0, self.shape[1] - 1)) * self.shape[2] \
            + m.clamp(0, self.shape[2] - 1)
        out = self.gen.flatten()[flat].long()
        return torch.where(ok, out, torch.zeros_like(out))

    def release(self):
        self.gen = None
