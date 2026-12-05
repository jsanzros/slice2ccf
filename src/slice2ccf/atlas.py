"""Allen CCFv3 (2017 annotation) files: download on first use, checksums, cache, and fast access.

Files come straight from the Allen Institute (download.alleninstitute.org, api.brain-map.org).
brainglobe-atlasapi is not used: its Allen atlas has no Nissl volume, which the refinement uses.

Cache layout (``atlas_dir``, default ``$SLICE2CCF_ATLAS_DIR`` or the user cache folder):

    raw/        the downloaded files, verified against pinned MD5 sums
    cache/      derived arrays, memory-mapped at run time:
                annotation_<res>_idx.npy   uint16 compact label index (AP, DV, ML), C order
                annotation_<res>_lut.npy   uint32 Allen structure id of each index (index 0 = outside brain)
                nissl_<res>_norm.npy       float32 Nissl scaled to [0, 1] inside the brain, 0 outside
                norm.json                  the scaling constants
    MANIFEST.json  what was downloaded and built, with checksums

Normalisation matches the prototype exactly: 1st and 99.5th percentiles of the brain voxels (every
k-th voxel in C order, k = n_brain // 2e6), linear scaling, clipped to [0, 1], outside the brain set to 0.
"""
import hashlib
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

log = logging.getLogger(__name__)

ALLEN = 'https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf'
# MD5 sums of the files as downloaded on 2026-11-01 (they equal the S3 ETags of the Allen bucket).
FILES = {
    'annotation_25': (f'{ALLEN}/annotation/ccf_2017/annotation_25.nrrd', '5012b7fa0c0fd23dc455462e9b6298f4', 4035363),
    'annotation_10': (f'{ALLEN}/annotation/ccf_2017/annotation_10.nrrd', '39855606cb6138718974dc93a8e9d901', 32802468),
    'nissl_25': (f'{ALLEN}/ara_nissl/ara_nissl_25.nrrd', 'f401225e3b161679be88bd702155a394', 136232577),
    'nissl_10': (f'{ALLEN}/ara_nissl/ara_nissl_10.nrrd', '8d31015324d7bd52f331468a18908721', 2169935951),
    'structures': ('https://api.brain-map.org/api/v2/structure_graph_download/1.json',
                   '2edb440f2c6afd463f6261712ba5bb6f', 637735),
}
RAW_NAMES = {'annotation_25': 'annotation_25.nrrd', 'annotation_10': 'annotation_10.nrrd',
             'nissl_25': 'ara_nissl_25.nrrd', 'nissl_10': 'ara_nissl_10.nrrd', 'structures': 'structure_graph_1.json'}
SHAPES = {25: (528, 320, 456), 10: (1320, 800, 1140)}
CACHE_VERSION = 1


class AtlasError(RuntimeError):
    pass


def default_atlas_dir():
    env = os.environ.get('SLICE2CCF_ATLAS_DIR')
    if env:
        return Path(env).expanduser()
    if sys.platform == 'win32':
        base = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local'))
    elif sys.platform == 'darwin':
        base = Path.home() / 'Library' / 'Caches'
    else:
        base = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'))
    return base / 'slice2ccf' / 'allen_ccfv3_2017'


# ----------------------------------------------------------------------------- download
def md5sum(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def download(url, dest, md5=None, retries=3, timeout=120):
    """Stream `url` to `dest` (via dest.part), checking the MD5 on the fly. Returns the MD5."""
    dest = Path(dest)
    tmp = dest.with_name(dest.name + '.part')
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            h = hashlib.md5()
            with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, 'wb') as fh:
                total = int(r.headers.get('Content-Length') or 0)
                done, t_last = 0, time.time()
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    fh.write(b)
                    h.update(b)
                    done += len(b)
                    if time.time() - t_last > 15:
                        t_last = time.time()
                        log.info('  %s: %.0f / %.0f MB', dest.name, done / 1e6, total / 1e6)
            got = h.hexdigest()
            if md5 and got != md5:
                raise AtlasError(f'checksum mismatch for {url}: got {got}, expected {md5}')
            os.replace(tmp, dest)
            return got
        except (urllib.error.URLError, OSError, AtlasError) as e:
            last_err = e
            log.warning('download attempt %d/%d of %s failed: %s', attempt, retries, url, e)
            time.sleep(5 * attempt)
    raise AtlasError(f'could not download {url}: {last_err}')


def _structures_ok(path):
    """Content check for the structure graph (the live API file may be re-serialised over time)."""
    try:
        g = json.load(open(path))['msg'][0]
        return g['id'] == 997 and len(g['children']) > 0
    except Exception:
        return False


@contextmanager
def _lock(path):
    """Advisory lock so that parallel jobs do not download/build the same cache twice (POSIX only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, 'a+')
    try:
        try:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX)
        except ImportError:        # Windows: no lock; outputs are still written atomically
            pass
        yield
    finally:
        fh.close()


def fetch(atlas_dir=None, resolutions=(10, 25), source_dir=None, verify_existing=True):
    """Make sure the raw files for `resolutions` are in atlas_dir/raw, downloading what is missing.
    `source_dir`: a folder that already holds some of the files (same names); they are verified and copied
    instead of downloaded."""
    atlas_dir = Path(atlas_dir or default_atlas_dir())
    raw = atlas_dir / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    keys = ['structures'] + [f'{k}_{r}' for r in resolutions for k in ('annotation', 'nissl')]
    manifest = {}
    with _lock(atlas_dir / '.lock'):
        for k in keys:
            url, md5, size = FILES[k]
            dest = raw / RAW_NAMES[k]
            if dest.exists() and dest.stat().st_size > 0:
                got = md5sum(dest) if verify_existing else md5
                if got == md5 or (k == 'structures' and _structures_ok(dest)):
                    manifest[k] = {'file': dest.name, 'md5': got, 'url': url}
                    continue
                log.warning('%s exists but has MD5 %s (expected %s); fetching again', dest, got, md5)
            src = Path(source_dir) / RAW_NAMES[k] if source_dir else None
            if src is not None and src.exists():
                got = md5sum(src)
                if got == md5:
                    log.info('copying verified %s from %s', src.name, source_dir)
                    import shutil
                    tmp = dest.with_name(dest.name + '.part')
                    shutil.copyfile(src, tmp)
                    os.replace(tmp, dest)
                    manifest[k] = {'file': dest.name, 'md5': got, 'url': url, 'copied_from': str(src)}
                    continue
                log.warning('%s has MD5 %s, expected %s: not used', src, got, md5)
            log.info('downloading %s (%.0f MB)', url, size / 1e6)
            if k == 'structures':
                got = download(url, dest, md5=None)
                if got != md5:
                    if not _structures_ok(dest):
                        raise AtlasError(f'{dest} is not a valid Allen structure graph')
                    log.warning('structure graph MD5 %s differs from the pinned %s; content checks passed', got, md5)
            else:
                got = download(url, dest, md5=md5)
            manifest[k] = {'file': dest.name, 'md5': got, 'url': url}
    return manifest


# ----------------------------------------------------------------------------- cache build
_NRRD_TYPES = {'unsigned int': '<u4', 'uint': '<u4', 'uint32': '<u4', 'uint32_t': '<u4', 'float': '<f4',
               'unsigned short': '<u2', 'ushort': '<u2', 'uint16': '<u2', 'uint16_t': '<u2', 'short': '<i2',
               'int': '<i4', 'double': '<f8', 'unsigned char': 'u1', 'uchar': 'u1', 'uint8': 'u1'}


def _iter_nrrd_bytes(fh, enc, chunk=1 << 22):
    """Yield the decoded data bytes of an attached nrrd payload (raw or gzip), in bounded pieces."""
    import zlib
    if enc == 'raw':
        while True:
            b = fh.read(chunk)
            if not b:
                return
            yield b
    elif enc in ('gzip', 'gz'):
        d = zlib.decompressobj(zlib.MAX_WBITS | 16)
        while True:
            data = fh.read(chunk)
            pending = data
            while pending:
                yield d.decompress(pending, 1 << 26)
                pending = d.unconsumed_tail
            if not data or d.eof:
                break
        yield d.flush()
    else:
        raise AtlasError(f'nrrd encoding {enc!r} not supported')


def _read_nrrd(path, block_bytes=1 << 28):
    """Read a 3D nrrd (raw or gzip) as a C-ordered (AP, DV, ML) array, streaming the decompression and
    transposing blocks of ML planes on the fly (nrrd stores the first axis fastest). Peak memory is the volume
    plus one block (pynrrd needs about twice the volume, and then a slow transpose)."""
    import nrrd
    with open(path, 'rb') as fh:
        header = nrrd.read_header(fh)
        if 'data file' in header or 'datafile' in header:
            raise AtlasError(f'{path}: detached nrrd data is not supported')
        n0, n1, n2 = (int(v) for v in header['sizes'])
        dt = np.dtype(_NRRD_TYPES[header['type']])
        if dt.itemsize > 1 and header.get('endian', 'little') == 'big':
            dt = dt.newbyteorder('>')
        plane = n0 * n1 * dt.itemsize                      # one ML plane: (DV, AP) with AP fastest
        k = max(1, min(n2, block_bytes // plane))
        out = np.empty((n0, n1, n2), dt)
        buf = np.empty(k * plane, np.uint8)
        fill, m0 = 0, 0

        def flush(nbytes):
            nonlocal m0
            kk = nbytes // plane
            planes = buf[:kk * plane].view(dt).reshape(kk, n1, n0)       # (ML, DV, AP)
            for j in range(n1):                                          # 2D transposes stay cache-friendly
                out[:, j, m0:m0 + kk] = planes[:, j, :].T
            m0 += kk

        for b in _iter_nrrd_bytes(fh, header.get('encoding', 'raw')):
            mv = memoryview(b)
            while len(mv):
                take = min(len(mv), buf.size - fill)
                buf[fill:fill + take] = np.frombuffer(mv[:take], np.uint8)
                fill += take
                mv = mv[take:]
                if fill == buf.size:
                    flush(fill)
                    fill = 0
        if fill:
            if fill % plane:
                raise AtlasError(f'{path}: truncated data')
            flush(fill)
    if m0 != n2:
        raise AtlasError(f'{path}: expected {n2} planes of data, got {m0}')
    return out, header


class _NpyWriter:
    """Write a C-ordered .npy file chunk by chunk with plain sequential writes (no memory map)."""

    def __init__(self, path, dtype, shape):
        self.fh = open(path, 'wb')
        self.dtype = np.dtype(dtype)
        np.lib.format.write_array_header_1_0(self.fh, {'descr': np.lib.format.dtype_to_descr(self.dtype),
                                                       'fortran_order': False, 'shape': tuple(shape)})

    def write(self, chunk):
        np.ascontiguousarray(chunk, dtype=self.dtype).tofile(self.fh)

    def close(self):
        self.fh.close()


def _build_resolution(atlas_dir, res):
    """Derived arrays for one resolution (see module docstring). Peak memory: one raw volume (4.8 GB at 10 um)
    plus a packed brain mask and one slab."""
    raw, cache = atlas_dir / 'raw', atlas_dir / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    out_idx, out_lut, out_nis = (cache / f'annotation_{res}_idx.npy', cache / f'annotation_{res}_lut.npy',
                                 cache / f'nissl_{res}_norm.npy')
    tmp = {f: f.with_name(f.name[:-4] + '.tmp.npy') for f in (out_idx, out_lut, out_nis)}
    t0 = time.time()
    # ---- annotation -> compact index + lookup table
    ann, _ = _read_nrrd(raw / RAW_NAMES[f'annotation_{res}'])
    shape = ann.shape
    if res in SHAPES and shape != SHAPES[res]:
        raise AtlasError(f'annotation_{res} has shape {shape}, expected {SHAPES[res]}')
    step_ap = max(1, int(4e7 // (shape[1] * shape[2])))     # AP slab of ~40 M voxels
    chunks = range(0, shape[0], step_ap)
    u = np.unique(np.concatenate([np.unique(ann[i:i + step_ap]) for i in chunks]))
    if u[0] != 0 or len(u) >= 65535:
        raise AtlasError(f'unexpected annotation labels: {u[:3]} ... ({len(u)} labels)')
    w = _NpyWriter(tmp[out_idx], np.uint16, shape)
    brain_bits, n_brain = [], 0
    for i in chunks:
        a = ann[i:i + step_ap]
        w.write(np.searchsorted(u, a).astype(np.uint16))
        b = a != 0
        n_brain += int(np.count_nonzero(b))
        brain_bits.append(np.packbits(b, axis=None))
    w.close()
    del ann, a, b               # `a` is a view: it would keep the whole annotation volume alive
    log.info('annotation %d um: %d labels, %d brain voxels (%.0fs)', res, len(u), n_brain, time.time() - t0)
    # ---- Nissl -> [0, 1] scaling identical to the prototype (percentiles of every k-th brain voxel)
    nis, _ = _read_nrrd(raw / RAW_NAMES[f'nissl_{res}'])
    if nis.shape != shape:
        raise AtlasError(f'nissl_{res} has shape {nis.shape}, expected {shape}')

    def brain(j, i):
        n = min(step_ap, shape[0] - i) * shape[1] * shape[2]
        return np.unpackbits(brain_bits[j], count=n).astype(bool).reshape((-1,) + shape[1:])

    k = max(1, n_brain // 2_000_000)
    sub, offset = [], 0
    for j, i in enumerate(chunks):
        v = nis[i:i + step_ap][brain(j, i)]
        sub.append(v[(-offset) % k::k])
        offset += v.size
    sub = np.concatenate(sub)
    lo, hi = np.percentile(sub, [1.0, 99.5])
    w = _NpyWriter(tmp[out_nis], np.float32, shape)
    for j, i in enumerate(chunks):
        o = nis[i:i + step_ap].astype(np.float32)
        o -= lo
        o /= (hi - lo)
        np.clip(o, 0, 1, out=o)
        o[~brain(j, i)] = 0
        w.write(o)
    w.close()
    del nis
    np.save(tmp[out_lut], u.astype(np.uint32))
    for f in (out_idx, out_nis, out_lut):
        os.replace(tmp[f], f)
    log.info('nissl %d um scaled with p1=%.4g p99.5=%.4g (%.0fs)', res, lo, hi, time.time() - t0)
    return {'res_um': res, 'n_labels': int(len(u)), 'n_brain_voxels': n_brain, 'nissl_p1': float(lo),
            'nissl_p99_5': float(hi), 'subsample_step': int(k)}


def ensure_atlas(atlas_dir=None, resolutions=(10, 25), source_dir=None):
    """Download (if needed) and build the cache for `resolutions`. Safe to call before every run."""
    atlas_dir = Path(atlas_dir or default_atlas_dir())
    man_path = atlas_dir / 'MANIFEST.json'
    man = json.load(open(man_path)) if man_path.exists() else {}
    built = man.get('built', {})
    need = [r for r in resolutions if str(r) not in built or not _cache_complete(atlas_dir, r)]
    if not need and (atlas_dir / 'raw' / RAW_NAMES['structures']).exists():
        return atlas_dir
    files = fetch(atlas_dir, resolutions, source_dir=source_dir)
    with _lock(atlas_dir / '.build.lock'):
        man = json.load(open(man_path)) if man_path.exists() else {}
        built = man.get('built', {})
        for r in resolutions:
            if str(r) in built and _cache_complete(atlas_dir, r):
                continue
            log.info('building the %d um atlas cache in %s (one-time)', r, atlas_dir / 'cache')
            built[str(r)] = _build_resolution(atlas_dir, r)
        man.update({'cache_version': CACHE_VERSION, 'files': {**man.get('files', {}), **files}, 'built': built,
                    'source': 'Allen Mouse Brain CCFv3, 2017 annotation (Wang et al. 2020, Cell)'})
        tmp = man_path.with_name('MANIFEST.json.tmp')
        json.dump(man, open(tmp, 'w'), indent=1)
        os.replace(tmp, man_path)
    return atlas_dir


def _cache_complete(atlas_dir, res):
    c = Path(atlas_dir) / 'cache'
    return all((c / f).exists() for f in (f'annotation_{res}_idx.npy', f'annotation_{res}_lut.npy',
                                          f'nissl_{res}_norm.npy'))


def verify(atlas_dir=None):
    """Re-check the MD5 of every raw file. Returns {key: (ok, md5)}."""
    atlas_dir = Path(atlas_dir or default_atlas_dir())
    out = {}
    for k, (url, md5, size) in FILES.items():
        p = atlas_dir / 'raw' / RAW_NAMES[k]
        if not p.exists():
            out[k] = (None, None)
            continue
        got = md5sum(p)
        out[k] = (got == md5 or (k == 'structures' and _structures_ok(p)), got)
    return out


# ----------------------------------------------------------------------------- access
class VolumeSampler:
    """Sampling of an (AP, DV, ML) .npy volume that reads only the AP slab the query needs.

    Slabs are read with large sequential file reads (memory-mapped page faults are slow on network
    filesystems such as Lustre). Results equal scipy.ndimage.map_coordinates on the full volume (order 1,
    mode 'constant', cval 0, no prefilter), and nearest-neighbour lookups equal rounding the voxel index,
    because the slab always contains every voxel the interpolation touches."""

    def __init__(self, path, res, lut=None):
        self.path = Path(path)
        mm = np.load(self.path, mmap_mode='r')
        if not mm.flags.c_contiguous:
            raise AtlasError(f'{path} is not C-ordered')
        self.shape, self.dtype, self._offset = mm.shape, mm.dtype, int(mm.offset)
        del mm
        self._row_bytes = int(np.prod(self.shape[1:])) * self.dtype.itemsize
        self.res = float(res)
        self.lut = lut
        self._lo, self._hi, self._slab = 0, 0, None

    def _read(self, lo, hi):
        out = np.empty((hi - lo,) + tuple(self.shape[1:]), self.dtype)
        with open(self.path, 'rb') as fh:
            fh.seek(self._offset + lo * self._row_bytes)
            n = fh.readinto(memoryview(out).cast('B'))
        if n != out.nbytes:
            raise AtlasError(f'short read from {self.path}')
        return out

    def _need(self, lo, hi):
        lo, hi = max(0, int(lo)), min(self.shape[0], int(hi))
        if hi <= lo:
            return False
        if self._slab is None or lo < self._lo or hi > self._hi:
            if self._slab is not None:
                lo, hi = min(lo, self._lo), max(hi, self._hi)
            self._slab = None
            self._slab = self._read(lo, hi)
            self._lo, self._hi = lo, hi
        return True

    def load_all(self):
        """The whole volume in memory (as one slab)."""
        self._need(0, self.shape[0])
        return self._slab

    def release(self):
        self._slab, self._lo, self._hi = None, 0, 0

    def sample(self, ap, dv, ml):
        """Trilinear interpolation at CCF um coordinates (flat arrays); 0 outside the volume."""
        r = self.res
        ia = np.ravel(ap) / r
        out_shape = ia.shape
        if ia.size == 0:
            return np.zeros(out_shape, np.float32)
        lo, hi = np.floor(np.nanmin(ia)) - 1, np.ceil(np.nanmax(ia)) + 2
        if not self._need(lo, hi):
            return np.zeros(out_shape, self.dtype)
        return ndi.map_coordinates(self._slab, np.vstack([ia - self._lo, np.ravel(dv) / r, np.ravel(ml) / r]),
                                   order=1, mode='constant', cval=0.0, prefilter=False)

    def nearest(self, ap, dv, ml):
        """Nearest-voxel values (through the lookup table if given); 0 outside the volume."""
        r = self.res
        idx = [np.rint(np.ravel(c) / r).astype(np.int64) for c in (ap, dv, ml)]
        ok = np.ones(idx[0].shape, bool)
        for i, n in zip(idx, self.shape):
            ok &= (i >= 0) & (i < n)
        dtype = self.lut.dtype if self.lut is not None else self.dtype
        out = np.zeros(idx[0].shape, dtype)
        if ok.any():
            self._need(idx[0][ok].min(), idx[0][ok].max() + 1)
            v = self._slab[idx[0][ok] - self._lo, idx[1][ok], idx[2][ok]]
            out[ok] = self.lut[v] if self.lut is not None else v
        return out


class Atlas:
    """Cached atlas at one resolution: label lookups and (optionally) normalised Nissl sampling."""

    def __init__(self, atlas_dir=None, res=10):
        atlas_dir = Path(atlas_dir or default_atlas_dir())
        if not _cache_complete(atlas_dir, res):
            raise AtlasError(f'no {res} um atlas cache in {atlas_dir}; run `slice2ccf atlas download` '
                             f'or call ensure_atlas()')
        c = atlas_dir / 'cache'
        self.dir, self.res = atlas_dir, float(res)
        self.lut = np.load(c / f'annotation_{res}_lut.npy')
        self.labels = VolumeSampler(c / f'annotation_{res}_idx.npy', res, lut=self.lut)
        self.nissl = VolumeSampler(c / f'nissl_{res}_norm.npy', res)
        self.shape = self.labels.shape
        self.n_lab = len(self.lut)

    def label_ids(self, ap, dv, ml):
        return self.labels.nearest(ap, dv, ml)

    def sample_nissl(self, ap, dv, ml):
        return self.nissl.sample(ap, dv, ml)

    def index_volume(self):
        """The whole compact label index (AP, DV, ML) in memory."""
        return self.labels.load_all()

    def release(self):
        self.labels.release()
        self.nissl.release()


# ----------------------------------------------------------------------------- ontology
def load_structures(atlas_dir=None):
    """Allen structure ontology (graph 1): id -> {acronym, name, parent, color, path (root..self), depth, graph_order}."""
    atlas_dir = Path(atlas_dir or default_atlas_dir())
    g = json.load(open(atlas_dir / 'raw' / RAW_NAMES['structures']))['msg'][0]
    out = {}
    stack = [(g, 0, ())]
    while stack:
        n, depth, parent_path = stack.pop()
        path = parent_path + (n['id'],)
        out[n['id']] = {'id': n['id'], 'acronym': n['acronym'], 'name': n['name'], 'parent': n['parent_structure_id'],
                        'color': n['color_hex_triplet'], 'path': list(path), 'depth': depth,
                        'graph_order': n['graph_order']}
        for ch in n['children']:
            stack.append((ch, depth + 1, path))
    return out
