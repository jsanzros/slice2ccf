"""Global slice-to-volume search: the CCF cutting plane (AP, pitch, yaw) and the in-plane placement
(rotation, scale, shear, translation, mirror) of one section, against the 25 um Allen annotation.

Objective: eta^2, the correlation ratio of the section intensity given the Allen region label under the pose
(the fraction of intensity variance explained by region membership). On real DAPI most of the signal is in
thin boundaries (DG granule layer, layer 1, ventricles, the outline), which region labels describe well.
NMI against the Allen Nissl/template passed a synthetic test but failed on real sections (dominated by the
outline), so it is not used. eta^2 leans on the outline too: on the three test registrations the brain-vs-outside
split alone gives 0.31-0.39 of totals of 0.60-0.65 (0.35-0.46 within the tissue).

Stage 1: every AP start (200 um apart) x 12 in-plane rotations (x 2 mirror states for hemibrains), each with
a short local fit of rotation, scale and translation (untilted plane).
Stage 2: full 9-parameter bounded local fits from the best distinct stage-1 candidates, 5 tilt starts each,
then a final polish of the 6 best distinct results.
"""
import logging
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize

from .pose import ML_MID, PARAMS, Pose, plane_summary, pose_to_ccf
from .preprocess import downsample

log = logging.getLogger(__name__)

SEARCH_RES = 25
SEARCH_FACTOR = 2.5         # working (10 um) image -> 25 um search image
RIM_UM = 300.0              # background rim around the tissue included in the objective


class SearchAtlas:
    """Compact 25 um annotation index for the eta^2 objective."""

    def __init__(self, atlas_dir, res=SEARCH_RES):
        c = Path(atlas_dir) / 'cache'
        self.idx = np.load(c / f'annotation_{res}_idx.npy')      # in memory (154 MB): random access is hot
        self.n_lab = len(np.load(c / f'annotation_{res}_lut.npy'))
        self.res = float(res)
        self.shape = self.idx.shape

    def brain_plane(self, i):
        return np.asarray(self.idx[i]) != 0


class SliceScorer:
    """eta^2 of the section image given the atlas label under a pose."""

    def __init__(self, atl, img, eval_mask, spacing, centre):
        yy, xx = np.nonzero(eval_mask)
        self.atl = atl
        self.x, self.y = xx * spacing[1], yy * spacing[0]
        self.v = img[yy, xx]
        v = self.v.astype(np.float64)
        self.vsum = v.sum()
        self.ss_tot = (v ** 2).sum() - self.vsum ** 2 / v.size
        self.centre = tuple(centre)

    def eta2(self, ap, dv, ml):
        atl = self.atl
        r = atl.res
        idx = [np.rint(c / r).astype(np.int64) for c in (ap, dv, ml)]
        ok = np.ones(idx[0].shape, bool)
        for i, n in zip(idx, atl.shape):
            ok &= (i >= 0) & (i < n)
        g = np.zeros(idx[0].shape, np.int64)
        g[ok] = atl.idx[idx[0][ok], idx[1][ok], idx[2][ok]]
        n = np.bincount(g, minlength=atl.n_lab)
        sg = np.bincount(g, weights=self.v, minlength=atl.n_lab)
        nz = n > 0
        return ((sg[nz] ** 2 / n[nz]).sum() - self.vsum ** 2 / self.v.size) / self.ss_tot

    def __call__(self, p, flip):
        return self.eta2(*pose_to_ccf(p, flip, self.x, self.y, self.centre))


# Optimisation runs on "virtual" parameters: isotropic log-scale + anisotropy instead of log_sx / log_sy, so
# that realistic tissue deformation can be bounded (iso 0.8-1.25, anisotropy and shear within +-5%).
VIRT = ['ap0', 'pitch', 'yaw', 'theta', 'log_s', 'log_an', 'shear', 'tm', 'td']
STEPS = {'ap0': 200.0, 'pitch': np.radians(3), 'yaw': np.radians(3), 'theta': np.radians(5), 'log_s': 0.05,
         'log_an': 0.02, 'shear': 0.02, 'tm': 200.0, 'td': 200.0}
ABS_BOUNDS = {'ap0': (0.0, 13200.0), 'pitch': (np.radians(-12), np.radians(12)),
              'yaw': (np.radians(-12), np.radians(12)), 'log_s': (np.log(0.8), np.log(1.25)),
              'log_an': (-0.05, 0.05), 'shear': (-0.05, 0.05)}


def to_virtual(p):
    v = {k: p[k] for k in ('ap0', 'pitch', 'yaw', 'theta', 'shear', 'tm', 'td')}
    v['log_s'] = 0.5 * (p['log_sx'] + p['log_sy'])
    v['log_an'] = 0.5 * (p['log_sx'] - p['log_sy'])
    return v


def from_virtual(v):
    p = {k: v[k] for k in ('ap0', 'pitch', 'yaw', 'theta', 'shear', 'tm', 'td')}
    p['log_sx'] = v['log_s'] + v['log_an']
    p['log_sy'] = v['log_s'] - v['log_an']
    return p


def optimise(scorer, p0, flip, names, maxfev, rel=None, ref=None):
    """Bounded Powell on `names`. `rel` = half-widths of a box centred on pose `ref` (default: the start),
    intersected with ABS_BOUNDS, so line searches cannot jump into another basin."""
    rel = rel or {}
    v0 = to_virtual(p0)
    vr = to_virtual(ref) if ref is not None else dict(v0)
    lims = {}
    for n in names:
        lo, hi = ABS_BOUNDS.get(n, (-np.inf, np.inf))
        if n in rel:
            lo, hi = max(lo, vr[n] - rel[n]), min(hi, vr[n] + rel[n])
        v0[n] = float(np.clip(v0[n], lo, hi))
        lims[n] = (lo, hi)

    def unpack(z):
        v = dict(v0)
        for n, zi in zip(names, z):
            v[n] = v0[n] + zi * STEPS[n]
        return from_virtual(v)

    def f(z):
        return -scorer(unpack(z), flip)

    b = [((lims[n][0] - v0[n]) / STEPS[n], (lims[n][1] - v0[n]) / STEPS[n]) for n in names]
    b = [(None if not np.isfinite(lo) else lo, None if not np.isfinite(hi) else hi) for lo, hi in b]
    r = minimize(f, np.zeros(len(names)), method='Powell', bounds=b,
                 options={'maxfev': maxfev, 'xtol': 0.02, 'ftol': 1e-5})
    return unpack(r.x), -r.fun, int(r.nfev)


# ----------------------------------------------------------------------------- worker state
_STATE = {}


def _init_worker(atlas_dir, spec):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    atl = SearchAtlas(atlas_dir)
    _STATE['atl'] = atl
    _STATE['scorer'] = SliceScorer(atl, *spec)


def atlas_centroid(atl, ap0, hemi):
    """Brain centroid (ML, DV) in the coronal atlas plane at ap0 (one hemisphere for hemibrains)."""
    i = int(np.clip(round(ap0 / atl.res), 0, atl.shape[0] - 1))
    m = atl.brain_plane(i)
    if hemi:
        m[:, : int(ML_MID / atl.res)] = False
    if m.sum() < 20:
        return None, 0.0
    dv, ml = np.nonzero(m)
    return (ml.mean() * atl.res, dv.mean() * atl.res), m.sum() * atl.res ** 2


def stage1_task(args):
    ap0, hemi, thetas, flips, section_area = args
    sc, atl = _STATE['scorer'], _STATE['atl']
    c, area = atlas_centroid(atl, ap0, hemi)
    if c is None or area < 0.15 * section_area:      # plane has (almost) no brain tissue there
        return []
    out = []
    for flip in flips:
        for th in thetas:
            p0 = dict(zip(PARAMS, [ap0, 0.0, 0.0, th, 0.0, 0.0, 0.0, c[0], c[1]]))
            p, s, nfev = optimise(sc, p0, flip, ['theta', 'log_s', 'tm', 'td'], maxfev=200,
                                  rel={'theta': np.radians(20), 'tm': 1500.0, 'td': 1500.0})
            out.append({'pose': p, 'flip': flip, 'score': s, 'ap_start': ap0, 'theta_start': th})
    return out


STAGE2_REL = {'ap0': 800.0, 'theta': np.radians(15), 'tm': 1000.0, 'td': 1000.0}
TILT_STARTS = [(0, 0), (5, 0), (-5, 0), (0, 5), (0, -5)]      # (pitch, yaw) starts in degrees
TOP_K = 8                                                     # distinct stage-1 candidates taken to stage 2


def stage2_task(args):
    cand, tilt = args
    sc = _STATE['scorer']
    ref, flip = dict(cand['pose']), cand['flip']
    p = dict(ref)
    p['pitch'], p['yaw'] = np.radians(tilt[0]), np.radians(tilt[1])
    p, s, n1 = optimise(sc, p, flip, ['ap0', 'theta', 'log_s', 'tm', 'td'], 500, STAGE2_REL, ref)
    p, s, n2 = optimise(sc, p, flip, VIRT, 2500, STAGE2_REL, ref)
    return {'pose': p, 'flip': flip, 'score': s, 'tilt_start': tilt,
            'from': {k: cand[k] for k in ('ap_start', 'theta_start', 'score')}, 'nfev': n1 + n2}


def polish_task(cand):
    sc = _STATE['scorer']
    rel = {'ap0': 300.0, 'theta': np.radians(5), 'tm': 300.0, 'td': 300.0}
    p, s, n = optimise(sc, cand['pose'], cand['flip'], VIRT, 3000, rel)
    out = dict(cand)
    out.update({'pose': p, 'score': s})
    return out


LOCAL_REL = {'ap0': 400.0, 'pitch': np.radians(4), 'yaw': np.radians(4), 'theta': np.radians(10),
             'tm': 600.0, 'td': 600.0}


def local_task(args):
    """Bounded local refinement of a given pose (e.g. DeepSlice's) from a tilt offset."""
    p0, flip, start, rel = args
    sc = _STATE['scorer']
    p = dict(p0)
    p['pitch'] += np.radians(start[0])
    p['yaw'] += np.radians(start[1])
    p, s1, _ = optimise(sc, p, flip, ['theta', 'log_s', 'tm', 'td'], 400, rel, p0)
    p, s2, _ = optimise(sc, p, flip, VIRT, 2500, rel, p0)
    return {'pose': p, 'flip': flip, 'score': s2, 'tilt_start': start}


def distinct(cands, k, ap_tol=500.0, th_tol=np.radians(25)):
    picked = []
    for c in sorted(cands, key=lambda c: -c['score']):
        ok = True
        for q in picked:
            dth = abs((c['pose']['theta'] - q['pose']['theta'] + np.pi) % (2 * np.pi) - np.pi)
            if c['flip'] == q['flip'] and abs(c['pose']['ap0'] - q['pose']['ap0']) < ap_tol and dth < th_tol:
                ok = False
                break
        if ok:
            picked.append(c)
        if len(picked) == k:
            break
    return picked


# ----------------------------------------------------------------------------- driver
def mp_context():
    method = os.environ.get('SLICE2CCF_MP_START') or ('forkserver' if sys.platform.startswith('linux') else 'spawn')
    return mp.get_context(method)


class _Pool:
    """Process pool with the search state in every worker; n_workers <= 1 runs in this process."""

    def __init__(self, n_workers, atlas_dir, spec):
        self.n = int(n_workers)
        self.args = (str(atlas_dir), spec)
        self.ex = None

    def __enter__(self):
        if self.n > 1:
            self._omp = os.environ.get('OMP_NUM_THREADS')
            os.environ['OMP_NUM_THREADS'] = '1'          # inherited by the workers
            self.ex = ProcessPoolExecutor(self.n, mp_context=mp_context(), initializer=_init_worker,
                                          initargs=self.args)
        else:
            _init_worker(*self.args)
        return self

    def map(self, fn, items):
        items = list(items)
        if self.ex is None:
            return [fn(it) for it in items]
        return list(self.ex.map(fn, items, chunksize=1))

    def __exit__(self, *exc):
        if self.ex is not None:
            self.ex.shutdown()
            if self._omp is None:
                os.environ.pop('OMP_NUM_THREADS', None)
            else:
                os.environ['OMP_NUM_THREADS'] = self._omp


def search_images(img10, mask10, sp10):
    """25 um image, evaluation mask (tissue + rim) and spacing used by the search."""
    f = SEARCH_FACTOR
    im = downsample(img10, f)
    mk = downsample(mask10.astype(np.float32), f) > 0.5
    ev = ndi.binary_dilation(mk, iterations=int(round(RIM_UM / (10 * f))))
    sp = (sp10[0] * mask10.shape[0] / im.shape[0], sp10[1] * mask10.shape[1] / im.shape[1])
    return im, ev, sp


def run_search(img10, mask10, sp10, hemi, atlas_dir, n_workers=8, centre=None):
    """img10: section image scaled to [0, 1] on the working grid; mask10: tissue mask; sp10: (dy, dx) um.
    Returns a dict with the best Pose, the ranked stage-2 candidates and the stage-1 AP profile."""
    t0 = time.time()
    if centre is None:
        yy, xx = np.nonzero(mask10)
        centre = (xx.mean() * sp10[1], yy.mean() * sp10[0])
    section_area = mask10.sum() * sp10[0] * sp10[1]
    im, ev, sp = search_images(img10, mask10, sp10)
    spec = (im, ev, sp, centre)
    thetas = list(np.radians(np.arange(0, 360, 30)))
    flips = [False, True] if hemi else [False]
    aps = np.arange(400.0, 13000.0, 200.0)
    with _Pool(n_workers, atlas_dir, spec) as pool:
        res1 = [r for rr in pool.map(stage1_task, [(a, hemi, thetas, flips, section_area) for a in aps]) for r in rr]
        log.info('search stage 1: %d local fits (%.0fs)', len(res1), time.time() - t0)
        prof = {}
        for r in res1:
            prof[r['ap_start']] = max(prof.get(r['ap_start'], -1), r['score'])
        top = distinct(res1, TOP_K)
        res2 = pool.map(stage2_task, [(c, t) for c in top for t in TILT_STARTS])
        res2 = distinct(res2, 6, ap_tol=250.0, th_tol=np.radians(10))
        res2 = pool.map(polish_task, res2)
    res2.sort(key=lambda r: -r['score'])
    log.info('search stage 2 done (%.0fs)', time.time() - t0)
    cands = []
    for r in res2:
        s = plane_summary(r['pose'], r['flip'], centre)
        log.info('  eta2 %.4f  AP %.0f um (bregma %+.2f mm) pitch %+.1f yaw %+.1f rot %.0f mirror %s scale %.3f/%.3f',
                 r['score'], s['ap_um'], s['bregma_ap_mm'], s['pitch_deg'], s['yaw_deg'], s['rotation_deg'],
                 r['flip'], s['scale_x'], s['scale_y'])
        cands.append({'pose': Pose(r['pose'], r['flip'], centre, {'score': float(r['score']), 'source': 'search'}),
                      'score': float(r['score']), 'from': r['from'], 'tilt_start': list(r['tilt_start'])})
    return {'best': cands[0]['pose'], 'candidates': cands, 'centre_um_xy': list(centre),
            'ap_profile_stage1': {f'{k:.0f}': float(v) for k, v in sorted(prof.items())},
            'runtime_s': time.time() - t0}


def score_pose(img10, mask10, sp10, pose, atlas_dir):
    """eta^2 of a pose on the 25 um search grid (same objective as the search)."""
    im, ev, sp = search_images(img10, mask10, sp10)
    return float(SliceScorer(SearchAtlas(atlas_dir), im, ev, sp, pose.centre)(pose.params, pose.flip))


def polish(img10, mask10, sp10, pose, atlas_dir, n_workers=5, rel=None,
           starts=((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2))):
    """Bounded local refinement of `pose` with the eta^2 objective (AP +-400 um, tilts +-4 deg, rotation
    +-10 deg, translation +-600 um by default), keeping the plane estimate it starts from."""
    rel = rel or LOCAL_REL
    im, ev, sp = search_images(img10, mask10, sp10)
    s0 = SliceScorer(SearchAtlas(atlas_dir), im, ev, sp, pose.centre)(pose.params, pose.flip)
    with _Pool(min(n_workers, len(starts)), atlas_dir, (im, ev, sp, pose.centre)) as pool:
        res = pool.map(local_task, [(pose.params, pose.flip, st, rel) for st in starts])
    best = max(res, key=lambda r: r['score'])
    return Pose(best['pose'], pose.flip, pose.centre, {'score': float(best['score']), 'score_start': float(s0),
                                                         'source': pose.extra.get('source', '') + '+polish'})
