"""Files for QuPath's ABBA extension (BIOP qupath-extension-abba 0.5) from a `slice2ccf register` result.

ABBA's "export registrations to QuPath" writes, for one image entry of a QuPath project, the atlas regions as
ImageJ ROIs and the atlas -> image transform. The extension's "Load Atlas Annotations" command and its script
"Compute_cell_centroid_atlas_coordinates.groovy" read them.
This module writes the same files:

<project>/<atlas>-Ontology.json                        Allen structure ontology in ABBA's format (if absent)
<project>/data/<entry id>/ABBA-RoiSet-<atlas>.zip      one composite ImageJ ROI per structure id (every annotation
                                                       label of the section and all its ancestors), named with the
                                                       id, plus 'Left' and 'Right'; full-resolution pixels, written
                                                       as shrunk pixel slabs (see "regions" below)
<project>/data/<entry id>/ABBA-Transform-<atlas>.json  atlas (mm) -> level-0 pixel transform

<atlas> is ABBA's legacy Allen atlas, "Adult Mouse Brain - Allen Brain Atlas V3p1". Its coordinates are CCF um /
1000 with X = AP, Y = DV, Z = ML, and it calls Z < 5.7 mm "Left", as slice2ccf does.

The transform is an imglib2 InvertibleRealTransformSequence in the JSON grammar of Warpy's RealTransformSerializer
(the reader the extension uses):
  0. AffineTransform3D   atlas mm -> q mm: the pose's plane ((p, q) along its in-plane axes, w along its normal)
     with the affine part of the deformation taken out, q = L^-1 (plane - b), where plane = L section + b is the
     least-squares affine map of section points to plane points over the tissue
  1..k. InvertibleWrapped2DTransformAs3D(WrappedIterativeInvertibleRealTransform(ThinplateSplineTransform)):
     the rest of the deformation, q -> section, as a chain of k thin-plate splines through the same landmark
     pixels, each moving them part of the way (stages n + t d, 0 = t_0 < ... < t_k = 1; k = 1 when one suffices)
  k+1. AffineTransform3D   section mm -> level-0 pixels (QuPath convention: pixel j spans [j, j + 1))
The extension maps detections with the inverse (pixel -> atlas): each spline is inverted iteratively by imglib2's
gradient descent (imglib2_inverse reproduces it). At the landmarks the inverse gives ccf.tif exactly; between them:
  - landmarks every 300 um followed the elastix field (600 um B-spline grid) to < 0.7 um, but not the segmentation
    fit, whose finest control grid is 80 um (up to 29-33 um on a test section); landmarks are therefore
    added where the inverse misses by more than 1 um (atlas um, to first order) on any tissue pixel (refine_chain);
  - the extension's descent stalls where a spline stretches tissue by about 2 (its line search then accepts steps
    that gain almost nothing), so the chain has as many splines as it takes to keep each one's stretch within
    0.8-1.6 on the tissue (chain_schedule).
The error of the inverse, computed the way the extension computes it, is measured on tissue pixels against ccf.tif
and reported in qupath_abba.json (docs/EXPORTS.md).

QuPath 0.5-0.7 converts ImageJ ROIs through java.awt.geom.Area, which can cut a region into adjacent pieces; its
conversion to JTS then drops some of them, and polygon outlines lose area on import (ABBA's own RoiSets too).
The regions are therefore written as pieces that survive that conversion (docs/EXPORTS.md).
"""
import json
import logging
import os
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

ATLAS_NAME = 'Adult Mouse Brain - Allen Brain Atlas V3p1'
NAMING_PROPERTY = 'acronym'
TPS_SPACING_UM = 300.0          # base landmark grid of the spline (the elastix B-spline grid is 600 um)
TPS_MARGIN_UM = 300.0           # landmarks also cover this much background around the tissue
TPS_TOL_UM = 1.0                # landmarks are added until the spline's inverse (pixel -> atlas) misses the
                                # deformation by less than this (atlas um, first order) on every tissue pixel
TPS_PEAK_UM = 80.0              # per round, one landmark at each local maximum of the miss within this radius (the
                                # finest control grid of the segmentation fit)
TPS_MAX_LANDMARKS = 6000        # dense spline solve: 0.3 GB and seconds at this size
TPS_MAX_ROUNDS = 40
TPS_CHECK_UM = 2.0              # warn when the transform differs from ccf.tif by more than this (the e2e test's limit)
TPS_STRETCH_BAND = (0.8, 1.6)   # each spline of the chain stretches tissue by factors (singular values of its
                                # Jacobian) in this band, where every step of the extension's inverse cuts the error by
                                # at least ~20%; near a stretch of 2 its line search accepts steps that gain ~nothing
TPS_MAX_CHAIN = 8               # at most this many splines in the chain
CHECK_POINTS = 4000             # tissue pixels used to measure the transform error
# the extension inverts the spline with imglib2's InverseRealTransformGradientDescent (imglib2-realtransform 4.0.4),
# which Warpy's reader configures with tolerance 1e-6 (mm here) and 1000 iterations; its minimum step is 1e-9
IMGLIB2_TOL, IMGLIB2_MAX_ITERS, IMGLIB2_MIN_STEP = 1e-6, 1000, 1e-9
LEFT, RIGHT = 'Left', 'Right'
# fields of ABBA's ontology nodes (the Allen structure graph's, as strings), in the order ABBA writes them
ONTOLOGY_KEYS = ('ontology_id', 'graph_order', 'atlas_id', 'acronym', 'name', 'parent_structure_id', 'id',
                 'color_hex_triplet', 'hemisphere_id', 'st_level')


def roiset_filename(atlas=ATLAS_NAME):
    return f'ABBA-RoiSet-{atlas}.zip'


def transform_filename(atlas=ATLAS_NAME):
    return f'ABBA-Transform-{atlas}.json'


def ontology_filename(atlas=ATLAS_NAME):
    return f'{atlas}-Ontology.json'


# ----------------------------------------------------------------------------- ontology
def abba_ontology(graph_root, name=ATLAS_NAME):
    """ABBA's ontology JSON (what AtlasHelper.saveOntologyToJsonFile writes for its Allen atlases) from the Allen
    structure graph (`structure_graph_1.json`, msg[0]): every field as a string, missing ones as "0" (the Java
    int default), the colour as [r, g, b, 255], children in graph order."""
    def node(n):
        c = n['color_hex_triplet']
        return {'id': int(n['id']), 'color': [int(c[i:i + 2], 16) for i in (0, 2, 4)] + [255],
                'data': {k: '0' if n.get(k) is None else str(n[k]) for k in ONTOLOGY_KEYS},
                'children': [node(ch) for ch in n['children']]}
    return {'name': name, 'namingProperty': NAMING_PROPERTY, 'root': node(graph_root)}


def ontology_ids(ontology):
    ids, stack = set(), [ontology['root']]
    while stack:
        n = stack.pop()
        ids.add(int(n['id']))
        stack.extend(n.get('children', []))
    return ids


# ----------------------------------------------------------------------------- transform
def plane_basis(pose):
    """(B, t): CCF um = B @ [p, q, w] + t, with (p, q) the pose's section coordinates (um, after the
    deformation) and w the distance from the plane (um) along its unit normal."""
    M, t = pose.affine()
    nrm = np.cross(M[:, 0], M[:, 1])
    return np.column_stack([M, nrm / np.linalg.norm(nrm)]), t


def landmark_pixels(tissue, spacing_um_yx, step_um=TPS_SPACING_UM, margin_um=TPS_MARGIN_UM):
    """(rows, cols) of the regular landmark grid of working pixels every `step_um`, over the tissue and `margin_um`
    around it."""
    from scipy import ndimage as ndi
    sy, sx = spacing_um_yx
    H, W = tissue.shape
    kr, kc = max(1, int(round(step_um / sy))), max(1, int(round(step_um / sx)))
    near = ndi.distance_transform_edt(~tissue, sampling=(sy, sx)) <= margin_um if tissue.any() \
        else np.ones_like(tissue, bool)
    rr, cc = np.meshgrid(np.arange(kr // 2, H, kr), np.arange(kc // 2, W, kc), indexing='ij')
    sel = near[rr, cc]
    if sel.sum() < 10:                     # tiny tissue: use the whole grid
        sel[:] = True
    return rr[sel], cc[sel]


def stage_points(rows, cols, disp_um, spacing_um_yx, t=1.0):
    """Points n + t * displacement(n) (mm) of the working pixels (rows, cols); n = (col * dx, row * dy). t = 0 gives
    the section points, t = 1 the plane points."""
    sy, sx = spacing_um_yx
    rows, cols = np.asarray(rows), np.asarray(cols)
    n = np.stack([cols * sx, rows * sy], 1) / 1000.0
    return n + t * np.stack([disp_um[0][rows, cols], disp_um[1][rows, cols]], 1) / 1000.0


def tps_landmarks(disp_um, tissue, spacing_um_yx, step_um=TPS_SPACING_UM, margin_um=TPS_MARGIN_UM):
    """Landmarks of a single plane -> section spline, in mm, as (src, tgt) arrays of shape (n, 2): section points
    n = (col * dx, row * dy) on the regular grid of landmark_pixels and the plane points src = n + displacement."""
    rr, cc = landmark_pixels(tissue, spacing_um_yx, step_um, margin_um)
    return stage_points(rr, cc, disp_um, spacing_um_yx, 1.0), stage_points(rr, cc, disp_um, spacing_um_yx, 0.0)


def displacement_gradient(disp_um, spacing_um_yx):
    """grad d (unitless), (H, W, 2, 2) with [..., c, j] = d disp_c / d x_j (x_0 = x, x_1 = y)."""
    sy, sx = spacing_um_yx
    return np.stack([np.stack([np.gradient(disp_um[c], sx, axis=1), np.gradient(disp_um[c], sy, axis=0)], -1)
                     for c in (0, 1)], -2)


def chain_stretch(A, ts):
    """Smallest and largest stretch (singular values of the Jacobian) of the splines of a chain on pixels with
    displacement gradients A (n, 2, 2): spline i maps stage t_i to stage t_(i-1) (n + t d), so its Jacobian is
    (I + t_(i-1) A)(I + t_i A)^-1. Infinite where a stage folds."""
    I = np.eye(2)
    lo, hi = np.inf, 0.0
    G0 = I + ts[0] * A
    for t in ts[1:]:
        G = I + t * A
        det = G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] * G[:, 1, 0]
        if not (det > 0).all():
            return 0.0, np.inf
        sv = np.linalg.svd(G0 @ np.linalg.inv(G), compute_uv=False)
        lo, hi = min(lo, float(sv[:, 1].min())), max(hi, float(sv[:, 0].max()))
        G0 = G
    return lo, hi


def chain_schedule(disp_um, tissue, spacing_um_yx, band=TPS_STRETCH_BAND, max_k=TPS_MAX_CHAIN):
    """Stages 0 = t_0 < ... < t_k = 1 of the chain of splines that carries the displacement: the fewest splines
    whose stretch on the tissue stays inside `band`, with stages evenly spaced or geometric for the strongest
    compression (equal ratios there). Returns (ts, record)."""
    if not tissue.any():
        return np.array([0.0, 1.0]), {'k': 1, 'stretch': [1.0, 1.0], 'in_band': True}
    A = displacement_gradient(disp_um, spacing_um_yx)[tissue]
    sv = np.linalg.svd(np.linalg.inv(np.eye(2) + A), compute_uv=False)     # stretch of the single spline
    c = 1.0 / float(sv[:, 0].max())
    best = None
    for k in range(1, max_k + 1):
        cands = [np.linspace(0.0, 1.0, k + 1)]
        if k > 1 and abs(c - 1.0) > 1e-6:
            cands.append((1.0 - c ** (np.arange(k + 1) / k)) / (1.0 - c))
        for ts in cands:
            lo, hi = chain_stretch(A, ts)
            excess = max(np.log(hi / band[1]) if np.isfinite(hi) else np.inf, np.log(band[0] / lo) if lo > 0
                         else np.inf, 0.0)
            if best is None or excess < best[0]:
                best = (excess, ts, lo, hi)
            if excess == 0.0:
                return ts, {'k': k, 'ts': ts.tolist(), 'stretch': [lo, hi], 'in_band': True,
                            'single_spline_stretch': [float(sv[:, 1].min()), float(sv[:, 0].max())]}
    _, ts, lo, hi = best
    return ts, {'k': len(ts) - 1, 'ts': ts.tolist(), 'stretch': [lo, hi], 'in_band': False,
                'single_spline_stretch': [float(sv[:, 1].min()), float(sv[:, 0].max())]}


def chain_landmarks(rows, cols, ts, disp_um, spacing_um_yx):
    """(src, tgt) of each spline of the chain, from the section side: spline i maps the stage-t_i points of the
    landmark pixels to their stage-t_(i-1) points."""
    st = [stage_points(rows, cols, disp_um, spacing_um_yx, t) for t in ts]
    return [(st[i], st[i - 1]) for i in range(1, len(ts))]


def _chain_miss(splines, stages, to_atlas):
    """Error (um) of the chain's inverse at tissue pixels, to first order: the inverse of spline i starts from the
    output of spline i-1's inverse, so with r_i = spline_i(stage_i) - stage_(i-1) the error propagates as
    delta_i = J_i^-1 (delta_(i-1) - r_i), delta_0 = 0; the miss is |to_atlas @ delta_k|. Infinite where a spline
    folds (J not orientation-preserving)."""
    delta = np.zeros_like(stages[0])
    bad = np.zeros(len(delta), bool)
    for i, tps in enumerate(splines, 1):
        f, J = tps.apply_jacobian(stages[i])
        v = delta - (f - stages[i - 1])
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        bad |= ~(det > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            delta = np.stack([J[:, 1, 1] * v[:, 0] - J[:, 0, 1] * v[:, 1],
                              J[:, 0, 0] * v[:, 1] - J[:, 1, 0] * v[:, 0]], 1) / det[:, None]
    with np.errstate(invalid='ignore'):
        miss = np.linalg.norm(delta @ np.asarray(to_atlas, float).T, axis=1) * 1000.0
    miss[bad | ~np.isfinite(miss)] = np.inf
    return miss


def refine_chain(rows, cols, ts, disp_um, tissue, spacing_um_yx, to_atlas=None, tol_um=TPS_TOL_UM,
                 peak_um=TPS_PEAK_UM, max_landmarks=TPS_MAX_LANDMARKS, max_rounds=TPS_MAX_ROUNDS):
    """Landmark pixels added to the chain of splines (shared by all of them; rows, cols from landmark_pixels) until
    its inverse, which maps pixels to the atlas, follows the displacement on tissue.
    The miss at a tissue pixel is the error of the chain's inverse there to first order (_chain_miss), mapped by
    `to_atlas` (3 x 2: atlas um; None: um of the displacement's frame). Each round fits the splines and adds the
    pixels at every local maximum of the miss (within `peak_um`) above `tol_um`. Rounds evaluate every 2nd tissue
    pixel in each direction until none misses by more than `tol_um`, then every tissue pixel; they stop when no
    pixel misses by more than `tol_um`, at `max_landmarks` per spline or after `max_rounds`.
    Returns (rows, cols, record)."""
    from scipy import ndimage as ndi
    M = np.eye(2) if to_atlas is None else np.asarray(to_atlas, float)
    sy, sx = spacing_um_yx
    rows, cols = np.asarray(rows), np.asarray(cols)
    rec = {'tol_um': tol_um, 'peak_um': peak_um, 'n_grid': int(len(rows)), 'rounds': 0, 'k': len(ts) - 1,
           'miss': 'first-order error of the inverse, ' + ('atlas um' if to_atlas is not None else 'um')}
    if not tissue.any():
        rec.update(n_added=0, evaluated_stride=1, max_miss_um=0.0, p99_miss_um=0.0, n_px_folded=0, converged=True)
        return rows, cols, rec
    fit = lambda: [ThinPlateSpline(s_, t_) for s_, t_ in chain_landmarks(rows, cols, ts, disp_um, spacing_um_yx)]
    splines, converged = fit(), False
    for stride in (2, 1):
        sub = tissue[::stride, ::stride]
        sr, sc = np.nonzero(sub)
        pr, pc = sr * stride, sc * stride
        stages = [stage_points(pr, pc, disp_um, spacing_um_yx, t) for t in ts]
        k = max(1, int(round(peak_um / (stride * min(sy, sx)))))
        img = np.full(sub.shape, -1.0)
        while True:
            miss = _chain_miss(splines, stages, M)
            converged = bool(miss.max() < tol_um)
            if converged or len(rows) >= max_landmarks or rec['rounds'] >= max_rounds:
                break
            img[sr, sc] = miss
            new = np.nonzero(((img == ndi.maximum_filter(img, size=2 * k + 1)) & (img > tol_um))[sr, sc])[0]
            new = new[np.argsort(-miss[new])][:max_landmarks - len(rows)]
            rows, cols = np.concatenate([rows, pr[new]]), np.concatenate([cols, pc[new]])
            splines = fit()
            rec['rounds'] += 1
        if not converged:
            break
    fin = np.isfinite(miss)
    rec.update(n_added=int(len(rows) - rec['n_grid']), evaluated_stride=stride,
               max_miss_um=float(miss[fin].max()) if fin.any() else None,
               p99_miss_um=float(np.percentile(miss[fin], 99)) if fin.any() else None,
               n_px_folded=int((~fin).sum()), converged=converged)
    return rows, cols, rec


def refine_landmarks(src, tgt, disp_um, tissue, spacing_um_yx, to_atlas=None, **kw):
    """refine_chain for a single spline whose landmarks (src, tgt) come from tps_landmarks with the same
    displacement. Returns (src, tgt, record)."""
    sy, sx = spacing_um_yx
    rows = np.rint(np.asarray(tgt)[:, 1] * 1000.0 / sy).astype(int)
    cols = np.rint(np.asarray(tgt)[:, 0] * 1000.0 / sx).astype(int)
    rows, cols, rec = refine_chain(rows, cols, np.array([0.0, 1.0]), disp_um, tissue, spacing_um_yx, to_atlas, **kw)
    return stage_points(rows, cols, disp_um, spacing_um_yx, 1.0), stage_points(rows, cols, disp_um,
                                                                             spacing_um_yx, 0.0), rec


def _inverse_miss(tps, p, n, to_atlas):
    """_chain_miss for one spline: error (um) of its inverse at section points n (mm) whose plane points are p."""
    return _chain_miss([tps], [n, p], to_atlas)


def _affine3d(R, s):
    return {'type': 'AffineTransform3D',
            'affinetransform3d': [float(v) for v in np.column_stack([R, s]).ravel()]}


def plane_affine(disp_um, tissue, spacing_um_yx):
    """Least-squares affine map from section points to plane points (n -> n + displacement, mm) over the tissue
    pixels, as (L, b): plane = L @ section + b."""
    sy, sx = spacing_um_yx
    rr, cc = np.nonzero(tissue)
    if rr.size < 3:
        return np.eye(2), np.zeros(2)
    n = np.stack([cc * sx, rr * sy], 1) / 1000.0
    p = n + np.stack([disp_um[0][rr, cc], disp_um[1][rr, cc]], 1) / 1000.0
    coef = np.linalg.lstsq(np.column_stack([n, np.ones(len(n))]), p, rcond=None)[0]
    return coef[:2].T, coef[2]


def residual_displacement(disp_um, L, b, spacing_um_yx):
    """The displacement (um) from section points n to the plane points mapped back by the affine part:
    L^-1 (n + displacement - b) - n."""
    sy, sx = spacing_um_yx
    H, W = disp_um.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W]
    n = np.stack([xx * sx, yy * sy]) / 1000.0
    q = np.einsum('ij,jhw->ihw', np.linalg.inv(L), n + disp_um / 1000.0 - np.asarray(b)[:, None, None])
    return (q - n) * 1000.0


def transform_json(pose, src_mm, tgt_mm, grid, affine=None):
    """The ABBA-Transform JSON (atlas mm -> level-0 pixels) for a pose, spline landmarks and the result's `grid`
    record (report.json). src_mm, tgt_mm: the landmarks of one spline, or lists of them for a chain of splines in
    the order the forward map applies them (plane side first). Without `affine` the splines map plane points to
    section points (mm); with affine = (L, b) (plane = L @ q + b) they map the points q, and the first element
    carries q = L^-1 (plane - b)."""
    B, t = plane_basis(pose)
    R0 = np.linalg.inv(B)
    s0 = -R0 @ (np.asarray(t, float) / 1000.0)
    if affine is not None:
        Q = np.eye(3)
        Q[:2, :2] = np.linalg.inv(affine[0])
        q0 = np.zeros(3)
        q0[:2] = -Q[:2, :2] @ np.asarray(affine[1], float)
        R0, s0 = Q @ R0, Q @ s0 + q0
    sy, sx = grid['spacing_um_yx']
    ky, kx = grid['scale_full_per_px_yx']
    full_px_um = (sx / kx + sy / ky) / 2.0
    # section um x = col * dx has its centre at level-0 pixel X = (col + 0.5) * kx
    R2 = np.diag([1000.0 * kx / sx, 1000.0 * ky / sy, 1000.0 / full_px_um])
    s2 = np.array([0.5 * kx, 0.5 * ky, 0.0])
    if not isinstance(src_mm, (list, tuple)):
        src_mm, tgt_mm = [src_mm], [tgt_mm]
    seq = [_affine3d(R0, s0)]
    for s_, t_ in zip(src_mm, tgt_mm):
        tps = {'type': 'ThinplateSplineTransform', 'srcPts': np.asarray(s_, float).T.tolist(),
               'tgtPts': np.asarray(t_, float).T.tolist()}
        seq.append({'type': 'InvertibleWrapped2DTransformAs3D',
                    'wrappedTransform': {'type': 'WrappedIterativeInvertibleRealTransform', 'wrappedTransform': tps}})
    seq.append(_affine3d(R2, s2))
    out = {'type': 'InvertibleRealTransformSequence', 'size': len(seq)}
    out.update({f'realTransform_{i}': tr for i, tr in enumerate(seq)})
    return out


_POOL = {}


def _map_chunks(fn, n, chunk):
    """fn(i) for i = 0, chunk, 2 chunk, ... < n, on threads (all available CPUs) when there are several chunks;
    each call writes its own rows, and numpy and scipy release the GIL in the work."""
    starts = range(0, n, chunk)
    if len(starts) < 2:
        for i in starts:
            fn(i)
        return
    from concurrent.futures import ThreadPoolExecutor
    if 'pool' not in _POOL:
        try:
            k = len(os.sched_getaffinity(0))
        except AttributeError:
            k = os.cpu_count() or 1
        _POOL['pool'] = ThreadPoolExecutor(max(1, k))
    try:                                   # one BLAS thread per chunk thread, when threadpoolctl is installed
        from threadpoolctl import threadpool_limits
    except ImportError:
        list(_POOL['pool'].map(fn, starts))
        return
    with threadpool_limits(1, user_api='blas'):
        list(_POOL['pool'].map(fn, starts))


def _tps_kernel(r):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(r > 1e-12, r * r * np.log(r), 0.0)


class ThinPlateSpline:
    """2D thin-plate spline (kernel r^2 log r, exact interpolation), as imglib2's ThinplateSplineTransform."""

    def __init__(self, src, tgt):
        from scipy.spatial.distance import cdist
        self.src = np.asarray(src, float)
        tgt = np.asarray(tgt, float)
        n = len(self.src)
        L = np.zeros((n + 3, n + 3))
        L[:n, :n] = _tps_kernel(cdist(self.src, self.src))
        P = np.hstack([np.ones((n, 1)), self.src])
        L[:n, n:], L[n:, :n] = P, P.T
        c = np.linalg.solve(L, np.vstack([tgt, np.zeros((3, 2))]))
        self.w, self.a = c[:n], c[n:]

    def apply(self, p, chunk=2000):
        from scipy.spatial.distance import cdist
        p = np.atleast_2d(np.asarray(p, float))
        out = np.empty_like(p)

        def run(i):
            q = p[i:i + chunk]
            out[i:i + chunk] = _tps_kernel(cdist(q, self.src)) @ self.w + self.a[0] + q @ self.a[1:]
        _map_chunks(run, len(p), chunk)
        return out

    def apply_jacobian(self, p, chunk=2000):
        """spline(p), (n, 2), and its Jacobian, (n, 2, 2) with [k, i, j] = d out_i / d in_j at point k, from one
        evaluation of the distances: d(r^2 log r)/dp = (2 log r + 1)(p - landmark)."""
        from scipy.spatial.distance import cdist
        p = np.atleast_2d(np.asarray(p, float))
        out, J = np.empty_like(p), np.empty((len(p), 2, 2))
        ws = [self.w * self.src[:, j:j + 1] for j in range(2)]

        def run(i):
            q = p[i:i + chunk]
            r = cdist(q, self.src)
            with np.errstate(divide='ignore', invalid='ignore'):
                lr = np.where(r > 1e-12, np.log(r), 0.0)
            out[i:i + chunk] = (r * r * lr) @ self.w + self.a[0] + q @ self.a[1:]
            g = np.where(r > 1e-12, 2.0 * lr + 1.0, 0.0)
            gw = g @ self.w
            for j in range(2):
                J[i:i + chunk, :, j] = q[:, j:j + 1] * gw - g @ ws[j]
        _map_chunks(run, len(p), chunk)
        J += self.a[1:].T[None]
        return out, J

    def jacobian(self, p):
        """(n, 2, 2): d out_i / d in_j."""
        return self.apply_jacobian(p)[1]

    def inverse(self, t, max_iter=50, tol=1e-12, chunk=2000):
        """Newton iterations from the target itself (like imglib2's iterative inverse)."""
        t = np.atleast_2d(np.asarray(t, float))
        out = t.copy()
        for i in range(0, len(t), chunk):
            p, tt = t[i:i + chunk].copy(), t[i:i + chunk]
            for _ in range(max_iter):
                f, J = self.apply_jacobian(p)
                f -= tt
                if np.abs(f).max() < tol:
                    break
                p -= np.linalg.solve(J, f[..., None])[..., 0]
            out[i:i + chunk] = p
        return out


def imglib2_inverse(tps, t, tol=IMGLIB2_TOL, max_iter=IMGLIB2_MAX_ITERS, min_step=IMGLIB2_MIN_STEP, chunk=4096,
                    info=False):
    """The extension's inverse of the spline: imglib2 4.0.4's InverseRealTransformGradientDescent as Warpy's reader
    configures it (tolerance 1e-6, at most 1000 iterations). From the target itself, each step goes along the
    normalized J^T (t - f(x)), with J evaluated at f(x) (inverseTol passes f(x) to directionToward, which takes the
    Jacobian there); its length starts at the current error |t - f(x)| and halves until the squared error decreases,
    and is at least 1e-9. Returns the points (and, with info, the iterations and final errors |t - f(x)|)."""
    t = np.atleast_2d(np.asarray(t, float))
    x, its, res = t.copy(), np.zeros(len(t), int), np.zeros(len(t))
    for i0 in range(0, len(t), chunk):
        tt = t[i0:i0 + chunk]
        xx = tt.copy()
        fx = tps.apply(xx)
        err = tt - fx
        e2 = (err ** 2).sum(1)
        act = np.sqrt(e2) >= tol
        k = 0
        while act.any() and k < max_iter:
            a = np.nonzero(act)[0]
            d = np.einsum('mji,mj->mi', tps.jacobian(fx[a]), err[a])
            nd = np.linalg.norm(d, axis=1)[:, None]
            d = np.divide(d, nd, out=np.zeros_like(d), where=nd > 0)
            step = np.sqrt(e2[a])
            todo = np.ones(a.size, bool)
            while todo.any():
                j = np.nonzero(todo)[0]
                ok = ((tt[a[j]] - tps.apply(xx[a[j]] + step[j, None] * d[j])) ** 2).sum(1) < e2[a[j]]
                todo[j[ok]] = False
                no = j[~ok]
                step[no] *= 0.5
                low = no[step[no] < min_step]
                step[low] = min_step
                todo[low] = False
            xx[a] += step[:, None] * d
            fx[a] = tps.apply(xx[a])
            err[a] = tt[a] - fx[a]
            e2[a] = (err[a] ** 2).sum(1)
            its[i0 + a] += 1
            act[a] = np.sqrt(e2[a]) >= tol
            k += 1
        x[i0:i0 + chunk], res[i0:i0 + chunk] = xx, np.sqrt(e2)
    return (x, {'iterations': its, 'residual': res}) if info else x


class RealTransform:
    """Python reading of the imglib2 transform JSON (the types this module writes): apply() and inverse() on
    (n, 3) point arrays."""

    def __init__(self, d):
        self.type = d['type']
        if self.type == 'AffineTransform3D':
            A = np.asarray(d['affinetransform3d'], float).reshape(3, 4)
            self.R, self.s = A[:, :3], A[:, 3]
        elif self.type in ('InvertibleRealTransformSequence', 'RealTransformSequence'):
            self.seq = [RealTransform(d[f'realTransform_{i}']) for i in range(int(d['size']))]
        elif self.type in ('InvertibleWrapped2DTransformAs3D', 'Wrapped2DTransformAs3D',
                           'WrappedIterativeInvertibleRealTransform'):
            self.inner = RealTransform(d['wrappedTransform'])
        elif self.type == 'ThinplateSplineTransform':
            self.tps = ThinPlateSpline(np.asarray(d['srcPts'], float).T, np.asarray(d['tgtPts'], float).T)
        else:
            raise ValueError(f'unsupported transform type {self.type!r}')

    def apply(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        if self.type == 'AffineTransform3D':
            return p @ self.R.T + self.s
        if hasattr(self, 'seq'):
            for tr in self.seq:
                p = tr.apply(p)
            return p
        if self.type.endswith('2DTransformAs3D'):
            return np.column_stack([self.inner.apply(p[:, :2]), p[:, 2:]])
        if self.type == 'WrappedIterativeInvertibleRealTransform':
            return self.inner.apply(p)
        return self.tps.apply(p)

    def inverse(self, p, method='imglib2'):
        """method 'imglib2': the iterative inverse the extension runs (imglib2_inverse); 'newton': Newton from the
        target to machine precision."""
        p = np.atleast_2d(np.asarray(p, float))
        if self.type == 'AffineTransform3D':
            return np.linalg.solve(self.R, (p - self.s).T).T
        if hasattr(self, 'seq'):
            for tr in reversed(self.seq):
                p = tr.inverse(p, method)
            return p
        if self.type.endswith('2DTransformAs3D'):
            return np.column_stack([self.inner.inverse(p[:, :2], method), p[:, 2:]])
        if self.type == 'WrappedIterativeInvertibleRealTransform':
            if method == 'imglib2' and self.inner.type == 'ThinplateSplineTransform':
                return imglib2_inverse(self.inner.tps, p)
            return self.inner.inverse(p, method)
        return self.tps.inverse(p)


def pixel_centres(rows, cols, grid):
    """Level-0 pixel coordinates (QuPath convention) of the centres of working pixels."""
    ky, kx = grid['scale_full_per_px_yx']
    return (np.asarray(cols) + 0.5) * kx, (np.asarray(rows) + 0.5) * ky


def transform_error(tjson, ccf, tissue, grid, n=CHECK_POINTS, seed=0):
    """Pixel -> atlas through the inverse of the transform JSON, as the extension computes it (imglib2_inverse),
    at the centres of `n` random tissue pixels, against ccf.tif there: error statistics in um."""
    rr, cc = np.nonzero(tissue)
    if rr.size == 0:
        return {'n_points': 0}
    sel = np.random.default_rng(seed).choice(rr.size, min(n, rr.size), replace=False)
    rr, cc = rr[sel], cc[sel]
    X, Y = pixel_centres(rr, cc, grid)
    got = RealTransform(tjson).inverse(np.column_stack([X, Y, np.zeros_like(X)]))
    e = np.linalg.norm(got * 1000.0 - ccf[:, rr, cc].T.astype(float), axis=1)
    return {'n_points': int(e.size), 'median_um': float(np.median(e)), 'p95_um': float(np.percentile(e, 95)),
            'p99_um': float(np.percentile(e, 99)), 'max_um': float(e.max())}


# ----------------------------------------------------------------------------- regions
# QuPath (0.5-0.7) converts every ImageJ area ROI through java.awt.geom.Area and then JTS. It joins the outlines that
# Area returns and polygonizes them with Polygonizer(true). Area sweeps in y and often returns one region as pieces
# that share an edge: polygon outlines, and even a rectangle whenever another edge of the same ROI begins or ends
# inside its y-range. Polygonizer(true) keeps only one piece of each pair that shares an edge. Region outlines written
# as polygons lost up to 66% of their area on import; ABBA's own RoiSets lose area too (docs/EXPORTS.md).
# So each region is written as horizontal slabs:
#   - a slab is a maximal band of consecutive rows of labels.tif with the same runs;
#   - each run of a slab is one rectangle, its exact pixels;
#   - every top edge moves down by `shrink` and every bottom edge moves up by `shrink`.
# Consequences:
#   - no edge of the ROI lies strictly inside another rectangle's y-range, so Area keeps every rectangle whole;
#   - neighbouring slabs are 2 * shrink apart, more than QuPath's 0.01 px coordinate grid, so they never share an
#     edge after rounding;
#   - the gaps cost 2 * shrink per slab height in full-resolution pixels: at most 0.083% at 0.69 um/px.
ROI_SHRINK_PX = 0.006


def roi_shrink_px(full_shape_yx):
    """Inward shift of rectangle tops and bottoms (level-0 px): ROI_SHRINK_PX, or more where float32 ROI coordinates
    (ImageJ's format) are too coarse to keep the gaps above QuPath's 0.01 px grid."""
    return max(ROI_SHRINK_PX, 3.0 * float(np.spacing(np.float32(max(full_shape_yx)))))


def mask_slabs(mask):
    """Rectangles (row0, row1, col0, col1), half-open, that tile a binary mask exactly.
    The mask is cut into slabs (maximal bands of consecutive rows with the same runs), and each run of a slab
    becomes one rectangle. No rectangle starts or ends strictly inside another one's rows. Sorted by row, then
    column."""
    m = np.asarray(mask, bool)
    H = m.shape[0]
    if not m.any():
        return np.zeros((0, 4), np.int64)
    d = np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 1))), axis=1)        # +1 at run starts, -1 after run ends
    first = np.ones(H, bool)
    first[1:] = np.any(d[1:] != d[:-1], axis=1)                           # a row whose runs differ starts a slab
    starts = np.flatnonzero(first)
    stops = np.append(starts[1:], H)
    slab_stop = np.repeat(stops, np.diff(np.append(starts, H)))           # slab end of every row
    rs, cs = np.nonzero(d == 1)
    _, ce = np.nonzero(d == -1)
    keep = first[rs]
    return np.column_stack([rs[keep], slab_stop[rs[keep]], cs[keep], ce[keep]]).astype(np.int64)


def slabs_path(rect, scale_full_per_px_yx, shrink, offset=(0, 0)):
    """ImageJ composite-shape path (float32) and bounds of slab rectangles given in working-pixel indices.
    Pixel edges sit at level-0 X = col * kx, Y = row * ky (QuPath convention), with tops moved down and bottoms
    moved up by `shrink` px."""
    ky, kx = scale_full_per_px_yx
    y0 = (rect[:, 0] + offset[0]) * ky + shrink
    y1 = (rect[:, 1] + offset[0]) * ky - shrink
    x0, x1 = (rect[:, 2] + offset[1]) * kx, (rect[:, 3] + offset[1]) * kx
    n = len(rect)
    seg = np.column_stack([np.zeros(n), x0, y0, np.ones(n), x1, y0, np.ones(n), x1, y1, np.ones(n), x0, y1,
                           np.full(n, 4.0)])
    return seg.ravel().astype(np.float32), (float(x0.min()), float(y0.min()), float(x1.max()), float(y1.max()))


def _polygons(geom):
    from shapely.geometry import MultiPolygon, Polygon
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for g in getattr(geom, 'geoms', []) if isinstance(g, Polygon)]       # drop stray lines/points


def shape_path(geom):
    """ImageJ composite-shape path (float32: 0 x y = MOVETO, 1 x y = LINETO, 4 = CLOSE) of a shapely (multi)polygon:
    shells counter-clockwise, holes clockwise (in x right, y up terms), so both fill rules give the holes."""
    from shapely.geometry.polygon import orient
    parts = []
    for p in _polygons(geom):
        p = orient(p, 1.0)
        for ring in (p.exterior, *p.interiors):
            xy = np.asarray(ring.coords, float)[:-1]
            if len(xy) < 3:
                continue
            seg = np.column_stack([np.ones(len(xy)), xy])
            seg[0, 0] = 0
            parts.append(np.concatenate([seg.ravel(), [4.0]]))
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)


def path_roi(path, bounds, name, rgb=None):
    """roifile ImagejRoi holding a composite-shape path (level-0 pixel coordinates), i.e. an ImageJ ShapeRoi."""
    import roifile
    if path.size == 0:
        raise ValueError(f'empty geometry for ROI {name!r}')
    roi = roifile.ImagejRoi()
    roi.version = 228                       # ImageJ's RoiEncoder version (roifile >= 2026.2 defaults to 229)
    roi.roitype = roifile.ROI_TYPE.RECT
    roi.name = str(name)
    roi.multi_coordinates = path
    roi.shape_roi_size = int(path.size)
    x0, y0, x1, y1 = bounds
    clip = lambda v: int(min(max(v, -32768), 32767))          # int16 header fields; ImageJ recomputes bounds
    roi.left, roi.top, roi.right, roi.bottom = clip(np.floor(x0)), clip(np.floor(y0)), clip(np.ceil(x1)), \
        clip(np.ceil(y1))
    if rgb is not None:
        roi.stroke_color = bytes([255, *(int(c) for c in rgb)])
    return roi


def composite_roi(geom, name, rgb=None):
    """roifile ImagejRoi holding a shapely geometry (level-0 pixel coordinates) as an ImageJ composite (ShapeRoi)."""
    return path_roi(shape_path(geom), geom.bounds, name, rgb)


def region_rois(lab, hemi, st, scale_full_per_px_yx, shrink=ROI_SHRINK_PX):
    """ROIs of the ABBA RoiSet in level-0 pixel coordinates.
    There is one ROI per structure id: every annotation label of the section and every ancestor of one (the union of
    its labels), in graph order, named with the id and coloured as the structure. Then come 'Left' and 'Right'. Each
    ROI is the set of shrunk slab rectangles described above.
    Returns (rois, ids, info); info[name] gives the number of rectangles and the area fraction given up to the gaps.
    Labels missing from the structure graph are skipped."""
    from scipy import ndimage as ndi
    ky, kx = scale_full_per_px_yx
    u, inv = np.unique(lab, return_inverse=True)
    inv = inv.reshape(lab.shape)
    boxes = ndi.find_objects(inv + 1)                 # boxes[k]: bounding box of label u[k]
    members = {}
    for k, sid in enumerate(u.tolist()):
        if sid == 0:
            continue
        if sid not in st:
            log.warning('label %d is not in the structure graph; left out of the RoiSet', sid)
            continue
        for a in st[sid]['path']:
            members.setdefault(a, []).append(k)
    rois, ids, info = [], [], {}

    def add(name, mask, offset, rgb):
        rect = mask_slabs(mask)
        if not len(rect):
            return False
        path, bounds = slabs_path(rect, scale_full_per_px_yx, shrink, offset)
        rois.append(path_roi(path, bounds, name, rgb))
        w = (rect[:, 3] - rect[:, 2]) * kx
        area = float(((rect[:, 1] - rect[:, 0]) * ky * w).sum())
        info[name] = {'n_rectangles': int(len(rect)), 'gap_area_frac': float(2 * shrink * w.sum() / area)}
        return True

    for a in sorted(members, key=lambda i: st[i]['graph_order']):
        ks = members[a]
        r0, r1 = min(boxes[k][0].start for k in ks), max(boxes[k][0].stop for k in ks)
        c0, c1 = min(boxes[k][1].start for k in ks), max(boxes[k][1].stop for k in ks)
        c = st[a]['color']
        if add(str(a), np.isin(inv[r0:r1, c0:c1], ks), (r0, c0), [int(c[i:i + 2], 16) for i in (0, 2, 4)]):
            ids.append(a)
    for side, hs in ((LEFT, 'L'), (RIGHT, 'R')):
        add(side, hemi == hs, (0, 0), None)
    return rois, ids, info


def write_roiset(path, rois):
    """ImageJ RoiSet zip (one <name>.roi entry per ROI), written atomically."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zf:
        for r in rois:
            zf.writestr(f'{r.name}.roi', r.tobytes())
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- QuPath project
def load_project(project):
    """(path of project.qpproj, parsed JSON) from a project folder or its .qpproj file."""
    p = Path(project)
    qp = p if p.suffix == '.qpproj' else p / 'project.qpproj'
    if not qp.is_file():
        raise FileNotFoundError(f'no QuPath project at {project} (project.qpproj not found)')
    return qp, json.loads(qp.read_text(encoding='utf-8'))


def uri_to_path(uri):
    if not uri:
        return None
    u = urllib.parse.urlparse(uri)
    if u.scheme != 'file':
        return None
    return urllib.request.url2pathname(u.path)


def entry_info(entry):
    """What slice2ccf needs from a project.qpproj image entry: id, name, image path, server builder types
    (outermost first), rotation and the image size QuPath recorded for the unrotated image."""
    chain, b = [], entry.get('serverBuilder')
    while isinstance(b, dict):
        chain.append(b)
        b = b.get('builder')
    uri = next((c['uri'] for c in reversed(chain) if c.get('uri')), None)
    rotation = next((c.get('rotation') for c in chain if c.get('builderType') == 'rotated'), None)
    size = None
    for i in range(len(chain) - 1, -1, -1):
        m = chain[i].get('metadata')
        if isinstance(m, dict) and 'width' in m and 'height' in m:
            w, h = int(m['width']), int(m['height'])
            # metadata of a builder outside the rotation describes the rotated image
            if rotation in ('ROTATE_90', 'ROTATE_270') and any(c.get('builderType') == 'rotated' for c in chain[i:]):
                w, h = h, w
            size = {'width': w, 'height': h, 'pixel_um': _pixel_um(m)}
            break
    return {'id': entry.get('entryID'), 'name': entry.get('imageName'), 'uri': uri, 'path': uri_to_path(uri),
            'builders': [c.get('builderType') for c in chain], 'rotation': rotation, 'size': size}


def _pixel_um(meta):
    try:
        pc = meta['pixelCalibration']
        if pc['pixelWidth']['unit'] in ('µm', 'um', 'micron', 'microns'):
            return [float(pc['pixelHeight']['value']), float(pc['pixelWidth']['value'])]
    except (KeyError, TypeError, ValueError):
        pass
    return None


def _same_file(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.realpath(a) == os.path.realpath(b)


def find_entry(images, image_path=None, entry=None):
    """The project image entry for the export: `entry` is an entry ID or an image name (or file name); without
    it, the entry whose image is `image_path` (the registered file), else one with the same file name."""
    infos = [(e, entry_info(e)) for e in images]
    if entry is not None:
        key = str(entry)
        hits = [x for x in infos if str(x[1]['id']) == key] or [x for x in infos if x[1]['name'] == key] or \
            [x for x in infos if x[1]['path'] and Path(x[1]['path']).name == key]
        how = f'--entry {entry!r}'
    else:
        if image_path is None:
            raise ValueError('no image path to match; pass the entry')
        hits = [x for x in infos if x[1]['path'] and _same_file(x[1]['path'], image_path)]
        how = f'image {image_path}'
        if not hits:
            name = Path(image_path).name
            hits = [x for x in infos if x[1]['path'] and Path(x[1]['path']).name == name] or \
                [x for x in infos if x[1]['name'] == name]
            how = f'file name {name!r} (the project has no entry for {image_path} itself)'
    listing = '\n'.join(f"  {i['id']}: {i['name']}  ({i['path'] or i['uri']})" for _, i in infos) or '  (none)'
    if not hits:
        raise LookupError(f'no image entry matches {how}; entries:\n{listing}\nchoose one with --entry <ID or name>')
    if len(hits) > 1:
        raise LookupError(f'{len(hits)} image entries match {how}; choose one with --entry <ID or name>:\n'
                          + '\n'.join(f"  {i['id']}: {i['name']}" for _, i in hits))
    return hits[0][1], how


# ----------------------------------------------------------------------------- export
def export_qupath_abba(result_dir, project, entry=None, overwrite=False, tps_spacing_um=TPS_SPACING_UM,
                       atlas_dir=None, force=False, atlas_name=ATLAS_NAME):
    """Write the ABBA-extension files of a `slice2ccf register` result into an image entry of a QuPath project.
    Returns a record of what was written (also saved as <result_dir>/qupath_abba.json)."""
    import tifffile
    from . import __version__
    from .atlas import RAW_NAMES, default_atlas_dir, load_structures
    from .export import hemisphere, write_json
    from .pose import Pose

    rd = Path(result_dir)
    rep = json.loads((rd / 'report.json').read_text())
    grid = rep['grid']
    lab = tifffile.imread(rd / 'labels.tif')
    ccf = tifffile.imread(rd / 'ccf.tif')
    disp = tifffile.imread(rd / 'intermediate' / 'displacement_um.tif').astype(np.float64)
    tm = rd / 'intermediate' / 'tissue_mask.tif'
    # the transform must hold wherever QuPath can have detections: the tissue and every region pixel
    tissue = (tifffile.imread(tm) > 0) | (lab > 0) if tm.exists() else lab > 0
    pose = Pose.from_dict(rep['poses'][rep['final']['pose_source']])
    warnings = []

    adir = Path(atlas_dir) if atlas_dir else Path(rep['atlas']['dir'])
    if not (adir / 'raw' / RAW_NAMES['structures']).exists():
        adir = default_atlas_dir()
    graph_file = adir / 'raw' / RAW_NAMES['structures']
    if not graph_file.exists():
        raise FileNotFoundError(f'Allen structure graph not found in {adir} (pass --atlas-dir)')
    st = load_structures(adir)
    graph = json.loads(graph_file.read_text())['msg'][0]

    # the files of the result must agree: ccf.tif = pose(section + displacement)
    H, W = lab.shape
    sy, sx = grid['spacing_um_yx']
    rr, cc = np.mgrid[0:H:max(1, H // 50), 0:W:max(1, W // 50)]
    a = np.stack(pose.to_ccf(cc.ravel() * sx + disp[0][rr, cc].ravel(), rr.ravel() * sy + disp[1][rr, cc].ravel()))
    off = float(np.abs(a - ccf[:, rr.ravel(), cc.ravel()]).max())
    if off > 1.0:
        raise ValueError(f'{rd}: ccf.tif differs from the final pose + displacement by up to {off:.1f} um; '
                         f'the result folder is inconsistent')

    qp, proj = load_project(project)
    info, how = find_entry(proj.get('images', []), rep['input']['image'], entry)
    log.info('QuPath entry %s (%s), matched by %s', info['id'], info['name'], how)
    size_check = None
    fh, fw = grid['full_shape_yx']
    if info['size']:
        size_check = {'qupath_wh': [info['size']['width'], info['size']['height']], 'slice2ccf_wh': [fw, fh]}
        if [info['size']['width'], info['size']['height']] != [fw, fh]:
            msg = (f"entry {info['id']} ({info['name']}) is {info['size']['width']} x {info['size']['height']} px "
                   f"in QuPath, but slice2ccf registered a {fw} x {fh} px image: pixel coordinates would not match")
            if not force:
                raise ValueError(msg + ' (use --force to write anyway)')
            warnings.append(msg)
        pu = info['size']['pixel_um']
        if pu and not np.allclose(pu, rep['input']['full_pixel_um'], rtol=0.01):
            warnings.append(f"pixel size {pu} um in QuPath vs {rep['input']['full_pixel_um']} um in the registered "
                            f"file (coordinates are in pixels and unaffected; check the image)")
    else:
        warnings.append('the project does not record the image size; could not check it against the registered image')
    other = [b for b in info['builders'] if b not in ('uri', 'rotated', 'pyramidize')]
    if other:
        warnings.append(f'entry image server is wrapped by {other}: the extension only corrects rotations, so '
                        f'regions may not line up')

    edir = qp.parent / 'data' / str(info['id'])
    f_roi, f_tr = edir / roiset_filename(atlas_name), edir / transform_filename(atlas_name)
    f_ont = qp.parent / ontology_filename(atlas_name)
    exists = [str(f) for f in (f_roi, f_tr) if f.exists()]
    if exists and not overwrite:
        raise FileExistsError('ABBA files already exist (from ABBA or an earlier export); use --overwrite to '
                              'replace them:\n  ' + '\n  '.join(exists))
    if edir.exists():
        others = sorted(p.name for p in edir.glob('ABBA-RoiSet-*.zip') if p.name != f_roi.name)
        if others:
            warnings.append(f"the entry also has {others}; the extension's coordinate script uses the first RoiSet "
                            f"it finds unless given the atlas name {atlas_name!r}")

    # regions
    hemi = hemisphere(ccf[2])
    shrink = roi_shrink_px(grid['full_shape_yx'])
    rois, ids, roi_info = region_rois(lab, hemi, st, grid['scale_full_per_px_yx'], shrink)
    gap = np.array([v['gap_area_frac'] for v in roi_info.values()])
    if gap.size and gap.max() > 0.005:
        warnings.append(f'the gaps between ROI pieces take up to {100 * gap.max():.2f}% of a region (coarse image '
                        f'pixels); QuPath will report region areas that much smaller')
    missing_parent = [i for i in ids if st[i]['parent'] is not None and st[i]['parent'] not in set(ids)]
    if missing_parent:
        raise RuntimeError(f'structures without their parent in the RoiSet: {missing_parent[:10]}')

    # ontology
    ont = abba_ontology(graph, atlas_name)
    write_ontology = True
    if f_ont.exists():
        try:
            have = ontology_ids(json.loads(f_ont.read_text(encoding='utf-8')))
        except (ValueError, KeyError) as e:
            raise ValueError(f'{f_ont} exists but cannot be read ({e}); remove it or use --overwrite') from e
        lacking = sorted(set(ids) - have)
        if lacking and not overwrite:
            raise ValueError(f'{f_ont} lacks structure ids {lacking[:10]}; use --overwrite to replace it')
        write_ontology = bool(lacking)
    # transform
    # the affine part of the deformation goes into the first (exactly invertible) element, the rest into the spline,
    # so the extension's iterative inverse only undoes the non-affine remainder
    # Where the remainder stretches tissue strongly, the extension's line search stalls (TPS_STRETCH_BAND), so the
    # remainder is carried by a chain of splines, each moving the points part of the way (chain_schedule).
    sp = grid['spacing_um_yx']
    L, b = plane_affine(disp, tissue, sp)
    rdisp = residual_displacement(disp, L, b, sp)
    ts, schedule = chain_schedule(rdisp, tissue, sp)
    rows, cols = landmark_pixels(tissue, sp, tps_spacing_um)
    src = stage_points(rows, cols, rdisp, sp, 1.0)
    from scipy.spatial import cKDTree
    if cKDTree(src).query(src, k=2)[0][:, 1].min() < 1e-3 * tps_spacing_um / 1000.0:
        raise RuntimeError('the deformation folds (two landmarks map to the same atlas point)')
    rows, cols, refine = refine_chain(rows, cols, ts, rdisp, tissue, sp, to_atlas=plane_basis(pose)[0][:, :2] @ L)
    chain = chain_landmarks(rows, cols, ts, rdisp, sp)[::-1]          # forward order: plane side first
    if not schedule['in_band']:
        warnings.append(f"the deformation stretches tissue by up to {schedule['stretch'][1]:.2f} per spline even with "
                        f"{schedule['k']} splines; the extension's inverse may stop early in those places")
    if not refine['converged']:
        miss = 'folds' if refine['n_px_folded'] else f"misses by up to {refine['max_miss_um']:.1f} um"
        warnings.append(f"the spline chain {miss} on tissue pixels after adding {refine['n_added']} landmarks to the "
                        f"{refine['n_grid']} of the grid (limit {TPS_MAX_LANDMARKS} landmarks, {TPS_MAX_ROUNDS} "
                        f"rounds)")
    tj = transform_json(pose, [c[0] for c in chain], [c[1] for c in chain], grid, affine=(L, b))
    err = transform_error(tj, ccf, tissue, grid)
    if err.get('max_um', 0) > TPS_CHECK_UM:
        warnings.append(f"the spline differs from ccf.tif by up to {err['max_um']:.1f} um on tissue pixels")

    edir.mkdir(parents=True, exist_ok=True)
    write_roiset(f_roi, rois)
    tmp = f_tr.with_name(f_tr.name + '.tmp')
    tmp.write_text(json.dumps(tj, indent=2))
    os.replace(tmp, f_tr)
    if write_ontology:
        tmp = f_ont.with_name(f_ont.name + '.tmp')
        tmp.write_text(json.dumps(ont, indent=2, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, f_ont)

    record = {'slice2ccf': __version__, 'atlas_name': atlas_name, 'project': str(qp),
              'entry': {k: info[k] for k in ('id', 'name', 'path', 'rotation', 'builders')}, 'matched_by': how,
              'files': {'roiset': str(f_roi), 'transform': str(f_tr),
                        'ontology': str(f_ont) + ('' if write_ontology else ' (kept)')},
              'n_structures': len(ids), 'n_rois': len(rois), 'sides': [r.name for r in rois[len(ids):]],
              'roi_pieces': {'kind': 'pixel slab rectangles, tops and bottoms moved inward', 'shrink_px': shrink,
                             'n_rectangles': int(sum(v['n_rectangles'] for v in roi_info.values())),
                             'gap_area_frac_median': float(np.median(gap)) if gap.size else 0.0,
                             'gap_area_frac_max': float(gap.max()) if gap.size else 0.0},
              'transform': {'tps_spacing_um': tps_spacing_um, 'tps_margin_um': TPS_MARGIN_UM,
                            'n_landmarks': int(len(rows)) * len(chain), 'n_splines': len(chain),
                            'n_landmarks_per_spline': int(len(rows)), 'chain': schedule, 'refinement': refine,
                            'affine_part': {'L': L.tolist(), 'b_mm': [float(v) for v in b],
                                            'residual_displacement_p95_um': float(np.percentile(
                                                np.hypot(rdisp[0][tissue], rdisp[1][tissue]), 95)) if tissue.any()
                                                else 0.0},
                            'inverse': 'imglib2 InverseRealTransformGradientDescent as Warpy configures it '
                                       '(imglib2_inverse)',
                            'pixel_to_atlas_error_vs_ccf_tif': err},
              'image_size_check': size_check, 'warnings': warnings}
    write_json(rd / 'qupath_abba.json', record)
    for w in warnings:
        log.warning(w)
    return record
