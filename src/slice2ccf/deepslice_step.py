"""DeepSlice (Carey et al. 2023), the automatic positioning step ABBA uses, as a second starting pose.

DeepSlice needs an upright coronal view: on 90-degree-rotated scans it was off by more than 1 mm. On a lone
hemisphere it was ~1.4 mm off; joining the hemisphere with its mirror image ("mirror-fill") fixes that. ABBA
does the same by hand (*Mirror Slices*, "before DeepSlice which needs full sections"); here it is automatic.
Both corrections use the in-plane rotation and midline of the eta^2 search pose, so DeepSlice's pose is not
independent of the search (its AP and angles are its own estimates):
  upright      rotated (and mirrored if the pose is) so that columns ~ ML and rows ~ DV
  mirrorfill   hemibrains: upright hemisphere + its mirror image joined at the pose's CCF midline
DeepSlice's QuickNII anchoring of that input is converted back to an exact section pose.
"""
import logging
import os
from pathlib import Path

import numpy as np

from .pose import ML_MID
from .quicknii import PIXEL_CENTRE, pose_from_anchoring

log = logging.getLogger(__name__)


def build_input(img01, mask, sp, variant, pose):
    """Return (8-bit image, M): M (2x3) maps working-grid pixel (col, row) -> input pixel (px, py)."""
    import cv2
    H, W = img01.shape
    if variant == 'raw':
        R = np.eye(2)
    else:
        # keep only the rotation (+ mirror) of the pose so that columns ~ ML and rows ~ DV
        U, _, Vt = np.linalg.svd(pose.matrix())
        R = U @ Vt
    yy, xx = np.nonzero(mask)
    pts = np.stack([xx, yy], 1).astype(float) @ R.T
    lo, hi = pts.min(0), pts.max(0)
    mg = 0.06 * (hi - lo).max()                       # 6% margin around the tissue
    lo, hi = lo - mg, hi + mg
    M = np.hstack([R, -lo[:, None]])
    w, h = int(np.ceil(hi[0] - lo[0])), int(np.ceil(hi[1] - lo[1]))
    out = cv2.warpAffine(img01, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    if variant == 'mirrorfill':
        rr, cc = np.mgrid[0:H:4, 0:W:4]
        ap, dv, ml = pose.to_ccf(cc.ravel() * sp[1], rr.ravel() * sp[0])
        near = np.abs(ml - ML_MID) < 60
        if near.sum() < 3:
            raise ValueError('the pose puts no part of the section near the midline; cannot mirror-fill')
        mid_px = (np.stack([cc.ravel()[near], rr.ravel()[near]], 1) @ R.T - lo)[:, 0].mean()
        tissue_right = (np.stack([xx, yy], 1) @ R.T - lo)[:, 0].mean() > mid_px
        mid = int(round(mid_px))
        if tissue_right:   # tissue right of the midline: mirror it to the left
            half = out[:, mid:]
            out = np.hstack([half[:, ::-1], half])
            M = M.copy()
            M[0, 2] += half.shape[1] - mid
        else:
            half = out[:, :mid]
            out = np.hstack([half, half[:, ::-1]])
    return (np.clip(out, 0, 1) * 255).astype(np.uint8), M


def section_to_input(M, sp):
    """3x3 affine: section um (x, y) -> QuickNII image coordinates of the DeepSlice input image."""
    G = np.diag([1.0 / sp[1], 1.0 / sp[0], 1.0])              # um -> working pixel (col, row)
    M3 = np.vstack([M, [0.0, 0.0, 1.0]])
    C = np.array([[1.0, 0.0, PIXEL_CENTRE], [0.0, 1.0, PIXEL_CENTRE], [0.0, 0.0, 1.0]])
    return C @ M3 @ G


class DeepSliceRunner:
    """Loads the DeepSlice mouse model once (TensorFlow) and predicts anchorings for 8-bit images."""

    def __init__(self, threads=None):
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
        try:
            import tensorflow as tf
            from DeepSlice import DSModel
        except ImportError as e:
            raise ImportError('DeepSlice is not installed: pip install "slice2ccf[deepslice]"') from e
        try:
            # DeepSlice runs on the CPU (seconds per section): TensorFlow would otherwise reserve nearly all GPU
            # memory for the process, which the segmentation stages (PyTorch) need; CPU also gives the same
            # DeepSlice numbers on GPU and CPU nodes
            tf.config.set_visible_devices([], 'GPU')
        except (RuntimeError, ValueError):
            pass
        if threads:
            try:
                tf.config.threading.set_intra_op_parallelism_threads(int(threads))
                tf.config.threading.set_inter_op_parallelism_threads(max(1, min(4, int(threads))))
            except RuntimeError:
                pass
        import DeepSlice
        self.version = getattr(DeepSlice, '__version__', None) or _dist_version('DeepSlice')
        self.model = DSModel('mouse')

    def predict(self, image_paths, ensemble=True, section_numbers=False):
        self.model.predict(image_list=[str(p) for p in image_paths], ensemble=ensemble,
                           section_numbers=section_numbers)
        df = self.model.predictions
        out = {}
        for _, row in df.iterrows():
            out[Path(row['Filenames']).name] = {k: (float(row[k]) if k not in ('Filenames',) else str(row[k]))
                                                for k in row.index}
        return out


def _dist_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def anchoring_row_to_list(row):
    return [row[k] for k in ('ox', 'oy', 'oz', 'ux', 'uy', 'uz', 'vx', 'vy', 'vz')]


def deepslice_pose(section, img01, search_pose, workdir, runner, variant=None):
    """Run DeepSlice on the upright (whole) or mirror-filled (hemi) section; returns (Pose, record)."""
    import cv2
    variant = variant or ('mirrorfill' if section.kind == 'hemi' else 'upright')
    sp = section.spacing_um_yx
    im8, M = build_input(img01, section.mask, sp, variant, search_pose)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    fn = workdir / f'{section.name}_deepslice_{variant}.png'
    cv2.imwrite(str(fn), im8)
    row = runner.predict([fn])[fn.name]
    h_in, w_in = im8.shape
    pose = pose_from_anchoring(anchoring_row_to_list(row), section_to_input(M, sp), w_in, h_in, search_pose.centre)
    pose.extra.update({'source': f'deepslice_{variant}'})
    s = pose.summary()
    rec = {'variant': variant, 'input_png': str(fn), 'input_size_wh': [w_in, h_in],
           'section_px_to_input_px': M.tolist(), 'anchoring': anchoring_row_to_list(row),
           'deepslice_version': runner.version, 'anisotropy': s['scale_x'] / s['scale_y']}
    log.info('DeepSlice (%s): AP %.0f um (bregma %+.2f mm) pitch %+.1f yaw %+.1f, scale %.3f/%.3f',
             variant, s['ap_um'], s['bregma_ap_mm'], s['pitch_deg'], s['yaw_deg'], s['scale_x'], s['scale_y'])
    return pose, rec
