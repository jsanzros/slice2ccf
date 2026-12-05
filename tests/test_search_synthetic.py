"""Synthetic pose recovery with the shipped objective (eta^2) and search, 25 um atlas only.

Sections are rendered from the Allen Nissl at known poses (gamma, smooth shading, noise; one hemisphere for
the hemibrain case) and searched for. The atlas is symmetric, so a mirror-image solution counts as correct
(the yaw sign flips for it). This checks geometry conventions and the optimiser, not real-data accuracy:
real sections add cracks, folds, stain differences and nonlinear deformation.

Pass criteria (fixed before the first run): median 3D error < 100 um, |AP error at the centre| < 100 um,
|pitch error| < 1.5 deg, |yaw error| < 1.5 deg.

Known failure (2026-11-02): the hemibrain case misses (median error 678 um, AP -211 um, pitch
-2.9 deg). It is the objective, not only the optimiser: the true pose scores eta^2 0.599 (0.644 after a local
polish from it, 138 um off), the search result 0.656, and wider tilt starts (+-8 deg) find 0.663 at 224 um.
On one hemisphere eta^2 alone does not pin down the pose;
the pipeline adds DeepSlice on the mirror-filled section and chooses after refinement. The case is kept as a
strict xfail so that a fix shows up.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from slice2ccf.pose import ML_MID, PARAMS, Pose

CASES = [
    ('whole_hippocampal', False, False, [7200, np.radians(4), np.radians(-3), np.radians(100), np.log(1.06),
                                         np.log(0.98), 0.03, 5700, 4000]),
    ('whole_striatal_mirrored', False, True, [4200, np.radians(-5), np.radians(2), np.radians(200), np.log(0.95),
                                              np.log(1.02), -0.02, 5700, 4000]),
    ('hemi_thalamic', True, True, [8000, np.radians(3), np.radians(4), np.radians(30), np.log(1.03), np.log(1.03),
                                   0.0, 5700, 4000]),
]
HEMI_XFAIL = pytest.mark.xfail(strict=True, reason='eta^2 alone does not pin down a hemibrain pose (see docstring)')
PARAMS_CASES = [pytest.param(c, id=c[0], marks=[HEMI_XFAIL] if c[1] else []) for c in CASES]


def render(atlas_dir, pose, H, W, sp, rng, hemi):
    from scipy import ndimage as ndi
    from slice2ccf.atlas import Atlas
    atl = Atlas(atlas_dir, 25)
    rr, cc = np.mgrid[0:H, 0:W]
    ap, dv, ml = pose.to_ccf(cc.ravel() * sp, rr.ravel() * sp)
    img = atl.sample_nissl(ap, dv, ml).reshape(H, W)
    brain_vol = (np.asarray(atl.index_volume()) != 0).astype(np.float32)
    brain = ndi.map_coordinates(brain_vol, np.vstack([ap / 25, dv / 25, ml / 25]), order=1, mode='constant',
                                cval=0.0, prefilter=False).reshape(H, W) > 0.5
    if hemi:
        brain &= ml.reshape(H, W) < ML_MID
    img = img ** 0.7 * (1 + 0.25 * np.sin(rr / 90.0) * np.cos(cc / 130.0)) + rng.normal(0, 0.05, img.shape)
    return (np.clip(img, 0, 1) * brain).astype(np.float32), brain


@pytest.mark.atlas
@pytest.mark.slow
@pytest.mark.parametrize('case', PARAMS_CASES)
def test_synthetic_pose_recovery(case, atlas_dir, n_workers):
    from slice2ccf.search import run_search
    name, hemi, flip, vals = case
    rng = np.random.default_rng(0)
    sp, H, W = 10.0, 1000, 1150
    centre = (W / 2 * sp, H / 2 * sp)
    truth = Pose(dict(zip(PARAMS, vals)), flip, centre)
    img, brain = render(atlas_dir, truth, H, W, sp, rng, hemi)
    res = run_search(img, brain, (sp, sp), hemi, atlas_dir, n_workers=n_workers)
    est = res['best']
    yy, xx = np.nonzero(brain)
    a = np.stack(truth.to_ccf(xx * sp, yy * sp))
    b = np.stack(est.to_ccf(xx * sp, yy * sp))
    am = a.copy()
    am[2] = 2 * ML_MID - am[2]                       # mirror-image solution
    e1, e2 = np.linalg.norm(a - b, axis=0), np.linalg.norm(am - b, axis=0)
    mirrored = np.median(e2) < np.median(e1)
    e = e2 if mirrored else e1
    st, se = truth.summary(), est.summary()
    # compare at the same section point: the search measures poses relative to the tissue centroid
    c_est = est.centre
    ap_t = truth.to_ccf(np.array([c_est[0]]), np.array([c_est[1]]))[0][0]
    out = {'case': name, 'median_err_um': float(np.median(e)), 'p95_err_um': float(np.percentile(e, 95)),
           'ap_true_um': float(ap_t), 'ap_est_um': se['ap_um'], 'pitch_true': st['pitch_deg'], 'pitch_est': se['pitch_deg'],
           'yaw_true': st['yaw_deg'], 'yaw_est': se['yaw_deg'], 'mirror_solution': bool(mirrored),
           'score': est.extra['score'], 'runtime_s': res['runtime_s']}
    rep = Path(os.environ.get('SLICE2CCF_TEST_REPORT_DIR', '.')) / f'synthetic_{name}.json'
    rep.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    yaw_err = (se['yaw_deg'] + st['yaw_deg']) if mirrored else (se['yaw_deg'] - st['yaw_deg'])
    assert out['median_err_um'] < 100
    assert abs(out['ap_est_um'] - out['ap_true_um']) < 100
    assert abs(se['pitch_deg'] - st['pitch_deg']) < 1.5
    assert abs(yaw_err) < 1.5
