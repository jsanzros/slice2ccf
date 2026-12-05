"""Series mode: helpers (fast) and a synthetic series run through the whole pipeline (slow).

Synthetic series: sections rendered from the Allen Nissl on parallel planes (shared pitch and yaw) at a fixed
spacing, each with its own in-plane rotation, scale and position, written as 10 um OME-TIFFs and registered
with `register_series` (spacing not given, so it is estimated). Pass criteria, fixed before the first run:
  whole sections: every section's median 3D error < 100 um; series pitch and yaw within 1 deg; estimated
                  spacing within 30 um of the truth
  hemibrains:     median over sections of the per-section median error < 150 um, and no section > 300 um
  whole sections with the spacing given (--spacing-um; added 2026-11-02 after the estimated-spacing case missed
                  its spacing criterion, 347 vs 300 um): the same criteria as for whole sections

Results of the segmentation-based series mode (2026-11-08, on a GPU; tilt and
line from the segmentation searches in all three cases):
  whole, spacing given:     pass. Errors 30, 30, 36, 33 um; pitch 2.41 vs 3.0 deg, yaw -2.05 vs -2.0; spacing 295 um.
  whole, spacing estimated: pass. Errors 74, 23, 29, 28 um; pitch 3.34, yaw -1.89; spacing 294.1 vs 300 um.
  hemibrain:                pass. Errors 61, 59, 45, 55 um (all four on the mirror solution; the atlas is symmetric).
Earlier results with the elastix pipeline (slice2ccf 0.1, until 2026-11-07):
whole with the spacing given passed (errors 47, 46, 35, 40 um; spacing 314.5 um); whole with the spacing estimated
failed on the spacing only (337.5 vs 300 um; errors 57, 47, 35, 92 um); hemibrain failed (errors 192, 126, 2648,
2659 um). Both were strict xfails, and both passed (XPASS) with the segmentation-based series mode.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from slice2ccf.pose import ML_MID, PARAMS, Pose
from slice2ccf.series import fit_ap_line, in_frame, mirror_pose, on_side, parse_indices, plane_factor, with_tilt


def test_parse_indices():
    assert parse_indices(['a.czi', 'b.czi', 'c.czi']) == [1, 2, 3]
    assert parse_indices(['br_s012.czi', 'br_s010.czi']) == [12, 10]
    assert parse_indices(['x.tif', 'y.tif'], indices=[4, 2]) == [4, 2]
    assert parse_indices(['br_s012.czi', 'other.czi']) == [1, 2]          # not all names carry an index
    with pytest.raises(ValueError):
        parse_indices(['a_s1.tif', 'b_s1.tif'])
    with pytest.raises(ValueError):
        parse_indices(['a.tif'], indices=[1, 2])


def test_line_fit_exact_and_robust():
    idx = np.array([1, 2, 3, 5, 6])                                     # a missing section (4)
    ap = 6000.0 + 250.0 * idx
    f = fit_ap_line(idx, ap)
    assert f['b'] == pytest.approx(250.0) and f['a'] == pytest.approx(6000.0)
    ap_out = ap.copy()
    ap_out[2] += 900.0                                                  # one section 0.9 mm off
    f = fit_ap_line(idx, ap_out)
    assert f['b'] == pytest.approx(250.0) and f['a'] == pytest.approx(6000.0)
    assert f['residuals_um'][2] == pytest.approx(900.0)
    g = fit_ap_line(idx[::-1], (8000.0 - 120.0 * idx)[::-1], spacing_um=100.0, factor=1.2)
    assert g['b'] == pytest.approx(-120.0) and g['spacing_um'] == pytest.approx(100.0)


def test_plane_factor():
    assert plane_factor(0.0, 0.0) == 1.0
    assert plane_factor(np.radians(5), np.radians(3)) == pytest.approx(np.sqrt(1 + np.tan(np.radians(5)) ** 2
                                                                               + np.tan(np.radians(3)) ** 2))


def test_with_tilt_keeps_ap_at_centre():
    p = Pose(dict(zip(PARAMS, [7000.0, 0.05, -0.02, 1.0, 0.03, -0.01, 0.01, 6100.0, 3500.0])), True, (4000.0, 3000.0))
    q = with_tilt(p, np.radians(-4), np.radians(2))
    assert q.summary()['ap_um'] == pytest.approx(p.summary()['ap_um'])
    assert q.summary()['pitch_deg'] == pytest.approx(-4) and q.summary()['yaw_deg'] == pytest.approx(2)
    for k in ('theta', 'log_sx', 'log_sy', 'shear', 'tm', 'td'):
        assert q.params[k] == p.params[k]
    assert with_tilt(p, 0.0, 0.0, ap_at_centre=8000.0).summary()['ap_um'] == pytest.approx(8000.0)


def test_mirror_pose():
    p = Pose(dict(zip(PARAMS, [7000.0, 0.05, -0.03, 1.0, 0.03, -0.01, 0.01, 6100.0, 3500.0])), False, (4000.0, 3000.0))
    m = mirror_pose(p)
    x, y = np.array([0.0, 2000.0, 5000.0]), np.array([0.0, 3000.0, 1000.0])
    a, b = np.stack(p.to_ccf(x, y)), np.stack(m.to_ccf(x, y))
    np.testing.assert_allclose(b[:2], a[:2], atol=1e-6)
    np.testing.assert_allclose(b[2], 2 * ML_MID - a[2], atol=1e-6)
    assert m.flip is True and m.summary()['yaw_deg'] == pytest.approx(-p.summary()['yaw_deg'])
    assert m.summary()['pitch_deg'] == pytest.approx(p.summary()['pitch_deg'])
    np.testing.assert_allclose(np.stack(mirror_pose(m).to_ccf(x, y)), a, atol=1e-6)
    assert in_frame(p, False) is p and in_frame(p, True).flip is True
    right = p.summary()['ml_um'] > ML_MID
    assert on_side(p, right) is p and (on_side(p, not right).summary()['ml_um'] > ML_MID) != right


# ----------------------------------------------------------------------------- synthetic series (slow)
SERIES = {
    'whole': dict(kind='whole', hemi=False, ap0=6400.0, spacing=300.0, pitch=3.0, yaw=-2.0,
                  rot=[10, 100, 200, 290], n=4),
    'hemi': dict(kind='hemi', hemi=True, ap0=7600.0, spacing=300.0, pitch=3.0, yaw=4.0,
                 rot=[30, 40, 25, 35], n=4),
    'whole_spacing_given': dict(kind='whole', hemi=False, ap0=6400.0, spacing=300.0, pitch=3.0, yaw=-2.0,
                                rot=[10, 100, 200, 290], n=4, given=True),
}


def _render_series(atlas_dir, cfg, tmp):
    import tifffile
    from test_search_synthetic import render
    rng = np.random.default_rng(1)
    sp, H, W = 10.0, 1000, 1150
    centre = (W / 2 * sp, H / 2 * sp)
    f = plane_factor(np.radians(cfg['pitch']), np.radians(cfg['yaw']))
    truths, paths = [], []
    for i in range(cfg['n']):
        vals = [cfg['ap0'] + i * cfg['spacing'] * f, np.radians(cfg['pitch']), np.radians(cfg['yaw']),
                np.radians(cfg['rot'][i]), rng.normal(0, 0.03), rng.normal(0, 0.03), rng.normal(0, 0.01),
                5700.0 + rng.normal(0, 150), 4000.0 + rng.normal(0, 150)]
        truth = Pose(dict(zip(PARAMS, vals)), False, centre)
        img, brain = render(atlas_dir, truth, H, W, sp, rng, cfg['hemi'])
        p = Path(tmp) / f"{cfg['kind']}_s{i + 1:03d}.ome.tif"
        tifffile.imwrite(p, (img * 4000).astype(np.uint16), ome=True,
                         metadata={'axes': 'YX', 'PhysicalSizeX': sp, 'PhysicalSizeY': sp, 'Channel': {'Name': ['DAPI']}})
        truths.append(truth)
        paths.append(str(p))
    return truths, paths


def _section_error(truth, result_dir):
    import tifffile
    ccf = tifffile.imread(Path(result_dir) / 'ccf.tif')
    mask = tifffile.imread(Path(result_dir) / 'intermediate' / 'tissue_mask.tif') > 0
    rep = json.loads((Path(result_dir) / 'report.json').read_text())
    sy, sx = rep['grid']['spacing_um_yx']
    rr, cc = np.nonzero(mask)
    a = np.stack(truth.to_ccf(cc * sx, rr * sy))
    b = ccf[:, rr, cc].astype(float)
    am = a.copy()
    am[2] = 2 * ML_MID - am[2]
    e1, e2 = np.linalg.norm(a - b, axis=0), np.linalg.norm(am - b, axis=0)
    return (float(np.median(e2)), True) if np.median(e2) < np.median(e1) else (float(np.median(e1)), False)


@pytest.mark.atlas
@pytest.mark.slow
@pytest.mark.parametrize('case', ['whole', 'hemi', 'whole_spacing_given'])
def test_synthetic_series(case, atlas_dir, n_workers, tmp_path):
    from slice2ccf.series import register_series
    cfg = SERIES[case]
    truths, paths = _render_series(atlas_dir, cfg, tmp_path)
    out = Path(os.environ.get('SLICE2CCF_TEST_REPORT_DIR', tmp_path)) / f'series_{case}'
    try:
        import DeepSlice  # noqa: F401
        ds = True
    except ImportError:
        ds = False
    summary = register_series(paths, out, channel='DAPI', kind=cfg['kind'], threads=n_workers, deepslice=ds,
                              spacing_um=cfg['spacing'] if cfg.get('given') else None)
    errs = []
    for row, truth in zip(summary['sections'], truths):
        e, mirrored = _section_error(truth, out / row['name'])
        errs.append({'name': row['name'], 'median_err_um': e, 'mirror_solution': mirrored, 'chosen': row['chosen'],
                     'ap_um': row['ap_um'], 'ap_true_um': float(truth.summary()['ap_um'])})
    # angles and spacing of the final (chosen) poses: plane offsets ap0 against the indices
    finals = [Pose.from_dict(json.loads((out / r['name'] / 'pose.json').read_text())['final']) for r in summary['sections']]
    pitch = float(np.median([p.summary()['pitch_deg'] for p in finals]))
    yaw = float(np.median([p.summary()['yaw_deg'] for p in finals]))
    fac = plane_factor(np.radians(pitch), np.radians(yaw))
    spacing = fit_ap_line(summary['indices'], [p.params['ap0'] for p in finals], None, fac)['spacing_um']
    mirrored = sum(e['mirror_solution'] for e in errs) > len(errs) / 2
    res = {'case': case, 'deepslice': ds, 'sections': errs,
           'pitch_est': pitch, 'yaw_est': yaw, 'pitch_true': cfg['pitch'], 'yaw_true': cfg['yaw'],
           'spacing_est_um': spacing, 'spacing_true_um': cfg['spacing'], 'series': summary['series']}
    (out / 'synthetic_check.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    med = [e['median_err_um'] for e in errs]
    if cfg['kind'] == 'whole':
        yaw_err = (yaw + cfg['yaw']) if mirrored else (yaw - cfg['yaw'])
        assert max(med) < 100, med
        assert abs(pitch - cfg['pitch']) < 1 and abs(yaw_err) < 1, (pitch, yaw)
        assert abs(spacing - cfg['spacing']) < 30, spacing
    else:
        assert np.median(med) < 150 and max(med) < 300, med
