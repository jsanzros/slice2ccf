"""Files for QuPath's ABBA extension: ontology, transform JSON, RoiSet, project entries, export."""
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

roifile = pytest.importorskip('roifile')

from slice2ccf import qupath_abba as QA  # noqa: E402
from slice2ccf.pose import PARAMS, Pose  # noqa: E402


def _node(i, acr, colour, order, children=(), atlas_id=1, parent=None):
    return {'id': i, 'atlas_id': atlas_id, 'ontology_id': 1, 'acronym': acr, 'name': f'{acr} name',
            'color_hex_triplet': colour, 'graph_order': order, 'st_level': 0, 'hemisphere_id': 3,
            'parent_structure_id': parent, 'children': list(children)}


def tiny_graph():
    """root > grey > (CA1, DG > DG-mo); root > fiber tracts; root > VS (absent from the label maps)."""
    dgmo = _node(10703, 'DG-mo', '66A83D', 4, parent=726)
    return _node(997, 'root', 'FFFFFF', 0, atlas_id=-1, children=[
        _node(8, 'grey', 'BFDAE3', 1, parent=997, children=[
            _node(382, 'CA1', '7ED04B', 2, parent=8),
            _node(726, 'DG', '7ED04B', 3, parent=8, children=[dgmo])]),
        _node(1009, 'fiber tracts', 'CCCCCC', 5, parent=997, atlas_id=None),
        _node(73, 'VS', 'AAAAAA', 6, parent=997)])


@pytest.fixture
def atlas_tiny(tmp_path):
    d = tmp_path / 'atlas'
    (d / 'raw').mkdir(parents=True)
    (d / 'raw' / 'structure_graph_1.json').write_text(json.dumps({'msg': [tiny_graph()]}))
    from slice2ccf.atlas import load_structures
    return d, load_structures(d)


def label_map(H=60, W=80):
    lab = np.zeros((H, W), np.uint32)
    lab[5:50, 5:70] = 382                       # CA1
    lab[20:30, 20:30] = 1009                     # fiber tracts island inside CA1 (a hole of CA1)
    lab[35:45, 40:60] = 10703                    # DG-mo
    lab[52:56, 10:16] = 10703                    # a second, separate DG-mo piece
    return lab


def section_pose():
    return Pose(dict(zip(PARAMS, [7000.0, np.radians(-4), np.radians(2), np.radians(100), 0.08, -0.03, 0.02,
                                  5700.0, 4000.0])), True, (400.0, 300.0))


def smooth_disp(H, W, sp):
    """A smooth stand-in for the elastix field (um): shear plus waves of 1.5-2 mm, 30-40 um amplitude."""
    yy, xx = np.mgrid[0:H, 0:W] * np.array(sp)[:, None, None]
    return np.stack([40 * np.sin(2 * np.pi * xx / 2000) + 0.02 * yy, 30 * np.cos(2 * np.pi * yy / 1500) - 0.01 * xx])


# ----------------------------------------------------------------------------- ontology
def test_ontology_matches_abba_format():
    o = QA.abba_ontology(tiny_graph())
    assert o['name'] == 'Adult Mouse Brain - Allen Brain Atlas V3p1' and o['namingProperty'] == 'acronym'
    r = o['root']
    assert list(r) == ['id', 'color', 'data', 'children']
    assert r['id'] == 997 and r['color'] == [255, 255, 255, 255]
    assert list(r['data']) == list(QA.ONTOLOGY_KEYS)
    assert all(isinstance(v, str) for v in r['data'].values())
    assert r['data']['parent_structure_id'] == '0' and r['data']['atlas_id'] == '-1' and r['data']['id'] == '997'
    assert [c['id'] for c in r['children']] == [8, 1009, 73]
    ft = r['children'][1]
    assert ft['data']['atlas_id'] == '0' and ft['color'] == [204, 204, 204, 255]       # null -> "0", as ABBA
    assert QA.ontology_ids(o) == {997, 8, 382, 726, 10703, 1009, 73}


# ----------------------------------------------------------------------------- transform
GRID = {'shape_yx': [60, 80], 'spacing_um_yx': [10.0, 10.0], 'scale_full_per_px_yx': [7.5, 7.5],
        'full_shape_yx': [450, 600]}


def make_transform(step_um=50.0):           # the test section is only 0.8 x 0.6 mm
    H, W = GRID['shape_yx']
    disp = smooth_disp(H, W, GRID['spacing_um_yx'])
    tissue = label_map() > 0
    src, tgt = QA.tps_landmarks(disp, tissue, GRID['spacing_um_yx'], step_um, 100.0)
    return QA.transform_json(section_pose(), src, tgt, GRID), disp, src, tgt


def test_transform_json_grammar():
    tj, _, src, _ = make_transform()
    json.dumps(tj, allow_nan=False)
    assert tj['type'] == 'InvertibleRealTransformSequence' and tj['size'] == 3
    assert set(tj) == {'type', 'size', 'realTransform_0', 'realTransform_1', 'realTransform_2'}
    for k in ('realTransform_0', 'realTransform_2'):
        assert tj[k]['type'] == 'AffineTransform3D' and len(tj[k]['affinetransform3d']) == 12
    w1 = tj['realTransform_1']
    assert w1['type'] == 'InvertibleWrapped2DTransformAs3D'
    w2 = w1['wrappedTransform']
    assert w2['type'] == 'WrappedIterativeInvertibleRealTransform'
    tps = w2['wrappedTransform']
    assert tps['type'] == 'ThinplateSplineTransform'
    assert np.shape(tps['srcPts']) == np.shape(tps['tgtPts']) == (2, len(src))      # [n dims][n landmarks]
    A0 = np.reshape(tj['realTransform_0']['affinetransform3d'], (3, 4))
    assert abs(np.linalg.det(A0[:, :3])) > 0.1                                       # full rank 3D


def ccf_of(pose, disp, rows, cols, sp=(10.0, 10.0)):
    x = cols * sp[1] + disp[0][rows, cols]
    y = rows * sp[0] + disp[1][rows, cols]
    return np.stack(pose.to_ccf(x, y), 1)


def test_pixel_to_atlas_matches_pose_and_displacement():
    """Inverse of the transform at the centre of working pixel (row, col), i.e. level-0 pixel
    ((col + 0.5) * kx, (row + 0.5) * ky), is pose(section + displacement): exact at the landmarks, close between."""
    tj, disp, src, tgt = make_transform()
    rt = QA.RealTransform(tj)
    rows, cols = np.nonzero(label_map() > 0)
    X, Y = QA.pixel_centres(rows, cols, GRID)
    got = rt.inverse(np.column_stack([X, Y, np.zeros_like(X)])) * 1000.0
    e = np.linalg.norm(got - ccf_of(section_pose(), disp, rows, cols), axis=1)
    assert np.median(e) < 0.01 and e.max() < 0.2
    lr, lc = np.rint(tgt[:, 1] * 100).astype(int), np.rint(tgt[:, 0] * 100).astype(int)     # landmark pixels
    X, Y = QA.pixel_centres(lr, lc, GRID)
    P = np.column_stack([X, Y, np.zeros_like(X)])
    np.testing.assert_allclose(rt.inverse(P, method='newton') * 1000.0, ccf_of(section_pose(), disp, lr, lc),
                               atol=1e-6)                                # the spline is exact at the landmarks
    np.testing.assert_allclose(rt.inverse(P) * 1000.0, ccf_of(section_pose(), disp, lr, lc),
                               atol=3e-3)                                # the reader stops at 1e-6 mm


def test_imglib2_inverse_converges_like_newton():
    """The extension's iterative inverse (imglib2 gradient descent from the target) reaches the Newton solution
    within its tolerance, in far fewer than its 1000 iterations, on a smooth spline."""
    _, disp, src, tgt = make_transform()
    tps = QA.ThinPlateSpline(src, tgt)
    rows, cols = np.nonzero(label_map() > 0)
    n = np.stack([cols * 10.0, rows * 10.0], 1) / 1000.0
    x, info = QA.imglib2_inverse(tps, n, info=True)
    assert info['residual'].max() < QA.IMGLIB2_TOL and info['iterations'].max() < 200
    np.testing.assert_allclose(x, tps.inverse(n), atol=5 * QA.IMGLIB2_TOL)


def compress_disp(H, W, sp, k=0.6):
    """A displacement that compresses a band 0.2 mm wide by the factor 1 - k (x only), smooth elsewhere."""
    yy, xx = np.mgrid[0:H, 0:W] * np.array(sp)[:, None, None]
    w = 100.0
    # dd/dx = -k inside the band (|x - 400| < w), tapering outside: d = -k * integral of a smooth bump
    from scipy.special import erf
    s = 40.0
    d = -k * 0.5 * (erf((xx - 400 + w) / s) - erf((xx - 400 - w) / s))
    dx = np.cumsum(d, axis=1) * sp[1]
    dx -= dx[:, :1]
    return np.stack([dx, np.zeros_like(dx)])


def test_chain_stretch_and_schedule():
    """The stretch of the splines of a chain on a pure compression c is c^-1 for one spline and c^(-1/k) per spline
    for geometric stages; chain_schedule picks the fewest splines inside the band."""
    A = np.zeros((1, 2, 2))
    A[0, 0, 0] = 0.25 - 1.0                                           # n + d compresses x by 0.25
    assert np.allclose(QA.chain_stretch(A, np.array([0.0, 1.0])), (1.0, 4.0))
    c = 0.25
    ts = (1 - c ** (np.arange(4) / 3)) / (1 - c)
    lo, hi = QA.chain_stretch(A, ts)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(4 ** (1 / 3))
    H, W = GRID['shape_yx']
    tissue = np.ones((H, W), bool)
    ts1, r1 = QA.chain_schedule(smooth_disp(H, W, GRID['spacing_um_yx']) * 0.2, tissue, GRID['spacing_um_yx'])
    assert r1['k'] == 1 and r1['in_band']
    ts2, r2 = QA.chain_schedule(compress_disp(H, W, GRID['spacing_um_yx']), tissue, GRID['spacing_um_yx'])
    assert r2['k'] >= 2 and r2['in_band'] and r2['single_spline_stretch'][1] > QA.TPS_STRETCH_BAND[1]
    assert QA.TPS_STRETCH_BAND[0] <= r2['stretch'][0] and r2['stretch'][1] <= QA.TPS_STRETCH_BAND[1]
    assert ts2[0] == 0 and ts2[-1] == 1 and np.all(np.diff(ts2) > 0)


def test_chain_inverse_through_the_reader():
    """A chain for a strong local compression: refined, its inverse through the extension's algorithm reaches
    pose(section + displacement) within the tolerance at every tissue pixel, and each spline stays in the band."""
    H, W = GRID['shape_yx']
    sp = GRID['spacing_um_yx']
    disp = compress_disp(H, W, sp)
    tissue = label_map() > 0
    ts, sched = QA.chain_schedule(disp, tissue, sp)
    assert sched['k'] >= 2
    M = QA.plane_basis(section_pose())[0][:, :2]
    rows, cols = QA.landmark_pixels(tissue, sp, 200.0, 100.0)
    rows, cols, rec = QA.refine_chain(rows, cols, ts, disp, tissue, sp, to_atlas=M)
    assert rec['converged'] and rec['k'] == sched['k']
    chain = QA.chain_landmarks(rows, cols, ts, disp, sp)
    tj = QA.transform_json(section_pose(), [c[0] for c in chain[::-1]], [c[1] for c in chain[::-1]], GRID)
    assert tj['size'] == sched['k'] + 2
    rr, cc = np.nonzero(tissue)
    X, Y = QA.pixel_centres(rr, cc, GRID)
    got = QA.RealTransform(tj).inverse(np.column_stack([X, Y, np.zeros_like(X)])) * 1000.0
    e = np.linalg.norm(got - ccf_of(section_pose(), disp, rr, cc), axis=1)
    assert e.max() < 1.05 * QA.TPS_TOL_UM
    for s_, t_ in chain:                                                # the spline Jacobians on tissue
        _, J = QA.ThinPlateSpline(s_, t_).apply_jacobian(s_)
        sv = np.linalg.svd(J, compute_uv=False)
        assert sv.max() < 1.05 * QA.TPS_STRETCH_BAND[1] and sv.min() > 0.95 * QA.TPS_STRETCH_BAND[0]


def test_affine_part_goes_into_the_first_element():
    """A purely affine deformation: with the affine part factored out, the spline carries nothing (its inverse
    needs no iteration) and pixel -> atlas is exact."""
    H, W = GRID['shape_yx']
    yy, xx = np.mgrid[0:H, 0:W] * 10.0
    disp = np.stack([0.15 * xx - 0.05 * yy + 40.0, 0.03 * xx + 0.1 * yy - 25.0])     # um
    tissue = label_map() > 0
    L, b = QA.plane_affine(disp, tissue, GRID['spacing_um_yx'])
    np.testing.assert_allclose(L, [[1.15, -0.05], [0.03, 1.1]], atol=1e-9)
    np.testing.assert_allclose(b, [0.04, -0.025], atol=1e-12)
    rdisp = QA.residual_displacement(disp, L, b, GRID['spacing_um_yx'])
    assert np.abs(rdisp).max() < 1e-9
    src, tgt = QA.tps_landmarks(rdisp, tissue, GRID['spacing_um_yx'], 50.0, 100.0)
    tj = QA.transform_json(section_pose(), src, tgt, GRID, affine=(L, b))
    rows, cols = np.nonzero(tissue)
    X, Y = QA.pixel_centres(rows, cols, GRID)
    got = QA.RealTransform(tj).inverse(np.column_stack([X, Y, np.zeros_like(X)])) * 1000.0
    np.testing.assert_allclose(got, ccf_of(section_pose(), disp, rows, cols), atol=1e-6)
    _, info = QA.imglib2_inverse(QA.ThinPlateSpline(src, tgt), tgt, info=True)
    assert info['iterations'].max() == 0


def test_atlas_to_pixel_forward_and_normal():
    tj, disp, _, _ = make_transform()
    rt = QA.RealTransform(tj)
    rows, cols = np.array([10, 30, 44]), np.array([12, 50, 33])
    a = ccf_of(section_pose(), disp, rows, cols) / 1000.0
    X, Y = QA.pixel_centres(rows, cols, GRID)
    out = rt.apply(a)
    np.testing.assert_allclose(out, np.column_stack([X, Y, np.zeros(3)]), atol=0.2)     # spline error only
    # off the plane: z grows with the distance along the plane normal (level-0 pixels per mm)
    B, _ = QA.plane_basis(section_pose())
    z = rt.apply(a + 0.1 * B[:, 2])[:, 2]
    np.testing.assert_allclose(z, 0.1 * 1000.0 / (10.0 / 7.5), rtol=1e-9)


def test_spline_converges_to_field_with_denser_landmarks():
    errs = []
    for step in (200.0, 100.0, 50.0):
        tj, disp, _, _ = make_transform(step)
        rows, cols = np.nonzero(label_map() > 0)
        X, Y = QA.pixel_centres(rows, cols, GRID)
        got = QA.RealTransform(tj).inverse(np.column_stack([X, Y, np.zeros_like(X)])) * 1000.0
        errs.append(np.linalg.norm(got - ccf_of(section_pose(), disp, rows, cols), axis=1).max())
    assert errs[0] > errs[1] > errs[2] and errs[2] < 0.2


def fine_disp(H, W, sp):
    """smooth_disp plus a 20 um bump of 80 um width (the scale of the segmentation fit's finest control grid)."""
    yy, xx = np.mgrid[0:H, 0:W] * np.array(sp)[:, None, None]
    bump = 20 * np.exp(-((xx - 400) ** 2 + (yy - 250) ** 2) / (2 * 80.0 ** 2))
    return smooth_disp(H, W, sp) + np.stack([bump, -0.5 * bump])


def test_refined_landmarks_follow_a_fine_deformation():
    """A 200 um grid misses an 80 um wide bump; landmarks added at the peaks of the miss bring every tissue pixel
    within the tolerance, and the inverse within TPS_CHECK_UM of pose(section + displacement)."""
    H, W = GRID['shape_yx']
    disp = fine_disp(H, W, GRID['spacing_um_yx'])
    tissue = label_map() > 0
    src, tgt = QA.tps_landmarks(disp, tissue, GRID['spacing_um_yx'], 200.0, 100.0)
    rows, cols = np.nonzero(tissue)
    X, Y = QA.pixel_centres(rows, cols, GRID)
    truth = ccf_of(section_pose(), disp, rows, cols)

    def worst(s, t):
        rt = QA.RealTransform(QA.transform_json(section_pose(), s, t, GRID))
        got = rt.inverse(np.column_stack([X, Y, np.zeros_like(X)])) * 1000.0
        return np.linalg.norm(got - truth, axis=1).max()

    M = QA.plane_basis(section_pose())[0][:, :2]
    s2, t2, rec = QA.refine_landmarks(src, tgt, disp, tissue, GRID['spacing_um_yx'], to_atlas=M)
    assert worst(src, tgt) > 5.0
    assert rec['converged'] and rec['evaluated_stride'] == 1 and rec['max_miss_um'] < QA.TPS_TOL_UM
    assert rec['n_added'] > 0 and len(s2) == rec['n_grid'] + rec['n_added'] == len(src) + rec['n_added']
    np.testing.assert_array_equal(s2[:len(src)], src)                  # the grid landmarks are kept
    assert worst(s2, t2) < QA.TPS_TOL_UM * 1.05                        # the first-order miss is the inverse error
    # the landmark limit stops the refinement and is reported
    s3, _, rec3 = QA.refine_landmarks(src, tgt, disp, tissue, GRID['spacing_um_yx'], to_atlas=M,
                                      max_landmarks=len(src) + 1)
    assert len(s3) == len(src) + 1 and not rec3['converged']


def test_inverse_miss_is_the_inverse_error():
    """The first-order miss used by the refinement against the iterated inverse, in plane and atlas um."""
    H, W = GRID['shape_yx']
    disp = fine_disp(H, W, GRID['spacing_um_yx'])
    tissue = label_map() > 0
    src, tgt = QA.tps_landmarks(disp, tissue, GRID['spacing_um_yx'], 200.0, 100.0)
    tps = QA.ThinPlateSpline(src, tgt)
    rows, cols = np.nonzero(tissue)
    n = np.stack([cols * 10.0, rows * 10.0], 1) / 1000.0
    p = n + np.stack([disp[0][rows, cols], disp[1][rows, cols]], 1) / 1000.0
    true = (tps.inverse(n) - p) * 1000.0
    M = QA.plane_basis(section_pose())[0][:, :2]
    for to_atlas, e in ((np.eye(2), np.linalg.norm(true, axis=1)), (M, np.linalg.norm(true @ M.T, axis=1))):
        m = QA._inverse_miss(tps, p, n, to_atlas)
        assert np.abs(m - e).max() < 0.02 * e.max()
    f, J = tps.apply_jacobian(p[:50])                                   # the Jacobian against finite differences
    h = 1e-6
    for j in range(2):
        dp = np.zeros(2)
        dp[j] = h
        np.testing.assert_allclose(J[:, :, j], (tps.apply(p[:50] + dp) - tps.apply(p[:50] - dp)) / (2 * h),
                                   rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(f, tps.apply(p[:50]), atol=1e-12)


# ----------------------------------------------------------------------------- ROIs
def test_composite_roi_round_trip(tmp_path):
    from shapely.geometry import MultiPolygon, Polygon
    g = MultiPolygon([Polygon([(10, 10), (110, 10), (110, 90), (10, 90)], [[(40, 40), (60, 40), (60, 60), (40, 60)]]),
                      Polygon([(200.5, 5.25), (230, 5.25), (230, 30)])])
    r = QA.composite_roi(g, 382, (126, 208, 75))
    QA.write_roiset(tmp_path / 'set.zip', [r, QA.composite_roi(g.geoms[1], QA.LEFT)])
    with zipfile.ZipFile(tmp_path / 'set.zip') as zf:
        assert zf.namelist() == ['382.roi', 'Left.roi']
    back = roifile.roiread(tmp_path / 'set.zip')
    assert [b.name for b in back] == ['382', 'Left']
    b = back[0]
    assert b.composite and b.roitype == roifile.ROI_TYPE.RECT and b.version == 228
    assert b.stroke_color == bytes([255, 126, 208, 75])
    rings = roifile.ImagejRoi.path2coords(b.multi_coordinates)
    assert len(rings) == 3
    area = sum(Polygon(c).area * (1 if Polygon(c).exterior.is_ccw else -1) for c in rings)
    assert area == pytest.approx(g.area)                       # holes run the other way
    np.testing.assert_allclose(sorted(map(tuple, rings[2][:-1])), sorted(g.geoms[1].exterior.coords[:-1]))


def random_mask(rng, H=40, W=50, p=0.55):
    from scipy import ndimage as ndi
    return ndi.binary_opening(rng.random((H, W)) < p) | (ndi.gaussian_filter(rng.random((H, W)), 3) > 0.52)


def rect_raster(rect, shape):
    out = np.zeros(shape, int)
    for r0, r1, c0, c1 in rect:
        out[r0:r1, c0:c1] += 1
    return out


def no_edge_inside(y0, y1):
    """No rectangle's top or bottom lies strictly inside another rectangle's y-range (what keeps java.awt.geom.Area
    from cutting a piece, and so QuPath from dropping half of it)."""
    ys = np.unique(np.concatenate([y0, y1]))
    for a, b in zip(y0, y1):
        if np.any((ys > a) & (ys < b)):
            return False
    return True


@pytest.mark.parametrize('seed', range(5))
def test_mask_slabs_tile_the_mask_exactly(seed):
    m = random_mask(np.random.default_rng(seed))
    rect = QA.mask_slabs(m)
    np.testing.assert_array_equal(rect_raster(rect, m.shape), m.astype(int))        # every pixel once
    assert no_edge_inside(rect[:, 0], rect[:, 1])
    assert len(QA.mask_slabs(np.ones((7, 9), bool))) == 1                               # identical rows merge
    assert len(QA.mask_slabs(np.zeros((3, 3), bool))) == 0
    m2 = np.zeros((6, 10), bool)
    m2[0:6, 0:3] = True
    m2[2:4, 6:9] = True                     # another run in rows 2-3 cuts the left column into three slabs
    assert QA.mask_slabs(m2).tolist() == [[0, 2, 0, 3], [2, 4, 0, 3], [2, 4, 6, 9], [4, 6, 0, 3]]


def decoded_pieces(roi):
    """Rectangles (x0, y0, x1, y1) of a decoded ROI; checks that every piece is an axis-aligned rectangle."""
    out = []
    for c in roifile.ImagejRoi.path2coords(roi.multi_coordinates):
        c = np.asarray(c, float)[:-1]
        assert len(c) == 4 and len(set(c[:, 0])) == 2 and len(set(c[:, 1])) == 2
        out.append((c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()))
    return np.array(out)


def min_gap(pieces):
    """Smallest distance between two pieces of a ROI (0 if they touch or overlap)."""
    x0, y0, x1, y1 = pieces.T
    dx = np.maximum(0, np.maximum(x0[:, None] - x1[None], x0[None] - x1[:, None]))
    dy = np.maximum(0, np.maximum(y0[:, None] - y1[None], y0[None] - y1[:, None]))
    d = np.hypot(dx, dy)
    np.fill_diagonal(d, np.inf)
    return d.min() if len(pieces) > 1 else np.inf


def test_region_rois_pieces_hierarchy_and_sides(atlas_tiny):
    _, st = atlas_tiny
    lab = label_map()
    H, W = lab.shape
    hemi = np.where(np.arange(W)[None, :] < 37, 'L', 'R').repeat(H, 0)
    hemi[40:, 30:45] = 'R'                                   # a stepped midline
    scale = (7.5, 7.0)
    shrink = QA.ROI_SHRINK_PX
    rois, ids, info = QA.region_rois(lab, hemi, st, scale, shrink)
    assert ids == [997, 8, 382, 726, 10703, 1009]                    # graph order, ancestors included, VS absent
    assert [r.name for r in rois] == [str(i) for i in ids] + ['Left', 'Right']
    px = scale[0] * scale[1]
    members = {997: [382, 10703, 1009], 8: [382, 10703], 382: [382], 726: [10703], 10703: [10703], 1009: [1009],
               'Left': None, 'Right': None}
    for r in rois:
        pieces = decoded_pieces(r)
        # no two pieces touch, the gap is wider than QuPath's 0.01 px coordinate grid after float32 storage, and no
        # piece has another's edge inside its y-range
        assert min_gap(pieces) > 0.0101, r.name
        assert no_edge_inside(pieces[:, 1], pieces[:, 3]), r.name
        m = members[int(r.name) if r.name.isdigit() else r.name]
        mask = np.isin(lab, m) if m else hemi == ('L' if r.name == 'Left' else 'R')
        area = ((pieces[:, 2] - pieces[:, 0]) * (pieces[:, 3] - pieces[:, 1])).sum()
        loss = 1 - area / (mask.sum() * px)
        assert 0 < loss <= 2 * shrink / scale[0] + 1e-6, r.name      # one gap per slab, slabs >= 1 row high
        assert loss == pytest.approx(info[r.name]['gap_area_frac'], abs=2e-6)
        # the pieces cover exactly the region's pixels (up to the gaps)
        cover = np.zeros((H, W), bool)
        for x0, y0, x1, y1 in pieces:
            cover[int(round(y0 / scale[0])):int(round(y1 / scale[0])), int(round(x0 / scale[1])):int(round(x1 / scale[1]))] = True
        np.testing.assert_array_equal(cover, mask)
    # Left and Right tile the image (up to the gaps)
    sides = {r.name: decoded_pieces(r) for r in rois[-2:]}
    tot = sum(((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])).sum() for p in sides.values())
    assert 1 - tot / (H * W * px) < 2 * shrink / scale[0]


def test_gaps_cost_under_a_tenth_of_a_percent_at_0_69_um():
    """At the test sections' 14.49 full-resolution px per working px, a region gives up < 0.1% to the gaps."""
    rng = np.random.default_rng(3)
    m = random_mask(rng, 80, 90)
    rect = QA.mask_slabs(m)
    w = (rect[:, 3] - rect[:, 2]) * 14.49
    frac = 2 * QA.ROI_SHRINK_PX * w.sum() / (m.sum() * 14.49 * 14.49)
    assert frac < 0.001


def test_shrink_grows_with_float32_coarseness():
    assert QA.roi_shrink_px((8693, 9232)) == QA.ROI_SHRINK_PX
    big = QA.roi_shrink_px((70000, 90000))
    assert big > QA.ROI_SHRINK_PX
    y = np.float32(90000.0)
    assert float(np.float32(y + 2 * big) - y) > 0.01 + float(np.spacing(y))   # gap survives float32 storage


def test_one_sided_section_has_one_side(atlas_tiny):
    _, st = atlas_tiny
    lab = label_map()
    rois, _, _ = QA.region_rois(lab, np.full(lab.shape, 'L'), st, (7.5, 7.5))
    assert [r.name for r in rois][-1] == 'Left' and 'Right' not in [r.name for r in rois]


# ----------------------------------------------------------------------------- project entries
def _entry(i, name, path, rotated=None, meta=(600, 450), meta_outer=False):
    b = {'builderType': 'uri', 'providerClassName': 'qupath.lib.images.servers.bioformats.BioFormatsServerBuilder',
         'uri': path if str(path).startswith('file:') else 'file:' + str(path), 'args': ['--series', '0']}
    m = {'width': meta[0], 'height': meta[1],
         'pixelCalibration': {'pixelWidth': {'value': 1.333, 'unit': 'µm'}, 'pixelHeight': {'value': 1.333, 'unit': 'µm'}}}
    if rotated:
        outer = {'builderType': 'rotated', 'rotation': rotated, 'builder': b}
        if meta_outer:
            outer['metadata'] = m
        else:
            b['metadata'] = m
        b = outer
    else:
        b['metadata'] = m
    return {'serverBuilder': b, 'entryID': i, 'randomizedName': f'r{i}', 'imageName': name, 'metadata': {}}


def test_find_entry(tmp_path):
    img = tmp_path / 'my scans' / 'sec.czi'
    img.parent.mkdir()
    img.write_bytes(b'')
    other = tmp_path / 'other.czi'
    images = [_entry(1, 'other.czi', other), _entry(4, 'sec.czi', 'file:' + img.as_uri()[len('file://'):]),
              _entry(7, 'sec.czi (rotated)', img.as_uri(), rotated='ROTATE_90', meta=(450, 600), meta_outer=True)]
    with pytest.raises(LookupError, match='2 image entries'):
        QA.find_entry(images, str(img))                                  # the plain and the rotated entry
    info, how = QA.find_entry(images, str(img), entry='4')
    assert info['id'] == 4 and info['path'] == str(img) and info['size']['width'] == 600
    info, _ = QA.find_entry(images, str(img), entry='sec.czi (rotated)')
    assert info['id'] == 7 and info['rotation'] == 'ROTATE_90' and info['builders'] == ['rotated', 'uri']
    assert (info['size']['width'], info['size']['height']) == (600, 450)    # back to the unrotated image
    info, _ = QA.find_entry(images[:2], str(img))
    assert info['id'] == 4
    moved = tmp_path / 'elsewhere' / 'sec.czi'                               # same file name, other folder
    info, how = QA.find_entry(images[:2], str(moved))
    assert info['id'] == 4 and 'file name' in how
    with pytest.raises(LookupError, match='no image entry'):
        QA.find_entry(images, str(tmp_path / 'nope.czi'))


# ----------------------------------------------------------------------------- export
def synthetic_result(tmp_path, atlas_dir):
    from slice2ccf.export import save_tif                   # written as the pipeline writes them
    rd = tmp_path / 'result'
    (rd / 'intermediate').mkdir(parents=True)
    lab = label_map()
    H, W = lab.shape
    pose = section_pose()
    disp = smooth_disp(H, W, GRID['spacing_um_yx'])
    rr, cc = np.mgrid[0:H, 0:W]
    ccf = ccf_of(pose, disp, rr.ravel(), cc.ravel()).T.reshape(3, H, W).astype(np.float32)
    save_tif(rd / 'labels.tif', lab)
    save_tif(rd / 'ccf.tif', ccf)
    save_tif(rd / 'intermediate' / 'displacement_um.tif', disp.astype(np.float32))
    save_tif(rd / 'intermediate' / 'tissue_mask.tif', ((lab > 0) * 255).astype(np.uint8))
    img = tmp_path / 'sec.czi'
    img.write_bytes(b'')
    rep = {'grid': GRID, 'poses': {'search': pose.to_dict()}, 'final': {'pose_source': 'search'},
           'input': {'image': str(img), 'full_pixel_um': [10 / 7.5, 10 / 7.5]}, 'atlas': {'dir': str(atlas_dir)}}
    (rd / 'report.json').write_text(json.dumps(rep))
    proj = tmp_path / 'qp'
    proj.mkdir()
    (proj / 'project.qpproj').write_text(json.dumps({'version': '0.7.0', 'images': [
        _entry(2, 'other.czi', tmp_path / 'other.czi'), _entry(5, 'sec.czi', img)]}))
    return rd, proj, ccf


def test_export(tmp_path, atlas_tiny):
    atlas_dir, _ = atlas_tiny
    rd, proj, ccf = synthetic_result(tmp_path, atlas_dir)
    rec = QA.export_qupath_abba(rd, proj, tps_spacing_um=50.0)
    edir = proj / 'data' / '5'
    atlas = 'Adult Mouse Brain - Allen Brain Atlas V3p1'
    assert sorted(p.name for p in edir.iterdir()) == [f'ABBA-RoiSet-{atlas}.zip', f'ABBA-Transform-{atlas}.json']
    ont = json.loads((proj / f'{atlas}-Ontology.json').read_text())
    assert ont['name'] == atlas and len(QA.ontology_ids(ont)) == 7
    assert [r.name for r in roifile.roiread(edir / f'ABBA-RoiSet-{atlas}.zip')] == \
        ['997', '8', '382', '726', '10703', '1009', 'Left', 'Right']
    assert rec['entry']['id'] == 5 and rec['n_structures'] == 6 and rec['sides'] == ['Left', 'Right']
    assert rec['roi_pieces']['n_rectangles'] > 8 and 0 < rec['roi_pieces']['gap_area_frac_max'] < 0.005
    err = rec['transform']['pixel_to_atlas_error_vs_ccf_tif']
    assert err['n_points'] == int((label_map() > 0).sum()) and err['max_um'] < 0.2
    assert rec['transform']['refinement']['converged']
    assert np.shape(rec['transform']['affine_part']['L']) == (2, 2)
    assert rec['transform']['n_splines'] == rec['transform']['chain']['k'] == 1
    assert json.loads((rd / 'qupath_abba.json').read_text())['entry']['id'] == 5
    tj = json.loads((edir / f'ABBA-Transform-{atlas}.json').read_text())
    assert tj['type'] == 'InvertibleRealTransformSequence'
    # existing files are kept unless --overwrite
    with pytest.raises(FileExistsError):
        QA.export_qupath_abba(rd, proj, tps_spacing_um=50.0)
    QA.export_qupath_abba(rd, proj, overwrite=True, entry='sec.czi')


def test_export_refuses_other_image_size(tmp_path, atlas_tiny):
    atlas_dir, _ = atlas_tiny
    rd, proj, _ = synthetic_result(tmp_path, atlas_dir)
    p = json.loads((proj / 'project.qpproj').read_text())
    p['images'][1]['serverBuilder']['metadata']['width'] = 601
    (proj / 'project.qpproj').write_text(json.dumps(p))
    with pytest.raises(ValueError, match='601 x 450'):
        QA.export_qupath_abba(rd, proj)
    rec = QA.export_qupath_abba(rd, proj, force=True)
    assert any('601 x 450' in w for w in rec['warnings'])


def test_export_covers_region_pixels_outside_the_tissue_mask(tmp_path, atlas_tiny):
    """Region pixels outside the tissue mask (labels.tif reaches past it) are part of the checked area."""
    from slice2ccf.export import save_tif
    atlas_dir, _ = atlas_tiny
    rd, proj, _ = synthetic_result(tmp_path, atlas_dir)
    mask = label_map() > 0
    mask[:, 50:] = False                                               # the mask stops short of the labels
    save_tif(rd / 'intermediate' / 'tissue_mask.tif', (mask * 255).astype(np.uint8))
    rec = QA.export_qupath_abba(rd, proj, tps_spacing_um=50.0)
    assert rec['transform']['pixel_to_atlas_error_vs_ccf_tif']['n_points'] == int((label_map() > 0).sum())


def test_export_rejects_inconsistent_result(tmp_path, atlas_tiny):
    import tifffile
    atlas_dir, _ = atlas_tiny
    rd, proj, ccf = synthetic_result(tmp_path, atlas_dir)
    tifffile.imwrite(rd / 'ccf.tif', ccf + 20)
    with pytest.raises(ValueError, match='inconsistent'):
        QA.export_qupath_abba(rd, proj)


def test_cli_args():
    from slice2ccf.cli import build_parser
    a = build_parser().parse_args(['qupath-abba', 'res', 'proj', '--entry', '3', '--overwrite'])
    assert a.result_dir == 'res' and a.project == 'proj' and a.entry == '3' and a.overwrite
    assert a.tps_spacing_um == 300.0 and not a.force
