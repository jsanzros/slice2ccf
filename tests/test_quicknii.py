import json

import numpy as np
import pytest

import slice2ccf.quicknii as Q
from slice2ccf.deepslice_step import anchoring_row_to_list, section_to_input
from slice2ccf.pose import Pose
from test_pose import random_pose

from conftest import DATA


def test_qn_ccf_inverse():
    rng = np.random.default_rng(0)
    ap, dv, ml = rng.uniform(0, 13200, 100), rng.uniform(0, 8000, 100), rng.uniform(0, 11400, 100)
    back = Q.qn_to_ccf(Q.ccf_to_qn(ap, dv, ml))
    np.testing.assert_allclose(np.stack(back), np.stack([ap, dv, ml]), atol=1e-9)


def test_qn_axes():
    """QuickNII: x = ML (same direction), y grows anterior, z grows superior; 25 um voxels."""
    a0 = np.array(Q.qn_to_ccf([10.0, 300.0, 100.0]))
    a1 = np.array(Q.qn_to_ccf([11.0, 301.0, 101.0]))
    np.testing.assert_allclose(a1 - a0, [-25.0, -25.0, 25.0])


def test_full_coronal_plane_anchoring():
    """An anchoring spanning the whole coronal plane at y = 300 is the untilted plane at AP (527-300)*25."""
    anch = [0.0, 300.0, 320.0, 456.0, 0.0, 0.0, 0.0, 0.0, -320.0]
    w, h = 456, 320
    to_img = np.diag([1.0 / 25.0, 1.0 / 25.0, 1.0])          # section um -> image px (25 um per px)
    p = Q.pose_from_anchoring(anch, to_img, w, h, (5700.0, 4000.0))
    s = p.summary()
    assert s['ap_um'] == pytest.approx((Q.QN_AP_MAX - 300) * 25)
    assert s['pitch_deg'] == pytest.approx(0, abs=1e-9) and s['yaw_deg'] == pytest.approx(0, abs=1e-9)
    ap, dv, ml = p.to_ccf(np.array([0.0, 11400.0]), np.array([0.0, 8000.0]))
    np.testing.assert_allclose(ml, [0.0, 11400.0], atol=1e-9)
    np.testing.assert_allclose(dv, [(Q.QN_DV_MAX - 320) * 25, (Q.QN_DV_MAX - 0) * 25], atol=1e-9)


@pytest.mark.parametrize('seed', range(10))
def test_pose_anchoring_round_trip(seed):
    rng = np.random.default_rng(seed)
    p = random_pose(rng)
    sp = (rng.uniform(5, 25), rng.uniform(5, 25))
    W, H = int(rng.integers(300, 2000)), int(rng.integers(300, 2000))
    img_to_sec, sec_to_img = Q.grid_to_image(sp, scale=rng.uniform(0.3, 3))
    anch = Q.anchoring_from_pose(p, img_to_sec, W, H)
    q = Q.pose_from_anchoring(anch, sec_to_img, W, H, p.centre)
    x, y = rng.uniform(0, 10000, 50), rng.uniform(0, 8000, 50)
    np.testing.assert_allclose(np.stack(p.to_ccf(x, y)), np.stack(q.to_ccf(x, y)), atol=1e-6)


def test_anchoring_maps_pixel_centres():
    """The centre of working pixel (col, row) is image point (col + 0.5, row + 0.5)."""
    rng = np.random.default_rng(3)
    p = random_pose(rng)
    sp = (10.0, 10.0)
    W, H = 600, 500
    img_to_sec, _ = Q.grid_to_image(sp)
    o, u, v = np.split(np.array(Q.anchoring_from_pose(p, img_to_sec, W, H)), 3)
    col, row = 123, 321
    P = o + (col + Q.PIXEL_CENTRE) / W * u + (row + Q.PIXEL_CENTRE) / H * v
    expect = np.stack(p.to_ccf(np.array([col * sp[1]]), np.array([row * sp[0]])))[:, 0]
    np.testing.assert_allclose(np.array(Q.qn_to_ccf(P)), expect, atol=1e-6)


def test_quint_json_round_trip(tmp_path):
    sl = [{'filename': 'a.png', 'anchoring': list(range(9)), 'width': 10, 'height': 20, 'nr': 3,
           'markers': [[1, 2, 3, 4]]}]
    Q.write_quint_json(tmp_path / 's.json', sl)
    target, slices = Q.read_quint_json(tmp_path / 's.json')
    assert target == Q.QN_TARGET
    assert slices[0]['anchoring'] == [float(i) for i in range(9)] and slices[0]['nr'] == 3
    assert slices[0]['markers'] == [[1.0, 2.0, 3.0, 4.0]]


@pytest.mark.parametrize('case', ['12mo_mirrorfill', '6mo_upright', '24mo_upright'])
def test_deepslice_conversion_matches_prototype(case, monkeypatch):
    """The prototype converted DeepSlice anchorings with pixel centres at integer coordinates; with that
    convention the new exact conversion must give the same map. With the QuickNII convention (centres at
    +0.5) the map moves by half an input pixel (<= ~0.7 x 10 um)."""
    c = json.loads((DATA / 'prototype_deepslice_poses.json').read_text())['cases'][case]
    row = c['deepslice_row']
    M = np.array(c['input_affine_section_px_to_input_px'])
    sp = c['spacing10_um_yx']
    proto = Pose(c['best']['pose'], c['best']['flip'], c['centre_um_xy'])
    gy, gx = np.mgrid[0:50, 0:50]
    x, y = gx.ravel() * 20.0 * sp[1], gy.ravel() * 20.0 * sp[0]
    monkeypatch.setattr(Q, 'PIXEL_CENTRE', 0.0)
    import slice2ccf.deepslice_step as D
    monkeypatch.setattr(D, 'PIXEL_CENTRE', 0.0)
    p0 = Q.pose_from_anchoring(anchoring_row_to_list(row), section_to_input(M, sp), row['width'], row['height'],
                               c['centre_um_xy'])
    np.testing.assert_allclose(np.stack(p0.to_ccf(x, y)), np.stack(proto.to_ccf(x, y)), atol=1e-6)
    assert p0.flip == proto.flip
    monkeypatch.setattr(D, 'PIXEL_CENTRE', 0.5)
    p1 = Q.pose_from_anchoring(anchoring_row_to_list(row), section_to_input(M, sp), row['width'], row['height'],
                               c['centre_um_xy'])
    d = np.linalg.norm(np.stack(p1.to_ccf(x, y)) - np.stack(proto.to_ccf(x, y)), axis=0)
    assert 0 < d.max() < 0.75 * 10 * 1.3
