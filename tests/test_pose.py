import numpy as np
import pytest

from slice2ccf.pose import DV_REF, ML_MID, PARAMS, Pose, in_plane_matrix, pose_to_ccf


def random_pose(rng, flip=None):
    vals = [rng.uniform(1000, 12000), np.radians(rng.uniform(-12, 12)), np.radians(rng.uniform(-12, 12)),
            rng.uniform(-np.pi, np.pi), rng.normal(0, 0.1), rng.normal(0, 0.1), rng.normal(0, 0.04),
            rng.uniform(2000, 9000), rng.uniform(1000, 7000)]
    return Pose(dict(zip(PARAMS, vals)), bool(rng.integers(2)) if flip is None else flip,
                (rng.uniform(2000, 6000), rng.uniform(2000, 6000)))


def test_identity_like_pose():
    p = Pose(dict(zip(PARAMS, [7000.0, 0, 0, 0, 0, 0, 0, 5700.0, 4000.0])), False, (3000.0, 2000.0))
    ap, dv, ml = p.to_ccf(np.array([3000.0, 3100.0, 3000.0]), np.array([2000.0, 2000.0, 2250.0]))
    np.testing.assert_allclose(ap, 7000.0)
    np.testing.assert_allclose(ml, [5700.0, 5800.0, 5700.0])
    np.testing.assert_allclose(dv, [4000.0, 4000.0, 4250.0])


def test_tilt_definition():
    """AP = ap0 + tan(pitch) (DV - DV_REF) + tan(yaw) (ML - ML_MID)."""
    pr = dict(zip(PARAMS, [7000.0, np.radians(5), np.radians(-3), 0.3, 0.05, -0.02, 0.01, 5000.0, 3000.0]))
    x, y = np.array([100.0, 900.0]), np.array([50.0, 700.0])
    ap, dv, ml = pose_to_ccf(pr, True, x, y, (400.0, 300.0))
    np.testing.assert_allclose(ap, 7000.0 + np.tan(np.radians(5)) * (dv - DV_REF) + np.tan(np.radians(-3)) * (ml - ML_MID))


def test_in_plane_matrix_parts():
    pr = dict(zip(PARAMS, [0, 0, 0, 0.7, 0, 0, 0, 0, 0]))
    R = in_plane_matrix(pr, False)
    np.testing.assert_allclose(R @ R.T, np.eye(2), atol=1e-12)
    assert np.linalg.det(in_plane_matrix(pr, True)) < 0


@pytest.mark.parametrize('seed', range(20))
def test_affine_round_trip(seed):
    rng = np.random.default_rng(seed)
    p = random_pose(rng)
    M, t = p.affine()
    q = Pose.from_affine(M, t, p.centre)
    assert q.flip == p.flip
    for k in PARAMS:
        a, b = p.params[k], q.params[k]
        if k == 'theta':
            a, b = np.cos(a - b), 1.0
        np.testing.assert_allclose(a, b, atol=1e-9, err_msg=k)
    x, y = rng.uniform(0, 10000, 50), rng.uniform(0, 8000, 50)
    np.testing.assert_allclose(np.stack(p.to_ccf(x, y)), np.stack(q.to_ccf(x, y)), atol=1e-6)


def test_from_affine_other_centre():
    """The same map expressed relative to another section point."""
    rng = np.random.default_rng(1)
    p = random_pose(rng)
    M, t = p.affine()
    q = Pose.from_affine(M, t, (123.0, 4567.0))
    x, y = rng.uniform(0, 10000, 50), rng.uniform(0, 8000, 50)
    np.testing.assert_allclose(np.stack(p.to_ccf(x, y)), np.stack(q.to_ccf(x, y)), atol=1e-6)


def test_dict_round_trip_and_prototype_layout():
    rng = np.random.default_rng(2)
    p = random_pose(rng)
    q = Pose.from_dict(p.to_dict())
    assert q.params == p.params and q.flip == p.flip and q.centre == p.centre
    proto = {'centre_um_xy': list(p.centre), 'best': {'pose': p.params, 'flip': p.flip, 'score': 0.5}}
    r = Pose.from_dict(proto)
    assert r.params == p.params and r.extra['score'] == 0.5


def test_summary_values():
    p = Pose(dict(zip(PARAMS, [7000.0, np.radians(4), np.radians(-2), np.radians(30), np.log(1.1), np.log(0.9),
                               0.0, 6000.0, 3500.0])), False, (0.0, 0.0))
    s = p.summary()
    assert s['ap_um'] == pytest.approx(7000 + np.tan(np.radians(4)) * (3500 - DV_REF) + np.tan(np.radians(-2)) * 300)
    assert s['bregma_ap_mm'] == pytest.approx((5400 - s['ap_um']) / 1000)
    assert s['pitch_deg'] == pytest.approx(4) and s['yaw_deg'] == pytest.approx(-2)
    assert s['rotation_deg'] == pytest.approx(30) and s['area_scale'] == pytest.approx(0.99)
