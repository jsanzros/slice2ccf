"""Section -> CCF affine poses in slice2ccf's convention (the convention of slice2ccf.pose, on plain dicts).

CCF um in (AP, DV, ML) order; section um x = col * dx, y = row * dy (origin at the centre of the top-left pixel).
    (m, d) = A @ ([x, y] - centre) + (tm, td),   A = R(theta) @ [[sx, shear], [0, sy]] @ diag(-1 if flip, 1)
    AP = ap0 + tan(pitch) * (d - 4000) + tan(yaw) * (m - 5700)
"""
import numpy as np

ML_MID, DV_REF = 5700.0, 4000.0
PARAMS = ('ap0', 'pitch', 'yaw', 'theta', 'log_sx', 'log_sy', 'shear', 'tm', 'td')


def in_plane_matrix(p, flip):
    c, s = np.cos(p['theta']), np.sin(p['theta'])
    R = np.array([[c, -s], [s, c]])
    S = np.array([[np.exp(p['log_sx']), p['shear']], [0.0, np.exp(p['log_sy'])]])
    F = np.diag([-1.0 if flip else 1.0, 1.0])
    return R @ S @ F


def to_ccf(p, flip, centre, x, y, xp=np):
    """x, y: section um (arrays, numpy or torch via xp). Returns ap, dv, ml (um)."""
    A = in_plane_matrix(p, flip)
    xs, ys = x - centre[0], y - centre[1]
    m = A[0, 0] * xs + A[0, 1] * ys + p['tm']
    d = A[1, 0] * xs + A[1, 1] * ys + p['td']
    ap = p['ap0'] + np.tan(p['pitch']) * (d - DV_REF) + np.tan(p['yaw']) * (m - ML_MID)
    return ap, d, m


def affine_of(p, flip, centre):
    """(M, t): ccf = M @ [x, y] + t, M 3x2 (rows AP, DV, ML)."""
    pts = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    c = np.stack(to_ccf(p, flip, centre, pts[0], pts[1]))
    t = c[:, 0]
    return np.stack([c[:, 1] - t, c[:, 2] - t], 1), t


def from_affine(M, t, centre):
    """Exact inverse of affine_of (as slice2ccf's Pose.from_affine). Returns (params, flip)."""
    M, t = np.asarray(M, float), np.asarray(t, float)
    c = np.asarray(centre, float)
    A = np.array([[M[2, 0], M[2, 1]], [M[1, 0], M[1, 1]]])
    ap_c, td, tm = M @ c + t
    g_m, g_d = M[0] @ np.linalg.inv(A)
    ap0 = ap_c - g_m * (tm - ML_MID) - g_d * (td - DV_REF)
    flip = bool(np.linalg.det(A) < 0)
    A2 = A @ np.diag([-1.0, 1.0]) if flip else A
    Q, R = np.linalg.qr(A2)
    D = np.diag(np.sign(np.diag(R)))
    Q, R = Q @ D, D @ R
    p = dict(zip(PARAMS, [ap0, np.arctan(g_d), np.arctan(g_m), np.arctan2(Q[1, 0], Q[0, 0]),
                          np.log(R[0, 0]), np.log(R[1, 1]), R[0, 1], tm, td]))
    return {k: float(v) for k, v in p.items()}, flip


def fit_affine(xy, ccf):
    """Least-squares affine ccf ~ M @ xy + t. xy: (n, 2), ccf: (n, 3)."""
    X = np.column_stack([xy, np.ones(len(xy))])
    sol, *_ = np.linalg.lstsq(X, ccf, rcond=None)
    return sol[:2].T, sol[2]
