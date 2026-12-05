"""Pose model: where a section lies in the Allen CCFv3.

Conventions
-----------
* CCF coordinates are micrometres in the axis order of the Allen nrrd volumes, (AP, DV, ML): AP grows
  posterior, DV grows ventral, ML grows along the volume's third axis. The atlas is left/right symmetric, so
  the "L"/"R" names follow the CCF axis; they cannot tell which real hemisphere a section is, nor whether it
  was mounted face down.
* Section coordinates are micrometres in the frame of the working image (about 10 um/px):
  x = column * dx, y = row * dy, origin at the centre of the top-left pixel.
* A pose maps section coordinates to the CCF. An in-plane 2x2 matrix A (rotation, scales, shear, optional
  mirror) and a translation put the section into plane coordinates (m ~ ML, d ~ DV) relative to a section
  point `centre` (mapped to (tm, td)); the plane is tilted:

      AP = ap0 + tan(pitch) * (d - DV_REF) + tan(yaw) * (m - ML_MID)

  The whole map is affine, so it can be written exactly as a QuickNII anchoring or a 3x3 affine matrix.
"""
from dataclasses import dataclass, field

import numpy as np

ML_MID = 5700.0      # CCF midline, um (456 voxels * 25 um / 2)
DV_REF = 4000.0      # pivot depth for the pitch angle, um
BREGMA_AP = 5400.0   # approximate bregma AP in CCF um (IBL/brainglobe convention); for orientation only
CCF_EXTENT_UM = (13200.0, 8000.0, 11400.0)   # AP, DV, ML size of the CCFv3 volume

PARAMS = ('ap0', 'pitch', 'yaw', 'theta', 'log_sx', 'log_sy', 'shear', 'tm', 'td')


def in_plane_matrix(p, flip):
    """2x2 in-plane matrix R(theta) @ S @ F with S = [[sx, shear], [0, sy]] and F = diag(-1 if flip, 1)."""
    c, s = np.cos(p['theta']), np.sin(p['theta'])
    R = np.array([[c, -s], [s, c]])
    S = np.array([[np.exp(p['log_sx']), p['shear']], [0.0, np.exp(p['log_sy'])]])
    F = np.diag([-1.0 if flip else 1.0, 1.0])
    return R @ S @ F


def pose_to_ccf(p, flip, x, y, centre):
    """Section coordinates (um) -> CCF (AP, DV, ML) um, as flat arrays."""
    A = in_plane_matrix(p, flip)
    xs, ys = np.ravel(x) - centre[0], np.ravel(y) - centre[1]
    m = A[0, 0] * xs + A[0, 1] * ys + p['tm']
    d = A[1, 0] * xs + A[1, 1] * ys + p['td']
    ap = p['ap0'] + np.tan(p['pitch']) * (d - DV_REF) + np.tan(p['yaw']) * (m - ML_MID)
    return ap, d, m


def plane_summary(p, flip, centre):
    """Human-readable description of a pose (values at the section centre)."""
    ap, dv, ml = (float(v[0]) for v in pose_to_ccf(p, flip, np.array([centre[0]]), np.array([centre[1]]), centre))
    A = in_plane_matrix(p, flip)
    return {'ap_um': ap, 'bregma_ap_mm': (BREGMA_AP - ap) / 1000.0, 'dv_um': dv, 'ml_um': ml,
            'pitch_deg': float(np.degrees(p['pitch'])), 'yaw_deg': float(np.degrees(p['yaw'])),
            'rotation_deg': float(np.degrees(p['theta'])), 'mirrored': bool(flip),
            'scale_x': float(np.exp(p['log_sx'])), 'scale_y': float(np.exp(p['log_sy'])),
            'shear': float(p['shear']), 'area_scale': float(abs(np.linalg.det(A)))}


@dataclass
class Pose:
    """A section-to-CCF pose: parameters (see module docstring), mirror flag and the section centre (um)."""
    params: dict
    flip: bool = False
    centre: tuple = (0.0, 0.0)
    extra: dict = field(default_factory=dict)      # free-form provenance (score, source, ...)

    def __post_init__(self):
        self.params = {k: float(self.params[k]) for k in PARAMS}
        self.flip = bool(self.flip)
        self.centre = (float(self.centre[0]), float(self.centre[1]))

    def to_ccf(self, x, y):
        return pose_to_ccf(self.params, self.flip, x, y, self.centre)

    def matrix(self):
        return in_plane_matrix(self.params, self.flip)

    def summary(self):
        return plane_summary(self.params, self.flip, self.centre)

    def affine(self):
        """(M, t) with ccf = M @ [x, y] + t; M is 3x2, rows (AP, DV, ML)."""
        pts = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        c = np.stack(self.to_ccf(pts[0], pts[1]))            # 3 x 3 (rows AP, DV, ML; columns the 3 points)
        t = c[:, 0]
        M = np.stack([c[:, 1] - t, c[:, 2] - t], 1)
        return M, t

    @classmethod
    def from_affine(cls, M, t, centre, extra=None):
        """Exact inverse of `affine()`: any affine map section (x, y) -> CCF with an invertible in-plane part."""
        M, t = np.asarray(M, float), np.asarray(t, float)
        c = np.asarray(centre, float)
        A = np.array([[M[2, 0], M[2, 1]], [M[1, 0], M[1, 1]]])       # (m, d) from (x, y)
        ap_c, td, tm = M @ c + t
        g_m, g_d = M[0] @ np.linalg.inv(A)                             # dAP/dm, dAP/dd on the plane
        ap0 = ap_c - g_m * (tm - ML_MID) - g_d * (td - DV_REF)
        flip = bool(np.linalg.det(A) < 0)
        A2 = A @ np.diag([-1.0, 1.0]) if flip else A
        Q, R = np.linalg.qr(A2)
        D = np.diag(np.sign(np.diag(R)))
        Q, R = Q @ D, D @ R
        p = dict(zip(PARAMS, [ap0, np.arctan(g_d), np.arctan(g_m), np.arctan2(Q[1, 0], Q[0, 0]),
                              np.log(R[0, 0]), np.log(R[1, 1]), R[0, 1], tm, td]))
        return cls(p, flip, tuple(c), dict(extra or {}))

    def to_dict(self):
        return {'params': dict(self.params), 'flip': self.flip, 'centre_um_xy': list(self.centre),
                'summary': self.summary(), **({'extra': self.extra} if self.extra else {})}

    @classmethod
    def from_dict(cls, d):
        """Read our own pose dict, or the prototype's json layout ({'best': {'pose', 'flip'}, 'centre_um_xy'})."""
        if 'params' in d:
            return cls(d['params'], d['flip'], d['centre_um_xy'], d.get('extra', {}))
        b = d['best']
        return cls(b['pose'], b['flip'], d['centre_um_xy'], {'score': b.get('score')})

    def copy(self, **changes):
        p = dict(self.params)
        p.update({k: v for k, v in changes.items() if k in PARAMS})
        return Pose(p, changes.get('flip', self.flip), changes.get('centre', self.centre), dict(self.extra))
