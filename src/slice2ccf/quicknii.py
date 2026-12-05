"""QuickNII / VisuAlign / DeepSlice ("QUINT") anchoring <-> pose conversions and JSON files.

A QuickNII anchoring (o, u, v) places an image in the 25 um CCFv3 volume used by QuickNII
("ABA_Mouse_CCFv3_2017_25um.cutlas"): the image point at fractional position (s, t) = (X / width,
Y / height) lies at o + s * u + t * v, in QuickNII voxel coordinates (x = ML, y = posterior -> anterior,
z = inferior -> superior, 25 um voxels). X, Y are image coordinates with the origin at the top-left corner
of the top-left pixel (pixel centres at +0.5).
"""
import json
import os
from pathlib import Path

import numpy as np

from .pose import Pose

QN_TARGET = 'ABA_Mouse_CCFv3_2017_25um.cutlas'
QN_VOXEL_UM = 25.0
QN_AP_MAX = 527.0          # QuickNII y = QN_AP_MAX - CCF AP index (25 um voxels)
QN_DV_MAX = 319.0          # QuickNII z = QN_DV_MAX - CCF DV index
# Image coordinate of the centre of pixel 0. QuickNII puts o at the top-left image corner, so 0.5 (PyNutil
# does the same). The 2026-11-01 prototype used 0; SLICE2CCF_QN_PIXEL_CENTRE=0 reproduces it exactly.
PIXEL_CENTRE = float(os.environ.get('SLICE2CCF_QN_PIXEL_CENTRE', 0.5))


def qn_to_ccf(P):
    """QuickNII voxel coordinates (..., 3) -> CCF um (AP, DV, ML) arrays."""
    P = np.asarray(P, float)
    return ((QN_AP_MAX - P[..., 1]) * QN_VOXEL_UM, (QN_DV_MAX - P[..., 2]) * QN_VOXEL_UM, P[..., 0] * QN_VOXEL_UM)


def ccf_to_qn(ap, dv, ml):
    """CCF um -> QuickNII voxel coordinates, stacked on the last axis."""
    ap, dv, ml = (np.asarray(a, float) for a in (ap, dv, ml))
    return np.stack([ml / QN_VOXEL_UM, QN_AP_MAX - ap / QN_VOXEL_UM, QN_DV_MAX - dv / QN_VOXEL_UM], -1)


def _affine2(A):
    A = np.asarray(A, float)
    return A if A.shape == (3, 3) else np.vstack([A, [0.0, 0.0, 1.0]])


def anchoring_from_pose(pose, image_to_section, width, height):
    """Anchoring [ox, oy, oz, ux, uy, uz, vx, vy, vz] of an image of size (width, height) px.
    `image_to_section`: 2x3 (or 3x3) affine mapping image coordinates (X, Y) to section um (x, y)."""
    T = _affine2(image_to_section)
    corners = np.array([[0.0, 0.0, 1.0], [width, 0.0, 1.0], [0.0, height, 1.0]]) @ T.T
    P = ccf_to_qn(*pose.to_ccf(corners[:, 0], corners[:, 1]))
    o, u, v = P[0], P[1] - P[0], P[2] - P[0]
    return [float(a) for a in np.concatenate([o, u, v])]


def pose_from_anchoring(anchoring, section_to_image, width, height, centre):
    """Exact pose for a QuickNII anchoring of an image; `section_to_image` maps section um (x, y) to image
    coordinates (X, Y) (2x3 or 3x3 affine)."""
    a = np.asarray(anchoring, float)
    o, u, v = a[0:3], a[3:6], a[6:9]
    T = _affine2(section_to_image)
    # section (x, y) -> (s, t) = (X / width, Y / height) -> QuickNII point -> CCF um: all affine
    S = np.diag([1.0 / width, 1.0 / height, 1.0]) @ T
    Q = np.stack([u, v, o], 1) @ S                     # 3x3: QuickNII xyz = Q @ [x, y, 1]
    ccf_of = np.array([[0.0, -QN_VOXEL_UM, 0.0], [0.0, 0.0, -QN_VOXEL_UM], [QN_VOXEL_UM, 0.0, 0.0]])
    ccf_off = np.array([QN_AP_MAX * QN_VOXEL_UM, QN_DV_MAX * QN_VOXEL_UM, 0.0])
    C = ccf_of @ Q
    M, t = C[:, :2], C[:, 2] + ccf_off
    return Pose.from_affine(M, t, centre)


def grid_to_image(spacing_um_yx, scale=1.0):
    """Affines between section um and the image coordinates of a picture of the working grid resampled by
    `scale` (image px per working px): (image_to_section, section_to_image), 3x3 each."""
    sy, sx = spacing_um_yx
    # pixel (col, row) of the working grid has its centre at section (col * sx, row * sy) and at image
    # coordinate (col + PIXEL_CENTRE) * scale (when scale is 1)
    to_img = np.array([[scale / sx, 0.0, PIXEL_CENTRE * scale], [0.0, scale / sy, PIXEL_CENTRE * scale], [0, 0, 1.0]])
    return np.linalg.inv(to_img), to_img


def write_quint_json(path, slices, target=QN_TARGET, aligner='slice2ccf'):
    """QUINT (QuickNII / VisuAlign / Nutil / DeepSlice) series JSON. `slices`: dicts with filename, anchoring,
    width, height, nr and optional markers."""
    out = {'name': '', 'target': target, 'aligner': aligner, 'slices': []}
    for i, s in enumerate(slices):
        d = {'filename': s['filename'], 'anchoring': [float(a) for a in s['anchoring']],
             'height': int(s['height']), 'width': int(s['width']), 'nr': int(s.get('nr', i + 1))}
        d['markers'] = [[float(c) for c in m] for m in s.get('markers', [])]
        out['slices'].append(d)
    Path(path).write_text(json.dumps(out, indent=1))
    return out


def read_quint_json(path):
    d = json.loads(Path(path).read_text())
    return d.get('target'), d['slices']
