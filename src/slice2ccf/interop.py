"""Hand-off files for manual correction and for other tools (docs/EXPORTS.md).

quicknii/<name>.png            the registration channel on the working grid (full image extent, as scanned)
quicknii/<name>.json           QUINT series JSON: the final pose as QuickNII anchoring (official QuickNII
                               convention, CCF AP index = 527 - y, DV = 319 - z) plus VisuAlign markers that
                               approximate the elastix deformation. Open in QuickNII (linear) or VisuAlign
                               (nonlinear) to correct by hand; PyNutil/Nutil read it for quantification.
quicknii/<name>_for_ABBA.json  the same anchoring shifted by +1 voxel in y and z, because ABBA converts
                               QuickNII coordinates with 528 - y and 320 - z. Use with ABBA's
                               "Import > ABBA - Import QuickNII Project" (linear part only: ABBA ignores markers).

VisuAlign markers are [ox, oy, nx, ny] in the width x height frame of the image: (nx, ny) is a point of the
section and (ox, oy) the point of the linear anchoring plane whose atlas content belongs there. VisuAlign
interpolates them piecewise-linearly (Delaunay, plus four fixed corners at -10% / 110%), so a sparse grid only
approximates the B-spline; the approximation error is reported.
"""
import logging
from pathlib import Path

import numpy as np

from . import quicknii as Q
from .quicknii import anchoring_from_pose, grid_to_image, write_quint_json

log = logging.getLogger(__name__)
MARKER_SPACING_UM = 500.0


def visualign_markers(sec, res, spacing_um=MARKER_SPACING_UM, margin_px=5):
    """Markers on a regular grid inside the tissue: n = grid pixel, o = n + elastix displacement."""
    from scipy import ndimage as ndi
    dx, dy = res['bspline']['disp_um']
    sy, sx = sec.spacing_um_yx
    H, W = sec.mask.shape
    keep = ndi.binary_dilation(sec.mask, iterations=margin_px)
    step_r, step_c = max(2, int(round(spacing_um / sy))), max(2, int(round(spacing_um / sx)))
    yy, xx = np.nonzero(sec.mask)
    rows = np.arange(yy.min() + step_r // 2, yy.max() + 1, step_r)
    cols = np.arange(xx.min() + step_c // 2, xx.max() + 1, step_c)
    rr, cc = np.meshgrid(rows, cols, indexing='ij')
    sel = keep[rr, cc]
    rr, cc = rr[sel], cc[sel]
    nx, ny = cc + Q.PIXEL_CENTRE, rr + Q.PIXEL_CENTRE
    ox, oy = nx + dx[rr, cc] / sx, ny + dy[rr, cc] / sy
    return np.stack([ox, oy, nx, ny], 1)


def visualign_field(markers, W, H, nx, ny):
    """VisuAlign's piecewise-linear interpolation of markers (with its four fixed corners) at points (nx, ny);
    returns (ox, oy)."""
    from scipy.interpolate import LinearNDInterpolator
    corners = np.array([[-0.1 * W, -0.1 * H], [1.1 * W, -0.1 * H], [-0.1 * W, 1.1 * H], [1.1 * W, 1.1 * H]])
    n = np.vstack([markers[:, 2:4], corners])
    o = np.vstack([markers[:, 0:2], corners])
    f = LinearNDInterpolator(n, o)
    out = f(np.stack([nx, ny], 1))
    return out[:, 0], out[:, 1]


def write_quicknii(out_dir, sec, img01, pose, res, markers=True):
    import cv2
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fn = f'{sec.name}.png'
    cv2.imwrite(str(out_dir / fn), (np.clip(img01, 0, 1) * 255).astype(np.uint8))
    H, W = img01.shape
    img_to_sec, _ = grid_to_image(sec.spacing_um_yx)
    anch = anchoring_from_pose(pose, img_to_sec, W, H)
    rec = {'json': str(out_dir / f'{sec.name}.json'), 'image': str(out_dir / fn), 'width': W, 'height': H,
           'anchoring': anch, 'n_markers': 0}
    mk = np.zeros((0, 4))
    if markers:
        mk = visualign_markers(sec, res)
        # how well VisuAlign's piecewise-linear field reproduces the elastix field (tissue pixels)
        yy, xx = np.nonzero(sec.mask)
        if mk.shape[0] >= 3:
            ox, oy = visualign_field(mk, W, H, xx + Q.PIXEL_CENTRE, yy + Q.PIXEL_CENTRE)
            dx, dy = res['bspline']['disp_um']
            sy, sx = sec.spacing_um_yx
            ex = (ox - (xx + Q.PIXEL_CENTRE)) * sx - dx[yy, xx]
            ey = (oy - (yy + Q.PIXEL_CENTRE)) * sy - dy[yy, xx]
            e = np.hypot(ex, ey)
            rec['markers_error_um'] = {'median': float(np.nanmedian(e)), 'p95': float(np.nanpercentile(e, 95)),
                                       'max': float(np.nanmax(e))}
        rec['n_markers'] = int(mk.shape[0])
    sl = {'filename': fn, 'anchoring': anch, 'width': W, 'height': H, 'nr': 1, 'markers': mk.tolist()}
    write_quint_json(out_dir / f'{sec.name}.json', [sl])
    # ABBA's QuickNII import uses 528 - y and 320 - z: shift o by one voxel so ABBA lands on the same CCF points
    a_abba = list(anch)
    a_abba[1] += 1.0
    a_abba[2] += 1.0
    write_quint_json(out_dir / f'{sec.name}_for_ABBA.json', [{**sl, 'anchoring': a_abba, 'markers': []}])
    rec['abba_json'] = str(out_dir / f'{sec.name}_for_ABBA.json')
    return rec
