"""Segmentation-guided atlas warp, version 2 (2026-11-06): an outline term and anti-aliased labels.

Made because the first warp's tissue outline was worse than that of slice2ccf's elastix pipeline. `warp.py` is
kept unchanged; this module reuses its pose refinement and deformable fit, and changes what they are given and how
labels are read:

1. Objective region: the predicted tissue (P(bg) < 0.5, as in warp.py) plus an outside rim, the pixels within
   `rim_px` (Euclidean; default 30 px = 300 um) outside the predicted tissue with holes filled. Background gets weight
   `w_bg` in the class-weighted soft Dice (warp.py: no rim, background weight 0). Atlas that spills past the tissue
   edge into the rim lowers the Dice of the spilled classes (their atlas area grows with no matching probability)
   and, with w_bg > 0, the background Dice. Holes inside the tissue (ventricles, cracks predicted as background) stay
   outside the region as in warp.py, and nothing beyond the rim is scored, so the missing half of a hemisection or a
   torn-off piece costs only within the rim.
2. Anti-aliased labels: each pixel takes the most frequent atlas label among ss x ss sub-pixel samples of
   pose(x + u(x)) (ties go to the pixel centre's label), i.e. the label covering most of the pixel, instead of the
   label at the pixel centre. CCF coordinates stay at pixel centres.
The rim, the background weight and the bending weight are chosen on synthetic sections
(`scripts/validate_warp2_synth.py`); `run_warp2.py` cuts the labels at the predicted tissue (no rim).
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from . import classes as C
from .warp import atlas_at, class_weights, deform, labels_from, refine_pose, soft_dice_hard


def weights(device, w_bg=0.0):
    """warp.py's class weights with background weight w_bg."""
    w = class_weights(device)
    w[C.CID['bg']] = float(w_bg)
    return w


def tissue_masks(P, tissue_thr=0.5):
    """Predicted tissue (P(bg) < thr; bool tensor on P's device) and the same with holes filled (numpy)."""
    tissue = P[C.CID['bg']] < tissue_thr
    filled = ndi.binary_fill_holes(tissue.cpu().numpy())
    return tissue, filled


def objective_region(P, rim_px=30, tissue_thr=0.5):
    """Predicted tissue plus the pixels within rim_px outside the hole-filled predicted tissue (bool tensor)."""
    tissue, filled = tissue_masks(P, tissue_thr)
    if rim_px <= 0:
        return tissue
    rim = (ndi.distance_transform_edt(~filled) <= rim_px) & ~filled
    return tissue | torch.from_numpy(rim).to(P.device)


def labels_aa(vols, pose, u, spacing, H, W, ss=3):
    """Allen ids and classes (H, W) by majority over ss x ss sub-pixel samples of pose(x + u(x)); u is
    interpolated bilinearly at the sub-pixel positions. Ties go to the centre sample (ss odd)."""
    dev = u.device
    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing='ij')
    offs = [(k - (ss - 1) / 2) / ss for k in range(ss)]
    G = []
    for oy in offs:
        for ox in offs:
            gx = (xx + ox) / (W - 1) * 2 - 1
            gy = (yy + oy) / (H - 1) * 2 - 1
            uu = F.grid_sample(u, torch.stack([gx, gy], -1)[None], mode='bilinear', padding_mode='border',
                               align_corners=True)[0]
            g, _ = atlas_at(vols, pose['params'], pose['flip'], pose['centre'],
                            (xx + ox + uu[0]) * spacing[1], (yy + oy + uu[1]) * spacing[0])
            G.append(g)
    G = torch.stack(G)                                                    # (ss*ss, H, W) generation labels
    cnt = torch.zeros(G.shape, device=dev, dtype=torch.float32)
    for k in range(G.shape[0]):                                           # votes for each sample's label
        cnt += (G == G[k:k + 1]).float()
    cnt[(ss * ss) // 2] += 0.5
    g = G.gather(0, cnt.argmax(0)[None])[0]
    return vols.allen_id[g], vols.clut[g]


def cut_mask2(pbg, pvs, spacing, min_piece_mm2=0.05):
    """Cut 2 (2026-11-07): pixels where the model's background + ventricle probability is < 0.5, with every enclosed
    hole filled, without connected pieces smaller than min_piece_mm2. Enclosed ventricles (and other enclosed holes)
    stay in; dark lumen open to the outside (tears, opened fissures, which the model tends to call VS) stays out,
    as in a threshold mask with holes filled. Cut 1 (run_warp2.py): P(bg) < 0.5, holes filled, same piece filter."""
    m = ndi.binary_fill_holes((pbg + pvs) < 0.5)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())
    ok = sizes * (spacing[0] * spacing[1] / 1e6) >= min_piece_mm2
    ok[0] = False
    return ok[lab]


def fill_labels(allen, cls, cut, max_px=None):
    """Labels (numpy) cut at `cut`, and every pixel of `cut` the atlas leaves unlabelled (allen == 0) given the label
    of the nearest labelled pixel of the cut, up to max_px away (None = no limit). Returns allen, cls, the filled
    pixels (bool) and their distance to the nearest labelled pixel (px)."""
    a = np.where(cut, allen, 0)
    c = np.where(cut, cls, 0)
    lab = a > 0
    if not lab.any():
        return a, c, np.zeros_like(cut), np.zeros(0)
    dist, (iy, ix) = ndi.distance_transform_edt(~lab, return_indices=True)
    todo = cut & ~lab
    if max_px is not None:
        todo &= dist <= max_px
    a[todo] = a[iy[todo], ix[todo]]
    c[todo] = c[iy[todo], ix[todo]]
    return a, c, todo, dist[todo]


def cut_mask(pbg, pvs, spacing, cut=1, min_piece_mm2=0.05):
    """Where labels are kept: cut 1 (P(bg) < 0.5, holes filled) or cut 2 (cut_mask2), pieces >= min_piece_mm2."""
    if cut == 2:
        return cut_mask2(pbg, pvs, spacing, min_piece_mm2)
    m = ndi.binary_fill_holes(pbg < 0.5)
    lab, n = ndi.label(m)
    if n:
        sizes = np.bincount(lab.ravel())
        ok = sizes * (spacing[0] * spacing[1] / 1e6) >= min_piece_mm2
        ok[0] = False
        m = ok[lab]
    return m


def finish_labels(allen, cls, pbg, pvs, spacing, cut=1, fill_px=None, min_piece_mm2=0.05):
    """Labels as written (numpy): cut 1 (P(bg) < 0.5, holes filled) or cut 2 (cut_mask2), pieces >= min_piece_mm2,
    then optionally the nearest-label fill up to fill_px. Returns allen, cls, info (fractions of the cut)."""
    m = cut_mask(pbg, pvs, spacing, cut, min_piece_mm2)
    n_cut = max(int(m.sum()), 1)
    info = {'cut': cut, 'fill_px': fill_px, 'cut_px': int(m.sum()),
            'atlas_unlabelled_frac': float((m & (allen == 0)).sum() / n_cut)}
    if fill_px:
        a, c, filled, fd = fill_labels(allen, cls, m, fill_px)
        info.update({'filled_frac': float(filled.sum() / n_cut),
                     'fill_dist_um': {'median': float(np.median(fd) * spacing[0]) if fd.size else 0.0,
                                      'p95': float(np.percentile(fd, 95) * spacing[0]) if fd.size else 0.0,
                                      'max': float(fd.max() * spacing[0]) if fd.size else 0.0}})
    else:
        a, c = np.where(m, allen, 0), np.where(m, cls, 0)
    info['unlabelled_frac'] = float((m & (a == 0)).sum() / n_cut)
    return a, c, info


def _recentre(p, flip, c_from, c_to):
    """The same pose expressed with another centre (section um)."""
    from . import pose_dl as PZ
    A = PZ.in_plane_matrix(p, flip)
    dm, dd = A @ (np.asarray(c_to, float) - np.asarray(c_from, float))
    q = dict(p)
    q['tm'], q['td'] = p['tm'] + dm, p['td'] + dd
    return q


def _centre_ap(p):
    from . import pose_dl as PZ
    return p['ap0'] + np.tan(p['pitch']) * (p['td'] - PZ.DV_REF) + np.tan(p['yaw']) * (p['tm'] - PZ.ML_MID)


@torch.no_grad()
def batch_scores(vols, P, region, w, spacing, centre, plist, stride=4, chunk=256):
    """The refinement objective (class-weighted soft Dice in `region`) for many poses at once, sampled every `stride`
    pixels. plist: list of (params, flip) with their centre at `centre`. Returns a numpy array of scores."""
    from . import pose_dl as PZ
    dev = P.device
    nC, H, W = P.shape
    rr = torch.arange(0, H, stride, device=dev)
    cc = torch.arange(0, W, stride, device=dev)
    R, Cc = torch.meshgrid(rr, cc, indexing='ij')
    sel = region[R, Cc]
    xs = Cc[sel].float() * spacing[1] - centre[0]
    ys = R[sel].float() * spacing[0] - centre[1]
    Pr = P[:, R[sel], Cc[sel]]
    sp_ = Pr.sum(1)
    T = torch.tensor([[p[k] for k in PZ.PARAMS] + [float(f)] for p, f in plist], device=dev, dtype=torch.float32)
    out = []
    for i in range(0, T.shape[0], chunk):
        t = T[i:i + chunk]
        ap0, pitch, yaw, th, lsx, lsy, sh, tm, td, fl = [t[:, j:j + 1] for j in range(10)]
        c, s = torch.cos(th), torch.sin(th)
        sx, sy = torch.exp(lsx), torch.exp(lsy)
        fx = torch.where(fl > 0.5, -1.0, 1.0)
        m = (c * sx * fx) * xs[None] + (c * sh - s * sy) * ys[None] + tm
        d = (s * sx * fx) * xs[None] + (s * sh + c * sy) * ys[None] + td
        ap = ap0 + torch.tan(pitch) * (d - PZ.DV_REF) + torch.tan(yaw) * (m - PZ.ML_MID)
        r = vols.res
        lab = vols.clut[vols.nearest(ap / r, d / r, m / r)]
        pa = Pr.gather(0, lab)
        b = lab.shape[0]
        idx = (lab + (torch.arange(b, device=dev) * nC)[:, None]).flatten()
        inter = torch.zeros(b * nC, device=dev).index_add_(0, idx, pa.flatten()).view(b, nC)
        sa = torch.zeros(b * nC, device=dev).index_add_(0, idx, torch.ones_like(pa).flatten()).view(b, nC)
        den = sa + sp_[None]
        dice = 2 * inter / den.clamp(min=1e-6)
        ww = w[None] * (den > 2).float()
        out.append((ww * dice).sum(1) / ww.sum(1).clamp(min=1e-6))
    return torch.cat(out).cpu().numpy()


def local_research(vols, P, region, w, cands, spacing, d_ap_um=(-1200, 1200, 200), d_tilt_deg=(-9, 9, 3), n=4,
                   min_sep_um=150.0, min_sep_deg=4.0):
    """Re-search around the refined starts (2026-11-10): the diagnosis of the synthetic validation failures found
    the objective preferring the truth on 22 of 24, with the chosen poses 150-1250 um away or with a tilt the
    refinement could not reach (it moves pitch and yaw by at most 6 deg). Around each refined candidate, a grid of
    AP offsets at the section centre x pitch offsets x yaw offsets (in-plane parameters kept) is scored in one batch;
    the best n distinct grid poses are refined. Returns {'re<k>': candidate dict} (shaped like run_section's)."""
    tissue = P[C.CID['bg']] < 0.5
    rr, cc = torch.nonzero(tissue, as_tuple=True)
    centre = (float(cc.float().mean()) * spacing[1], float(rr.float().mean()) * spacing[0])
    d_ap = np.arange(d_ap_um[0], d_ap_um[1] + 0.1, d_ap_um[2], dtype=float)
    d_t = np.radians(np.arange(d_tilt_deg[0], d_tilt_deg[1] + 0.01, d_tilt_deg[2], dtype=float))
    grid, owner = [], []
    for name, c in cands.items():
        fl = c['pose']['flip']
        p0 = _recentre(c['pose']['params'], fl, c['pose']['centre'], centre)
        apc = _centre_ap(p0)
        for da in d_ap:
            for dp in d_t:
                for dy in d_t:
                    q = dict(p0)
                    q['pitch'], q['yaw'] = p0['pitch'] + dp, p0['yaw'] + dy
                    q['ap0'] = p0['ap0'] + (apc + da - _centre_ap(q))
                    grid.append((q, fl))
                    owner.append(name)
    s = batch_scores(vols, P, region, w, spacing, centre, grid)
    picked = []
    for j in np.argsort(-s):
        q, fl = grid[j]
        a = _centre_ap(q)
        if all(fl != f2 or abs(a - a2) >= min_sep_um or abs(q['pitch'] - p2) >= np.radians(min_sep_deg)
               or abs(q['yaw'] - y2) >= np.radians(min_sep_deg) for _, f2, a2, p2, y2 in picked):
            picked.append((j, fl, a, q['pitch'], q['yaw']))
        if len(picked) >= n:
            break
    out = {}
    for k, (j, fl, _, _, _) in enumerate(picked):
        p1, _, s1, nfev = refine_pose(vols, P, region, {'params': grid[j][0], 'flip': fl, 'centre': centre}, spacing, w)
        out[f're{k}'] = {'pose': p1, 'score_initial': float(s[j]), 'score_refined': s1, 'nfev': nfev,
                         'from': owner[j], 'grid_n': len(grid)}
    return out


def run_section(vols, P, poses, spacing, lam_bend, rim_px=30, w_bg=0.0, ss=3, tissue_thr=0.5, refine_kw=None,
                research=None):
    """As warp.run_section, with the outline objective and anti-aliased labels. P: (C, H, W) tensor on the device;
    poses: {name: {'params', 'flip', 'centre'}}, each refined with the same objective; the best refined score wins.
    refine_kw: {name: keyword arguments of warp.refine_pose} (series mode: free parameters and bounds).
    research: keyword arguments of local_research (None: no re-search; series mode passes None)."""
    w = weights(P.device, w_bg)
    tissue, filled = tissue_masks(P, tissue_thr)
    region = objective_region(P, rim_px, tissue_thr)
    cands = {}
    for name, p0 in poses.items():
        p1, s0, s1, nfev = refine_pose(vols, P, region, p0, spacing, w, **(refine_kw or {}).get(name, {}))
        cands[name] = {'pose': p1, 'score_initial': s0, 'score_refined': s1, 'nfev': nfev}
    if research is not None and not refine_kw:
        cands.update(local_research(vols, P, region, w, cands, spacing, **research))
    best = max(cands, key=lambda k: cands[k]['score_refined'])
    pose = cands[best]['pose']
    u, log = deform(vols, P, region, pose, spacing, w, lam_bend=lam_bend)
    H, W = P.shape[1:]
    allen, cls, ccf = labels_from(vols, pose, u, spacing, H, W)
    if ss > 1:
        allen, cls = labels_aa(vols, pose, u, spacing, H, W, ss)
    _, _, ccf0 = labels_from(vols, pose, torch.zeros_like(u), spacing, H, W)
    disp_um = torch.sqrt(((ccf - ccf0) ** 2).sum(0))
    dsc_final, per_class = soft_dice_hard(cls, P, w, region)
    return {'chosen': best, 'candidates': cands, 'pose': pose, 'u': u, 'allen': allen, 'classes': cls,
            'ccf': ccf, 'deform_log': log, 'score_final': dsc_final, 'dice_per_class': per_class,
            'disp_um': disp_um, 'tissue': tissue, 'tissue_filled': filled, 'region': region}
