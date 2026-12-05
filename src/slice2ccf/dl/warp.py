"""Segmentation-guided atlas warp (prototype).

Given the model's class probabilities P (C x H x W) on a section's 10 um grid and one or more initial affine
poses (here: slice2ccf's 'search' and 'deepslice' poses), the Allen atlas is fitted to the predicted structures:

1. Pose refinement per candidate: Powell search over the 9 pose parameters (AP, pitch, yaw, in-plane rotation,
   scales, shear, translation) maximising a class-weighted soft Dice between the atlas class map under the pose
   and P, at 20 um, inside the predicted tissue. The candidate with the highest score is kept.
2. Deformable fit: an in-plane affine (200 Adam steps), then a smooth 2D displacement field u on top of it
   (cubic interpolation of control grids at 320, 160 and 80 um, fitted in that order), maximising the same
   weighted soft Dice with the bilinearly warped atlas one-hot, plus a bending-energy penalty and a folding
   penalty (Jacobian determinant < 0.1).
3. Labels: Allen 2017 id at pose(x + u(x)) for every pixel (nearest voxel), plus CCF coordinates.

Class weights (fixed a priori): DG layers and CA pyramidal layers 2, other DAPI-visible classes 1, context classes
0.25, background 0. Context classes have no DAPI-visible border, so the atlas shape carries them.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from . import classes as C
from . import pose_dl as PZ

PARAM_SCALE = np.array([150.0, math.radians(2), math.radians(2), math.radians(3), 0.04, 0.04, 0.03, 150.0, 150.0])
PARAM_BOUND = np.array([4.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 4.0, 4.0])      # in units of PARAM_SCALE


def class_weights(device):
    w = torch.where(torch.tensor(C.VISIBLE, device=device), 1.0, 0.25)
    for n in ('DG-sg', 'DG-mo', 'DG-po', 'CA1sp', 'CA2sp', 'CA3sp'):
        w[C.CID[n]] = 2.0
    w[C.CID['bg']] = 0.0
    return w


def atlas_at(vols, p, flip, centre, x, y):
    """Generation labels of the atlas at section um coordinates (torch tensors)."""
    A = PZ.in_plane_matrix(p, flip)
    xs, ys = x - centre[0], y - centre[1]
    m = A[0, 0] * xs + A[0, 1] * ys + p['tm']
    d = A[1, 0] * xs + A[1, 1] * ys + p['td']
    ap = p['ap0'] + math.tan(p['pitch']) * (d - PZ.DV_REF) + math.tan(p['yaw']) * (m - PZ.ML_MID)
    r = vols.res
    return vols.nearest(ap / r, d / r, m / r), (ap, d, m)


def soft_dice_hard(lab, P, w, region, min_px=4):
    """Weighted mean soft Dice between hard labels `lab` (H, W long) and probabilities P (C, H, W) in `region`."""
    nC = P.shape[0]
    Pr = P * region
    l = torch.where(region, lab, torch.zeros_like(lab))
    pa = Pr.gather(0, l[None])[0]
    # index_add_ instead of a weighted bincount: on the GPU the latter sums with atomics in a varying order, and the
    # pose search and refinement amplify the last-bit differences (runs were not reproducible); index_add_ is
    # deterministic in torch's deterministic mode (dlstages.DLEnv)
    lf = l.flatten()
    inter = torch.zeros(nC, device=P.device, dtype=pa.dtype).index_add_(0, lf, pa.flatten())
    sa = torch.zeros(nC, device=P.device, dtype=torch.float32).index_add_(0, lf, region.flatten().float())
    sp = Pr.sum((1, 2))
    dice = 2 * inter / (sa + sp).clamp(min=1e-6)
    present = (sa + sp) > min_px
    ww = w * present
    return float((ww * dice).sum() / ww.sum().clamp(min=1e-6)), dice


def soft_dice_soft(Ahat, P, w, region, min_px=4):
    Ar, Pr = Ahat * region, P * region
    inter = (Ar * Pr).sum((1, 2))
    den = Ar.sum((1, 2)) + Pr.sum((1, 2))
    dice = 2 * inter / den.clamp(min=1e-6)
    present = (den > min_px).float()
    ww = w * present
    return (ww * dice).sum() / ww.sum().clamp(min=1e-6), dice


def refine_pose(vols, P, region, pose0, spacing, w, stride=2, maxfev=1500, free=None, bound=None):
    """Powell refinement of one pose (dict params, flip, centre) at `stride` x the grid spacing.
    free: the parameters refined (default all of PZ.PARAMS; the others keep pose0's values; empty: no refinement,
    only the score); bound: {parameter: largest change} replacing PARAM_BOUND * PARAM_SCALE for those parameters
    (series mode: the AP tolerance around the series line)."""
    dev = P.device
    H, W = P.shape[1:]
    rr = torch.arange(0, H, stride, device=dev, dtype=torch.float32)
    cc = torch.arange(0, W, stride, device=dev, dtype=torch.float32)
    Y, X = torch.meshgrid(rr * spacing[0], cc * spacing[1], indexing='ij')
    Ps = P[:, ::stride, ::stride]
    Rs = region[::stride, ::stride]
    p0 = np.array([pose0['params'][k] for k in PZ.PARAMS])
    flip, centre = pose0['flip'], pose0['centre']
    clut = vols.clut
    lim = PARAM_BOUND.astype(float).copy()
    for k, b in (bound or {}).items():
        lim[PZ.PARAMS.index(k)] = float(b) / PARAM_SCALE[PZ.PARAMS.index(k)]
    idx = np.arange(len(PZ.PARAMS)) if free is None else np.array([PZ.PARAMS.index(k) for k in free], dtype=int)

    def full(zf):
        z = np.zeros(len(PZ.PARAMS))
        z[idx] = zf
        return np.clip(z, -lim, lim)

    def score(zf):
        p = dict(zip(PZ.PARAMS, p0 + full(zf) * PARAM_SCALE))
        g, _ = atlas_at(vols, p, flip, centre, X, Y)
        s, _ = soft_dice_hard(clut[g], Ps, w, Rs)
        return s

    s0 = score(np.zeros(len(idx)))
    if len(idx) == 0:
        return {'params': dict(pose0['params']), 'flip': flip, 'centre': centre}, s0, s0, 1
    res = minimize(lambda z: -score(z), np.zeros(len(idx)), method='Powell',
                   options={'xtol': 0.05, 'ftol': 1e-4, 'maxfev': maxfev, 'disp': False})
    z = full(res.x)
    p = dict(zip(PZ.PARAMS, (p0 + z * PARAM_SCALE).tolist()))
    return {'params': p, 'flip': flip, 'centre': centre}, s0, -float(res.fun), int(res.nfev)


_CUBIC = {}


def _cubic_matrix(n_in, n_out, device):
    """(n_out, n_in) weights of PyTorch's 1-D bicubic resize (align_corners=True, borders clamped), read off
    F.interpolate applied to the identity (channel i = unit vector i; the width-1 axis is copied exactly)."""
    key = (n_in, n_out, str(device))
    if key not in _CUBIC:
        eye = torch.eye(n_in, device=device, dtype=torch.float32).view(1, n_in, n_in, 1)
        _CUBIC[key] = F.interpolate(eye, size=(n_out, 1), mode='bicubic', align_corners=True)[0, :, :, 0].T.contiguous()
    return _CUBIC[key]


def upsample_bicubic(ctrl, H, W):
    """F.interpolate(ctrl, size=(H, W), mode='bicubic', align_corners=True) as Ky @ ctrl @ Kx^T (the 2-D bicubic
    resize is separable). Same weights; the backward pass is two matrix products, deterministic on the GPU, where
    upsample_bicubic2d's backward adds into the control grid with atomics in a varying order (the fitted field then
    differed between runs by up to 38 um)."""
    Ky = _cubic_matrix(ctrl.shape[-2], H, ctrl.device)
    Kx = _cubic_matrix(ctrl.shape[-1], W, ctrl.device)
    return torch.matmul(torch.matmul(Ky, ctrl), Kx.T)


def _bending(u):
    d2x = u[..., :, 2:] - 2 * u[..., :, 1:-1] + u[..., :, :-2]
    d2y = u[..., 2:, :] - 2 * u[..., 1:-1, :] + u[..., :-2, :]
    dxy = u[..., 1:, 1:] - u[..., 1:, :-1] - u[..., :-1, 1:] + u[..., :-1, :-1]
    return (d2x ** 2).mean() + (d2y ** 2).mean() + 2 * (dxy ** 2).mean()


def _jacdet(u):
    ux_x = (u[:, 0, 1:-1, 2:] - u[:, 0, 1:-1, :-2]) / 2
    ux_y = (u[:, 0, 2:, 1:-1] - u[:, 0, :-2, 1:-1]) / 2
    uy_x = (u[:, 1, 1:-1, 2:] - u[:, 1, 1:-1, :-2]) / 2
    uy_y = (u[:, 1, 2:, 1:-1] - u[:, 1, :-2, 1:-1]) / 2
    return (1 + ux_x) * (1 + uy_y) - ux_y * uy_x


def deform(vols, P, region, pose, spacing, w, levels=(32, 16, 8), iters=(150, 150, 150), lam_bend=3.0,
           lr=0.5, pad=64, affine_iters=200):
    """Fit the displacement field (px, (1, 2, H, W): x then y). Returns u and a log.
    First an in-plane affine (gradient-based, about the image centre; zero bending energy), then cubic control grids
    at `levels` px spacing on top of it."""
    dev = P.device
    nC, H, W = P.shape
    rr = torch.arange(-pad, H + pad, device=dev, dtype=torch.float32)
    cc = torch.arange(-pad, W + pad, device=dev, dtype=torch.float32)
    Y, X = torch.meshgrid(rr * spacing[0], cc * spacing[1], indexing='ij')
    g, _ = atlas_at(vols, pose['params'], pose['flip'], pose['centre'], X, Y)
    lab = vols.clut[g]
    A1 = F.one_hot(lab, nC).permute(2, 0, 1).float()[None]                   # (1, C, H+2p, W+2p)
    Hp, Wp = H + 2 * pad, W + 2 * pad
    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing='ij')
    u_tot = torch.zeros((1, 2, H, W), device=dev)
    log = []
    regf = region.float()

    def sample(u):
        gx = (xx + pad + u[0, 0]) / (Wp - 1) * 2 - 1
        gy = (yy + pad + u[0, 1]) / (Hp - 1) * 2 - 1
        return F.grid_sample(A1, torch.stack([gx, gy], -1)[None], mode='bilinear', padding_mode='border',
                             align_corners=True)[0]

    if affine_iters:
        xs, ys = xx - (W - 1) / 2, yy - (H - 1) / 2
        dM = torch.zeros(4, device=dev, requires_grad=True)          # M = 0.05 * dM (2 x 2, row major)
        tt = torch.zeros(2, device=dev, requires_grad=True)          # translation, px
        opt = torch.optim.Adam([{'params': [dM], 'lr': 0.02}, {'params': [tt], 'lr': 0.5}])
        for it in range(affine_iters):
            M = 0.05 * dM
            u = torch.stack([M[0] * xs + M[1] * ys + tt[0], M[2] * xs + M[3] * ys + tt[1]])[None]
            dsc, _ = soft_dice_soft(sample(u), P, w, regf)
            loss = 1 - dsc
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            M = 0.05 * dM
            u_tot = torch.stack([M[0] * xs + M[1] * ys + tt[0], M[2] * xs + M[3] * ys + tt[1]])[None]
        log.append({'level_px': 'affine', 'dice': float(dsc), 'M': [float(v) for v in M],
                    't_px': [float(v) for v in tt]})
    for s, n_it in zip(levels, iters):
        gh, gw = int(math.ceil(H / s)) + 3, int(math.ceil(W / s)) + 3
        ctrl = torch.zeros((1, 2, gh, gw), device=dev, requires_grad=True)
        opt = torch.optim.Adam([ctrl], lr=lr)
        for it in range(n_it):
            u = u_tot + upsample_bicubic(ctrl, H, W)
            dsc, _ = soft_dice_soft(sample(u), P, w, regf)
            be = _bending(u)
            jd = _jacdet(u)
            fold = F.relu(0.1 - jd).pow(2).mean()
            loss = (1 - dsc) + lam_bend * be + 10.0 * fold
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            u_tot = u_tot + upsample_bicubic(ctrl.detach(), H, W)
        log.append({'level_px': s, 'dice': float(dsc), 'bending': float(be), 'neg_jac_frac': float((jd <= 0).float().mean())})
    return u_tot.detach(), log


def labels_from(vols, pose, u, spacing, H, W):
    """Allen ids, classes and CCF (3, H, W) at pose(x + u(x))."""
    dev = u.device
    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing='ij')
    X = (xx + u[0, 0]) * spacing[1]
    Y = (yy + u[0, 1]) * spacing[0]
    g, (ap, d, m) = atlas_at(vols, pose['params'], pose['flip'], pose['centre'], X, Y)
    return vols.allen_id[g], vols.clut[g], torch.stack([ap, d, m])


def run_section(vols, P, poses, spacing, lam_bend=3.0, do_refine=True, tissue_thr=0.5):
    """P: (C, H, W) float tensor on device. poses: {name: {'params', 'flip', 'centre'}}.
    Returns dict with chosen pose, scores, u (1, 2, H, W), labels, classes, ccf."""
    w = class_weights(P.device)
    region = P[C.CID['bg']] < tissue_thr
    cands = {}
    for name, p0 in poses.items():
        if do_refine:
            p1, s0, s1, nfev = refine_pose(vols, P, region, p0, spacing, w)
        else:
            p1, nfev = p0, 0
            H, W = P.shape[1:]
            yy, xx = torch.meshgrid(torch.arange(H, device=P.device, dtype=torch.float32),
                                    torch.arange(W, device=P.device, dtype=torch.float32), indexing='ij')
            g, _ = atlas_at(vols, p0['params'], p0['flip'], p0['centre'], xx * spacing[1], yy * spacing[0])
            s0 = s1 = soft_dice_hard(vols.clut[g], P, w, region)[0]
        cands[name] = {'pose': p1, 'score_initial': s0, 'score_refined': s1, 'nfev': nfev}
    best = max(cands, key=lambda k: cands[k]['score_refined'])
    pose = cands[best]['pose']
    u, log = deform(vols, P, region, pose, spacing, w, lam_bend=lam_bend)
    H, W = P.shape[1:]
    allen, cls, ccf = labels_from(vols, pose, u, spacing, H, W)
    _, _, ccf0 = labels_from(vols, pose, torch.zeros_like(u), spacing, H, W)
    disp_um = torch.sqrt(((ccf - ccf0) ** 2).sum(0))
    dsc_final, per_class = soft_dice_hard(cls, P, w, region)
    return {'chosen': best, 'candidates': cands, 'pose': pose, 'u': u, 'allen': allen, 'classes': cls,
            'ccf': ccf, 'deform_log': log, 'score_final': dsc_final,
            'dice_per_class': per_class, 'disp_um': disp_um, 'region': region}
