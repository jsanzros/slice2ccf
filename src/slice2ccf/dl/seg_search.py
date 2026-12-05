"""Global section-to-CCF pose search driven by the model's segmentation (no eta^2, no DeepSlice, no slice2ccf).

Objective: the class-weighted soft Dice between the atlas class map under a pose and the model's class
probabilities, inside the predicted tissue (same objective as the warp, `warp.py`).

Stage 1 (exhaustive grid, batched on the GPU, probabilities at 40 um, atlas classes at 25 um):
    AP every 100 um over the brain extent x in-plane rotation every 7.5 deg x mirror x isotropic scale
    {0.85, 0.95, 1.05, 1.15} x ML offset {0, -2.4, +2.4 mm} (whole section or either hemisphere), pitch = yaw = 0.
    The section's tissue centroid is put on the atlas plane's brain centroid (+ the ML offset).
Stage 2: the best distinct stage-1 poses (non-maximum suppression in AP, rotation, mirror, ML) are refined with
    Powell over all 9 pose parameters at 40 um, from 5 tilt starts each (pitch/yaw 0 or +-7 deg); wide bounds
    (AP +-800 um, tilts +-15 deg, rotation +-15 deg, scales +-25%, shear +-0.1, translation +-1.5 mm).
Stage 3: the best stage-2 poses are refined at 20 um (`warp.refine_pose`); the best one is returned, with the
    ranked list for QC (a second solution with a similar score at a different AP is reported).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from . import pose_dl as PZ
from .warp import class_weights, refine_pose


class ClassVolume:
    """Atlas classes at 25 um (uint8) on the device, plus the brain centroid of every coronal plane."""

    def __init__(self, device, path):
        v = np.load(path)
        self.res = 25.0
        self.shape = v.shape
        brain = v > 0
        n = brain.sum((1, 2))
        dv = np.arange(v.shape[1]) * self.res
        ml = np.arange(v.shape[2]) * self.res
        with np.errstate(invalid='ignore', divide='ignore'):
            self.dv_c = (brain.sum(2) * dv[None]).sum(1) / n
            self.ml_c = (brain.sum(1) * ml[None]).sum(1) / n
        ok = np.nonzero(n > 0)[0]
        self.ap_lo, self.ap_hi = ok[0] * self.res, ok[-1] * self.res
        self.dv_c = np.interp(np.arange(len(n)), ok, self.dv_c[ok])
        self.ml_c = np.interp(np.arange(len(n)), ok, self.ml_c[ok])
        self.v = torch.from_numpy(v).to(device)
        self.flat = self.v.flatten()

    def centroid(self, ap):
        i = np.clip(ap / self.res, 0, self.shape[0] - 1)
        return float(np.interp(i, np.arange(self.shape[0]), self.ml_c)), float(np.interp(i, np.arange(self.shape[0]), self.dv_c))

    def nearest(self, ap, dv, ml):
        r, S = self.res, self.shape
        a, d, m = torch.round(ap / r).long(), torch.round(dv / r).long(), torch.round(ml / r).long()
        ok = (a >= 0) & (a < S[0]) & (d >= 0) & (d < S[1]) & (m >= 0) & (m < S[2])
        idx = (a.clamp(0, S[0] - 1) * S[1] + d.clamp(0, S[1] - 1)) * S[2] + m.clamp(0, S[2] - 1)
        out = self.flat[idx].long()
        return torch.where(ok, out, torch.zeros_like(out))


def _pose_tensor(plist, dev):
    """plist: list of (params dict, flip) -> (B, 10) tensor [ap0 pitch yaw theta log_sx log_sy shear tm td flip]."""
    return torch.tensor([[p[k] for k in PZ.PARAMS] + [float(f)] for p, f in plist], device=dev, dtype=torch.float32)


class SegScorer:
    """Batched weighted soft Dice of atlas class maps under many poses against probabilities P at a coarse grid."""

    def __init__(self, cv, P, spacing, centre, factor=4, device=None):
        self.cv = cv
        dev = P.device
        nC, H, W = P.shape
        self.Pd = F.avg_pool2d(P[None], factor, factor, ceil_mode=True)[0]          # (C, h, w)
        bg = self.Pd[0]
        self.region = (bg < 0.5).flatten()
        h, w = self.Pd.shape[1:]
        # section um of the coarse pixel centres (fine pixel (r, c) at (c * dx, r * dy))
        ry = (torch.arange(h, device=dev, dtype=torch.float32) * factor + (factor - 1) / 2) * spacing[0]
        rx = (torch.arange(w, device=dev, dtype=torch.float32) * factor + (factor - 1) / 2) * spacing[1]
        Y, X = torch.meshgrid(ry, rx, indexing='ij')
        sel = self.region
        self.xs = (X.flatten()[sel] - centre[0])
        self.ys = (Y.flatten()[sel] - centre[1])
        self.Pr = self.Pd.flatten(1)[:, sel]                                           # (C, N)
        self.sp = self.Pr.sum(1)                                                       # (C,)
        self.nC = nC
        self.w = class_weights(dev)
        self.centre = centre

    @torch.no_grad()
    def scores(self, T, chunk=384):
        """T: (B, 10) pose tensor. Returns (B,) scores."""
        out = []
        N = self.xs.numel()
        for i in range(0, T.shape[0], chunk):
            t = T[i:i + chunk]
            ap0, pitch, yaw, th, lsx, lsy, sh, tm, td, fl = [t[:, j:j + 1] for j in range(10)]
            c, s = torch.cos(th), torch.sin(th)
            sx, sy = torch.exp(lsx), torch.exp(lsy)
            fx = torch.where(fl > 0.5, -1.0, 1.0)
            a00, a01 = c * sx * fx, c * sh - s * sy
            a10, a11 = s * sx * fx, s * sh + c * sy
            m = a00 * self.xs[None] + a01 * self.ys[None] + tm
            d = a10 * self.xs[None] + a11 * self.ys[None] + td
            ap = ap0 + torch.tan(pitch) * (d - PZ.DV_REF) + torch.tan(yaw) * (m - PZ.ML_MID)
            lab = self.cv.nearest(ap, d, m)                                            # (b, N)
            pa = self.Pr.gather(0, lab)                                                # pa[b, n] = P[lab[b, n], n]
            b = lab.shape[0]
            off = (torch.arange(b, device=lab.device) * self.nC)[:, None]
            idx = (lab + off).flatten()
            # index_add_, not a weighted bincount (deterministic; see dl/warp.py soft_dice_hard)
            inter = torch.zeros(b * self.nC, device=lab.device, dtype=pa.dtype).index_add_(0, idx, pa.flatten())
            inter = inter.view(b, self.nC)
            sa = torch.bincount(idx, minlength=b * self.nC).view(b, self.nC).float()      # integer counts: exact
            den = sa + self.sp[None]
            dice = 2 * inter / den.clamp(min=1e-6)
            ww = self.w[None] * (den > 2).float()
            out.append((ww * dice).sum(1) / ww.sum(1).clamp(min=1e-6))
        return torch.cat(out)

    def score_one(self, p, flip):
        return float(self.scores(_pose_tensor([(p, flip)], self.Pr.device))[0])


def _distinct(cands, k, ap_tol=250.0, rot_tol=math.radians(20), ml_tol=1000.0):
    out = []
    for sc, p, fl in cands:
        ok = True
        for _, q, fq in out:
            dr = abs((p['theta'] - q['theta'] + math.pi) % (2 * math.pi) - math.pi)
            if fl == fq and abs(p['ap0'] - q['ap0']) < ap_tol and dr < rot_tol and abs(p['tm'] - q['tm']) < ml_tol:
                ok = False
                break
        if ok:
            out.append((sc, p, fl))
        if len(out) >= k:
            break
    return out


S2_SCALE = np.array([200.0, math.radians(3), math.radians(3), math.radians(4), 0.06, 0.06, 0.03, 250.0, 250.0])
S2_BOUND = np.array([4.0, 5.0, 5.0, 3.75, 4.0, 4.0, 3.3, 6.0, 6.0])


def global_search(cv, vols, P, spacing, n_stage2=12, n_stage3=3, log=print):
    """Returns (best pose dict, ranked list of (score, pose) after stage 3, diagnostics)."""
    dev = P.device
    region = P[0] < 0.5
    rr, cc = torch.nonzero(region, as_tuple=True)
    centre = (float(cc.float().mean()) * spacing[1], float(rr.float().mean()) * spacing[0])
    sc = SegScorer(cv, P, spacing, centre)
    # ---- stage 1 grid
    aps = np.arange(cv.ap_lo + 200, cv.ap_hi - 200 + 1, 100.0)
    thetas = np.radians(np.arange(0, 360, 7.5))
    scales = np.log([0.85, 0.95, 1.05, 1.15])
    offs = [0.0, -2400.0, 2400.0]
    grid = []
    for ap in aps:
        mlc, dvc = cv.centroid(ap)
        for th in thetas:
            for fl in (False, True):
                for ls in scales:
                    for o in offs:
                        grid.append(({'ap0': ap, 'pitch': 0.0, 'yaw': 0.0, 'theta': th, 'log_sx': ls, 'log_sy': ls,
                                      'shear': 0.0, 'tm': mlc + o, 'td': dvc}, fl))
    T = _pose_tensor(grid, dev)
    s1 = sc.scores(T).cpu().numpy()
    order = np.argsort(-s1)
    top = _distinct([(float(s1[i]), grid[i][0], grid[i][1]) for i in order[:4000]], n_stage2)
    log(f'  stage 1: {len(grid)} poses; best {s1[order[0]]:.3f} at AP {grid[order[0]][0]["ap0"]:.0f}')
    # ---- stage 2: Powell from 5 tilt starts per distinct pose, at 40 um
    s2 = []
    for s0, p0, fl in top:
        best = None
        for tp, ty in ((0, 0), (7, 0), (-7, 0), (0, 7), (0, -7)):
            q = dict(p0)
            q['pitch'], q['yaw'] = math.radians(tp), math.radians(ty)
            base = np.array([q[k] for k in PZ.PARAMS])

            def f(z):
                p = dict(zip(PZ.PARAMS, base + np.clip(z, -S2_BOUND, S2_BOUND) * S2_SCALE))
                return -sc.score_one(p, fl)

            r = minimize(f, np.zeros(9), method='Powell', options={'xtol': 0.05, 'ftol': 1e-4, 'maxfev': 700})
            p = dict(zip(PZ.PARAMS, (base + np.clip(r.x, -S2_BOUND, S2_BOUND) * S2_SCALE).tolist()))
            if best is None or -r.fun > best[0]:
                best = (-float(r.fun), p, fl)
        s2.append(best)
    s2.sort(key=lambda t: -t[0])
    s2 = _distinct(s2, n_stage3)
    log('  stage 2: ' + ' | '.join(f'{s:.3f} AP {p["ap0"]:.0f} rot {math.degrees(p["theta"]) % 360:.0f} '
                                   f'{"M" if fl else ""}' for s, p, fl in s2))
    # ---- stage 3: 20 um refinement
    s3 = []
    w = class_weights(dev)
    for s, p, fl in s2:
        pz, _, s_ref, _ = refine_pose(vols, P, region, {'params': p, 'flip': fl, 'centre': centre}, spacing, w)
        s3.append((s_ref, pz))
    s3.sort(key=lambda t: -t[0])
    diag = {'stage1_best': float(s1[order[0]]), 'n_stage1': len(grid),
            'stage3': [(float(s), {'ap0': p['params']['ap0'], 'pitch_deg': math.degrees(p['params']['pitch']),
                                   'yaw_deg': math.degrees(p['params']['yaw']),
                                   'rot_deg': math.degrees(p['params']['theta']) % 360, 'flip': p['flip']})
                       for s, p in s3]}
    return s3[0][1], s3, diag
