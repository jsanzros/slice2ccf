"""Segmentation stages of the registration.

The DAPI segmentation model (dl/segment.py; trained on synthetic sections generated from the Allen CCFv3)
segments the DAPI-visible structures of the registration channel; the atlas is then
fitted to that segmentation instead of to the raw intensities:
- stage_segment: class probabilities P on the registration grid (GPU if available, else CPU);
- stage_seg_search: a global search of the cutting plane on P (a third start pose next to slice2ccf's eta^2
  search and DeepSlice);
- stage_warp: every start pose refined with the segmentation objective (class-weighted soft Dice + outline rim),
  the best refined score wins, then a smooth deformable fit, anti-aliased labels, labels cut at the predicted
  tissue (SETTINGS['cut']: 1 = P(bg) < 0.5, 2 = P(bg) + P(VS) < 0.5; holes filled, pieces >= 0.05 mm^2; optional
  nearest-label fill of SETTINGS['fill_px']). This replaces the elastix candidates and the eta^2 choice. Its result
  is shaped like an elastix candidate, so stage_export is shared.
Settings (SETTINGS) were chosen on synthetic sections only.
"""
import logging
import os
import time

import numpy as np

from .pose import Pose
from .qc import all_metrics

log = logging.getLogger(__name__)

# Chosen 2026-11-08 by the rule fixed before the deployment-like benchmark (80 synthetic sections with real-like
# edges, start poses as in a deployment): model v1 (14/80 sections with AP error > 150 um, v0 27/80); background
# weight 30 of {1, 3, 10, 30} (failures within 2 of the lowest, then the lowest 90th percentile CCF error, 582 um);
# cut 1 without the nearest-label fill (lowest labels-on-background + unlabelled
# tissue, 1.3% of the section; with the fill 1.5%, cut 2 2.3%, cut 2 + fill 2.5%).
SETTINGS = {'model': 'dapi_unet_v1.pt', 'rim_px': 30, 'w_bg': 30.0, 'lam_bend': 1000.0, 'aa': 3, 'cut': 1,
            'fill_px': 0}
# Local re-search after the refined starts (dl/warp2.local_research; 2026-11-10, chosen on the 120 seen validation
# sections): AP -1200..1200 um step 200 x pitch, yaw -9..9 deg step 3; best 4 refined. Second validation, 120 new
# synthetic sections: failures 27 without it, 18 with it.
RESEARCH = {'d_ap_um': (-1200, 1200, 200), 'd_tilt_deg': (-9, 9, 3), 'n': 4}

# Failure flag, fixed on the benchmark before the validation: displacement p95 of the deformable fit > 200 um.
# Second validation with this version (120 new synthetic sections): raised on 11 of the 18 failures (AP error
# > 150 um) and on 17 of the 102 other sections (11 of the 28 flagged sections failed).
FLAG_DISP_P95_UM = 200.0


class DLEnv:
    """Device, model and derived atlas volumes, loaded once per process (lazily)."""

    def __init__(self, atlas_dir, threads):
        import torch
        from .dl import atlas_dl
        self.torch = torch
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device.type == 'cpu':
            torch.set_num_threads(int(threads))
        else:
            # reproducible runs on the GPU: deterministic kernels (the pose search and refinement turn last-bit
            # differences into different poses). The deformable fit's grid_sample backward still warns, but only its
            # grid gradient is computed (per output pixel, no atomics: the atlas one-hot needs no gradient); the
            # control-grid upsampling is a matrix product (dl/warp.upsample_bicubic)
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True, warn_only=True)
            # full float32 convolutions on Ampere and newer GPUs too (TF32 is on there by default); the settings
            # were chosen and validated on P100s, which have no TF32
            torch.backends.cudnn.allow_tf32 = False
        self.dir = atlas_dl.ensure(atlas_dir)
        self._atlas = self._cv = self._model = None
        self.model_path = self.dir / 'models' / SETTINGS['model']

    @property
    def atlas(self):
        if self._atlas is None:
            from .dl.atlas_dl import DLAtlas
            self._atlas = DLAtlas(self.dir, self.device)
        return self._atlas

    @property
    def cv(self):
        if self._cv is None:
            from .dl.seg_search import ClassVolume
            self._cv = ClassVolume(self.device, self.dir / 'class_25um.npy')
        return self._cv

    @property
    def model(self):
        if self._model is None:
            from .dl.segment import load_model
            from .dl.weights import ensure_model
            ensure_model(self.model_path)          # downloaded once, SHA256-checked at every load
            self._model, self.model_ck = load_model(self.model_path, self.device)
        return self._model

    def release(self):
        self._atlas = self._cv = self._model = None


def dl_env(env):
    if getattr(env, '_dl', None) is None:
        env._dl = DLEnv(env.atlas_dir, env.threads)
    return env._dl


def _pose_dict(p):
    d = p.to_dict() if hasattr(p, 'to_dict') else p
    return {'params': dict(d['params']), 'flip': bool(d['flip']),
            'centre': tuple(d.get('centre_um_xy', d.get('centre')))}


def stage_segment(run, env):
    t0 = time.time()
    from .dl.segment import predict
    D = dl_env(env)
    probs, _ = predict(D.model, run.sec.reg.astype(np.float32), D.device)
    run.P = probs
    from .export import save_tif
    save_tif(run.work / 'segmentation_classes.tif', probs.argmax(0).astype(np.uint8))   # class index (dl/classes.py)
    run.timings['segment_s'] = time.time() - t0


def stage_seg_search(run, env):
    t0 = time.time()
    from .dl.seg_search import global_search
    D = dl_env(env)
    P = D.torch.from_numpy(np.ascontiguousarray(run.P)).to(D.device)
    best, ranked, diag = global_search(D.cv, D.atlas, P, run.sec.spacing_um_yx, log=lambda m: log.debug(m))
    run.poses['seg_search'] = Pose(params=best['params'], flip=best['flip'], centre=tuple(best['centre']))
    run.extra_report['seg_search'] = {'runtime_s': time.time() - t0, **{k: v for k, v in diag.items()
                                                                       if isinstance(v, (int, float, str))},
                                      'top': [{'score': float(s), 'ap_um': Pose(params=p['params'], flip=p['flip'],
                                                                                 centre=tuple(p['centre'])).summary()['ap_um']}
                                              for s, p in ranked[:5]]}
    run.timings['seg_search_s'] = time.time() - t0


def _objective(run, D):
    """This section's segmentation objective: probabilities on the device, class weights, scored region (made per
    call, so a series does not keep every section's probabilities on the device)."""
    from .dl.warp2 import objective_region, weights
    P = D.torch.from_numpy(np.ascontiguousarray(run.P)).to(D.device)
    return P, weights(D.device, SETTINGS['w_bg']), objective_region(P, SETTINGS['rim_px'])


SERIES_FREE = ('ap0', 'theta', 'log_sx', 'log_sy', 'shear', 'tm', 'td')     # the plane tilt stays the series'


def refit_series(run, env, starts, ap0_target, ap0_tol):
    """Series mode: refit one section with the segmentation objective, plane tilt fixed (the series' pitch and yaw,
    already set in `starts`), ap0 within ap0_tol of the series line, in-plane parameters free within
    dl.warp.refine_pose's bounds. starts: Poses in the series' mirror frame. Returns (best Pose, its score)."""
    from .dl.warp import refine_pose
    D = dl_env(env)
    P, w, region = _objective(run, D)
    best = None
    for st in starts:
        d = _pose_dict(st)
        d['params']['ap0'] = float(ap0_target)
        p1, _, s1, _ = refine_pose(D.atlas, P, region, d, run.sec.spacing_um_yx, w, free=SERIES_FREE,
                                   bound={'ap0': float(ap0_tol)})
        if best is None or s1 > best[1]:
            best = (Pose(p1['params'], p1['flip'], tuple(p1['centre']),
                         {'score': float(s1), 'source': 'series', 'start': st.extra.get('source', '')}), float(s1))
    return best


def stage_warp(run, env, starts=('seg_search', 'search', 'deepslice'), refine_kw=None):
    """Refine every start pose with the segmentation objective, keep the best, deformable fit, cut (+ fill).
    starts: keys of run.poses; refine_kw: {key: warp.refine_pose keyword arguments} (series mode)."""
    t0 = time.time()
    from .dl import classes as C
    from .dl.warp import labels_from
    from .dl.warp2 import cut_mask, finish_labels, run_section
    D = dl_env(env)
    torch = D.torch
    sec, img01 = run.sec, run.img01
    sp = sec.spacing_um_yx
    P = torch.from_numpy(np.ascontiguousarray(run.P)).to(D.device)
    poses = {k: _pose_dict(run.poses[k]) for k in starts if k in run.poses}
    S = SETTINGS
    res = run_section(D.atlas, P, poses, sp, lam_bend=S['lam_bend'], rim_px=S['rim_px'], w_bg=S['w_bg'], ss=S['aa'],
                      refine_kw=refine_kw, research=None if refine_kw else RESEARCH)
    H, W = P.shape[1:]
    pbg, pvs = run.P[C.CID['bg']].astype(np.float32), run.P[C.CID['VS']].astype(np.float32)
    lab, cls, cut_info = finish_labels(res['allen'].cpu().numpy().astype(np.uint32),
                                       res['classes'].cpu().numpy().astype(np.uint8), pbg, pvs, sp,
                                       cut=S['cut'], fill_px=S['fill_px'] or None)
    cut = cut_mask(pbg, pvs, sp, S['cut'])        # the tissue the labels are kept on (also the region table's mask)
    from .dl.section import section_mask
    # the section: the tissue mask and the fitted labels, holes filled, the pieces holding both (dl/section.py).
    # Fitted labels off it (debris the atlas was fitted onto) are dropped
    sect = section_mask(lab, sec.mask)
    off_px = int(((lab > 0) & ~sect).sum())
    lab[~sect] = 0
    cls[~sect] = 0
    cut &= sect
    ccf = res['ccf'].cpu().numpy().astype(np.float32)
    u = res['u'][0].cpu().numpy()
    dx, dy = u[0] * sp[1], u[1] * sp[0]
    disp = res['disp_um'][res['tissue']].cpu().numpy()
    nissl = env.atl10.sample_nissl(ccf[0], ccf[1], ccf[2]).reshape(H, W)
    zero = torch.zeros((1, 2, H, W), device=D.device)
    cands = []
    for k, c in res['candidates'].items():
        a_k, _, _ = labels_from(D.atlas, c['pose'], zero, sp, H, W)
        L = a_k.cpu().numpy().astype(np.uint32)
        L[~cut] = 0
        cands.append({'tag': f'warp_from_{k}', 'pose_key': k, 'labels': L, 'metrics': all_metrics(L, sec, img01, env.sets),
                      'score_initial': float(c['score_initial']), 'score_refined': float(c['score_refined']),
                      'refined_pose': Pose(params=c['pose']['params'], flip=c['pose']['flip'], centre=tuple(c['pose']['centre'])),
                      'chosen': k == res['chosen'], 'research_from': c.get('from')})
    chosen = next(c for c in cands if c['chosen'])
    run.poses['refined'] = chosen['refined_pose']
    m = all_metrics(lab, sec, img01, env.sets)          # QC of the atlas fit, before the ventricle relabelling
    # the fitted ventricles follow the section's (dl/ventricles.py): where the model reads ventricle lumen on dark DAPI
    # connected to the atlas's own ventricle, the nearest atlas ventricle label replaces the atlas region drawn there;
    # atlas ventricle on DAPI that is not dark comes off; near the midline the V3 takes the shape of its dark cavity;
    # tissue with lumen on both sides is choroid plexus; what came off takes the nearest region's label and class
    from scipy import ndimage as ndi
    from .dl import holes as HO
    from .dl import ventricles as V
    from .qc import smoothed_log
    top = run.P.argmax(0)
    net_vs = top == C.CID['VS']
    lab, vcode, (sy, sx) = V.relabel_ventricles(lab, net_vs, V.ventricle_dark(sec.reg, lab, net_vs, sec.mask_threshold),
                                                source=(cls != C.CID['bg']) & (cls != C.CID['VS']),
                                                sm=smoothed_log(sec.reg), ccf=ccf, px_um=float(np.mean(sp)),
                                                v3_zone=~np.isin(cls, [C.CID[n] for n in V.CORTEX_CLASSES]))
    cls[(vcode == 1) | (vcode == 3)] = C.CID['VS']
    cls[vcode == 2] = cls[sy, sx]
    # big holes (dl/holes.py): where the section has no tissue, no label and no class
    holes, hole_edge = HO.big_holes(lab, (top == C.CID['bg']) | net_vs,
                                    V.ventricle_dark(sec.reg, lab, net_vs, sec.mask_threshold), sec.reg,
                                    sec.mask_threshold)
    hole_pieces = int(ndi.label(holes, structure=np.ones((3, 3), bool))[1])
    lab[holes] = 0
    cls[holes] = C.CID['bg']
    vcode[holes] = 4
    cut &= ~holes
    # the lumen names no ventricle in labels.tif either (the codes keep where it is: 1 relabelled, 5 the atlas's own)
    lumen = np.isin(lab, V.LUMEN_IDS)
    lab, vcode = V.blank_lumen(lab, vcode)
    cls[lumen] = C.CID['bg']
    run.ventricle_relabelled = vcode
    px_mm2 = sp[0] * sp[1] / 1e6
    run.extra_report['labels'] = {
        'section': {'rule': 'tissue mask and fitted labels, holes filled, the connected pieces holding both '
                            '(dl/section.section_mask); fitted labels off it are dropped',
                    'fitted_px_dropped': off_px},
        'ventricles': {'rule': 'grown: model class VS, dark DAPI and connected to the atlas ventricle: nearest atlas '
                               'ventricle label; third ventricle: near the CCF midline, dark DAPI joined to the atlas '
                               'V3 and its edge half-way up to the bright lining: V3; choroid plexus: tissue with '
                               'lumen on both sides where the model reads VS or the atlas had ventricle or choroid '
                               'plexus, and the tissue it and the lumen enclose: choroid plexus; removed: atlas '
                               'ventricle on DAPI that is not dark, unless enclosed by dark ventricle, and atlas '
                               'choroid plexus elsewhere: nearest region label. '
                               'Dark: at or below the tissue threshold with the dim rim joined to it, or model VS '
                               'several times dimmer than the tissue median (dl/ventricles.py)',
                       'rim_frac': V.RIM_FRAC, 'vs_dimmer': V.VS_DIMMER, 'midline_um': V.MIDLINE_UM,
                       'solid_px': V.SOLID_PX, 'v3_reach_px': V.V3_REACH_PX, 'v3_half': V.V3_HALF,
                       'pocket_solid_px': V.POCKET_SOLID_PX,
                       'v3_edge_px': V.V3_EDGE_PX, 'lining_px': V.LINING_PX, 'plexus_span_um': V.PLEXUS_SPAN_UM,
                       'plexus_dirs': V.PLEXUS_DIRS, 'plexus_edge_px': V.PLEXUS_EDGE_PX,
                       'plexus_gap_px': V.PLEXUS_GAP_PX,
                       'grown_px': int((vcode == 1).sum()), 'grown_mm2': round(float((vcode == 1).sum()) * px_mm2, 4),
                       'removed_px': int((vcode == 2).sum()),
                       'removed_mm2': round(float((vcode == 2).sum()) * px_mm2, 4),
                       'plexus_px': int((vcode == 3).sum()),
                       'plexus_mm2': round(float((vcode == 3).sum()) * px_mm2, 4),
                       'lumen_px': int(lumen.sum()), 'lumen_mm2': round(float(lumen.sum()) * px_mm2, 4),
                       'lumen_label': 'none: the lumen carries no label in labels.tif (codes 1 and 5)',
                       'output': 'intermediate/ventricle_relabelled.tif (1 lumen the atlas did not have there, 2 '
                                 'atlas ventricle or choroid plexus on tissue: the nearest region, 3 choroid plexus '
                                 'the atlas did not have there, 4 big hole, 5 lumen the atlas had there; 1, 4 and 5 '
                                 'carry no label)'},
        'holes': {'rule': 'no tissue: 8-connected pieces of dark DAPI (as for the ventricles) where the model reads '
                          'background or VS, inside the fitted labels (holes filled), not ventricle lumen, that '
                          'hold a disk of hole_solid_px, have at least hole_min_px pixels and are black: '
                          + HO.darker_than().rule + '; plus the dark pixels within hole_edge_px of them; label 0 '
                          'and class bg (dl/holes.py)',
                  'hole_solid_px': HO.HOLE_SOLID_PX, 'hole_min_px': HO.HOLE_MIN_PX, 'hole_dark': HO.HOLE_DARK,
                  'hole_edge_px': HO.HOLE_EDGE_PX, 'glass_px': HO.GLASS_PX, 'emptied_px': int(holes.sum()),
                  'emptied_mm2': round(float(holes.sum()) * px_mm2, 4), 'edge_px': int(hole_edge.sum()),
                  'pieces': hole_pieces,
                  'output': 'intermediate/ventricle_relabelled.tif (4)'}}
    run.cands = cands
    run.best = {'tag': f"warp_from_{res['chosen']}", 'pose_key': 'refined', 'source': res['chosen'], 'labels': lab,
                'mask': cut,
                'labels_steps': {'linear': chosen['labels'], 'affine': chosen['labels'], 'bspline': lab},
                'step_titles': ('pose refined on the segmentation (plane + in-plane affine)',
                                'the same pose (no separate affine step)', '+ segmentation-guided deformation'),
                'metrics': m, 'chosen': True, 'settings': dict(S), 'atlas_classes': cls,
                'res': {'bspline': {'ccf': (ccf[0], ccf[1], ccf[2]), 'nissl': nissl, 'disp_um': (dx, dy), 'labels': lab},
                        'metrics': {'displacement_um_bspline': {'median': float(np.median(disp)),
                                                                'p95': float(np.percentile(disp, 95)),
                                                                'max': float(disp.max())}}}}
    run.extra_report['warp'] = {'settings': dict(S), 'model': str(D.model_path), 'device': str(D.device),
                                'chosen': res['chosen'], 'score_final': float(res['score_final']),
                                'deform_log': res['deform_log'], 'cut': cut_info,
                                'candidates': {c['pose_key']: {'score_initial': c['score_initial'],
                                                               'score_refined': c['score_refined'],
                                                               'research_from': c['research_from'],
                                                               'refined_pose': c['refined_pose'].to_dict()}
                                               for c in cands}}
    p95 = run.best['res']['metrics']['displacement_um_bspline']['p95']
    flagged = p95 > FLAG_DISP_P95_UM
    run.extra_report['warp']['flag'] = {'flagged': bool(flagged), 'displacement_p95_um': p95,
                                        'threshold_um': FLAG_DISP_P95_UM,
                                        'validation': 'raised on 11 of 18 failures and 17 of 102 other synthetic '
                                                      'sections'}
    if flagged:
        run.warnings.append(f'check this section: the deformable fit moved the atlas far (displacement p95 {p95:.0f} '
                            f'um > {FLAG_DISP_P95_UM:.0f} um); on synthetic validation sections about 4 in 10 of those '
                            f'above this were misregistered (AP error > 150 um)')
    log.info('%s warp: chose %s (score %.4f; %s)', sec.name, res['chosen'], res['score_final'],
             ', '.join(f"{c['pose_key']} {c['score_refined']:.4f}" for c in cands))
    run.timings['warp_s'] = time.time() - t0
