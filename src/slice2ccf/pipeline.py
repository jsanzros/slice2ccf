"""The automatic registration of one section, end to end.

1. read the image, keep the registration channel (+ channels to measure) at ~10 um/px, tissue mask
2. segmentation of the DAPI-visible structures by the DAPI model (dlstages.stage_segment)
3. global eta^2 search of the cutting plane and in-plane placement (25 um atlas)
4. DeepSlice on the upright (whole) or mirror-filled (hemi) section, as a second pose (its AP and angles are
   DeepSlice's own; its input uses the search's rotation and midline)
5. global search of the cutting plane on the segmentation, a third pose (dlstages.stage_seg_search)
6. every pose refined against the segmentation, the best refined score wins, deformable fit, labels cut at the
   predicted tissue (dlstages.stage_warp)
7. exports and QC

Until 2026-11-07 (slice2ccf 0.1) there was no segmentation (steps 2 and 5), and step 6 was three elastix candidates
(search pose + label-mean or Nissl image, DeepSlice pose + Nissl image) of which the highest eta^2 was kept;
stage_refine remains only for the comparison-only ABBA-like baseline (`baseline=True`).
The stages are separate functions so that series registration (series.py) can reuse them.
"""
import json
import logging
import os
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import __version__
from .atlas import Atlas, default_atlas_dir, ensure_atlas, load_structures
from .export import (candidates_figure, hemisphere, qc_figures, qupath_geojson, region_table, save_tif,
                     write_json)
from .preprocess import FOCUS_LOG10_THRESHOLD, norm_section, prepare_section
from .qc import all_metrics, id_sets
from .refine import ABBA_LIKE, Context, run_setting, write_parameter_map
from .search import run_search, score_pose

log = logging.getLogger(__name__)

BASELINE = ('abba_like', 'deepslice', ABBA_LIKE)


def available_threads():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def set_threads(n):
    os.environ['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'] = str(n)
    try:
        import itk
        itk.MultiThreaderBase.SetGlobalDefaultNumberOfThreads(int(n))
    except Exception as e:      # itk missing or API change: elastix then uses its own default
        log.debug('could not set ITK threads: %s', e)


def _versions():
    out = {'slice2ccf': __version__, 'python': platform.python_version(), 'platform': platform.platform()}
    from importlib.metadata import PackageNotFoundError, version
    for p in ('numpy', 'scipy', 'itk-elastix', 'itk', 'DeepSlice', 'tensorflow', 'czifile', 'tifffile',
              'imagecodecs', 'opencv-python-headless', 'scikit-image'):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            pass
    return out


@dataclass
class Env:
    """What every stage needs: threads, atlas location, ontology and the QC region sets."""
    threads: int
    atlas_dir: Path
    st: dict
    sets: dict
    _atl10: object = None

    @classmethod
    def create(cls, threads=None, atlas_dir=None):
        threads = int(threads or available_threads())
        set_threads(threads)
        atlas_dir = ensure_atlas(atlas_dir or default_atlas_dir())
        st = load_structures(atlas_dir)
        return cls(threads, Path(atlas_dir), st, id_sets(st))

    @property
    def atl10(self):
        if self._atl10 is None:
            self._atl10 = Atlas(self.atlas_dir, 10)
        return self._atl10

    def release(self):
        if self._atl10 is not None:
            self._atl10.release()
        if getattr(self, '_dl', None) is not None:
            self._dl.release()


@dataclass
class SectionRun:
    """Working state of one section through the stages."""
    image: str
    out: Path
    sec: object
    img01: np.ndarray
    t_start: float
    poses: dict = field(default_factory=dict)
    sr: dict = None
    ds_rec: dict = None
    cands: list = field(default_factory=list)
    best: dict = None
    warnings: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    extra_report: dict = field(default_factory=dict)

    @property
    def work(self):
        return self.out / 'intermediate'


# ----------------------------------------------------------------------------- stages
def stage_prepare(image, out_dir, env, channel='DAPI', kind='whole', pixel_um=None, measure='all', name=None,
                  invert=False, focus=True):
    t0 = time.time()
    out = Path(out_dir)
    (out / 'qc').mkdir(parents=True, exist_ok=True)
    (out / 'intermediate').mkdir(exist_ok=True)
    sec = prepare_section(image, channel, kind, pixel_um, measure, name, invert, focus)
    run = SectionRun(str(image), out, sec, norm_section(sec.reg, sec.mask), t0)
    run.timings['prepare_s'] = time.time() - t0
    save_tif(run.work / 'registration_channel.tif', sec.reg)
    save_tif(run.work / 'tissue_mask.tif', sec.mask.astype(np.uint8) * 255)
    return run


def stage_search(run, env):
    t0 = time.time()
    sec = run.sec
    sr = run_search(run.img01, sec.mask, sec.spacing_um_yx, sec.kind == 'hemi', env.atlas_dir, n_workers=env.threads)
    run.timings['search_s'] = time.time() - t0
    run.sr = sr
    run.poses['search'] = sr['best']
    c0 = sr['candidates']
    alt = [c for c in c0[1:] if abs(c['pose'].summary()['ap_um'] - c0[0]['pose'].summary()['ap_um']) > 300]
    if alt and c0[0]['score'] - alt[0]['score'] < 0.015:
        run.warnings.append(f"eta^2 search: a second AP solution {alt[0]['pose'].summary()['ap_um']:.0f} um scores "
                            f"{alt[0]['score']:.3f} vs {c0[0]['score']:.3f} at {c0[0]['pose'].summary()['ap_um']:.0f} um "
                            f"(AP is ambiguous from the intensities of this section alone"
                            f"{'; common for hemibrains' if sec.kind == 'hemi' else ''})")
    write_json(run.work / 'search.json', {**{k: v for k, v in sr.items() if k not in ('best', 'candidates')},
                                          'best': sr['best'].to_dict(),
                                          'candidates': [{**c, 'pose': c['pose'].to_dict()} for c in sr['candidates']]})


def add_deepslice_pose(run, env, pose_ds, rec, key='deepslice'):
    """Store a DeepSlice pose under poses[key], with its eta^2 and the plausibility warnings."""
    sec = run.sec
    pose_ds.extra['score'] = score_pose(run.img01, sec.mask, sec.spacing_um_yx, pose_ds, env.atlas_dir)
    run.poses[key] = pose_ds
    d_ap = pose_ds.summary()['ap_um'] - run.poses['search'].summary()['ap_um']
    rec['ap_minus_search_um'] = d_ap
    label = 'DeepSlice' if key == 'deepslice' else f'DeepSlice ({key})'
    if abs(d_ap) > 300:
        run.warnings.append(f'{label} and the eta^2 search disagree by {d_ap:+.0f} um in AP; check the QC figures')
    if abs(np.log(rec['anisotropy'])) > 0.15:
        run.warnings.append(f"{label} fit is anisotropic (x/y scale {rec['anisotropy']:.2f}): its pose is "
                            f"probably unreliable")
    write_json(run.work / f'{key}.json', {**rec, 'pose': pose_ds.to_dict()})


def stage_deepslice(run, env, runner=None):
    t0 = time.time()
    try:
        from .deepslice_step import DeepSliceRunner, deepslice_pose
        runner = runner or DeepSliceRunner(env.threads)
        pose_ds, rec = deepslice_pose(run.sec, run.img01, run.poses['search'], run.work / 'deepslice', runner)
        add_deepslice_pose(run, env, pose_ds, rec)
        run.ds_rec = rec
    except ImportError as e:
        run.warnings.append(f'DeepSlice not available ({e}); search-based candidates only')
    except Exception as e:      # DeepSlice problems must not stop the search-based result
        log.exception('DeepSlice failed')
        run.warnings.append(f'DeepSlice failed: {e!r}; search-based candidates only')
    run.timings['deepslice_s'] = time.time() - t0
    return runner


def stage_refine(run, env, specs):
    """elastix candidates: specs = [(tag, pose key, settings)]; poses that are missing are skipped."""
    t0 = time.time()
    sec, img01 = run.sec, run.img01
    ctxs = {}
    for tag, pose_key, settings in specs:
        if pose_key not in run.poses:
            continue
        tc = time.time()
        if pose_key not in ctxs:
            ctxs[pose_key] = Context(img01, sec.mask, sec.spacing_um_yx, run.poses[pose_key], env.atl10)
        ctx = ctxs[pose_key]
        res = run_setting(ctx, settings, run.work / 'elastix_logs', tag)
        labs = {}
        for step, L in (('linear', ctx.lab_lin), ('affine', res['affine']['labels']), ('bspline', res['bspline']['labels'])):
            L = L.copy()
            L[~sec.mask] = 0
            labs[step] = L
        m = all_metrics(labs['bspline'], sec, img01, env.sets)
        m_lin = all_metrics(labs['linear'], sec, img01, env.sets)
        run.cands.append({'tag': tag, 'pose_key': pose_key, 'settings': res['settings'], 'labels': labs['bspline'],
                          'labels_steps': labs, 'res': res, 'metrics': m, 'metrics_linear': m_lin,
                          'elastix': {k: v for k, v in res['metrics'].items()}, 'runtime_s': time.time() - tc})
        log.info('%s candidate %-22s eta2 %.4f  DG %.2f  L2/3:L1 %.2f  outside %.1f%%  (%.0fs)', sec.name, tag,
                 m['eta2'], m['dg_contrast'], m['l23_l1'], 100 * m['outside_frac'], time.time() - tc)
    run.timings['refine_s'] = run.timings.get('refine_s', 0.0) + time.time() - t0
    if not run.cands:
        raise RuntimeError('no refinement candidate could run')


def stage_export(run, env):
    t0 = time.time()
    sec, img01, out, work, best = run.sec, run.img01, run.out, run.work, run.best
    st = env.st
    pose = run.poses[best['pose_key']]
    res = best['res']
    lab = best['labels']
    H, W = lab.shape
    a2, d2, m2 = res['bspline']['ccf']
    ccf = np.stack([a2.reshape(H, W), d2.reshape(H, W), m2.reshape(H, W)]).astype(np.float32)
    hemi = hemisphere(ccf[2])
    save_tif(out / 'labels.tif', lab.astype(np.uint32))
    save_tif(out / 'ccf.tif', ccf)
    tab = region_table(lab, hemi, best.get('mask', sec.mask), sec.channels, st, sec.spacing_um_yx)
    tab.to_csv(out / 'regions.csv', index=False)
    gj = qupath_geojson(lab, hemi, st, sec.scale_full_per_px_yx)
    (out / 'regions_qupath.geojson').write_text(json.dumps(gj))
    save_tif(work / 'atlas_nissl_warped.tif', res['bspline']['nissl'].astype(np.float32))
    dx, dy = res['bspline']['disp_um']
    save_tif(work / 'displacement_um.tif', np.stack([dx, dy]).astype(np.float32))
    tp = res['bspline'].get('tp')
    if tp is not None:
        for i in range(tp.GetNumberOfParameterMaps()):
            write_parameter_map(tp.GetParameterMap(i), work / f'elastix_TransformParameters.{i}.txt')
    for c in run.cands:
        save_tif(work / f"labels_{c['tag']}.tif", c['labels'].astype(np.uint32))
    if getattr(run, 'ventricle_relabelled', None) is not None:
        # 1 lumen relabelled, 2 atlas ventricle/plexus on tissue (nearest region), 3 choroid plexus relabelled,
        # 4 big hole (dl/holes.py), 5 lumen the atlas had; 1, 4 and 5 carry no label
        save_tif(work / 'ventricle_relabelled.tif', run.ventricle_relabelled.astype(np.uint8))
    from .interop import write_quicknii
    qn = write_quicknii(out / 'quicknii', sec, img01, pose, res)
    others = [ch for ch in sec.channels if ch != sec.reg_channel]
    qc_figures(out / 'qc', sec.name, sec, lab, best['labels_steps']['linear'], best['labels_steps']['affine'],
               res['bspline']['nissl'], hemi, st, extra_channels=others,
               title_extra=f"\n[{best['tag']}; eta2 {best['metrics']['eta2']:.3f}]", step_titles=best.get('step_titles'))
    candidates_figure(out / 'qc' / 'candidates.png', sec, run.cands, st)
    if sec.focus is not None:
        _focus_figure(out / 'qc' / 'focus.png', sec)
    run.timings['export_s'] = time.time() - t0

    warnings = run.warnings
    focus_info = None
    if sec.focus is not None:
        bad = float((sec.focus[sec.mask] < FOCUS_LOG10_THRESHOLD).mean())
        focus_info = {'out_of_focus_tissue_frac': bad, 'threshold_log10': FOCUS_LOG10_THRESHOLD,
                      'note': 'threshold chosen on 10x/0.45 DAPI scans at 0.69 um/px'}
        if bad > 0.2:
            warnings.append(f'{100 * bad:.0f}% of the tissue looks out of focus (qc/focus.png)')
    m = best['metrics']
    if m['outside_frac'] > 0.03:
        warnings.append(f"{100 * m['outside_frac']:.1f}% of the tissue falls outside the atlas brain")
    if sec.kind == 'hemi':
        warnings.append('hemibrain: the atlas is left/right symmetric, so the CCF side ("L"/"R") is a convention, '
                        'not the real hemisphere')
    s = pose.summary()
    sr = run.sr
    report = {
        'tool': 'slice2ccf', 'version': __version__, 'versions': _versions(),
        'input': {'image': run.image, 'channel': sec.reg_channel, 'kind': sec.kind, 'name': sec.name,
                  'pixel_um': list(sec.full_pixel_um), **sec.info},
        'atlas': {'dir': str(env.atlas_dir), 'name': 'Allen Mouse Brain CCFv3 (2017 annotation)', 'search_res_um': 25,
                  'refine_res_um': 10},
        'final': {'candidate': best['tag'], 'pose_source': best['pose_key'], 'start_pose': best.get('source', best['pose_key']),
                  'ap_um': s['ap_um'],
                  'bregma_ap_mm_approx': s['bregma_ap_mm'], 'pitch_deg': s['pitch_deg'], 'yaw_deg': s['yaw_deg'],
                  'rotation_deg': s['rotation_deg'], 'mirrored': s['mirrored'], 'scale_x': s['scale_x'],
                  'scale_y': s['scale_y'], **m,
                  'displacement_um': res['metrics']['displacement_um_bspline']},
        'poses': {k: p.to_dict() for k, p in run.poses.items()},
        'search': {'top_candidates': [{'score': c['score'], **{k: c['pose'].summary()[k] for k in
                                       ('ap_um', 'pitch_deg', 'yaw_deg', 'rotation_deg', 'mirrored')}}
                                      for c in sr['candidates']],
                   'ap_profile_stage1': sr['ap_profile_stage1'], 'runtime_s': sr['runtime_s']},
        'deepslice': run.ds_rec,
        'candidates': [{'tag': c['tag'], 'pose': c['pose_key'], 'settings': c.get('settings'), 'chosen': bool(c.get('chosen')),
                        'metrics': c['metrics'], 'metrics_pose_only': c.get('metrics_linear'), 'elastix': c.get('elastix'),
                        'score_refined': c.get('score_refined'), 'runtime_s': c.get('runtime_s')} for c in run.cands],
        'focus': focus_info, 'quicknii': qn, **run.extra_report,
        'warnings': warnings, 'timings_s': {**run.timings, 'total_s': time.time() - run.t_start}, 'threads': env.threads,
        'outputs': {'labels': 'labels.tif', 'ccf': 'ccf.tif', 'regions': 'regions.csv',
                    'qupath_geojson': 'regions_qupath.geojson', 'qc': 'qc/', 'quicknii': 'quicknii/'},
        'grid': {'shape_yx': [H, W], 'spacing_um_yx': list(sec.spacing_um_yx),
                 'scale_full_per_px_yx': list(sec.scale_full_per_px_yx), 'full_shape_yx': list(sec.full_shape_yx),
                 'convention': 'working pixel (row, col) has its centre at full-resolution pixel coordinates '
                               '((row + 0.5) * scale_y, (col + 0.5) * scale_x), pixel j spanning [j, j + 1)'},
    }
    write_json(out / 'report.json', report)
    write_json(out / 'pose.json', {'final': pose.to_dict(), 'candidate': best['tag'], **report['grid']})
    for w in warnings:
        log.warning('%s: %s', sec.name, w)
    log.info('%s: AP %.0f um (bregma ~%+.2f mm), pitch %+.1f, yaw %+.1f deg; eta2 %.3f; %.0fs total -> %s',
             sec.name, s['ap_um'], s['bregma_ap_mm'], s['pitch_deg'], s['yaw_deg'], m['eta2'],
             time.time() - run.t_start, out)
    return report


def drop_heavy(run):
    """Free the per-candidate arrays once a section is exported (series runs keep many sections)."""
    for c in run.cands:
        c.pop('res', None)
        c.pop('labels_steps', None)
        c.pop('labels', None)


# ----------------------------------------------------------------------------- single section
def register_section(image, out_dir, channel='DAPI', kind='whole', pixel_um=None, atlas_dir=None, threads=None,
                     deepslice=True, baseline=False, measure='all', name=None, invert=False, focus=True,
                     candidates=None, env=None):
    """Register one coronal section to the Allen CCFv3. Returns the report dict (also in out_dir/report.json).
    `baseline` adds the ABBA-like elastix candidate for comparison (never chosen); `candidates` is no longer used.
    `env` (Env.create): reuse the loaded atlas, segmentation model and DeepSlice across sections (the caller
    releases it); without it they are loaded for this section and released after it."""
    from .dlstages import stage_seg_search, stage_segment, stage_warp
    own = env is None
    env = env or Env.create(threads, atlas_dir)
    run = stage_prepare(image, out_dir, env, channel, kind, pixel_um, measure, name, invert, focus)
    stage_segment(run, env)
    stage_search(run, env)
    if deepslice:
        env._ds_runner = stage_deepslice(run, env, getattr(env, '_ds_runner', None))
    stage_seg_search(run, env)
    stage_warp(run, env)
    if baseline:
        best = run.best
        stage_refine(run, env, [BASELINE])
        run.best = best
    report = stage_export(run, env)
    if own:
        env.release()
    return report


def _focus_figure(path, sec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f = np.where(sec.mask, sec.focus, np.nan)
    H, W = f.shape
    fig, ax = plt.subplots(figsize=(10, 10 * H / W + 0.5))
    im = ax.imshow(f, cmap='RdYlGn', vmin=FOCUS_LOG10_THRESHOLD - 1, vmax=FOCUS_LOG10_THRESHOLD + 1)
    ax.contour(sec.focus < FOCUS_LOG10_THRESHOLD, levels=[0.5], colors='k', linewidths=0.4)
    fig.colorbar(im, ax=ax, fraction=0.03, label='log10 focus metric (red = blurred)')
    ax.set_axis_off()
    ax.set_title(f'{sec.name}: focus map (threshold {FOCUS_LOG10_THRESHOLD})')
    fig.savefig(path, dpi=90, bbox_inches='tight')
    plt.close(fig)
