"""Series registration: several coronal sections of one brain, cut in a known order.

Sections of one brain share the cutting angle and lie at (roughly) regular positions along the cutting axis.
Single sections cannot use that; a series can:

1. each section as for single sections: preparation, DAPI segmentation, the eta^2 search and the search on the
   segmentation (dlstages.py)
2. DeepSlice on all sections at once (upright or mirror-filled inputs), then DeepSlice's own series
   post-processing: `propagate_angles` (one cutting angle for all) and `enforce_index_spacing` (positions from
   the section indices and, if given, the nominal spacing)
3. series poses: one cutting angle and an AP line over the section indices, from each of two reference sources,
   the segmentation searches and (if DeepSlice ran) DeepSlice's series poses. Poses are first brought into one
   mirror frame (the atlas is symmetric, so a section can also match the mirror image; that flips the sign of the
   yaw). Per source: median tilt, AP line, then every section refitted with the segmentation objective (tilt
   fixed, AP within a quarter spacing of the line, in-plane placement free, started from each of the section's
   poses). The source whose refits score higher on average is kept; its refitted positions update the line (with
   a known spacing only its offset, by their median), and a second refit keeps each section within a tenth of the
   spacing of the updated line
4. each section: the deformable fit to its segmentation from the series pose, labels and cut (dlstages.stage_warp)
5. per-section outputs as for single sections, plus a series summary and one QUINT series JSON

Section indices: `_s<number>` in the file names (as DeepSlice), or `indices=`, or the order given (1..n).
The spacing is the distance between consecutive *indices* along the cutting axis (e.g. every 4th 40 um section:
160 um); without it the line slope is estimated from the sections themselves.
"""
import logging
import re
import time
from pathlib import Path

import numpy as np

from .pipeline import (BASELINE, Env, add_deepslice_pose, drop_heavy, stage_export, stage_prepare, stage_refine,
                       stage_search)
from .pose import DV_REF, ML_MID, Pose
from .export import write_json

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- pure helpers
def parse_indices(images, indices=None):
    """Section indices: explicit, else `_s<digits>` in every file name, else 1..n in the given order."""
    if indices is not None:
        idx = [int(i) for i in indices]
        if len(idx) != len(images):
            raise ValueError(f'{len(idx)} indices for {len(images)} images')
    else:
        found = [re.findall(r'_s(\d+)', Path(str(p)).name) for p in images]
        idx = [int(f[-1]) for f in found] if all(len(f) == 1 for f in found) else list(range(1, len(images) + 1))
    if len(set(idx)) != len(idx):
        raise ValueError(f'section indices are not unique: {idx}')
    return idx


def plane_factor(pitch, yaw):
    """AP offset between parallel planes per um of distance along their normal."""
    return float(np.sqrt(1.0 + np.tan(pitch) ** 2 + np.tan(yaw) ** 2))


def fit_ap_line(idx, ap0, spacing_um=None, factor=1.0):
    """Robust line ap0 = a + b * index (Theil-Sen slope; with `spacing_um`, |b| = spacing * factor and the sign
    of the Theil-Sen slope). Returns dict with a, b, residuals and the implied spacing along the plane normal."""
    idx, ap = np.asarray(idx, float), np.asarray(ap0, float)
    slopes = [(ap[j] - ap[i]) / (idx[j] - idx[i]) for i in range(len(idx)) for j in range(i + 1, len(idx))
              if idx[j] != idx[i]]
    b_ts = float(np.median(slopes)) if slopes else 0.0
    if spacing_um:
        b = float(np.copysign(spacing_um * factor, b_ts if b_ts != 0 else 1.0))
    else:
        b = b_ts
    a = float(np.median(ap - b * idx))
    resid = ap - (a + b * idx)
    return {'a': a, 'b': b, 'slope_theil_sen': b_ts, 'residuals_um': resid.tolist(),
            'spacing_um': abs(b) / factor if factor else abs(b), 'spacing_given': spacing_um is not None}


def with_tilt(pose, pitch, yaw, ap_at_centre=None):
    """Same in-plane placement with another plane tilt; AP at the section centre kept (or set)."""
    p = dict(pose.params)
    ap_c = pose.summary()['ap_um'] if ap_at_centre is None else ap_at_centre
    p['pitch'], p['yaw'] = float(pitch), float(yaw)
    p['ap0'] = ap_c - np.tan(pitch) * (p['td'] - DV_REF) - np.tan(yaw) * (p['tm'] - ML_MID)
    return Pose(p, pose.flip, pose.centre, dict(pose.extra))


def mirror_pose(pose):
    """The mirror-image solution (CCF ML reflected about the midline): same anatomy on the symmetric atlas;
    the in-plane mirror flag toggles and the yaw changes sign."""
    M, t = pose.affine()
    M2, t2 = M.copy(), t.copy()
    M2[2] *= -1.0
    t2[2] = 2 * ML_MID - t2[2]
    return Pose.from_affine(M2, t2, pose.centre, dict(pose.extra))


def in_frame(pose, flip):
    """`pose`, or its mirror image, whichever has the in-plane mirror flag `flip`."""
    return pose if pose.flip == flip else mirror_pose(pose)


def on_side(pose, right):
    """`pose`, or its mirror image, whichever puts the section centre on the given CCF side of the midline.
    For hemibrains this, not the in-plane flag, defines one frame: the mirror image moves the hemisphere to the
    other side of the atlas."""
    return pose if (pose.summary()['ml_um'] > ML_MID) == right else mirror_pose(pose)


def frame_key(pose, hemi):
    return (pose.summary()['ml_um'] > ML_MID) if hemi else pose.flip


def to_frame(pose, key, hemi):
    return on_side(pose, key) if hemi else in_frame(pose, key)


# ----------------------------------------------------------------------------- series steps
def series_deepslice(runs, env, indices, spacing_um, workdir):
    """DeepSlice on all sections, then propagate_angles / enforce_index_spacing; stores poses 'deepslice'
    (per-section prediction) and 'deepslice_series' (after the series post-processing)."""
    import cv2
    from .deepslice_step import (DeepSliceRunner, anchoring_row_to_list, build_input, section_to_input)
    from .quicknii import pose_from_anchoring
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    runner = DeepSliceRunner(env.threads)
    info = {}
    for run, n in zip(runs, indices):
        variant = 'mirrorfill' if run.sec.kind == 'hemi' else 'upright'
        im8, M = build_input(run.img01, run.sec.mask, run.sec.spacing_um_yx, variant, run.poses['search'])
        fn = workdir / f'section_{n:04d}.png'          # names DeepSlice will not parse (we set 'nr' ourselves)
        cv2.imwrite(str(fn), im8)
        info[fn.name] = (run, n, M, im8.shape, variant, str(fn))
    model = runner.model
    model.predict(image_list=[v[5] for v in info.values()], ensemble=True, section_numbers=False)
    df = model.predictions
    df['nr'] = [info[Path(f).name][1] for f in df['Filenames']]
    df = df.sort_values('nr').reset_index(drop=True)
    model.predictions = df
    raw = {Path(r['Filenames']).name: r.to_dict() for _, r in df.iterrows()}
    steps = []
    if len(df) >= 2:
        # DeepSlice 1.2.8's 'weighted_mean' indexes a 2-element weight list by depth for <= 2 sections
        # (IndexError); use the plain mean there (ABBA only propagates angles for > 2 slices)
        method = 'weighted_mean' if len(df) > 2 else 'mean'
        model.propagate_angles(method=method)
        steps.append(f'propagate_angles({method})')
        if spacing_um is not None or len(df) >= 3:
            thickness = spacing_um
            if spacing_um is not None:
                # DeepSlice spaces a given thickness as if indices grew rostrally (ABBA reverses the slices before
                # calling it); take the direction from DeepSlice's own per-section depths instead
                from DeepSlice.coord_post_processing.depth_estimation import calculate_brain_center_depths
                depths = np.asarray(calculate_brain_center_depths(model.predictions), float)
                nr = model.predictions['nr'].to_numpy(float)
                slope = fit_ap_line(nr, depths)['slope_theil_sen']
                thickness = float(spacing_um) if slope >= 0 else -float(spacing_um)
            model.enforce_index_spacing(section_thickness=thickness, suppress=True)
            steps.append(f'enforce_index_spacing({thickness if thickness is not None else "estimated"})')
    adj = {Path(r['Filenames']).name: r.to_dict() for _, r in model.predictions.iterrows()}
    model.save_predictions(str(workdir / 'deepslice_series'))
    for name, (run, n, M, shape, variant, _) in info.items():
        h, w = shape
        S = section_to_input(M, run.sec.spacing_um_yx)
        for key, rows in (('deepslice', raw), ('deepslice_series', adj)):
            row = rows[name]
            pose = pose_from_anchoring(anchoring_row_to_list(row), S, w, h, run.poses['search'].centre)
            pose.extra['source'] = f'{key}_{variant}'
            s = pose.summary()
            rec = {'variant': variant, 'input_png': str(workdir / name), 'input_size_wh': [w, h],
                   'section_px_to_input_px': M.tolist(), 'anchoring': anchoring_row_to_list(row),
                   'deepslice_version': runner.version, 'anisotropy': s['scale_x'] / s['scale_y'],
                   'series_steps': steps if key == 'deepslice_series' else []}
            add_deepslice_pose(run, env, pose, rec, key=key)
            if key == 'deepslice':
                run.ds_rec = rec
    return {'steps': steps, 'n': len(df)}


START_KEYS = ('seg_search', 'deepslice')        # per-section poses tried as in-plane starts of every series refit


def _series_trial(runs, env, indices, spacing_um, name, refs, hemi, ap_tol_frac):
    """One reference source for the series: common tilt (median pitch and yaw of `refs`), AP line over the indices,
    then pass 1: every section refitted with the segmentation objective (tilt fixed, ap0 within ap_tol of the
    line), starting from the reference pose and the section's other poses brought into the same frame and tilt."""
    from .dlstages import refit_series
    pitch = float(np.median([p.params['pitch'] for p in refs]))
    yaw = float(np.median([p.params['yaw'] for p in refs]))
    tilted = [with_tilt(p, pitch, yaw) for p in refs]
    f = plane_factor(pitch, yaw)
    line = fit_ap_line(indices, [p.params['ap0'] for p in tilted], spacing_um, f)
    step = abs(line['b']) if len(runs) > 1 else 0.0
    ap_tol = max(50.0, ap_tol_frac * step) if step else 150.0
    pass1, scores = [], []
    for run, n, ref in zip(runs, indices, tilted):
        ref.extra['source'] = name
        starts = [ref]
        for k in START_KEYS:
            if k in run.poses and k != name:
                q = with_tilt(to_frame(run.poses[k], frame_key(ref, hemi), hemi), pitch, yaw)
                q.extra['source'] = k
                starts.append(q)
        pose, s = refit_series(run, env, starts, line['a'] + line['b'] * n, ap_tol)
        pass1.append(pose)
        scores.append(s)
    return {'source': name, 'pitch': pitch, 'yaw': yaw, 'factor': f, 'line': line, 'ap_tol': ap_tol,
            'pass1': pass1, 'scores': scores, 'mean_score': float(np.mean(scores))}


def series_poses(runs, env, indices, spacing_um, ap_tol_frac=0.25):
    """One cutting angle and an AP line for the series; every section refitted with the segmentation objective.
    Reference sources for angle and line: the sections' segmentation searches, and DeepSlice's series poses when
    DeepSlice ran; the source whose pass-1 refits score higher on average is kept."""
    from .dlstages import refit_series
    hemi = runs[0].sec.kind == 'hemi'
    sources = {}
    if all('deepslice_series' in r.poses for r in runs):
        keys = [frame_key(r.poses['deepslice'], hemi) for r in runs]
        if len(set(keys)) > 1:
            # DeepSlice matched some sections as the mirror image and others not; its propagate_angles then
            # averages across the two frames. Use the per-section DeepSlice poses in one frame instead.
            k0 = max(set(keys), key=keys.count)
            sources['deepslice'] = [to_frame(r.poses['deepslice'], k0, hemi) for r in runs]
            for r in runs:
                r.warnings.append(f'series: DeepSlice matched {sum(k != k0 for k in keys)} of {len(keys)} sections '
                                  f'in the other mirror frame; its series post-processing was not used')
        else:
            sources['deepslice_series'] = [r.poses['deepslice_series'] for r in runs]
    keys = [frame_key(r.poses['seg_search'], hemi) for r in runs]
    k0 = max(set(keys), key=keys.count)
    sources['seg_search'] = [to_frame(r.poses['seg_search'], k0, hemi) for r in runs]
    trials = {nm: _series_trial(runs, env, indices, spacing_um, nm, refs, hemi, ap_tol_frac)
              for nm, refs in sources.items()}
    T = trials[max(trials, key=lambda k: trials[k]['mean_score'])]
    line, pass1 = T['line'], T['pass1']
    dev = [p.params['ap0'] - (line['a'] + line['b'] * n) for p, n in zip(pass1, indices)]
    # the refitted positions vote for the line: with a known spacing only its offset moves (median of the
    # deviations); otherwise slope and offset are refitted (Theil-Sen)
    if spacing_um is not None or len(runs) < 3:
        line2 = {**line, 'a': line['a'] + float(np.median(dev))}
    else:
        line2 = fit_ap_line(indices, [p.params['ap0'] for p in pass1], None, T['factor'])
    step2 = abs(line2['b']) if len(runs) > 1 else 0.0
    ap_tol2 = max(25.0, 0.1 * step2) if step2 else 50.0
    # pass 2: tight AP bound around the updated line, in-plane placement from pass 1
    for run, n, p1 in zip(runs, indices, pass1):
        target = line2['a'] + line2['b'] * n
        pose, s = refit_series(run, env, [p1], target, ap_tol2)
        pose.extra.update({'line_ap0_um': target, 'ap0_minus_line_um': pose.params['ap0'] - target,
                           'tilt_source': T['source'], 'start': p1.extra.get('start', '')})
        run.poses['series'] = pose
        log.info('%s (index %d): series pose AP %.0f um (segmentation search %.0f; plane offset %+.0f um from the '
                 'line), score %.4f, start %s', run.sec.name, n, pose.summary()['ap_um'],
                 run.poses['seg_search'].summary()['ap_um'], pose.params['ap0'] - target, s, pose.extra['start'])
    return {'tilt_and_line_from': T['source'], 'pitch_deg': float(np.degrees(T['pitch'])),
            'yaw_deg': float(np.degrees(T['yaw'])), 'ap_tol_um': T['ap_tol'], 'line': line,
            'pass1_deviation_um': dev, 'line_refitted': line2, 'ap_tol_pass2_um': ap_tol2,
            'sources': {nm: {'mean_score_pass1': t['mean_score'], 'scores_pass1': t['scores'],
                             'pitch_deg': float(np.degrees(t['pitch'])), 'yaw_deg': float(np.degrees(t['yaw'])),
                             'spacing_um': t['line']['spacing_um']} for nm, t in trials.items()}}


def register_series(images, out_dir, channel='DAPI', kind='whole', spacing_um=None, indices=None, pixel_um=None,
                    atlas_dir=None, threads=None, deepslice=True, baseline=False, measure='all', invert=False,
                    focus=True):
    """Register several sections of one brain with a shared cutting angle and positions along one line."""
    from .dlstages import stage_seg_search, stage_segment, stage_warp
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = Env.create(threads, atlas_dir)
    idx = parse_indices(images, indices)
    order = np.argsort(idx)
    images, idx = [images[i] for i in order], [idx[i] for i in order]
    from .readers import safe_name
    names = [safe_name(Path(str(p)).name.split('.')[0]) for p in images]
    if len(set(names)) != len(names):
        names = [f'{nm}_{n}' for nm, n in zip(names, idx)]
    runs = []
    for img, n, nm in zip(images, idx, names):
        run = stage_prepare(img, out / nm, env, channel, kind, pixel_um, measure, nm, invert, focus)
        stage_segment(run, env)
        stage_search(run, env)
        stage_seg_search(run, env)
        runs.append(run)
        log.info('series: %s (index %d) searched: AP %.0f um (segmentation search %.0f um)', nm, n,
                 run.poses['search'].summary()['ap_um'], run.poses['seg_search'].summary()['ap_um'])
    ds_info = None
    if deepslice:
        try:
            ds_info = series_deepslice(runs, env, idx, spacing_um, out / 'series_deepslice')
        except ImportError as e:
            for r in runs:
                r.warnings.append(f'DeepSlice not available ({e}); segmentation-search series only')
        except Exception as e:
            log.exception('series DeepSlice failed')
            for r in runs:
                r.warnings.append(f'DeepSlice failed: {e!r}; segmentation-search series only')
    ss = series_poses(runs, env, idx, spacing_um)
    summary = {'n_sections': len(runs), 'indices': idx, 'names': names, 'spacing_um_given': spacing_um,
               'series': ss, 'deepslice': ds_info, 'sections': []}
    reports = []
    for run, n in zip(runs, idx):
        # the deformable fit, labels and cut from the series pose (already refitted: no further pose change)
        stage_warp(run, env, starts=('series',), refine_kw={'series': {'free': ()}})
        if baseline:
            best = run.best
            stage_refine(run, env, [BASELINE])
            run.best = best
        run.extra_report['series'] = {'index': n, 'series_dir': str(out), 'tilt_and_line_from': ss['tilt_and_line_from'],
                                      'common_pitch_deg': ss['pitch_deg'], 'common_yaw_deg': ss['yaw_deg']}
        rep = stage_export(run, env)
        reports.append(rep)
        fin = rep['final']
        row = {'name': run.sec.name, 'index': n, 'chosen': fin.get('candidate'), 'ap_um': fin.get('ap_um'),
               'pitch_deg': fin.get('pitch_deg'), 'yaw_deg': fin.get('yaw_deg'), 'eta2': fin.get('eta2'),
               'dg_contrast': fin.get('dg_contrast'), 'outside_frac': fin.get('outside_frac'),
               'score': run.extra_report.get('warp', {}).get('score_final')}
        for key in ('search', 'seg_search', 'deepslice', 'series', 'deepslice_series'):
            if key in run.poses:
                row[f'ap_{key}_um'] = run.poses[key].summary()['ap_um']
        summary['sections'].append(row)
        drop_heavy(run)
        run.P = None
    _write_series_outputs(out, runs, reports, summary)
    summary['runtime_s'] = time.time() - t0
    write_json(out / 'series.json', summary)
    env.release()
    log.info('series of %d sections done in %.0fs: tilt and line from %s, spacing %.0f um, pitch %+.1f, yaw %+.1f -> %s',
             len(runs), time.time() - t0, ss['tilt_and_line_from'], ss['line_refitted']['spacing_um'], ss['pitch_deg'],
             ss['yaw_deg'], out)
    return summary


def _write_series_outputs(out, runs, reports, summary):
    import shutil
    import pandas as pd
    from .quicknii import write_quint_json, read_quint_json
    pd.DataFrame(summary['sections']).to_csv(out / 'series_summary.csv', index=False)
    qd = out / 'quicknii_series'
    qd.mkdir(exist_ok=True)
    slices, slices_abba = [], []
    for run, rep in zip(runs, reports):
        q = rep['quicknii']
        _, sl = read_quint_json(q['json'])
        _, sl_a = read_quint_json(q['abba_json'])
        n = rep['series']['index']
        shutil.copyfile(q['image'], qd / Path(q['image']).name)
        slices.append({**sl[0], 'nr': n})
        slices_abba.append({**sl_a[0], 'nr': n})
    write_quint_json(qd / 'series.json', slices)
    write_quint_json(qd / 'series_for_ABBA.json', slices_abba)
    _series_figure(out / 'series_qc.png', summary)


def _series_figure(path, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = summary['sections']
    idx = [r['index'] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, style, label in (('ap_search_um', 'o', 'search, independent'),
                              ('ap_seg_search_um', 'D', 'segmentation search, independent'),
                              ('ap_deepslice_um', 's', 'DeepSlice, independent'),
                              ('ap_series_um', '^', 'series pose (refitted)'), ('ap_deepslice_series_um', 'v', 'DeepSlice, series'),
                              ('ap_um', 'k+', 'final')):
        ys = [r.get(key) for r in rows]
        if all(y is None for y in ys):
            continue
        ax.plot([i for i, y in zip(idx, ys) if y is not None], [y for y in ys if y is not None], style,
                label=label, mfc='none' if style != 'k+' else None, ms=8 if style == 'k+' else 6)
    ax.set_xlabel('section index')
    ax.set_ylabel('CCF AP at the section centre (um)')
    ss = summary['series']
    ax.set_title(f"series: tilt and line from {ss['tilt_and_line_from']}, pitch {ss['pitch_deg']:+.1f}, "
                 f"yaw {ss['yaw_deg']:+.1f} deg, spacing {ss['line_refitted']['spacing_um']:.0f} um", fontsize=9)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)
