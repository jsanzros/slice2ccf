"""Outputs of a registered section: label/CCF maps, region table, QuPath GeoJSON, QuickNII/VisuAlign JSON,
QC figures."""
import json
import logging
from pathlib import Path

import numpy as np

from .pose import ML_MID
from .readers import safe_name

log = logging.getLogger(__name__)


def hemisphere(ccf_ml):
    """'L' / 'R' by the CCF ML axis: ML < 5.7 mm is 'L'. A convention: the atlas is left/right symmetric, so it
    cannot tell which real hemisphere a section is."""
    return np.where(ccf_ml < ML_MID, 'L', 'R')


# ----------------------------------------------------------------------------- tables
def region_table(lab, hemi, mask, channels, st, spacing_um_yx):
    """Every structure (each annotation label and all its ancestors) x hemisphere (L, R, both): area and
    mean intensity of each channel over the section tissue."""
    import pandas as pd
    sel = mask & (lab > 0)
    df = pd.DataFrame({'id': lab[sel].astype(np.int64), 'hemi': hemi[sel]})
    cols = []
    for nm, img in channels.items():
        c = f'mean_{nm}'
        df[c] = img[sel].astype(np.float64)
        cols.append(c)
    agg_spec = {'n': ('id', 'size')}
    agg_spec.update({c: (c, 'sum') for c in cols})
    leaf = df.groupby(['id', 'hemi']).agg(**agg_spec).reset_index()
    rows = []
    for vals in leaf[['id', 'hemi', 'n', *cols]].itertuples(index=False, name=None):
        sid, hh, n, sums = int(vals[0]), vals[1], vals[2], vals[3:]
        if sid not in st:
            log.warning('label %d not in the structure graph', sid)
            continue
        for anc in st[sid]['path']:
            rows.append((anc, hh, n, *sums, anc == sid))
    agg = pd.DataFrame(rows, columns=['id', 'hemi', 'n', *cols, 'is_leaf_label'])
    spec = {'n': ('n', 'sum'), 'is_annotation_label': ('is_leaf_label', 'any')}
    spec.update({c: (c, 'sum') for c in cols})
    agg = agg.groupby(['id', 'hemi']).agg(**spec).reset_index()
    both = agg.groupby('id').agg(**{k: (k, 'sum' if k != 'is_annotation_label' else 'any')
                                    for k in ['n', 'is_annotation_label', *cols]}).reset_index()
    both['hemi'] = 'both'
    agg = pd.concat([agg, both], ignore_index=True)
    px_mm2 = spacing_um_yx[0] * spacing_um_yx[1] / 1e6
    agg['area_mm2'] = agg.n * px_mm2
    for c in cols:
        agg[c] = agg[c] / agg.n
    for k in ('acronym', 'name', 'depth', 'parent', 'graph_order'):
        agg[k] = agg.id.map(lambda i: st[i][k])
    agg = agg.rename(columns={'n': 'n_px'})
    agg = agg.sort_values(['graph_order', 'hemi'])
    return agg[['id', 'acronym', 'name', 'depth', 'parent', 'hemi', 'area_mm2', *cols, 'n_px',
                'is_annotation_label', 'graph_order']].reset_index(drop=True)


# ----------------------------------------------------------------------------- QuPath GeoJSON
def polygons_for(mask_px, simplify=0.3):
    """Polygons (with holes) tracing pixel edges of a binary mask, in working-pixel units with pixel centres
    at integer coordinates (so pixel k spans [k - 0.5, k + 0.5]). Marching squares cuts every corner by 1/8 px^2."""
    from scipy import ndimage as ndi
    from shapely.geometry import Polygon
    from skimage import measure
    polys = []
    lab, n = ndi.label(mask_px)
    for i in range(1, n + 1):
        comp = lab == i
        if comp.sum() < 4:
            continue
        filled = ndi.binary_fill_holes(comp)
        cs = measure.find_contours(np.pad(filled, 1).astype(float), 0.5)
        if not cs:
            continue
        shell = max(cs, key=len) - 1
        holes = []
        hl, hn = ndi.label(filled & ~comp)
        for j in range(1, hn + 1):
            hm = hl == j
            if hm.sum() < 4:
                continue
            hc = measure.find_contours(np.pad(hm, 1).astype(float), 0.5)
            if hc:
                holes.append(max(hc, key=len) - 1)
        p = Polygon(shell[:, ::-1], [h[:, ::-1] for h in holes])
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty:
            polys.append(p.simplify(simplify) if simplify else p)
    return polys


def to_full_res(geom, scale_full_per_px_yx):
    """Working-pixel coordinates (pixel centres at integers) -> full-resolution image pixel coordinates with
    QuPath's convention (pixel j spans [j, j + 1)): X = sx * (x + 0.5)."""
    from shapely import affinity
    sy, sx = scale_full_per_px_yx
    return affinity.affine_transform(geom, [sx, 0, 0, sy, 0.5 * sx, 0.5 * sy])


def qupath_geojson(lab, hemi, st, scale_full_per_px_yx, min_px=4):
    """Leaf regions per hemisphere as locked QuPath annotations (FeatureCollection)."""
    from shapely.geometry import MultiPolygon, mapping
    feats = []
    for sid in np.unique(lab):
        sid = int(sid)
        if sid == 0 or sid not in st:
            continue
        for hh in ('L', 'R'):
            m = (lab == sid) & (hemi == hh)
            if m.sum() < min_px:
                continue
            polys = polygons_for(m)
            if not polys:
                continue
            geom = to_full_res(MultiPolygon(polys) if len(polys) > 1 else polys[0], scale_full_per_px_yx)
            c = st[sid]['color']
            rgb = [int(c[i:i + 2], 16) for i in (0, 2, 4)]
            feats.append({'type': 'Feature', 'geometry': mapping(geom),
                          'properties': {'objectType': 'annotation', 'name': f"{hh}: {st[sid]['acronym']}",
                                         'classification': {'name': st[sid]['acronym'], 'color': rgb},
                                         'isLocked': True}})
    return {'type': 'FeatureCollection', 'features': feats}


# ----------------------------------------------------------------------------- images
def save_tif(path, arr):
    import tifffile
    tifffile.imwrite(str(path), arr, compression='zlib')


def grey(im, mask, lo=1, hi=99.7):
    a, b = np.percentile(im[mask], [lo, hi])
    return np.clip((im - a) / max(b - a, 1e-9), 0, 1)


def boundaries(lab):
    from skimage import segmentation
    return segmentation.find_boundaries(lab, mode='inner') & (lab > 0)


def coarse_labels(lab, st, depth=4):
    lut = {}
    for sid in np.unique(lab):
        if sid == 0 or int(sid) not in st:
            lut[sid] = 0
            continue
        p = st[int(sid)]['path']
        lut[sid] = p[min(len(p) - 1, depth)]
    u, inv = np.unique(lab, return_inverse=True)
    return np.array([lut[x] for x in u])[inv].reshape(lab.shape)


STEP_TITLES_ELASTIX = ('pose only (plane + in-plane affine)', '+ elastix affine', '+ elastix B-spline')


def qc_figures(out_dir, name, section, lab, lab_lin, lab_aff, warped_nissl, hemi, st, extra_channels=(),
               title_extra='', step_titles=None):
    """overview.png (boundaries + acronyms), steps.png (the three registration steps, titled by `step_titles`;
    default: pose / elastix affine / elastix B-spline), atlas.png (section | warped Nissl | blend) and one boundary
    overlay per extra channel."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy import ndimage as ndi
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mask = section.mask
    H, W = lab.shape
    sp = section.spacing_um_yx
    px_mm2 = sp[0] * sp[1] / 1e6
    dg = grey(section.reg, mask)
    bnd = boundaries(lab)
    bnd_c = ndi.binary_dilation(boundaries(coarse_labels(lab, st)))
    fig_w = 16
    fig, ax = plt.subplots(figsize=(fig_w, fig_w * H / W))
    rgb = np.dstack([dg, dg, dg])
    rgb[bnd] = [1.0, 0.85, 0.2]
    rgb[bnd_c] = [0.1, 0.9, 1.0]
    ax.imshow(rgb, interpolation='nearest')
    for sid in np.unique(lab):
        if sid == 0 or int(sid) not in st:
            continue
        for hh in ('L', 'R'):
            yy, xx = np.nonzero((lab == sid) & (hemi == hh))
            if yy.size * px_mm2 < 0.08:
                continue
            k = np.argmin((yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2)
            ax.text(xx[k], yy[k], st[int(sid)]['acronym'], color='white', fontsize=6, ha='center', va='center',
                    bbox=dict(facecolor='black', alpha=0.35, pad=0.5, lw=0))
    ax.set_axis_off()
    ax.set_title(f'{name}: Allen CCFv3 boundaries on {section.reg_channel} (yellow = annotation labels, '
                 f'cyan = major divisions){title_extra}')
    fig.savefig(out_dir / 'overview.png', dpi=110, bbox_inches='tight')
    plt.close(fig)

    for ch in extra_channels:
        gg = grey(section.channels[ch], mask, 1, 99.5)
        fig, ax = plt.subplots(figsize=(fig_w, fig_w * H / W))
        rgb = np.dstack([gg, gg * 0.2, gg])
        rgb[bnd] = [0.9, 0.9, 0.9]
        ax.imshow(rgb, interpolation='nearest')
        ax.set_axis_off()
        ax.set_title(f'{name}: {ch} with atlas boundaries')
        fig.savefig(out_dir / f'channel_{safe_name(ch)}.png', dpi=110, bbox_inches='tight')
        plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(18, 6 * H / W + 0.6))
    ng = np.clip(warped_nissl / max(np.percentile(warped_nissl[mask], 99.5), 1e-6), 0, 1)
    axs[0].imshow(dg, cmap='gray')
    axs[0].set_title(f'section {section.reg_channel}')
    axs[1].imshow(ng, cmap='gray')
    axs[1].set_title('Allen Nissl, warped to the section')
    axs[2].imshow(np.dstack([ng, dg, ng]))
    axs[2].set_title('blend: atlas magenta, section green')
    for a in axs:
        a.set_axis_off()
    fig.savefig(out_dir / 'atlas.png', dpi=110, bbox_inches='tight')
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(21, 7 * H / W + 0.6))
    for a, L, ttl in zip(axs, (lab_lin, lab_aff, lab), step_titles or STEP_TITLES_ELASTIX):
        r = np.dstack([dg, dg, dg])
        r[boundaries(L)] = [1.0, 0.3, 0.2]
        a.imshow(r, interpolation='nearest')
        a.set_title(ttl)
        a.set_axis_off()
    fig.savefig(out_dir / 'steps.png', dpi=110, bbox_inches='tight')
    plt.close(fig)


def candidates_figure(path, section, cands, st):
    """One panel per candidate registration with its eta^2 and DG contrast."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dg = grey(section.reg, section.mask)
    H, W = dg.shape
    n = len(cands)
    fig, axs = plt.subplots(1, n, figsize=(6.5 * n, 6.5 * H / W + 0.8), squeeze=False)
    for a, c in zip(axs[0], cands):
        r = np.dstack([dg, dg, dg])
        r[boundaries(c['labels'])] = [1.0, 0.3, 0.2]
        a.imshow(r, interpolation='nearest')
        m = c['metrics']
        a.set_title(f"{c['tag']}{'  [chosen]' if c.get('chosen') else ''}\neta2 {m['eta2']:.3f}  DG {m['dg_contrast']:.2f}"
                    f"  outside {100 * m['outside_frac']:.1f}%", fontsize=10)
        a.set_axis_off()
    fig.savefig(path, dpi=90, bbox_inches='tight')
    plt.close(fig)


def write_json(path, obj):
    def default(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        if hasattr(o, 'to_dict'):
            return o.to_dict()
        raise TypeError(type(o))
    Path(path).write_text(json.dumps(obj, indent=1, default=default))
