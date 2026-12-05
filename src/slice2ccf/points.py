"""Map points of a registered image (e.g. QuPath detection centroids) to CCF coordinates and regions."""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

X_COLS = ['x', 'X', 'Centroid X px', 'Centroid X µm', 'Centroid X um', 'centroid_x', 'Centroid_X']
Y_COLS = ['y', 'Y', 'Centroid Y px', 'Centroid Y µm', 'Centroid Y um', 'centroid_y', 'Centroid_Y']


def load_result(result_dir):
    import tifffile
    d = Path(result_dir)
    rep = json.loads((d / 'report.json').read_text())
    ccf = tifffile.imread(d / 'ccf.tif')
    return rep, ccf


def map_points(result_dir, x_full, y_full, atlas=None, structures=None):
    """Full-resolution pixel coordinates (QuPath convention, pixel j spans [j, j+1)) -> dict of arrays:
    ccf_ap_um, ccf_dv_um, ccf_ml_um, allen_id, hemisphere, in_section_grid, no_tissue (on the ventricle lumen or a big
    hole, which carry no label: allen_id 0)."""
    from .atlas import Atlas
    from .export import hemisphere
    rep, ccf = load_result(result_dir)
    sy, sx = rep['grid']['scale_full_per_px_yx']
    col = np.asarray(x_full, float) / sx - 0.5
    row = np.asarray(y_full, float) / sy - 0.5
    H, W = ccf.shape[1:]
    inside = (col >= -0.5) & (col <= W - 0.5) & (row >= -0.5) & (row <= H - 0.5)
    coords = np.vstack([row, col])
    ap, dv, ml = (ndi.map_coordinates(ccf[k], coords, order=1, mode='nearest') for k in range(3))
    atl = atlas or Atlas(rep['atlas']['dir'], 10)
    ids = atl.label_ids(ap, dv, ml)
    relab = Path(result_dir) / 'intermediate' / 'ventricle_relabelled.tif'
    no_tissue = np.zeros(np.shape(ids), bool)
    if relab.exists():          # points on ventricle-relabelled pixels take the relabelled id, as labels.tif does
        import tifffile
        r = np.clip(np.rint(row).astype(int), 0, H - 1)
        c = np.clip(np.rint(col).astype(int), 0, W - 1)
        code = tifffile.imread(relab)[r, c]
        hit = inside & (code > 0)
        if hit.any():
            ids = np.where(hit, tifffile.imread(Path(result_dir) / 'labels.tif')[r, c], ids)
        no_tissue = inside & np.isin(code, (1, 4, 5))   # lumen relabelled, big hole, lumen the atlas had
    return {'ccf_ap_um': ap, 'ccf_dv_um': dv, 'ccf_ml_um': ml, 'allen_id': ids,
            'hemisphere': hemisphere(ml), 'in_section_grid': inside, 'no_tissue': no_tissue}


def map_points_csv(result_dir, csv, output, x_col=None, y_col=None, units=None, sep=None):
    import pandas as pd
    from .atlas import load_structures
    sep = sep or ('\t' if str(csv).endswith(('.tsv', '.txt')) else ',')
    df = pd.read_csv(csv, sep=sep)
    x_col = x_col or next((c for c in X_COLS if c in df.columns), None)
    y_col = y_col or next((c for c in Y_COLS if c in df.columns), None)
    if x_col is None or y_col is None:
        raise ValueError(f'no x/y columns found; pass --x-col/--y-col (columns: {list(df.columns)[:12]})')
    rep, _ = load_result(result_dir)
    if units is None:
        units = 'um' if ('µm' in x_col or ' um' in x_col) else 'px'
    x, y = df[x_col].to_numpy(float), df[y_col].to_numpy(float)
    if units == 'um':
        py, px = rep['input']['full_pixel_um']
        x, y = x / px, y / py
    r = map_points(result_dir, x, y)
    st = load_structures(rep['atlas']['dir'])
    for k, v in r.items():
        df[k] = v
    df['acronym'] = [st.get(int(i), {}).get('acronym', '') if i else '' for i in r['allen_id']]
    df['region_name'] = [st.get(int(i), {}).get('name', '') if i else ('no tissue' if e else 'outside brain')
                         for i, e in zip(r['allen_id'], r['no_tissue'])]
    df.to_csv(output, index=False, sep=sep)
    return len(df)
