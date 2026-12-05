"""Quality measures of a registration.

eta2          fraction of section-intensity variance (tissue + 300 um background rim) explained by the atlas
              labels. Region-agnostic, so it is used to choose between candidate registrations.
dg_contrast   mean intensity in the DG granule layer (DG-sg) / mean in DG molecular + polymorph layers.
              The granule layer is ~60 um thick, so a misplaced boundary mixes the two and the ratio falls.
l23_l1        mean intensity in isocortex layer 2/3 / mean in layer 1 (cell-sparse), over all areas.
vl_hole_frac  fraction of pixels labelled lateral ventricle that are tissue-free in the section (ventricles
              are holes, so higher means the ventricle label sits on the real hole).
outside_frac  fraction of section tissue that the atlas calls outside the brain.
The anatomical measures assume a nuclear stain (DAPI/Hoechst/Nissl) and test thin, high-contrast
boundaries; they are not a full accuracy measure.
"""
import numpy as np
from scipy import ndimage as ndi


def nmi(a, b, bins=32, smooth=0.0):
    """Normalised mutual information (H(a)+H(b))/H(a,b) for values in [0, 1]."""
    ai = np.clip((a * bins).astype(np.int32), 0, bins - 1)
    bi = np.clip((b * bins).astype(np.int32), 0, bins - 1)
    h = np.bincount(ai * bins + bi, minlength=bins * bins).reshape(bins, bins).astype(np.float64)
    if smooth:
        h = ndi.gaussian_filter(h, smooth)
    p = h / h.sum()
    pa, pb = p.sum(1), p.sum(0)

    def H(q):
        q = q[q > 0]
        return -(q * np.log(q)).sum()

    return float((H(pa) + H(pb)) / H(p.ravel()))


def eta2(lab, img, region):
    g = lab[region].astype(np.int64)
    v = img[region].astype(np.float64)
    u, inv = np.unique(g, return_inverse=True)
    n = np.bincount(inv)
    sg = np.bincount(inv, weights=v)
    ss_tot = (v ** 2).sum() - v.sum() ** 2 / v.size
    return float(((sg ** 2 / n).sum() - v.sum() ** 2 / v.size) / ss_tot)


def id_sets(st):
    by_acr = {v['acronym']: k for k, v in st.items()}
    desc = lambda root: {k for k, v in st.items() if root in v['path']}
    iso_ids = desc(by_acr['Isocortex'])
    l1 = {k for k in iso_ids if st[k]['name'].endswith('layer 1')}
    l23 = {k for k in iso_ids if st[k]['name'].endswith('layer 2/3')}
    return {'DG-sg': {by_acr['DG-sg']}, 'DG-mo/po': {by_acr['DG-mo'], by_acr['DG-po']}, 'L1': l1, 'L2/3': l23,
            'VL': desc(by_acr['VL'])}


def smoothed_log(img10):
    """The registration channel as the tissue threshold sees it: log(1 + DAPI), Gaussian sigma 1 px."""
    return ndi.gaussian_filter(np.log1p(np.maximum(img10, 0)), 1)


def raw_tissue(img10, threshold):
    """Tissue without hole filling (ventricles and cracks stay holes)."""
    return smoothed_log(img10) > threshold


def anatomical(lab, img10, tissue_raw, mask, sets):
    """DG and cortical-layer contrasts, ventricle-on-hole and outside fractions (see module docstring)."""
    m = {}

    def mean_in(ids):
        sel = np.isin(lab, list(ids))
        return (float(img10[sel].mean()) if sel.sum() > 20 else np.nan), int(sel.sum())

    sg, nsg = mean_in(sets['DG-sg'])
    mo, nmo = mean_in(sets['DG-mo/po'])
    l23, n23 = mean_in(sets['L2/3'])
    l1, n1 = mean_in(sets['L1'])
    m['dg_contrast'] = sg / mo if nsg and nmo else float('nan')
    m['l23_l1'] = l23 / l1 if n23 and n1 else float('nan')
    vl = np.isin(lab, list(sets['VL']))
    m['vl_hole_frac'] = float((~tissue_raw[vl]).mean()) if vl.sum() > 20 else float('nan')
    m['outside_frac'] = float((lab[mask] == 0).mean())
    m['n_px_DG-sg'], m['n_px_L1'] = nsg, n1
    return m


def all_metrics(lab, section, img01, sets):
    """eta2 + anatomical measures for a label image on the section's working grid."""
    region = ndi.binary_dilation(section.mask, iterations=30)
    tissue = raw_tissue(section.reg, section.mask_threshold)
    out = {'eta2': eta2(lab, img01, region)}
    out.update(anatomical(lab, section.reg, tissue, section.mask, sets))
    return out
