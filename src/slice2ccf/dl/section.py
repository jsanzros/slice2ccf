"""The section on the working grid: where the fitted labels are kept (docs/METHOD.md, step 6)."""
import numpy as np


def section_mask(labels, tissue):
    """The section on the working grid: the tissue mask and the fitted labels' footprint together, holes filled
    (ventricle lumens, tears), keeping only the connected pieces that hold both tissue-mask pixels and fitted labels.
    Dropped: dust and debris (no fitted labels) and specks the atlas was fitted onto outside the tissue mask.
    Without any fitted label, the tissue mask with its holes filled."""
    from scipy import ndimage as ndi
    have, tis = np.asarray(labels) > 0, np.asarray(tissue) > 0
    if not have.any():
        return ndi.binary_fill_holes(tis)
    pieces, n = ndi.label(ndi.binary_fill_holes(have | tis))
    both = np.intersect1d(np.unique(pieces[have]), np.unique(pieces[tis]))
    keep = np.zeros(n + 1, bool)
    keep[both if both.size else np.unique(pieces[have])] = True
    keep[0] = False
    return keep[pieces]
