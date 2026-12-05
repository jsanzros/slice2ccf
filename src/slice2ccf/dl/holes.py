"""Big holes: where the section has no tissue, nothing is labelled (docs/METHOD.md, step 6).

The fitted labels cover every gap the section encloses (warp2.cut_mask fills them), so thin cracks stay labelled. A
big hole (a tear, a hole made by a brush or a pipette tip, a gap between the hippocampus and the diencephalon) is
emptied in labels.tif, whatever the atlas or the ventricle steps gave it.
After the ventricle step (dl/ventricles.py), a big hole is an 8-connected piece of
- dark DAPI (ventricles.ventricle_dark) where the model's most probable class is background or the ventricular system
  (VS), inside the fitted labels (holes filled), not ventricle lumen,
that
- HOLE_SOLID_PX: holds a disk of this radius (at least 5 px = 50 um wide); a thin crack does not, and stays filled;
- HOLE_MIN_PX: has at least this many pixels;
- is black (is_black; default darker_than(HOLE_DARK)): the 25th percentile of the registration channel in the piece
  sits at most HOLE_DARK of the way from the slide's glass level (glass_level) to the tissue median (tissue_median).
  Sparse tissue that the model reads as background (Xenium CA strata, layer 1, piriform cortex) or as VS (strata and
  bands along the ventral edge in other spatial-transcriptomics images) is dark between its nuclei, but its nuclei
  lift the 25th percentile: on the 51 re-registered sections and four examples, judged holes reach 0.13 and judged
  sparse tissue starts at 0.14, with no piece of 150 px or more between 0.143 and 0.172;
plus its edge: HOLE_EDGE_PX, the dark pixels (inside the fitted labels, not lumen) within this many pixels of the piece
(8-connected dilation), whatever the model reads there, so the hole ends where the dark ends, not at a coloured rim
(the model reads the dim rim of some holes as tissue); never pixels that are not dark.
"""
import numpy as np
from scipy import ndimage as ndi

from ..qc import smoothed_log
from .ventricles import LUMEN_IDS, _disk

HOLE_SOLID_PX = 2      # a big hole holds a disk of this radius (pixels)
HOLE_MIN_PX = 150      # ... has at least this many pixels (0.015 mm2 at 10 um)
HOLE_DARK = 0.14       # ... and its 25th percentile is at most this far from the glass level to the tissue median
HOLE_EDGE_PX = 2       # ... plus the dark pixels within this many pixels of it
GLASS_PX = 15          # the glass level: the median more than this many pixels outside the fitted labels
_S8 = np.ones((3, 3), bool)


def tissue_median(img10, labels, threshold):
    """Median registration channel on the section's tissue: labelled pixels above the tissue threshold (on
    qc.smoothed_log, as ventricles.ventricle_dark), not ventricle lumen."""
    lab = np.asarray(labels)
    tis = (lab > 0) & (smoothed_log(img10) > threshold) & ~np.isin(lab, LUMEN_IDS)
    return float(np.median(np.asarray(img10)[tis])) if tis.any() else 0.0


def glass_level(img10, labels):
    """The slide's glass level: the median registration channel more than GLASS_PX pixels (4-connected steps) outside
    the fitted labels with their holes filled; 0 when the section leaves no such pixel."""
    far = ~ndi.binary_dilation(ndi.binary_fill_holes(np.asarray(labels) > 0), iterations=GLASS_PX)
    return float(np.median(np.asarray(img10)[far])) if far.any() else 0.0


def darker_than(frac=HOLE_DARK):
    """Darkness test: (25th percentile in the piece - glass) / (tissue - glass) <= frac."""
    def is_black(values, glass, tissue):
        return tissue > glass and (float(np.percentile(values, 25)) - glass) / (tissue - glass) <= frac
    is_black.rule = (f'(25th percentile of the registration channel in the piece - glass level) / (tissue median - '
                     f'glass level) <= {frac}')
    return is_black


def big_holes(labels, model_empty, dark, img10, threshold, is_black=None):
    """The big holes of the module docstring (boolean mask). labels: fitted Allen ids after the ventricle step (0 =
    none); model_empty: the model's most probable class is background or VS; dark: ventricles.ventricle_dark on these
    labels; img10: the registration channel; threshold: the section's tissue threshold (on qc.smoothed_log);
    is_black: (registration-channel values in the piece, glass level, tissue median) -> bool; default darker_than().
    Returns (holes, edge): boolean masks, edge (in holes) the pixels the HOLE_EDGE_PX step added."""
    lab = np.asarray(labels)
    img = np.asarray(img10)
    lumen = np.isin(lab, LUMEN_IDS)
    dark = np.asarray(dark, bool) & ndi.binary_fill_holes(lab > 0) & ~lumen
    cand = dark & np.asarray(model_empty, bool)
    pieces, n = ndi.label(cand, structure=_S8)
    if n == 0:
        return cand, cand.copy()
    keep = np.zeros(n + 1, bool)
    keep[np.unique(pieces[ndi.binary_opening(cand, structure=_disk(HOLE_SOLID_PX))])] = True
    keep &= np.bincount(pieces.ravel(), minlength=n + 1) >= HOLE_MIN_PX
    keep[0] = False
    if keep.any():
        is_black = is_black or darker_than()
        glass, tissue = glass_level(img, lab), tissue_median(img, lab, threshold)
        for i, sl in enumerate(ndi.find_objects(pieces), start=1):
            if keep[i]:
                keep[i] = bool(is_black(img[sl][pieces[sl] == i], glass, tissue))
    core = keep[pieces]
    if not core.any() or not HOLE_EDGE_PX:
        return core, np.zeros(core.shape, bool)
    holes = (ndi.binary_dilation(core, structure=_S8, iterations=HOLE_EDGE_PX) & dark) | core
    return holes, holes & ~core
