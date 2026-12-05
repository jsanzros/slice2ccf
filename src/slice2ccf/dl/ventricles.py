"""Fitted ventricle labels made to follow the ventricles the section shows (docs/METHOD.md, step 6).

The atlas brain has thin ventricles, and the smooth deformable fit cannot open them to the size of an older brain's
ventricles, so atlas regions (caudoputamen, fiber tracts, ...) end up drawn on the lumen; where the fit shifts a
ventricle, atlas ventricle ends up drawn on tissue. relabel_ventricles corrects both, in this order:
- grow (grow_ventricles): a pixel takes the label of the nearest atlas ventricle pixel when
  - the model's most probable class there is the ventricular system (VS);
  - the DAPI is dark (no nuclei; ventricle_dark);
  - it connects to the atlas's own ventricle through such pixels;
- remove: atlas ventricle where the DAPI is not dark comes off, unless the dark lumen encloses it (a bright speck
  inside an open ventricle stays lumen);
- third ventricle (v3_cavity): near the CCF midline the V3 takes the shape of the dark cavity inside its bright
  ependymal lining, also where the model does not read VS (the hypothalamic V3's floor, its dim edges);
- pockets: dark pixels the model reads as VS, behind a tuft of choroid plexus, are lumen too;
- choroid plexus (choroid_plexus): tissue with ventricle lumen on both sides, where the model reads VS or the atlas
  had ventricle or choroid plexus, is labelled choroid plexus (not the region drawn there), as
  is the tissue it and the lumen enclose; atlas choroid plexus elsewhere comes off;
- what came off (atlas ventricle or choroid plexus on tissue) takes the label of the nearest pixel with a region.
The grow step comes first: it needs the atlas ventricle for connectivity. Nothing else changes. These steps decide where
the lumen is; blank_lumen then takes its label off (labels.tif names no ventricle: the lumen, like a big hole of
dl/holes.py, has no tissue), and the codes keep where it was (1 relabelled, LUMEN_KEPT the atlas's own).

Dark (ventricle_dark) is read on the smoothed log DAPI that qc.raw_tissue thresholds, and has two parameters:
- RIM_FRAC: a ventricle's rim and narrow slits look black but sit above the slide-background threshold; pixels up to
  half-way from that threshold to the tissue median count as dark when they join a pixel at or below the threshold;
- VS_DIMMER: in some spatial-transcriptomics DAPI images the ventricles are about 3.7x dimmer than the tissue and
  never reach the slide threshold (Mica ventricles are about 12x dimmer and do); where the model reads VS, 2x dimmer
  than the tissue median counts as dark. On its own, 2x dimmer marks 9-22 % of the grey and white matter in those
  images (the nuclear texture), hence the model's VS.
The third ventricle, the pockets and the choroid plexus have their own (v3_cavity, pockets, choroid_plexus):
- MIDLINE_UM: the V3 step stays this close to the CCF midline; the tears of the Mica ventral diencephalon, which look
  like the V3's slit, lie 450-1600 um from it;
- SOLID_PX, POCKET_SOLID_PX, V3_REACH_PX: the V3's cavity, the pockets and the lumen on both sides of the choroid
  plexus are solid (sparse tissue, with dark gaps between the nuclei, is not; specks of atlas ventricle kept on such
  gaps do not count as lumen there); the V3's cavity joins the V3 lumen within a short reach;
- V3_HALF, V3_EDGE_PX, LINING_PX: the V3's edge sits half-way from its dark floor up to the bright ependymal lining,
  a few pixels out from the dark cavity, where the model reads VS (the dim band inside the lining is not dark, and the
  model's VS rim covers it; in sparse tissue the brightest pixel nearby is a stray nucleus, not a lining);
- PLEXUS_SPAN_UM, PLEXUS_DIRS, PLEXUS_EDGE_PX: the widest choroid plexus with lumen on both sides; in how many of 8
  directions a piece of it has lumen on both sides somewhere (a tuft or strand inside the lumen has it in many; a bay
  in a ragged ventricle wall only along the wall); and its edge where it joins the wall (lumen on one side only). The
  model's VS also covers a 1-3 px rim along each ventricle wall, with lumen on one side only, so the rim away from the
  plexus stays tissue. A pocket lies within half the span of the lumen, across the model's VS, and is no larger
  than the lumen piece that reaches it (a tear the model reads as VS is larger);
- PLEXUS_GAP_PX: inside a thick tuft, candidate pixels with plexus on both sides this close are plexus too (the edge
  step does not reach them); tissue that the plexus and the lumen enclose, no thicker than the span, is plexus
  whatever the model reads there (it floats in the ventricle: the model reads some tufts as tissue).
"""
import numpy as np
from scipy import ndimage as ndi

from ..pose import ML_MID
from ..qc import smoothed_log

# Allen 2017 lumen structures: VL, V3, AQ, V4, V4r, c (the subependymal zone and the choroid plexus are cellular)
LUMEN_IDS = (81, 129, 140, 145, 153, 164)
V3_ID = 129          # third ventricle
CHPL_ID = 108        # choroid plexus
CORTEX_CLASSES = ('L1', 'L2/3', 'L4', 'L5', 'L6a', 'L6b')   # model classes (dl/classes.py) the V3 step never takes
RIM_FRAC = 0.5       # dark rim: up to this fraction of the way from the tissue threshold to the tissue median
VS_DIMMER = 2.0      # model VS at least this many times dimmer than the tissue median is dark
MIDLINE_UM = 350.0   # the V3 step stays within this distance of the CCF midline
SOLID_PX = 2         # V3 cavity: dark pixels that a disk of this radius (pixels) inside the dark covers; plexus:
#                      lumen pieces that hold such a disk
V3_REACH_PX = 15     # V3 cavity: joined to the V3 lumen within this many pixels
POCKET_SOLID_PX = 1  # pockets: dark pixels that a disk of this radius (pixels) inside the dark covers
V3_HALF = 0.5        # V3 edge: up to this fraction of the way from the V3's floor to the lining nearby
V3_EDGE_PX = 3       # ... within this many pixels of the V3's dark cavity
LINING_PX = 4        # the lining nearby: the brightest smoothed log DAPI within this radius (pixels)
PLEXUS_SPAN_UM = 200.0   # choroid plexus: ventricle lumen on both sides within this span
PLEXUS_DIRS = 4          # ... in a piece with lumen on both sides along at least this many of 8 directions somewhere
PLEXUS_EDGE_PX = 2       # ... and its edge: candidate pixels within this many pixels of it
PLEXUS_GAP_PX = 3        # ... and candidate pixels with plexus on both sides within this many pixels
LUMEN_KEPT = 5           # code of the atlas's own lumen, kept by the steps above (blank_lumen)
_S8 = np.ones((3, 3), bool)


def blank_lumen(labels, code):
    """The ventricle lumen carries no label: every lumen pixel (LUMEN_IDS, the atlas's own and the relabelled) is
    set to 0; code (relabel_ventricles') marks the atlas's own lumen LUMEN_KEPT (the relabelled lumen is 1), so the
    lumen stays measurable from the codes. Returns (labels, code): new arrays."""
    lab = np.array(labels, copy=True)
    out = np.array(code, dtype=np.uint8, copy=True)
    lumen = np.isin(lab, LUMEN_IDS)
    out[lumen & (out == 0)] = LUMEN_KEPT
    lab[lumen] = 0
    return lab, out


def ventricle_dark(img10, labels, net_vs, threshold):
    """Dark (no nuclei) for the ventricle steps. img10: the registration channel; labels: fitted Allen ids (0 = none);
    net_vs: the model's most probable class is VS; threshold: the section's tissue threshold (on smoothed_log).
    A pixel inside the fitted atlas (labels, holes filled) is dark when
    - it is at or below RIM_FRAC of the way from the threshold to the tissue median, in an 8-connected piece of such
      pixels that holds a pixel at or below the threshold (a ventricle's dark core with its dim rim); or
    - the model reads VS there and it is at least VS_DIMMER times dimmer than the tissue median.
    Tissue: labelled pixels above the threshold. Returns a boolean mask."""
    sm = smoothed_log(img10)
    lab = np.asarray(labels)
    inside = ndi.binary_fill_holes(lab > 0)
    core = (sm <= threshold) & inside
    tissue = (lab > 0) & (sm > threshold)
    if not tissue.any():
        return core
    med = float(np.median(sm[tissue]))
    pieces, n = ndi.label((sm <= threshold + RIM_FRAC * (med - threshold)) & inside, structure=_S8)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(pieces[core])] = True
    keep[0] = False
    return keep[pieces] | (np.asarray(net_vs, bool) & inside & (sm <= med - np.log(VS_DIMMER)))


def grow_ventricles(labels, net_vs, dark):
    """labels: fitted Allen ids (0 = none); net_vs: the model's most probable class is VS; dark: no nuclei.
    Returns (labels with the grown pixels, boolean mask of the grown pixels)."""
    lab = np.asarray(labels)
    lumen = np.isin(lab, LUMEN_IDS)
    cand = np.asarray(net_vs, bool) & np.asarray(dark, bool) & (lab > 0) & ~lumen
    out = lab.copy()
    none = np.zeros(lab.shape, bool)
    if not cand.any() or not lumen.any():
        return out, none
    pieces, n = ndi.label(cand | lumen)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(pieces[lumen])] = True
    keep[0] = False
    grown = cand & keep[pieces]
    if not grown.any():
        return out, none
    _, (ri, ci) = ndi.distance_transform_edt(~lumen, return_indices=True)
    out[grown] = lab[ri[grown], ci[grown]]
    return out, grown


def _off_tissue(lumen, dark):
    """Atlas ventricle on tissue: lumen where the DAPI is not dark and the dark lumen does not enclose it."""
    return lumen & ~dark & ~ndi.binary_fill_holes(lumen & dark)


def shrink_ventricles(labels, dark, source=None):
    """Atlas ventricle (LUMEN_IDS) where the DAPI is not dark, and not enclosed by dark ventricle, takes the label of
    the nearest source pixel: by default a labelled pixel that is not ventricle; slice2ccf passes the pixels whose
    class is a region (not the ventricular system, so no 'root', subependymal zone or choroid plexus).
    Returns (labels, boolean mask of the removed pixels, (sy, sx): the source pixel of each, in row-major order)."""
    lab = np.asarray(labels)
    out = lab.copy()
    lumen = np.isin(lab, LUMEN_IDS)
    removed = _off_tissue(lumen, np.asarray(dark, bool))
    src = ((lab > 0) if source is None else np.asarray(source, bool)) & ~lumen
    if not removed.any() or not src.any():
        e = np.zeros(0, np.intp)
        return out, np.zeros(lab.shape, bool), (e, e)
    _, (ri, ci) = ndi.distance_transform_edt(~src, return_indices=True)
    sy, sx = ri[removed], ci[removed]
    out[removed] = lab[sy, sx]
    return out, removed, (sy, sx)


def _disk(r):
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return yy * yy + xx * xx <= r * r


def v3_cavity(labels, sm, dark, kept, net_vs, midline_um, dv_um, zone=None):
    """The third ventricle the section shows. labels: fitted Allen ids after the grow step; sm: smoothed log DAPI
    (qc.smoothed_log); dark: ventricle_dark; kept: the lumen after the remove rule; net_vs: the model reads VS;
    midline_um: distance from the CCF midline per pixel; dv_um: CCF dorsoventral coordinate per pixel (um, ventral
    larger); zone: the pixels the V3 may take (default all; slice2ccf passes those whose class is not a cortical
    layer: the interhemispheric fissure above the V3 carries the atlas's layer 1). Within MIDLINE_UM of the midline,
    not above the atlas V3's dorsal end, inside the fitted atlas, in the zone and off the other ventricles:
    1. the cavity: solid dark pixels (ventricle_dark opened with a disk of SOLID_PX) joined to the V3 lumen that
       the remove rule keeps within V3_REACH_PX, whatever the model reads there;
    2. the edge: pixels within V3_EDGE_PX of that V3, where the model reads VS, whose smoothed log DAPI is at most
       V3_HALF of the way from the V3's floor (the median over its connected piece) to the lining nearby (the
       brightest pixel within LINING_PX), where that lining is at least 2x brighter than the floor.
    Returns the boolean mask of the V3 lumen."""
    lab = np.asarray(labels)
    v3a = lab == V3_ID
    seed = np.asarray(kept, bool) & v3a
    if not seed.any():
        return seed
    dv = np.asarray(dv_um)
    near = ((np.asarray(midline_um) <= MIDLINE_UM) & ndi.binary_fill_holes(lab > 0) & ~(np.asarray(kept, bool) & ~v3a)
            & (dv >= dv[v3a].min()))
    if zone is not None:
        near &= np.asarray(zone, bool)
    cav = ndi.binary_opening(np.asarray(dark, bool), structure=_disk(SOLID_PX)) & near
    v3 = ndi.binary_dilation(seed, structure=_S8, iterations=V3_REACH_PX, mask=seed | cav)
    yy, xx = np.nonzero(v3)                          # the edge, on a crop around the V3
    m = V3_EDGE_PX + LINING_PX + 1
    sl = (slice(max(0, yy.min() - m), yy.max() + m + 1), slice(max(0, xx.min() - m), xx.max() + m + 1))
    s, v = np.asarray(sm, np.float32)[sl], v3[sl]
    pc, k = ndi.label(v, structure=_S8)
    floor = np.zeros(k + 1, np.float32)
    floor[1:] = ndi.median(s, pc, np.arange(1, k + 1))
    _, (ri, ci) = ndi.distance_transform_edt(~v, return_indices=True)
    f = floor[pc[ri, ci]]
    crest = ndi.maximum_filter(s, footprint=_disk(LINING_PX))
    edge = near[sl] & np.asarray(net_vs, bool)[sl] & (crest - f >= np.log(2.0)) & (s <= f + V3_HALF * (crest - f))
    out = v3.copy()
    out[sl] = ndi.binary_dilation(v, structure=_S8, iterations=V3_EDGE_PX, mask=v | edge)
    return out


def _shift(m, dy, dx):
    """out[y, x] = m[y + dy, x + dx], False off the image."""
    out = np.zeros(m.shape, bool)
    H, W = m.shape
    if abs(dy) >= H or abs(dx) >= W:
        return out
    ys, yd = (slice(dy, H), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, H))
    xs, xd = (slice(dx, W), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, W))
    out[yd, xd] = m[ys, xs]
    return out


def between(mask, half):
    """For each pixel, in how many of 8 directions (0, 22.5, ... 157.5 degrees) it has a mask pixel on both sides
    within `half` pixels (uint8, 0-8; mask pixels inside a piece of the mask count too)."""
    m = np.asarray(mask, bool)
    out = np.zeros(m.shape, np.uint8)
    if not m.any():
        return out
    yy, xx = np.nonzero(m)                           # a pixel between two mask pixels lies in their bounding box
    sl = (slice(yy.min(), yy.max() + 1), slice(xx.min(), xx.max() + 1))
    c = m[sl]
    o = np.zeros(c.shape, np.uint8)
    for a in np.arange(8) * np.pi / 8:
        steps = {(int(round(t * np.sin(a))), int(round(t * np.cos(a)))) for t in range(1, half + 1)}
        fwd = np.zeros(c.shape, bool)
        bwd = np.zeros(c.shape, bool)
        for dy, dx in steps:
            fwd |= _shift(c, dy, dx)
            bwd |= _shift(c, -dy, -dx)
        o += fwd & bwd
    out[sl] = o
    return out


def _half_span(px_um):
    return max(1, int(round(PLEXUS_SPAN_UM / 2.0 / float(px_um))))


def pockets(lumen, dark, net_vs, labelled, px_um):
    """Solid dark pixels (ventricle_dark opened with a disk of POCKET_SOLID_PX) where the model reads VS (8-connected
    pieces, labelled, not lumen) next to the lumen or reached from it across at most half of PLEXUS_SPAN_UM of pixels
    where the model reads VS (a tuft of choroid plexus), when the piece is no larger than the largest lumen piece that
    reaches it. Returns a boolean mask."""
    lumen = np.asarray(lumen, bool)
    vs = np.asarray(net_vs, bool) & np.asarray(labelled, bool)
    cand = ndi.binary_opening(np.asarray(dark, bool), structure=_disk(POCKET_SOLID_PX)) & vs & ~lumen
    if not cand.any() or not lumen.any():
        return np.zeros(lumen.shape, bool)
    lp, m = ndi.label(lumen, structure=_S8)
    size = np.bincount(lp.ravel())
    size[0] = 0
    rank = np.zeros(m + 1, np.int64)                 # lumen pieces ranked by size: larger pieces rank higher
    rank[np.argsort(size[1:], kind='stable') + 1] = np.arange(1, m + 1)
    size_of_rank = np.zeros(m + 1, np.int64)
    size_of_rank[rank[1:]] = size[1:]
    ids = rank[lp]
    bridge = vs & ~cand & ~lumen
    for _ in range(_half_span(px_um)):
        ids = np.where(bridge & (ids == 0), ndi.grey_dilation(ids, footprint=_S8), ids)
    comp, n = ndi.label(cand, structure=_S8)
    best = np.zeros(n + 1, np.int64)
    best[1:] = ndi.maximum(ndi.grey_dilation(ids, footprint=_S8), comp, np.arange(1, n + 1))
    ok = (best > 0) & (np.bincount(comp.ravel(), minlength=n + 1) <= size_of_rank[best])
    ok[0] = False
    return ok[comp]


def _enclosed(plexus, lumen, tissue, half):
    """Tissue pieces (8-connected) that the plexus and the lumen enclose, touching the plexus, with no pixel farther
    than `half` pixels from them."""
    pl = plexus | lumen
    enc = ndi.binary_fill_holes(pl) & tissue & ~pl
    pieces, n = ndi.label(enc, structure=_S8)
    if n == 0:
        return enc
    keep = np.zeros(n + 1, bool)
    keep[np.unique(pieces[ndi.binary_dilation(plexus, structure=_S8) & enc])] = True
    far = np.zeros(n + 1)
    far[1:] = ndi.maximum(ndi.distance_transform_edt(~pl), pieces, np.arange(1, n + 1))
    keep &= far <= half
    keep[0] = False
    return keep[pieces]


def choroid_plexus(lumen, cand, px_um, tissue=None):
    """Choroid plexus: candidate pixels, not lumen, with ventricle lumen on both sides within PLEXUS_SPAN_UM along at
    least one of 8 directions (between; lumen pieces that hold a disk of SOLID_PX), in 8-connected pieces that
    somewhere have it along at least PLEXUS_DIRS directions, plus the candidate pixels within PLEXUS_EDGE_PX of them
    (through candidates: where the plexus joins the wall) and those with plexus on both sides within PLEXUS_GAP_PX
    (inside a thick tuft). cand: where the model reads VS, atlas ventricle that came off tissue, or atlas choroid
    plexus. tissue (labelled pixels; optional): its pieces that the plexus and the lumen enclose, touching the plexus,
    no thicker than PLEXUS_SPAN_UM, are plexus too. Returns a boolean mask."""
    lumen = np.asarray(lumen, bool)
    cand = np.asarray(cand, bool) & ~lumen
    lp, n = ndi.label(lumen, structure=_S8)
    solid = np.zeros(n + 1, bool)
    solid[np.unique(lp[ndi.binary_opening(lumen, structure=_disk(SOLID_PX))])] = True
    solid[0] = False
    nd = between(solid[lp], _half_span(px_um))
    pl = (nd > 0) & cand
    pieces, n = ndi.label(pl, structure=_S8)
    if n == 0:
        return pl
    most = np.zeros(n + 1, np.int64)
    most[1:] = ndi.maximum(nd, pieces, np.arange(1, n + 1))
    keep = most >= PLEXUS_DIRS
    keep[0] = False
    pl = keep[pieces]
    if not pl.any():
        return pl
    pl = ndi.binary_dilation(pl, structure=_S8, iterations=PLEXUS_EDGE_PX, mask=cand)
    pl |= cand & (between(pl, PLEXUS_GAP_PX) > 0)
    if tissue is not None:
        pl |= _enclosed(pl, lumen, np.asarray(tissue, bool), _half_span(px_um))
    return pl


def relabel_ventricles(labels, net_vs, dark, source=None, sm=None, ccf=None, px_um=10.0, v3_zone=None):
    """The steps of the module docstring. labels: fitted Allen ids (0 = none); net_vs: the model's most probable class
    is VS; dark: ventricle_dark; source: the pixels whose label a pixel that came off may take (default: labelled
    pixels; slice2ccf passes those whose class is a region, so no 'root', subependymal zone or choroid plexus);
    sm, ccf: smoothed log DAPI and the fitted CCF coordinates (3, H, W: AP, DV, ML in um) for the V3 step (skipped
    when None); px_um: pixel size (um) for the choroid plexus and the pockets; v3_zone: the pixels the V3 step may
    take (v3_cavity's zone).
    Returns (labels, code, (sy, sx)): code (uint8) 1 = lumen the atlas did not have there (grown, the V3's cavity, or a
    pocket), 2 = atlas ventricle or choroid plexus that came off tissue, 3 = choroid plexus the atlas did not have
    there; (sy, sx): the source pixel of each code-2 pixel, in row-major order."""
    lab0 = np.asarray(labels)
    net_vs = np.asarray(net_vs, bool)
    dark = np.asarray(dark, bool)
    out, _ = grow_ventricles(lab0, net_vs, dark)
    lumen = np.isin(out, LUMEN_IDS)
    off = _off_tissue(lumen, dark)
    lum = lumen & ~off
    if sm is not None and ccf is not None:
        v3 = v3_cavity(out, sm, dark, lum, net_vs, np.abs(np.asarray(ccf[2]) - ML_MID), ccf[1], v3_zone)
        out[v3] = V3_ID
        lum |= v3
    pk = pockets(lum, dark, net_vs, lab0 > 0, px_um)
    if pk.any():
        _, (ri, ci) = ndi.distance_transform_edt(~lum, return_indices=True)
        out[pk] = out[ri[pk], ci[pk]]
        lum |= pk
    chpl0 = lab0 == CHPL_ID
    plexus = choroid_plexus(lum, (net_vs | off | chpl0) & (lab0 > 0), px_um, tissue=lab0 > 0)
    out[plexus] = CHPL_ID
    take = (off | chpl0) & ~lum & ~plexus
    src = ((lab0 > 0) if source is None else np.asarray(source, bool)) & ~(lumen | lum | plexus | chpl0)
    if take.any() and src.any():
        _, (ri, ci) = ndi.distance_transform_edt(~src, return_indices=True)
        sy, sx = ri[take], ci[take]
        out[take] = out[sy, sx]
    else:
        take = np.zeros(lab0.shape, bool)
        sy = sx = np.zeros(0, np.intp)
    code = np.zeros(lab0.shape, np.uint8)
    code[np.isin(out, LUMEN_IDS) & ~np.isin(lab0, LUMEN_IDS)] = 1
    code[take] = 2
    code[plexus & ~chpl0] = 3
    return out, code, (sy, sx)
