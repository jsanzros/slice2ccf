"""Fitted ventricle labels that follow the section's ventricles (dl/ventricles.py)."""
import numpy as np

from slice2ccf.dl.ventricles import LUMEN_IDS, relabel_ventricles

VL, V3, CP, FT = 81, 129, 672, 1009


def scene():
    lab = np.full((40, 60), CP, np.uint32)
    lab[:, 50:] = FT
    lab[10:30, 20:22] = VL                       # the atlas's thin lateral ventricle
    lab[35:40, 0:3] = 0                          # no fitted label here
    net_vs = np.zeros(lab.shape, bool)
    net_vs[8:32, 16:28] = True                   # the lumen the model sees: much wider than the atlas's
    net_vs[2:6, 40:46] = True                    # a dark crack the model calls ventricle, away from any ventricle
    net_vs[30:34, 52:56] = True                  # model ventricle on bright tissue
    net_vs[36:40, 0:3] = True                    # model ventricle without a fitted label
    dark = np.zeros(lab.shape, bool)
    dark[8:32, 16:28] = True
    dark[2:6, 40:46] = True
    dark[36:40, 0:3] = True
    return lab, net_vs, dark


def test_lumen_pixels_take_the_nearest_atlas_ventricle_label():
    lab, net_vs, dark = scene()
    out, code, _ = relabel_ventricles(lab, net_vs, dark)
    relab = code == 1
    assert not (code == 2).any()                 # the atlas ventricle lies on dark DAPI: nothing removed
    want = net_vs & dark & (lab > 0)
    want[2:6, 40:46] = False                     # not connected to the atlas's ventricle
    want &= ~np.isin(lab, LUMEN_IDS)
    assert (relab == want).all()
    assert (out[relab] == VL).all()
    assert (out[~relab] == lab[~relab]).all()    # nothing else changes
    assert (out[30:34, 52:56] == FT).all() and (out[2:6, 40:46] == CP).all() and (out[36:40, 0:3] == 0).all()


def test_nearest_of_two_ventricles_and_no_ventricle():
    lab, net_vs, dark = scene()
    lab[10:30, 26:28] = V3                       # a second atlas ventricle at the right edge of the lumen
    out, code, _ = relabel_ventricles(lab, net_vs, dark)
    assert (out[15, 23] == VL) and (out[15, 25] == V3)
    lab[np.isin(lab, LUMEN_IDS)] = CP            # no atlas ventricle in the section: nothing to connect to
    out, code, _ = relabel_ventricles(lab, net_vs, dark)
    assert not code.any() and (out == lab).all()


def test_atlas_ventricle_on_tissue_takes_the_nearest_region():
    lab = np.full((30, 40), CP, np.uint32)
    lab[:, 30:] = FT
    lab[:, 26:30] = VL                           # atlas ventricle the fit shifted onto tissue: bright DAPI
    dark = np.zeros(lab.shape, bool)
    out, code, (sy, sx) = relabel_ventricles(lab, np.zeros(lab.shape, bool), dark)
    assert (code[:, 26:30] == 2).all() and (code == 2).sum() == 120 and sy.size == 120
    assert (out[:, 26:28] == CP).all() and (out[:, 28:30] == FT).all()
    keep = code == 0
    assert (out[keep] == lab[keep]).all() and not np.isin(out, LUMEN_IDS).any()
    lab[:, 25] = 997                             # unassigned 'root' voxels next to it
    out, code, _ = relabel_ventricles(lab, np.zeros(lab.shape, bool), dark)
    assert (out[:, 26] == 997).all()             # by default any labelled non-ventricle pixel
    out, code, _ = relabel_ventricles(lab, np.zeros(lab.shape, bool), dark, source=(lab != 997) & (lab > 0))
    assert (out[:, 26] == CP).all()              # with a source mask, only regions


def test_bright_speck_inside_dark_lumen_stays_lumen():
    lab = np.full((30, 40), CP, np.uint32)
    lab[5:25, 10:30] = VL                        # a large atlas ventricle
    dark = np.zeros(lab.shape, bool)
    dark[5:25, 10:28] = True                     # the section's lumen: dark except along the right edge
    dark[14:16, 18:20] = False                   # a bright speck (choroid plexus) inside the dark lumen
    out, code, _ = relabel_ventricles(lab, np.zeros(lab.shape, bool), dark)
    assert (out[14:16, 18:20] == VL).all() and (code[14:16, 18:20] == 0).all()
    assert (out[5:25, 28:30] == CP).all() and (code[5:25, 28:30] == 2).all()
    assert (out[dark] == VL).all()


def test_ventricle_dark_rim_and_model_ventricle():
    """Dark: a ventricle at slide-background level with its dim rim, and model ventricle 2x dimmer than the tissue
    (some spatial-transcriptomics images: about 3.7x dimmer, never at the slide-background level); not a dim patch
    away from any dark core, nor a dim area the model does not call ventricle."""
    from slice2ccf.dl.ventricles import RIM_FRAC, VS_DIMMER, ventricle_dark
    lab = np.full((120, 120), CP, np.uint32)
    lab[:, :8] = 0                                 # slide background left of the section
    img = np.full(lab.shape, np.exp(7.0), np.float32)
    img[:, :8] = np.exp(3.0)
    img[20:40, 20:40] = np.exp(3.0)               # Mica-like ventricle: dark as the slide background
    img[16:44, 16:20] = np.exp(5.0)               # its dim rim, above the threshold
    img[70:90, 20:40] = np.exp(5.0)               # an equally dim patch with no dark core
    img[20:40, 70:90] = np.exp(7.0 - 1.31)        # a ventricle about 3.7x dimmer than the tissue
    img[70:90, 70:90] = np.exp(7.0 - 1.31)        # the same, where the model does not read ventricle
    net_vs = np.zeros(lab.shape, bool)
    net_vs[18:42, 68:92] = True
    thr = 4.0
    dark = ventricle_dark(img, lab, net_vs, thr)
    assert RIM_FRAC == 0.5 and VS_DIMMER == 2.0
    assert dark[22:38, 22:38].all() and dark[18:42, 17:19].all()       # core and the rim joined to it
    assert not dark[72:88, 22:38].any()                                # dim patch with no dark core
    assert dark[22:38, 72:88].all() and not dark[72:88, 72:88].any()   # model ventricle only
    assert not dark[50:60, 50:110].any() and not dark[:, :8].any()     # tissue; outside the fitted atlas


def v3_scene():
    """A hypothalamic V3 seen dorsal up: a narrow slit on the CCF midline that widens into a dark floor, inside a
    bright lining; the model reads VS on the slit only; a tear 500 um off the midline; the fitted V3 is a thin strip."""
    H, W = 60, 120
    sm = np.full((H, W), 7.0, np.float32)            # tissue (smoothed log DAPI)
    lab = np.full((H, W), 1097, np.uint32)           # hypothalamus
    mid = np.abs(np.arange(W)[None, :] - 60.0).repeat(H, 0) * 10.0     # um from the midline, 10 um pixels
    dv = np.arange(H)[:, None].repeat(W, 1) * 10.0 + 5000.0             # ventral down
    sm[10:40, 57:64] = 8.0                           # the bright lining of the slit
    sm[11:40, 58:63] = 6.2                           # the dim band inside it (not dark)
    sm[11:40, 59:62] = 5.0                           # the slit's dark lumen
    sm[38:50, 48:73] = 8.0                           # the lining of the floor
    sm[39:49, 49:72] = 5.0                           # the dark floor
    sm[20:45, 108:113] = 5.0                         # a dark tear 500 um off the midline
    lab[11:49, 60] = 129                             # the fitted V3: a thin strip
    net_vs = np.zeros((H, W), bool)
    net_vs[11:40, 58:63] = True                      # the model's VS: the slit with its dim band
    net_vs[20:45, 108:113] = True                    # ... and the tear
    dark = sm <= 5.5
    ccf = np.stack([np.full((H, W), 7000.0), dv, mid + 5700.0])
    return lab, sm, dark, net_vs, ccf


def test_v3_takes_the_dark_cavity_inside_its_lining():
    from slice2ccf.dl.ventricles import V3_ID
    lab, sm, dark, net_vs, ccf = v3_scene()
    out, code, _ = relabel_ventricles(lab, net_vs, dark, sm=sm, ccf=ccf)
    v3 = out == V3_ID
    assert v3[41:47, 51:70].all()                    # the dark floor, where the model does not read VS
    assert v3[12:38, 58:63].all()                    # the slit with its dim band (the model's VS rim)
    assert not v3[:, :48].any() and not v3[:, 73:].any()   # not past the lining
    assert not v3[20:45, 108:113].any() and (out[20:45, 108:113] == 1097).all()   # the tear stays tissue
    assert (code[v3 & (lab != V3_ID)] == 1).all()
    out0, _, _ = relabel_ventricles(lab, net_vs, dark)       # without the CCF coordinates: no V3 step
    assert not (out0 == V3_ID)[41:47, 51:57].any()


def test_v3_step_stays_off_cortex_and_above_the_v3():
    from slice2ccf.dl.ventricles import V3_ID
    lab, sm, dark, net_vs, ccf = v3_scene()
    zone = np.ones(lab.shape, bool)
    zone[44:, :] = False                             # say the floor carried cortical labels
    out, _, _ = relabel_ventricles(lab, net_vs, dark, sm=sm, ccf=ccf, v3_zone=zone)
    assert not (out == V3_ID)[44:49, 49:59].any()
    sm2 = sm.copy()
    sm2[0:11, 55:66] = 5.0                           # dark above the atlas V3's dorsal end, joined to the slit
    out, _, _ = relabel_ventricles(lab, net_vs, sm2 <= 5.5, sm=sm2, ccf=ccf)
    assert not (out == V3_ID)[0:9, :].any()


def test_choroid_plexus_inside_the_lumen_not_the_wall_rim():
    from slice2ccf.dl.ventricles import CHPL_ID
    lab = np.full((60, 60), CP, np.uint32)
    lab[10:50, 10:50] = VL                           # the atlas ventricle
    lab[2:6, 52:56] = CHPL_ID                        # atlas choroid plexus drawn on tissue
    dark = np.zeros(lab.shape, bool)
    dark[10:50, 10:50] = True                        # the lumen the section shows
    dark[28:32, 12:44] = False                       # a strand of choroid plexus across it, attached at one end
    dark[10:50, 10:12] = False                       # the wall's bright edge (model VS rim)
    net_vs = np.zeros(lab.shape, bool)
    net_vs[8:52, 8:52] = True                        # the model's VS: the lumen, the strand, a rim along the wall
    out, code, (sy, sx) = relabel_ventricles(lab, net_vs, dark)
    assert (out[28:32, 20:42] == CHPL_ID).all() and (code[28:32, 20:42] == 3).all()
    assert not (out[8:52, 8:10] == CHPL_ID).any()    # the rim along the wall stays tissue
    assert (out[2:6, 52:56] == CP).all() and (code[2:6, 52:56] == 2).all()   # atlas plexus on tissue comes off
    lab2 = lab.copy()
    lab2[28:32, 12:44] = CP                          # the atlas has caudoputamen on the strand
    net_vs2 = net_vs.copy()
    net_vs2[29:31, 30:32] = False                    # and the model reads tissue inside it
    out2, code2, _ = relabel_ventricles(lab2, net_vs2, dark)
    assert (out2[28:32, 20:42] == CHPL_ID).all() and (code2[28:32, 20:42] == 3).all()
    assert not (out2[8:52, 8:10] == CHPL_ID).any()


def test_choroid_plexus_takes_the_tissue_it_encloses():
    from slice2ccf.dl.ventricles import choroid_plexus
    lumen = np.zeros((60, 60), bool)
    lumen[10:50, 10:50] = True
    tuft = np.zeros(lumen.shape, bool)
    tuft[23:37, 23:37] = True                        # a thick tuft floating in the lumen (140 um)
    lumen &= ~tuft
    cand = tuft.copy()
    cand[28:32, 28:32] = False                       # the model reads tissue at its middle
    assert not choroid_plexus(lumen, cand, 10.0)[28:32, 28:32].any()   # candidates only, unless tissue is given
    pl = choroid_plexus(lumen, cand, 10.0, tissue=~lumen)
    assert pl[tuft].all() and not pl[~tuft].any()    # the whole tuft; never the tissue around the ventricle



def test_blank_lumen_takes_the_ventricle_ids_off_and_keeps_where_the_lumen_was():
    from slice2ccf.dl.ventricles import LUMEN_KEPT, blank_lumen
    lab, net_vs, dark = scene()
    out, code, _ = relabel_ventricles(lab, net_vs, dark)
    lab2, code2 = blank_lumen(out, code)
    lumen = np.isin(out, LUMEN_IDS)
    assert lumen.any() and not np.isin(lab2, LUMEN_IDS).any()           # no ventricle named in labels.tif
    assert not lab2[lumen].any() and (lab2[~lumen] == out[~lumen]).all()
    assert (np.isin(code2, (1, LUMEN_KEPT)) == lumen).all()             # where the lumen was, from the codes
    assert (code2[lumen & (code == 0)] == LUMEN_KEPT).all() and (code2[~lumen] == code[~lumen]).all()


def test_pocket_behind_plexus_is_lumen_a_tear_is_not():
    from slice2ccf.dl.ventricles import pockets
    lumen = np.zeros((80, 80), bool)
    lumen[10:40, 10:40] = True                       # the open lumen
    dark = lumen.copy()
    dark[44:50, 14:22] = True                        # a pocket behind a tuft of plexus (rows 40-43)
    dark[44:79, 44:79] = True                        # a big dark tear the model reads as VS, 5 px away
    net_vs = np.zeros(lumen.shape, bool)
    net_vs[8:52, 8:42] = True
    net_vs[40:79, 40:79] = True
    got = pockets(lumen, dark, net_vs, np.ones(lumen.shape, bool), 10.0)
    assert got[45:49, 15:21].all() and got[44:50, 14:22].sum() >= 44   # (the opening trims its corners)
    assert not got[44:79, 44:79].any()               # larger than the lumen piece that reaches it
