"""Big holes: where the section has no tissue, no label (dl/holes.py)."""
import numpy as np
from scipy import ndimage as ndi

from slice2ccf.dl import holes as HO
from slice2ccf.dl.ventricles import CHPL_ID, ventricle_dark

VL, CP = 81, 672
THR = 5.0                      # tissue threshold on log(1 + DAPI): tissue 1000 (6.9), glass 20 (3.0)


def scene():
    img = np.full((140, 140), 20.0, np.float32)          # the slide's glass
    lab = np.zeros(img.shape, np.uint32)
    img[20:120, 20:120] = 1000.0                          # the section, fitted labels everywhere (gaps filled)
    lab[20:120, 20:120] = CP
    empty = np.zeros(img.shape, bool)                     # the model reads background or VS
    vs = np.zeros(img.shape, bool)
    img[40:60, 40:60] = 20.0                              # a hole, 20 x 20 px, black as the glass
    empty[40:60, 40:60] = True
    lab[40:60, 64:66] = CHPL_ID                           # choroid plexus beside it
    img[70:73, 30:110] = 20.0                             # a crack, 3 px wide
    empty[70:73, 30:110] = True
    img[40:60, 80:100] = 250.0                            # sparse tissue the model reads as VS: dark, not black
    empty[40:60, 80:100] = vs[40:60, 80:100] = True
    img[90:110, 40:60] = 20.0                             # a ventricle's lumen
    lab[90:110, 40:60] = VL
    empty[90:110, 40:60] = vs[90:110, 40:60] = True
    return img, lab, empty, vs


def test_black_hole_is_emptied_crack_dim_tissue_lumen_and_plexus_are_not():
    img, lab, empty, vs = scene()
    holes, edge = HO.big_holes(lab, empty, ventricle_dark(img, lab, vs, THR), img, THR)
    assert holes[40:60, 40:60].all() and (holes & ~edge).sum() == 400
    lab2 = np.where(holes, 0, lab)
    assert not lab2[40:60, 40:60].any()                                # no label in the hole
    assert (lab2[70:73, 30:110] == CP).all()                           # the crack stays labelled
    assert (lab2[40:60, 80:100] == CP).all()                           # dim tissue too
    assert (lab2[90:110, 40:60] == VL).all()                           # lumen: never a hole
    assert (lab2[40:60, 64:66] == CHPL_ID).all()                       # the plexus stays


def test_darkness_is_measured_from_the_glass_level():
    img, lab, empty, vs = scene()
    assert HO.glass_level(img, lab) == 20.0 and HO.tissue_median(img, lab, THR) == 1000.0
    black = HO.darker_than(0.14)
    assert black(np.full(100, 20.0 + 0.13 * 980), 20.0, 1000.0)
    assert not black(np.full(100, 20.0 + 0.15 * 980), 20.0, 1000.0)
    assert not black(np.full(100, 5.0), 20.0, 10.0)                          # no tissue above the glass
    img[40:60, 40:60] = 1000.0                                               # tissue where the hole was
    empty[40:60, 40:60] = False
    img[40:52, 40:52] = 20.0                                                 # a black 12 x 12 px hole: 144 px,
    empty[40:52, 40:52] = True                                               # fewer than HOLE_MIN_PX
    assert not HO.big_holes(lab, empty, ventricle_dark(img, lab, vs, THR), img, THR)[0].any()


def test_hole_edge_takes_the_dark_rim_the_model_reads_as_tissue():
    img, lab, empty, vs = scene()
    dark = ventricle_dark(img, lab, vs, THR)
    holes, edge = HO.big_holes(lab, empty, dark, img, THR)
    core = holes & ~edge
    assert core[40:60, 40:60].all() and core.sum() == 400              # the black hole the model reads as empty
    assert edge.any() and dark[edge].all() and not empty[edge].any()    # its dark rim, which it reads as tissue
    near = ndi.binary_dilation(core, structure=np.ones((3, 3), bool), iterations=HO.HOLE_EDGE_PX)
    assert not (holes & ~near).any()                                    # no farther than HOLE_EDGE_PX
