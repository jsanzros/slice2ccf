"""The section on the working grid (dl/section.py): where the fitted labels are kept."""
import numpy as np

from slice2ccf.dl.section import section_mask


def test_section_mask():
    """The section: the tissue mask and the fitted labels, holes filled, the connected pieces holding both."""
    labels = np.zeros((60, 80), np.uint32)
    labels[10:50, 10:40] = 315                         # the fitted atlas on the section
    labels[20:30, 60:70] = 315                         # a detached piece of the section, also fitted
    labels[30:35, 15:20] = 0                           # a lumen the fitted labels leave open
    tissue = labels > 0
    labels[52:56, 60:66] = 315                         # a speck the atlas was fitted onto, outside the tissue mask
    tissue[2:5, 70:74] = True                          # debris in the tissue mask, no fitted label
    s = section_mask(labels, tissue)
    assert s[30:35, 15:20].all() and s[20:30, 60:70].all() and s[10:50, 10:40].all()
    assert not s[52:56, 60:66].any() and not s[2:5, 70:74].any()
