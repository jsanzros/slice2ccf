"""slice2ccf: automatic, headless registration of mouse coronal brain sections (DAPI) to the Allen CCFv3.

Start poses come from a label-based global search, DeepSlice and a search on the output of a DAPI segmentation
model; the atlas is then fitted to the segmented structures. Method: docs/METHOD.md.
"""
__version__ = "0.5.0"

from .pose import Pose  # noqa: E402,F401
