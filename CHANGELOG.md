# Changelog

## 0.5.0 (2026-12-04)

First public release.

- Registers mouse coronal DAPI sections, whole or hemisections, to the Allen CCFv3 with no manual steps: a DAPI
  segmentation model, pose searches (with DeepSlice) and a deformable fit of the atlas to the segmented structures.
- Outputs the fitted Allen labels (`labels.tif`), CCF coordinates (`ccf.tif`), region tables, QuPath annotations,
  files for QuickNII / VisuAlign, ABBA and ABBA's QuPath extension, and QC figures.
- No label where there is no tissue: ventricle lumen, tears and big holes. The choroid plexus keeps its own label.
- Reads the major vendors' formats, and any other through Bio-Formats or OpenSlide.
