# Checking and correcting results in other tools

Every result folder holds files for QuPath, QuickNII/VisuAlign and ABBA. None of these steps needs QuPath or Java
to be installed for slice2ccf itself.

## QuPath, without extensions

- Import `regions_qupath.geojson` on the original image (*File > Import objects from file*): leaf regions per
  hemisphere, as locked annotations in full-resolution pixel coordinates, exact.
- `slice2ccf points <result dir> detections.csv -o detections_ccf.csv` adds CCF coordinates, the Allen region and
  the hemisphere to exported detections (centroids in pixels or um). A point on a pixel the ventricle step
  relabelled (docs/METHOD.md, step 6: choroid plexus, or the region next to a misplaced ventricle) gets that
  label, as in `labels.tif`; a point on the ventricle lumen or in a big hole gets none (region name
  "no tissue"). `labels.tif` and every table and export made from it name no ventricle. The ventricle area is
  in `intermediate/ventricle_relabelled.tif` (codes 1 and 5); a ventricle slit that does not join the atlas
  ventricle counts as a big hole (4) there, not as lumen.

## QuPath with ABBA's extension (qupath-extension-abba 0.5)

```bash
slice2ccf qupath-abba <result dir> <QuPath project> [--entry <ID or name>]
```

It writes the files that ABBA's *export to QuPath* writes for that image. The extension's *Load Atlas Annotations*
(split by hemisphere or not) and its script `Compute_cell_centroid_atlas_coordinates.groovy` then work as after an
ABBA export.

**Files written:**
- `data/<entry ID>/ABBA-RoiSet-<atlas>.zip`:
  - one region per structure id (each annotation label of the section and all its ancestors), plus `Left` and
    `Right`;
  - each region made of the exact pixels of `labels.tif` (see below).
- `data/<entry ID>/ABBA-Transform-<atlas>.json`: atlas (mm) -> image pixels.
  - It holds the final pose, the affine part of the deformation, and the rest of it as a chain of thin-plate
    splines (often one).
  - Landmarks lie every 300 um (`--tps-spacing-um`). Extra landmarks are added wherever the extension's own
    inverse would miss `ccf.tif` by more than 1 um on a tissue pixel.
  - There are as many splines as it takes for that inverse to converge everywhere.
- `<atlas>-Ontology.json` next to `project.qpproj` (the Allen ontology, as ABBA writes it), if absent.

**Notes:**
- `<atlas>` is ABBA's legacy Allen atlas name, `Adult Mouse Brain - Allen Brain Atlas V3p1`. Its coordinates are
  CCF um / 1000, with X = AP, Y = DV and Z = ML; Z < 5.7 mm is "Left", as in slice2ccf.
- **Which entry:** the one whose image is the registered file, else one with the same file name.
- **Safety:** the command stops if QuPath records another image size. It replaces existing ABBA files only with
  `--overwrite`.
- **Record:** the measured transform error goes to `qupath_abba.json` in the result folder.

**Checked with QuPath 0.7.0, Bio-Formats and the extension's own code, run headless on a test section:**
- QuPath reads the CZI on the same pixel grid as slice2ccf.
- The extension's pixel -> atlas transform matches `ccf.tif`: median 0.19 um, max 0.98 um on 20,000 pixels
  (segmentation pipeline, two splines), 0.43 ms per point.
- The ontology equals ABBA's own.

**Regions survive QuPath's import.**
- **The problem:** QuPath 0.5-0.7 converts ImageJ ROIs through `java.awt.geom.Area`, and that conversion drops
  pieces of complex outlines. ABBA's own RoiSet for one test section lost area in 81 of 218 regions.
- **The fix:** slice2ccf writes each region as horizontal slabs of exact pixel rectangles, kept 0.012 px apart.
- **Result:** after *Load Atlas Annotations*, every region of three test sections kept at least 99.88% of its
  `labels.tif` area (median 99.93%), split or not.
- **Costs:**
  - The gaps cost 0.08% of the area at 0.69 um/px, and more for coarser images.
  - The pieces are blocky at the 10 um working grid. For smooth outlines, import `regions_qupath.geojson`.

## QuickNII / VisuAlign

- Open `quicknii/<name>.json` in VisuAlign.
- **Markers:** the anchoring is the final pose, and the VisuAlign markers (one per 0.5 mm of tissue) approximate
  the deformable fit. VisuAlign interpolates markers piecewise-linearly, so the approximation is coarser than
  `ccf.tif`.
- **Error:** the error per section is in `report.json` (`quicknii.markers_error_um`).
- Save, then quantify with Nutil or PyNutil.

## ABBA

- *Import > ABBA - Import QuickNII Project* with `quicknii/<name>_for_ABBA.json` creates an ABBA slice at the
  final pose.
- **One-voxel shift:** the file shifts the anchoring by one QuickNII voxel, because ABBA converts QuickNII
  coordinates with 528/320 where QuickNII uses 527/319.
- **Check with ABBA 0.25.0 (run headless, on a test hemisection):**
  - ABBA set the same slicing angles.
  - Its pixel -> atlas map matched the final pose up to a constant 17 um shift, mostly in DV.
  - The plain QuickNII file landed 48 um off.
- **Approximate only:** ABBA's import depends on the image geometry, not just on the anchoring. The same
  registration with the image padded by 40/20 px landed 0.5 mm off; at twice the resolution, several mm off. Check
  the slice in ABBA after importing.
- **What carries over:** only the linear part (ABBA ignores VisuAlign markers). ABBA works on the exported PNG,
  not on your original image.
