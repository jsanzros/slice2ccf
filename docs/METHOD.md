# Method

**Coordinates.** CCF um in the Allen volume axis order (AP, DV, ML). A pose maps the section onto a CCF plane:
- an in-plane rotation, scale, shear, mirror and translation;
- a plane tilted by *pitch* (AP change along DV) and *yaw* (AP change along ML).

The whole map is affine, so it converts exactly to a QuickNII anchoring.

## Steps

1. **Image.** The file is read by the reader for its format (README, "Run"), from the coarsest pyramid
   level with pixels of at most 2.5 um.
   - The registration channel is area-averaged to ~10 um/px; a tissue mask comes from Otsu on the smoothed log
     intensity.
   - Other channels are kept at the same resolution for the region table.
   - A focus map (fine-detail energy relative to brightness, per 44 um block of the full-resolution image) flags
     blurred tiles. It is a QC measure only.
2. **Global search (eta^2).** Against the 25 um annotation, the search finds the AP position, both cutting angles
   and the in-plane placement (and the mirror state for hemisections).
   - Objective: eta^2 (the correlation ratio), the fraction of the section's intensity variance explained by Allen
     region membership under the pose. It includes the outline.
   - Stage 1 starts a short local fit every 200 um in AP x 12 in-plane rotations. Stage 2 runs bounded
     9-parameter fits from the 8 best distinct starts, with 5 tilt starts each; the 6 best are polished.
   - Deformation is bounded: isotropic scale 0.8-1.25, anisotropy and shear within 5%, tilts within 12 deg.
3. **DeepSlice** (Carey et al. 2023; the step ABBA automates), on the section rotated upright with the search's
   in-plane rotation.
   - For hemisections it runs on the hemisphere joined with its mirror image at the search's midline. ABBA offers
     the same mirroring by hand (*Mirror Slices*); slice2ccf places the midline automatically.
   - Its QuickNII anchoring becomes a second start pose. Its AP and angles are DeepSlice's own estimates, but its
     input depends on the search (rotation, midline), so it is not independent of it.
   - Optional (`pip install "slice2ccf[deepslice]"`), recommended for hemisections. DeepSlice runs on the CPU, so
     that the GPU memory stays with the segmentation stages.
4. **Segmentation** (`dl/`, `dlstages.py`). A 2D U-Net gives, for every pixel of the ~10 um registration channel,
   the probabilities of 36 classes:
   - DAPI-visible structures: the dentate gyrus granule, molecular and polymorph layers, the CA1-3 pyramidal layers,
     isocortex layers 1, 2/3, 4, 5, 6a and 6b, fiber tracts, ventricles, cell-dense nuclei;
   - plus context classes, so that every pixel has a class.

   The model was trained only on synthetic sections generated from the Allen CCFv3 volumes (random cutting planes,
   deformations, damage, DAPI-like intensities). The CA pyramidal layers, absent from the 2017 annotation, come from
   the Allen Nissl. The weights are downloaded once and checked against a pinned SHA256 (`dl/weights.py`). The
   derived atlas volumes are built once from the atlas cache (`<atlas dir>/dl/`, about 1.5 min).
5. **Search on the segmentation:** a global search of the cutting plane and in-plane placement that matches the
   atlas classes to the predicted classes. It gives a third start pose.
6. **Fit to the segmentation.**
   - **Refinement:** each start pose is refined (9 pose parameters) by maximising a class-weighted soft Dice
     between the atlas classes and the predicted probabilities. The score covers the predicted tissue plus a
     300 um rim outside it; background is weighted, so atlas spilling past the tissue edge costs.
   - **Local re-search:** the refinement moves pitch and yaw by at most 6 deg, so a re-search follows
     (`dl/warp2.local_research`, `dlstages.RESEARCH`).
     - Around each refined start, a grid is scored in one batch at 40 um: AP offsets of -1200 to 1200 um (200 um
       steps, at the section centre) x pitch and yaw offsets of -9 to 9 deg (3 deg steps), in-plane parameters
       kept.
     - The 4 best distinct grid poses are refined as well; the best refined score among all candidates wins.
   - **Deformable fit:** an in-plane affine and a smooth displacement field (cubic control grids at 320, 160 and
     80 um, bending and folding penalties), fitted with the same objective.
   - **Labels:** each pixel takes the Allen 2017 id covering most of it (3 x 3 sub-samples).
     - **Cut:** labels are cut at the predicted tissue (background probability < 0.5, holes filled, pieces under
       0.05 mm^2 dropped).
     - **Section:** labels are kept only on the section (`dl/section.section_mask`): the tissue mask and the
       fitted labels together, holes filled, keeping the connected pieces that hold both. This drops debris the
       atlas was fitted onto.
     - **Ventricles** (`dl/ventricles.py`): the fitted ventricles are made to follow the section's.
       - **Grown:** the atlas brain's ventricles are thin, and the smooth fit cannot open them to an older brain's
         size, so atlas regions end up on the lumen. A pixel takes the label of the nearest atlas ventricle pixel
         (VL, V3, AQ, V4, V4r, c) when the model's most probable class there is the ventricular system, the DAPI is
         dark (below), and it connects through such pixels to the atlas's own ventricle.
       - **Removed:** then atlas ventricle where the DAPI is not dark (a ventricle the fit shifted onto tissue)
         comes off, unless the dark lumen encloses it.
       - **Third ventricle:** near the CCF midline the V3 takes the shape of the dark cavity inside its bright
         ependymal lining, also where the model does not read the ventricular system (the hypothalamic V3's floor):
         solid dark pixels joined to the V3 lumen, and its edge half-way up to the lining where the model reads it.
       - **Pockets:** solid dark pixels the model reads as ventricle, behind a tuft of choroid plexus, are lumen too
         when the lumen reaches them across at most 100 um of the model's ventricle and they are no larger than the
         lumen piece that reaches them.
       - **Choroid plexus:** tissue with lumen on both sides, where the model reads the ventricular system or the
         atlas had ventricle or choroid plexus, takes the Allen label choroid plexus (chpl), as does the tissue it
         and the lumen enclose (the model reads parts of some tufts as tissue); atlas choroid plexus elsewhere
         comes off. What came off takes the label of the nearest pixel with a region.
       - **Dark** (`ventricle_dark`, on the smoothed log DAPI the tissue threshold uses): at or below the section's
         tissue threshold, with two extensions inside the fitted atlas:
         - `RIM_FRAC` = 0.5: a ventricle's rim and narrow slits look black but sit above the slide-background
           threshold, so pixels up to half-way from the threshold to the tissue median count when they join a pixel
           at or below it.
         - `VS_DIMMER` = 2: in some spatial-transcriptomics DAPI images the ventricles are about 3.7x dimmer than
           the tissue and never reach the slide-background threshold (Mica ventricles are about 12x dimmer and do),
           so where the model reads the ventricular system, 2x dimmer than the tissue median counts; without the
           model's reading, 2x dimmer would also mark 9-22% of the grey and white matter in those images.
       - **Third ventricle, pockets and choroid plexus** (`v3_cavity`, `pockets`, `choroid_plexus`):
         - `MIDLINE_UM` = 350: the tears of the Mica ventral diencephalon, which look like the V3's slit, lie
           450-1600 um from the midline; the V3 step never goes farther.
         - `SOLID_PX` = 2: the V3's cavity holds a 50 um disk of dark pixels; sparse tissue (Xenium), with dark gaps
           between the nuclei, does not.
         - `V3_REACH_PX` = 15: the cavity joins the V3 lumen within 150 um; the demo's V3 floor lies within 100 um.
         - The V3 takes no cortical layer (the interhemispheric fissure above the V3 carries the atlas's layer 1)
           and nothing above the atlas V3's dorsal end.
         - `V3_HALF` = 0.5, `V3_EDGE_PX` = 3, `LINING_PX` = 4: the dim band inside the lining is not dark; the edge
           sits half-way from the V3's floor up to the brightest pixel within 40 um, at most 30 um out, where the
           model reads the ventricular system (in sparse tissue the brightest pixel nearby is a stray nucleus).
         - `POCKET_SOLID_PX` = 1: a pocket holds a 30 um disk of dark pixels; 50 um would cut the demo's pocket off.
         - `PLEXUS_SPAN_UM` = 200: the widest plexus with lumen on both sides; the lumen on its sides holds a
           50 um disk (specks of atlas ventricle kept on the gaps of sparse tissue do not count).
         - `PLEXUS_DIRS` = 4: a tuft or strand inside the lumen has lumen on both sides in many directions; a bay
           in a ragged ventricle wall only along the wall, and the model's 1-3 px rim along each wall in none.
         - `PLEXUS_EDGE_PX` = 2: the plexus's edge where it joins the wall, through the model's ventricle.
         - `PLEXUS_GAP_PX` = 3: inside a thick tuft, pixels the edge does not reach join the plexus when they
           have plexus on both sides within 30 um; tissue the plexus and the lumen enclose joins it when it is no
           thicker than `PLEXUS_SPAN_UM`, whatever the model reads there.

       These steps decide where the lumen is. The lumen then carries no label in `labels.tif`: it names no
       ventricle, as a big hole (below) names nothing. The choroid plexus is tissue and keeps its label.
     - **Big holes** (`dl/holes.py`): where the section has no tissue (a tear, a hole from a brush or pipette tip,
       a gap between the hippocampus and the diencephalon), `labels.tif` stays empty. A big hole is a piece of
       dark DAPI (as above) where the model reads background or the ventricular system, inside the fitted labels
       and not ventricle lumen, that
       - `HOLE_SOLID_PX` = 2: holds a disk 50 um wide; thinner cracks stay labelled;
       - `HOLE_MIN_PX` = 150: covers at least 0.015 mm2;
       - `HOLE_DARK` = 0.14: is black: the 25th percentile of the DAPI in it sits at most 14% of the way from
         the slide's glass level (the median more than 150 um outside the section) to the tissue median.
         Sparse tissue that the model reads as background or ventricle (Xenium CA strata, for example) is
         dark between its nuclei, but its nuclei lift the 25th percentile above that;
       - `HOLE_EDGE_PX` = 2: plus the dark pixels within 20 um of it, whatever the model reads there, so the hole
         ends where the dark ends (the model reads the dim rim of some holes as tissue).

       `intermediate/ventricle_relabelled.tif` keeps what step 6 changed: 1 lumen the atlas did not have there
       (grown, the V3's cavity, a pocket), 2 atlas ventricle or choroid plexus on tissue (it took the nearest
       region's label), 3 choroid plexus the atlas did not have there, 4 big hole, 5 lumen the atlas had there.
       The lumen is 1 and 5, so its area stays measurable; 1, 4 and 5 carry no label. A ventricle slit that does
       not join the atlas ventricle (a V3 slit beside a misplaced atlas V3) is a big hole (4), so the lumen area
       from 1 and 5 leaves it out. `slice2ccf points` uses these labels too: a point on the lumen or in a big hole
       gets no region.
   - The settings (`dlstages.SETTINGS`) were chosen on synthetic sections only, by a rule fixed before a
     deployment-like benchmark.

## Devices and reproducibility

- **GPU:** the segmentation stages use a GPU when PyTorch sees one, otherwise the CPU.
- **Determinism:** on a GPU the run is deterministic. slice2ccf turns on PyTorch's deterministic kernels, so the
  output does not depend on what else the process registered before. This was tested on P100s.
- **CPU vs GPU:** the two can differ, because the refinement can reach a different optimum from the same start
  under last-bit differences. On one test hemisection the final AP was 6532 um on the CPU and 6486 um on the GPU.

## QC measures and warnings (`report.json`)

The QC measures describe the atlas fit, before the ventricle relabelling. `report.json` records the label
corrections under `labels`: fitted pixels dropped off the section, and pixels relabelled as ventricle.

- **Measures** (nuclear stains):
  - `dg_contrast`: dentate granule layer vs molecular + polymorph layers;
  - `l23_l1`: cortical layer 2/3 vs layer 1;
  - `vl_hole_frac`: lateral-ventricle label on tissue-free pixels;
  - `outside_frac`: tissue the atlas calls outside the brain;
  - `eta2`.
- **Check flag** (`warp.flag`, and a warning): the deformable fit's displacement p95 is above 200 um.
- **Other warnings:**
  - a second eta^2-search AP solution with nearly the same score;
  - DeepSlice and the eta^2 search disagreeing by more than 300 um;
  - an anisotropic DeepSlice fit;
  - more than 3% of the tissue outside the atlas;
  - more than 20% of the tissue out of focus.

## Before 0.2: elastix

Until slice2ccf 0.1 (2026-11-07), steps 4-6 were elastix refinement at 10 um from the search and DeepSlice poses:
- affine, then a B-spline on a 0.6 mm grid; a tissue-mask term and a bending penalty; label-mean or Nissl moving
  image;
- the candidate whose labels explained the most section intensity (eta^2) was kept.

On the 80-section benchmark that pipeline failed on 60 of 73 sections, and 7 crashed. elastix
remains only for `--baseline`: DeepSlice, then elastix with Nissl mutual information on a 0.5 mm B-spline grid, no
regularisation. That candidate is written for comparison and never chosen. ABBA's own defaults differ: affine at
40 um, then a B-spline at 20 um with 10 control points across the section.
