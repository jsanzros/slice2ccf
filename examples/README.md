# Examples

## The demo section

`demo_section_dapi.ome.tif` is a whole coronal section of an adult mouse brain.
- **Image:** DAPI only, block-averaged from a 0.69 um/px widefield scan to 3.45 um/px, 2203 x 3045 px
  (7.6 x 10.5 mm). OME-TIFF, 16-bit, deflate-compressed.
- **Metadata:** the OME header holds the pixel size and the channel name `DAPI`, so no option is needed for them.

```bash
slice2ccf atlas download                    # once: the Allen CCFv3 and the segmentation model
slice2ccf register demo_section_dapi.ome.tif --kind whole -o demo_out
```

**Expected** (`demo_out/report.json`):

| field | value |
|---|---|
| `final.ap_um` | 6959.5 on a GPU (P100), 7019.0 on the CPU |
| `final.bregma_ap_mm_approx` | -1.6 |
| `final.pitch_deg`, `final.yaw_deg` | 2.45 (GPU) / 4.37 (CPU), -0.69 / -0.38 |
| `warp.flag.flagged` | false |
| `timings_s.total_s` | 571 s on a P100 with 8 CPU threads; 1014 s on 16 CPU cores |

- **CPU vs GPU:** the two can end at slightly different poses, because the refinement can reach another optimum
  under last-bit differences.
- **Test tolerance:** the end-to-end test (`pytest -m e2e`) accepts the demo's AP within 50 um of the value for
  your device.

**Output folder:**

```
demo_out/
  labels.tif  ccf.tif  regions.csv  regions_qupath.geojson
  quicknii/  qc/  intermediate/  report.json  pose.json
```

- `qc/overview.png` draws the fitted atlas on the section; the figure at the top of the main README shows the same
  result.

## Many sections on a Slurm cluster

`slurm_register.sbatch` registers every image of a folder with a job array. Fill in the partition, the environment
and the atlas cache, then:

```bash
sbatch --array=0-3 slurm_register.sbatch /data/brain1 /results/brain1 whole
```

Hemisections and whole sections need separate runs (`--kind`).
