# slice2ccf

Registers mouse coronal brain sections stained with DAPI to the Allen Mouse Brain Atlas (CCFv3) automatically.
No manual alignment, no Fiji or QuPath needed.

![Three coronal sections: DAPI and the fitted Allen atlas](docs/images/overview.png)
*Three coronal sections from anterior to posterior (bregma about -1.1, -1.6 and -2.4 mm): the DAPI image (the only input) and the fitted Allen atlas, every structure. The first is a hemisection, the second the demo section. Dust outside the section is blanked.*

## Install

```bash
pip install torch                       # pick your build at https://pytorch.org/get-started/locally/
pip install "slice2ccf[deepslice] @ git+https://github.com/jsanzros/slice2ccf"
slice2ccf atlas download                # once: Allen atlas (2.3 GB) and model (63 MB)
```

Older Linux clusters (glibc 2.17): see [docs/INSTALL.md](docs/INSTALL.md).

## Run

```bash
curl -LO https://github.com/jsanzros/slice2ccf/raw/main/examples/demo_section_dapi.ome.tif
slice2ccf register demo_section_dapi.ome.tif -o demo_out      # then open demo_out/qc/overview.png
```

```bash
slice2ccf info my_section.czi                                 # channels and pixel size
slice2ccf register my_section.czi -c DAPI -o out/s1           # one section
slice2ccf register *.nd2 -c DAPI -o out/                      # several sections, one folder each
slice2ccf register half.tif -c 0 -k hemi --pixel-size 0.65 -o out/h1   # one hemisphere; pixel size in µm
slice2ccf register-series s1.czi s2.czi s3.czi --spacing-um 120 -o out/brain1   # sections of one brain (experimental)
```

`-c` picks the DAPI channel by name or number. `-k hemi` is for half sections (default: whole).

Built-in readers: TIFF / OME-TIFF, Zeiss `.czi`, Leica `.lif` `.lof` `.scn`, Nikon `.nd2`, Olympus `.oib` `.oif`,
Hamamatsu `.ndpi`, Aperio `.svs`, Akoya `.qptiff`. Other formats: `pip install "slice2ccf[bioformats]"` (needs
Java) or `"slice2ccf[openslide]"` (3DHistech `.mrxs`). `slice2ccf convert` writes any of them as OME-TIFF.

## Outputs

| file | what it is |
|---|---|
| `labels.tif` | Allen region of every pixel (10 µm grid); no label where there is no tissue (ventricles, tears, holes) |
| `ccf.tif` | CCF coordinates (AP, DV, ML in µm) of every pixel |
| `regions.csv` | area and mean intensity of every region, per hemisphere and channel |
| `regions_qupath.geojson` | the regions as QuPath annotations |
| `quicknii/` | files to check or adjust in QuickNII / VisuAlign, or to import into ABBA |
| `qc/` | figures to check the result |

`slice2ccf points` maps cell coordinates (for example QuPath detections) to Allen regions. More in [docs/](docs/).

## Cite

Please cite this repository and the Allen Mouse Brain Common Coordinate Framework (Wang et al., Cell 2020),
and DeepSlice (Carey et al., Nature Communications 2023) if you use it.

MIT licence. The Allen atlas, and the model trained on it, are also under the Allen Institute's terms of use.
