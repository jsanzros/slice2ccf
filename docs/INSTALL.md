# Installing slice2ccf

## The usual way

```bash
pip install torch                       # the build for your system and GPU: https://pytorch.org/get-started/locally/
pip install "slice2ccf[deepslice] @ git+https://github.com/jsanzros/slice2ccf"
slice2ccf atlas download                # once: the Allen atlas (2.3 GB, MD5-checked) and the model (63 MB, SHA256-checked)
```

- **Python and GPU:** Python 3.12 or newer. A GPU is used when PyTorch sees one; otherwise the CPU (on 16 cores,
  9 to 17 minutes per section).
- **Disk and memory:** about 13 GB of disk for the atlas cache and derived volumes, and about 10 GB of RAM for a
  whole section.
- **Cache location:** the atlas cache is `$SLICE2CCF_ATLAS_DIR` (default: the user cache folder). `slice2ccf atlas
  info` prints it, together with the model's folder and URL; on a machine without internet, copy the model file
  there.
- **DeepSlice** (`[deepslice]`, which brings TensorFlow) gives a second start pose, which matters most for
  hemisections. Without it, run with `--no-deepslice`.
- **Bio-Formats** (`[bioformats]`) reads formats without a built-in reader. It needs Java 11 or newer: it uses
  `JAVA_HOME`, else downloads a Java runtime on first use. Bio-Formats itself is downloaded on first use too.
- **OpenSlide** (`[openslide]`) reads 3DHistech `.mrxs`, Ventana `.bif` and Hamamatsu `.vms`. Its binary wheels
  need glibc 2.28 or newer.

Tested on Linux only: a CentOS 7 cluster, and Ubuntu in CI.

## Older Linux (glibc 2.17, e.g. CentOS 7 clusters)

The newest wheels of numpy, pandas, imagecodecs and others need glibc 2.28 or newer, and on older systems pip
tries to compile them. `uv` with `--only-binary` picks releases that have glibc 2.17 wheels:

```bash
uv venv slice2ccf-env --python 3.12
# PyTorch 2.6.0+cu124 is the newest CUDA build that installs on glibc 2.17 (tested on P100 GPUs)
uv pip install --python slice2ccf-env/bin/python --only-binary :all: torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python slice2ccf-env/bin/python --only-binary :all: --no-binary slice2ccf \
    "slice2ccf[deepslice] @ git+https://github.com/jsanzros/slice2ccf"
```

- **`--no-binary slice2ccf`** lets uv build slice2ccf itself, which has no wheel, while every dependency must come
  as a wheel.
- **Bio-Formats** installs the same way (`slice2ccf[deepslice,bioformats]`). Load a Java module first, for example
  `module load java/17`. The OpenSlide extra does not install on glibc 2.17.
- **CZI files:** on glibc 2.17, `czifile` resolves to 2019.7.2.3. That release cannot decode ZSTD-compressed CZI
  tiles (it silently returns zero-filled mosaics), so slice2ccf registers its own decoder for it.
- **Clusters:** run the installs and `slice2ccf atlas download` inside a job, not on a login node.
  `examples/slurm_register.sbatch` registers a folder of images with a Slurm job array.

## Tests

```bash
pip install -e ".[test]"
pytest -m "not slow and not e2e and not samples"   # unit tests: no atlas, GPU or network needed
pytest -m samples        # input formats: downloads about 260 MB of public sample files once
pytest -m "not slow"     # + the atlas tests and the demo end to end (after `slice2ccf atlas download`)
pytest                   # + the synthetic search and series tests (about 2.5 h on a GPU)
```

- **Sample files:** they go to `$SLICE2CCF_TEST_SAMPLES` (default: the user cache), and the tests skip when the
  files cannot be downloaded.
- **Demo end to end:** the test checks the demo's AP against this release's CPU or GPU value.
