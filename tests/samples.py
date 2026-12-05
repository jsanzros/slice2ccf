"""Public vendor sample files for the format tests (tests/test_formats.py).

Files are downloaded on first use into $SLICE2CCF_TEST_SAMPLES (default: <user cache>/slice2ccf/test_samples),
checked against the pinned size and SHA256, and the test is skipped when a download fails (offline). Sources:
OME's public image downloads (downloads.openmicroscopy.org/images, each folder's COPYING/readme gives its terms) and
the OpenSlide test data (openslide.cs.cmu.edu/download/openslide-testdata; CC0 or "distributable").

Expected values: channel names, pixel size and full-resolution shape, as slice2ccf reads them. Where Bio-Formats
opens the same file, it gives the same pixel size and shape (test_bioformats_agrees); the OIR sample is also
checked against the OME-TIFF its depositor exported from it.
"""
import hashlib
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pytest

OME = 'https://downloads.openmicroscopy.org/images/'
OSL = 'https://openslide.cs.cmu.edu/download/openslide-testdata/'
RGB = ['luminance', 'red', 'green', 'blue', 'max']

SAMPLES = {
    'ndpi': dict(
        vendor='Hamamatsu NDPI (fluorescence, DAPI)', reader='native', bioformats=False,
        files=[('ndpi/test3-DAPI 2 (387) .ndpi', OME + 'Hamamatsu-NDPI/manuel/test3-DAPI%202%20%28387%29%20.ndpi',
                3544235, '9294d31f304f20ef1df1e08650d3f225b8ed44db8b2dc0d52f584449f85bdca2')],
        channels=['DAPI 2 (387)'], pixel_um=0.228175, shape=(4864, 3968)),
    'svs': dict(
        vendor='Aperio SVS (brightfield)', reader='native', bioformats=True,
        files=[('svs/CMU-1-Small-Region.svs', OSL + 'Aperio/CMU-1-Small-Region.svs',
                1938955, 'ed92d5a9f2e86df67640d6f92ce3e231419ce127131697fbbce42ad5e002c8a7')],
        channels=RGB, pixel_um=0.499, shape=(2967, 2220)),
    'scn': dict(
        vendor='Leica SCN (fluorescence, 3 channels)', reader='native', bioformats=False,
        files=[('scn/Leica-Fluorescence-1.scn', OSL + 'Leica/Leica-Fluorescence-1.scn',
                21740518, 'a9037f7d683dc0a95e2e5f33bceee71f0449042e70e6d1421ca580bcd97a023a')],
        channels=['405|Empty', 'L5|Empty', 'TX2|Empty'], pixel_um=0.5, shape=(6338, 4737)),
    'qptiff': dict(
        vendor='Akoya/PerkinElmer Vectra QPI (7-colour + DAPI)', reader='native', bioformats=False, slow=True,
        files=[('qpi/LuCa-7color_[13860,52919]_1x1component_data.tif',
                OME + 'Vectra-QPTIFF/perkinelmer/PKI_fields/LuCa-7color_%5B13860%2C52919%5D_1x1component_data.tif',
                85347446, '50c3cc12b4e644467cb752d3e5cc778bb7c43209b99f3cac0ba5f44bbbb28fcc')],
        channels=['PDL1 (Opal 520)', 'CD8 (Opal 540)', 'FoxP3 (Opal 570)', 'CD68 (Opal 620)', 'PD1 (Opal 650)',
                  'CK (Opal 690)', 'DAPI', 'Autofluorescence'], pixel_um=0.497994, shape=(1400, 1868)),
    'czi': dict(
        vendor='Zeiss CZI (widefield, 3 channels, Z stack)', reader='native', bioformats=True,
        files=[('czi/Plate1-Blue-A-02-Scene-1-P2-E1-01.czi',
                OME + 'Zeiss-CZI/idr0011/Plate1-Blue-A_TS-Stinger/Plate1-Blue-A-02-Scene-1-P2-E1-01.czi',
                43560352, '494936fa5a8c2e53b73672980986e2c44f3779e9b709ebfd406ffda723336376')],
        channels=['TagYFP', 'mRFP1.2', 'TL DIC'], pixel_um=0.204762, shape=(512, 672)),
    'nd2': dict(
        vendor='Nikon ND2 (time series, Z stack)', reader='native', bioformats=True,
        files=[('nd2/header_test2.nd2', OME + 'ND2/jonas/header_test2.nd2',
                14700544, '48a6302fa0667b68fea455a880d4ccc8fd589fcbdfe771114af2d0034b86ad05')],
        channels=['Jonas_DIC'], pixel_um=0.128635, shape=(520, 696)),
    'nd2_rgb': dict(
        vendor='Nikon ND2 (RGB brightfield)', reader='native', bioformats=True,
        files=[('nd2/MRAP1 KO DN_10X03.nd2', OME + 'ND2/zenodo-10277961/MRAP1%20KO%20DN_10X03.nd2',
                17801216, 'e5580afa1e3331656ac4822eeb351de5ce6a5493446fbdf8d21f232355efe87c')],
        channels=RGB, pixel_um=0.24, shape=(2048, 2880)),
    'lif': dict(
        vendor='Leica LIF (tile scan, Z stack, 2 channels)', reader='native', bioformats=True,
        files=[('lif/PR2729_frameOrderCombinedScanTypes.lif', OME + 'Leica-LIF/michael/PR2729_frameOrderCombinedScanTypes.lif',
                227429, '17994bb1bdf93dd1a34a19ed53e5a3d7f672470a8057e2998e25d2474437a052')],
        channels=['Ch0', 'Ch1'], pixel_um=3.968254, shape=(64, 64)),
    'oib': dict(
        vendor='Olympus FluoView OIB (confocal, DAPI + Alexa 594, Z stack)', reader='native', bioformats=True,
        files=[('oib/20220824_4492_cord_dapi__iba568_60x.oib',
                OME + 'Olympus-FluoView/imagesc-71616/20220824_4492_cord_dapi__iba568_60x.oib',
                26001408, '580d36a9d0dcac1c77ccd6780ad988e94e10cf90d065b9da14fe0e1de83c01af')],
        channels=['DAPI', 'Alexa Fluor 594'], pixel_um=0.207, shape=(1024, 1024)),
    'oir': dict(
        vendor='Evident/Olympus OIR (Bio-Formats)', reader='bioformats',
        files=[('oir/amy slice z stack_0001.oir', OME + 'Olympus-OIR/etienne/amy%20slice%20z%20stack_0001.oir',
                25957525, '2c530b25c188baec977147850cf4c71d70da0a9a45d949e44aeeba7d5aa1c94d'),
               ('oir/amy slice z stack_0001.ome.tif', OME + 'Olympus-OIR/etienne/amy%20slice%20z%20stack_0001.ome.tif',
                24734542, 'b75214a5fc068b34c84cac512fe4fbe6e4578caddc7d30e951d98d73daab73b1')],
        channels=['CH3'], pixel_um=1.242961, shape=(512, 512)),
    'vsi': dict(
        vendor='Evident cellSens VSI (Bio-Formats)', reader='bioformats',
        files=[('vsi/metadataTest_01.vsi', OME + 'CellSens/zenodo-17590655/metadataTest_01.vsi',
                109714, 'abefda78a992220e816b809ce07c4f148c7a1a9e3fc6b41de04f13d212a7eebd'),
               ('vsi/_metadataTest_01_/stack1/frame_t_0.ets',
                OME + 'CellSens/zenodo-17590655/_metadataTest_01_/stack1/frame_t_0.ets',
                20225812, '9cca4926768fc1249612e92f7a986b0a82f2314dabf86393a6666c0b50761206')],
        channels=['488/640_50um_1x', '488/640_50um_1x'], pixel_um=0.065, shape=(216, 260)),
    'mrxs': dict(
        vendor='3DHistech MRXS (OpenSlide)', reader='openslide', unzip='mrxs/CMU-1-Saved-1_16.zip',
        open='mrxs/CMU-1-Saved-1_16.mrxs',
        files=[('mrxs/CMU-1-Saved-1_16.zip', OSL + 'Mirax/CMU-1-Saved-1_16.zip',
                3754715, '5bf66d612475e30bdc46e0f16e8e88558e02fb1fd3cb83bfd804366462b842bc')],
        channels=RGB, pixel_um=None, shape=None),
}


def cache_dir():
    d = os.environ.get('SLICE2CCF_TEST_SAMPLES')
    if d:
        return Path(d)
    return Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'slice2ccf' / 'test_samples'


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def fetch(key):
    """Path of the sample's main file, downloading what is missing (skip when that fails)."""
    s = SAMPLES[key]
    d = cache_dir()
    for rel, url, size, sha in s['files']:
        p = d / rel
        if p.exists() and p.stat().st_size == size:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + '.part')
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'slice2ccf-tests'})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as fh:
                shutil.copyfileobj(r, fh, 1 << 20)
        except OSError as e:
            tmp.unlink(missing_ok=True)
            pytest.skip(f'sample {rel} could not be downloaded ({e})')
        if tmp.stat().st_size != size or _sha256(tmp) != sha:
            tmp.unlink(missing_ok=True)
            pytest.fail(f'sample {rel}: size or SHA256 differs from the pinned value')
        tmp.replace(p)
    if s.get('unzip'):
        target = d / s['open']
        if not target.exists():
            with zipfile.ZipFile(d / s['unzip']) as z:
                z.extractall(d / Path(s['unzip']).parent)
    return d / s.get('open', s['files'][0][0])
