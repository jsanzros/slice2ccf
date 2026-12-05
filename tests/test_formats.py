"""Image formats (readers.py): plane selection, pixel sizes, the pyramidal OME-TIFF converter, and the public
vendor sample files (tests/samples.py; downloaded on first use, skipped when offline)."""
import numpy as np
import pytest
import tifffile

from slice2ccf.readers import MissingPixelSize, RawImage, _plane, convert, read_image, write_ome_pyramid


def test_plane_selection():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 1000, (2, 3, 4, 5, 6), dtype=np.uint16)          # T C Z Y X
    np.testing.assert_array_equal(_plane(a, 'TCZYX', 1), a[0, 1].max(axis=0))
    rgb = rng.integers(0, 255, (5, 6, 3), dtype=np.uint8)
    lum = _plane(rgb, 'YXS')
    assert lum.shape == (5, 6) and lum.dtype == np.float32
    np.testing.assert_allclose(lum, rgb.astype(np.float32) @ np.array([0.2125, 0.7154, 0.0721], np.float32))
    np.testing.assert_array_equal(_plane(a[0], 'CZYX', 2), a[0, 2].max(axis=0))


def test_single_channel_is_used_whatever_the_name():
    img = RawImage('x.ndpi', ['C0'], (0.5, 0.5), (4, 4), lambda i: None)
    assert img.channel_index('DAPI') == 0
    two = RawImage('y.tif', ['C0', 'C1'], (0.5, 0.5), (4, 4), lambda i: None)
    with pytest.raises(ValueError):
        two.channel_index('DAPI')


def test_tiff_resolution_tags(tmp_path):
    a = np.zeros((32, 40), np.uint16)
    p = tmp_path / 'cm.tif'
    tifffile.imwrite(p, a, resolution=(1e4 / 0.65, 1e4 / 0.65), resolutionunit='CENTIMETER')
    assert read_image(p).full_pixel_um == pytest.approx((0.65, 0.65))
    q = tmp_path / 'dpi.tif'                         # 72 dpi: a screen default, not a pixel size
    tifffile.imwrite(q, a, resolution=(72, 72), resolutionunit='INCH')
    with pytest.raises(MissingPixelSize):
        read_image(q)
    assert read_image(q, pixel_um=1.5).full_pixel_um == (1.5, 1.5)


def test_pyramid_writer_and_levels(tmp_path):
    rng = np.random.default_rng(1)
    a = rng.integers(0, 4000, (2100, 1700), dtype=np.uint16)
    p = tmp_path / 'p.ome.tif'
    n = write_ome_pyramid(p, a, (0.4, 0.4), 'DAPI')
    assert n == 3                                    # 2100 -> 1050 -> 525
    full = read_image(p, max_level_um=0)
    assert full.channel_names == ['DAPI'] and full.full_pixel_um == pytest.approx((0.4, 0.4))
    np.testing.assert_array_equal(full.get_channel(0), a)
    coarse = read_image(p, max_level_um=1.0)         # level 1: 0.8 um/px
    assert coarse.shape_yx == (1050, 850) and coarse.pixel_um == pytest.approx((0.8, 0.8))
    assert coarse.full_shape_yx == (2100, 1700)


def test_convert_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    a = rng.integers(0, 4000, (3, 300, 260), dtype=np.uint16)
    src = tmp_path / 'src.ome.tif'
    tifffile.imwrite(src, a, ome=True, metadata={'axes': 'CYX', 'PhysicalSizeX': 0.325, 'PhysicalSizeY': 0.325,
                                                 'Channel': {'Name': ['GFAP', 'DAPI', 'NeuN']}})
    out = tmp_path / 'dapi.ome.tif'
    info = convert(src, out, channel='DAPI')
    assert info['channel'] == 'DAPI' and info['shape_yx'] == [300, 260]
    img = read_image(out, max_level_um=0)
    assert img.channel_names == ['DAPI'] and img.full_pixel_um == pytest.approx((0.325, 0.325))
    np.testing.assert_array_equal(img.get_channel(0), a[1])
    with pytest.raises(FileExistsError):
        convert(src, out, channel='DAPI')
    plain = tmp_path / 'plain.tif'
    tifffile.imwrite(plain, a[0])
    with pytest.raises(MissingPixelSize):
        convert(plain, tmp_path / 'x.ome.tif')
    assert convert(plain, tmp_path / 'x.ome.tif', pixel_um=0.5)['pixel_um'] == [0.5, 0.5]


def test_unknown_format_message(tmp_path, monkeypatch):
    import importlib.util
    if importlib.util.find_spec('bioio_bioformats') is not None:
        pytest.skip('Bio-Formats is installed: unknown formats go to it')
    p = tmp_path / 'x.vsi'
    p.write_bytes(b'not an image')
    with pytest.raises(ValueError, match='bioformats'):
        read_image(p)


# ----------------------------------------------------------------------------- public vendor samples
from samples import RGB, SAMPLES, cache_dir, fetch  # noqa: E402

NATIVE = [k for k, s in SAMPLES.items() if s['reader'] == 'native']


def _param(k):
    return pytest.param(k, marks=[pytest.mark.slow] if SAMPLES[k].get('slow') else [])


@pytest.mark.samples
@pytest.mark.parametrize('key', [_param(k) for k in NATIVE])
def test_native_reader(key):
    s = SAMPLES[key]
    img = read_image(fetch(key))
    assert img.meta['format'] != 'bioformats', 'read through the fallback, not natively'
    assert img.channel_names == s['channels']
    assert img.full_pixel_um == pytest.approx((s['pixel_um'], s['pixel_um']), rel=1e-5)
    assert img.full_shape_yx == s['shape']
    a = np.asarray(img.get_channel(0))
    assert a.shape == img.shape_yx and np.isfinite(a).all() and a.max() > 0


@pytest.mark.samples
@pytest.mark.parametrize('key', [_param(k) for k in NATIVE])
def test_bioformats_agrees(key):
    pytest.importorskip('bioio_bioformats')
    if not SAMPLES[key]['bioformats']:
        pytest.skip('bioio-bioformats 3.0 fails on this file (Bio-Formats NullPointerException); read natively')
    p = fetch(key)
    nat, bf = read_image(p), read_image(p, reader='bioformats')
    assert bf.full_pixel_um == pytest.approx(nat.full_pixel_um, rel=1e-5)
    assert bf.full_shape_yx == nat.full_shape_yx


@pytest.mark.samples
@pytest.mark.parametrize('key', ['oir', 'vsi'])
def test_bioformats_formats(key):
    pytest.importorskip('bioio_bioformats')
    s = SAMPLES[key]
    img = read_image(fetch(key))                     # no native reader: Bio-Formats
    assert img.meta['format'] == 'bioformats'
    assert img.channel_names == s['channels']
    assert img.full_pixel_um == pytest.approx((s['pixel_um'], s['pixel_um']), rel=1e-5)
    assert img.full_shape_yx == s['shape']
    if key == 'oir':                                  # the OME-TIFF its depositor exported from it
        ref = read_image(cache_dir() / 'oir/amy slice z stack_0001.ome.tif')
        assert ref.full_pixel_um == pytest.approx(img.full_pixel_um, rel=1e-6)
        np.testing.assert_array_equal(np.asarray(ref.get_channel(0)), np.asarray(img.get_channel(0)))


@pytest.mark.samples
def test_openslide_mrxs():
    pytest.importorskip('openslide')
    import configparser
    p = fetch('mrxs')
    img = read_image(p)
    assert img.meta['reader'].startswith('openslide') and img.channel_names == RGB
    ini = configparser.ConfigParser(strict=False, interpolation=None)
    ini.read(p.with_suffix('') / 'Slidedat.ini', encoding='utf-8-sig')
    sec = ini['LAYER_0_LEVEL_0_SECTION']
    want = (float(sec['MICROMETER_PER_PIXEL_Y']), float(sec['MICROMETER_PER_PIXEL_X']))
    assert img.full_pixel_um == pytest.approx(want, rel=1e-6)
    a = np.asarray(img.get_channel(0))
    assert a.shape == img.shape_yx and a.max() > 0


@pytest.mark.samples
def test_convert_a_vendor_file(tmp_path):
    """OIB (two channels, Z stack) -> the DAPI channel as a pyramidal OME-TIFF, read back unchanged."""
    p = fetch('oib')
    out = tmp_path / 'dapi.ome.tif'
    info = convert(p, out, channel='DAPI')
    src, back = read_image(p, max_level_um=0), read_image(out, max_level_um=0)
    assert info['channel'] == 'DAPI' and back.channel_names == ['DAPI']
    assert back.full_pixel_um == pytest.approx(src.full_pixel_um)
    np.testing.assert_array_equal(np.asarray(back.get_channel(0)), np.asarray(src.get_channel(src.channel_index('DAPI'))))
