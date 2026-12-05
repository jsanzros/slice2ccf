import numpy as np
import pytest

from slice2ccf.readers import RawImage, read_image, zstd1_decode

imagecodecs = pytest.importorskip('imagecodecs')


def test_zstd1_plain():
    a = np.random.default_rng(0).integers(0, 4096, (37, 53), dtype=np.uint16)
    payload = bytes([1]) + imagecodecs.zstd_encode(a.tobytes())
    np.testing.assert_array_equal(zstd1_decode(payload).reshape(a.shape), a)


def test_zstd1_hilo_packing():
    """Header (3, chunk id 1, flags bit 0): all low bytes first, then all high bytes."""
    a = np.random.default_rng(1).integers(0, 65535, (31, 29), dtype=np.uint16)
    b = a.view(np.uint8).reshape(-1, 2)
    packed = np.concatenate([b[:, 0], b[:, 1]]).tobytes()
    payload = bytes([3, 1, 1]) + imagecodecs.zstd_encode(packed)
    np.testing.assert_array_equal(zstd1_decode(payload).reshape(a.shape), a)


def test_zstd1_uint8():
    a = np.random.default_rng(2).integers(0, 255, (20, 20), dtype=np.uint8)
    payload = bytes([1]) + imagecodecs.zstd_encode(a.tobytes())
    np.testing.assert_array_equal(zstd1_decode(payload, 'u1').reshape(a.shape), a)


def test_channel_lookup():
    img = RawImage('x.czi', ['DAPI', 'AF647', 'AF488'], (0.69, 0.69), (10, 10), lambda i: None)
    assert img.channel_index('dapi') == 0 and img.channel_index('AF6') == 1 and img.channel_index('2') == 2
    assert RawImage('y.czi', ['405', '488'], (1, 1), (5, 5), lambda i: None).channel_index('488') == 1
    with pytest.raises(ValueError):
        img.channel_index('647')         # digits = index unless a channel has that exact name
    with pytest.raises(ValueError):
        img.channel_index('AF')          # ambiguous
    with pytest.raises(ValueError):
        img.channel_index('GFP')


def test_ome_tiff(tmp_path):
    tifffile = pytest.importorskip('tifffile')
    a = np.random.default_rng(3).integers(0, 1000, (2, 64, 80), dtype=np.uint16)
    p = tmp_path / 'x.ome.tif'
    tifffile.imwrite(p, a, ome=True, metadata={'axes': 'CYX', 'PhysicalSizeX': 0.5, 'PhysicalSizeY': 0.5,
                                               'Channel': {'Name': ['DAPI', 'GFAP']}})
    img = read_image(p)
    assert img.channel_names == ['DAPI', 'GFAP']
    assert img.full_pixel_um == pytest.approx((0.5, 0.5))
    np.testing.assert_array_equal(img.get_channel(img.channel_index('GFAP')), a[1])


def test_plain_tiff_needs_pixel_size(tmp_path):
    tifffile = pytest.importorskip('tifffile')
    p = tmp_path / 'x.tif'
    tifffile.imwrite(p, np.zeros((16, 16), np.uint16))
    with pytest.raises(ValueError, match='pixel size'):
        read_image(p)
    img = read_image(p, pixel_um=2.0)
    assert img.full_pixel_um == (2.0, 2.0) and img.channel_names == ['C0']
