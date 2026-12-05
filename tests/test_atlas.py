import hashlib
import json

import numpy as np
import pytest
from scipy import ndimage as ndi

import slice2ccf.atlas as A


def test_sampler_matches_full_volume(tmp_path):
    rng = np.random.default_rng(0)
    vol = rng.random((60, 30, 40)).astype(np.float32)
    np.save(tmp_path / 'v.npy', vol)
    s = A.VolumeSampler(tmp_path / 'v.npy', res=10)
    for lo, hi in ((5, 15), (0, 60), (-3, 4), (55, 62), (20, 21)):     # incl. points outside the volume
        ap = rng.uniform(lo, hi, 500) * 10
        dv, ml = rng.uniform(-1, 31, 500) * 10, rng.uniform(-1, 41, 500) * 10
        got = s.sample(ap, dv, ml)
        ref = ndi.map_coordinates(vol, np.vstack([ap / 10, dv / 10, ml / 10]), order=1, mode='constant', cval=0.0,
                                  prefilter=False)
        np.testing.assert_array_equal(got, ref)


def test_nearest_with_lut(tmp_path):
    rng = np.random.default_rng(1)
    lut = np.array([0, 7, 99, 614454277], np.uint32)
    idx = rng.integers(0, 4, (50, 20, 30)).astype(np.uint16)
    np.save(tmp_path / 'i.npy', idx)
    s = A.VolumeSampler(tmp_path / 'i.npy', res=25, lut=lut)
    ap, dv, ml = rng.uniform(-30, 1300, 400), rng.uniform(-30, 520, 400), rng.uniform(-30, 770, 400)
    got = s.nearest(ap, dv, ml)
    ii = [np.rint(c / 25).astype(int) for c in (ap, dv, ml)]
    ok = np.all([(i >= 0) & (i < n) for i, n in zip(ii, idx.shape)], 0)
    ref = np.zeros(400, np.uint32)
    ref[ok] = lut[idx[ii[0][ok], ii[1][ok], ii[2][ok]]]
    np.testing.assert_array_equal(got, ref)
    assert got.dtype == np.uint32


def _prototype_normalise(vol, brain, lo=1.0, hi=99.5):
    """The prototype's normalisation, for comparison."""
    v = vol[brain]
    a, b = np.percentile(v[:: max(1, v.size // 2_000_000)], [lo, hi])
    out = vol.astype(np.float32)
    out -= a
    out /= (b - a)
    np.clip(out, 0, 1, out=out)
    out[~brain] = 0
    return out


def test_cache_build_matches_prototype(tmp_path, monkeypatch):
    nrrd = pytest.importorskip('nrrd')
    rng = np.random.default_rng(2)
    shape = (90, 120, 150)                                   # 1.6 M voxels, > 1 subsample step not needed
    ann = np.zeros(shape, np.uint32)
    ann[10:80, 20:100, 30:140] = rng.choice([8, 1000, 614454277, 0], size=(70, 80, 110), p=[.4, .3, .2, .1])
    nis = (rng.random(shape) * 100).astype(np.float32)
    raw = tmp_path / 'raw'
    raw.mkdir()
    nrrd.write(str(raw / 'ann.nrrd'), ann)
    nrrd.write(str(raw / 'nis.nrrd'), nis)
    monkeypatch.setitem(A.RAW_NAMES, 'annotation_50', 'ann.nrrd')
    monkeypatch.setitem(A.RAW_NAMES, 'nissl_50', 'nis.nrrd')
    info = A._build_resolution(tmp_path, 50)
    idx = np.load(tmp_path / 'cache' / 'annotation_50_idx.npy')
    lut = np.load(tmp_path / 'cache' / 'annotation_50_lut.npy')
    np.testing.assert_array_equal(lut[idx], ann)
    got = np.load(tmp_path / 'cache' / 'nissl_50_norm.npy')
    np.testing.assert_array_equal(got, _prototype_normalise(nis, ann > 0))
    assert info['n_brain_voxels'] == int((ann > 0).sum())


def test_subsample_step_replication(tmp_path, monkeypatch):
    """Brain-voxel subsampling (every k-th voxel in C order) must match across AP chunks when k > 1."""
    nrrd = pytest.importorskip('nrrd')
    rng = np.random.default_rng(3)
    shape = (200, 120, 200)                                  # 4.8 M voxels -> k = 2
    ann = (rng.random(shape) < 0.95).astype(np.uint32) * 5
    nis = rng.random(shape).astype(np.float32)
    raw = tmp_path / 'raw'
    raw.mkdir()
    nrrd.write(str(raw / 'ann.nrrd'), ann)
    nrrd.write(str(raw / 'nis.nrrd'), nis)
    monkeypatch.setitem(A.RAW_NAMES, 'annotation_50', 'ann.nrrd')
    monkeypatch.setitem(A.RAW_NAMES, 'nissl_50', 'nis.nrrd')
    info = A._build_resolution(tmp_path, 50)
    assert info['subsample_step'] == 2
    got = np.load(tmp_path / 'cache' / 'nissl_50_norm.npy')
    np.testing.assert_array_equal(got, _prototype_normalise(nis, ann > 0))


def test_fetch_from_source_dir_verifies(tmp_path, monkeypatch):
    src = tmp_path / 'src'
    src.mkdir()
    good = b'atlas bytes'
    (src / 'f.bin').write_bytes(good)
    md5 = hashlib.md5(good).hexdigest()
    monkeypatch.setattr(A, 'FILES', {'structures': ('http://invalid/s', 'x', 1), 'annotation_25': ('http://invalid/a', md5, 11),
                                     'nissl_25': ('http://invalid/n', md5, 11)})
    monkeypatch.setattr(A, 'RAW_NAMES', {'structures': 's.json', 'annotation_25': 'f.bin', 'nissl_25': 'f.bin'})
    (tmp_path / 'atlas' / 'raw').mkdir(parents=True)
    (tmp_path / 'atlas' / 'raw' / 's.json').write_text(json.dumps({'msg': [{'id': 997, 'children': [{}]}]}))
    man = A.fetch(tmp_path / 'atlas', resolutions=(25,), source_dir=src)
    assert man['annotation_25']['md5'] == md5 and 'copied_from' in man['annotation_25']
    assert (tmp_path / 'atlas' / 'raw' / 'f.bin').read_bytes() == good
    # a corrupted source file is not used: the download is attempted instead (and fails here)
    (tmp_path / 'atlas' / 'raw' / 'f.bin').unlink()
    (src / 'f.bin').write_bytes(b'corrupted')
    monkeypatch.setattr(A, 'download', lambda *a, **k: (_ for _ in ()).throw(A.AtlasError('no network')))
    with pytest.raises(A.AtlasError):
        A.fetch(tmp_path / 'atlas', resolutions=(25,), source_dir=src)


@pytest.mark.atlas
def test_real_cache(atlas_dir):
    """The real cache: shapes, label table, Nissl range, structure graph."""
    for res in (25, 10):
        if not A._cache_complete(atlas_dir, res):
            continue
        atl = A.Atlas(atlas_dir, res)
        assert atl.shape == A.SHAPES[res]
        assert atl.lut[0] == 0 and 997 not in atl.lut[:1]
        v = atl.sample_nissl(np.array([7000.0]), np.array([3000.0]), np.array([4000.0]))
        assert 0 < v[0] <= 1
    st = A.load_structures(atlas_dir)
    assert st[997]['acronym'] == 'root' and st[382]['acronym'] == 'CA1'
    assert all(int(i) in st for i in A.Atlas(atlas_dir, 25).lut[1:])


@pytest.mark.parametrize('encoding', ['gzip', 'raw'])
@pytest.mark.parametrize('dtype', [np.uint32, np.float32, np.uint16])
def test_streaming_nrrd_reader_matches_pynrrd(tmp_path, encoding, dtype):
    nrrd = pytest.importorskip('nrrd')
    rng = np.random.default_rng(4)
    vol = (rng.random((37, 23, 29)) * 1000).astype(dtype)
    p = tmp_path / f'v_{encoding}.nrrd'
    nrrd.write(str(p), vol, header={'encoding': encoding})
    ref, _ = nrrd.read(str(p))
    for block in (1, 37 * 23 * np.dtype(dtype).itemsize * 5, 1 << 28):     # one plane, 5 planes, everything
        got, _ = A._read_nrrd(p, block_bytes=block)
        assert got.flags.c_contiguous and got.dtype == ref.dtype
        np.testing.assert_array_equal(got, ref)
