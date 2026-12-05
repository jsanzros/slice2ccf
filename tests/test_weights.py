"""The model download: SHA256 check, nothing kept from a bad download, the released file pinned (no network)."""
import hashlib

import pytest

from slice2ccf.dl import weights as W


@pytest.fixture
def source(tmp_path, monkeypatch):
    """A local 'release' file served through SLICE2CCF_MODEL_URL (file://), registered as model 'fake.pt'."""
    src = tmp_path / 'release' / 'fake.pt'
    src.parent.mkdir()
    src.write_bytes(b'not really weights' * 1000)
    for v in W.TOKEN_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv('SLICE2CCF_MODEL_URL', src.as_uri())
    monkeypatch.setitem(W.MODELS, 'fake.pt', {'sha256': hashlib.sha256(src.read_bytes()).hexdigest(),
                                              'bytes': src.stat().st_size})
    return src


def test_download_then_check(tmp_path, source):
    dst = tmp_path / 'dl' / 'models' / 'fake.pt'
    assert W.ensure_model(dst) == dst
    assert dst.read_bytes() == source.read_bytes()
    assert not list(dst.parent.glob('*.part'))
    assert W.ensure_model(dst) == dst                  # present and intact: used as it is
    dst.write_bytes(b'corrupted')
    with pytest.raises(RuntimeError, match='SHA256'):
        W.ensure_model(dst)


def test_bad_download_is_not_kept(tmp_path, source, monkeypatch):
    monkeypatch.setitem(W.MODELS, 'fake.pt', {'sha256': '0' * 64, 'bytes': 1})
    dst = tmp_path / 'dl' / 'models' / 'fake.pt'
    with pytest.raises(RuntimeError, match='SHA256'):
        W.ensure_model(dst)
    assert not dst.exists() and not list(dst.parent.glob('*'))


def test_unknown_file_names(tmp_path):
    with pytest.raises(FileNotFoundError):
        W.ensure_model(tmp_path / 'models' / 'unknown.pt')
    own = tmp_path / 'models' / 'own.pt'
    own.parent.mkdir()
    own.write_bytes(b'x')
    assert W.ensure_model(own) == own                  # not a released name: used unchecked


def test_released_model_is_pinned(monkeypatch):
    from slice2ccf.dlstages import SETTINGS
    monkeypatch.delenv('SLICE2CCF_MODEL_URL', raising=False)
    info = W.MODELS[SETTINGS['model']]
    assert len(info['sha256']) == 64 and info['bytes'] > 10_000_000
    assert W.release_url(SETTINGS['model']).startswith('https://github.com/')
