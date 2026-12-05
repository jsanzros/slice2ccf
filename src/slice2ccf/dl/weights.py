"""The segmentation model's weights: downloaded once from the project's GitHub release into <dl dir>/models/ and
checked against a pinned SHA256 every time they are loaded.

- Download URL: https://github.com/<REPO>/releases/download/<RELEASE>/<file>. SLICE2CCF_MODEL_URL replaces it
  (a mirror, or a file:// URL to a copy on disk).
- Private repository: anonymous downloads fail. With SLICE2CCF_GITHUB_TOKEN (or GH_TOKEN / GITHUB_TOKEN) set to a
  token that can read the repository, the file is fetched through the GitHub API instead.
- Offline machines: put the file into <dl dir>/models/ yourself (`slice2ccf atlas info` prints that folder); it is
  checked like a downloaded one.
"""
import hashlib
import json
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

REPO = 'jsanzros/slice2ccf'
RELEASE = 'v0.5.0'           # the release whose assets hold the weights (later code releases keep pointing here)
MODELS = {
    'dapi_unet_v1.pt': {'sha256': '59d2ffd1df4e6a59b888bc3b5f012aba1944819a0a2ee3e942d03dccfa9a816a',
                        'bytes': 62928518},
}
TOKEN_VARS = ('SLICE2CCF_GITHUB_TOKEN', 'GH_TOKEN', 'GITHUB_TOKEN')
AGENT = 'slice2ccf-model-download'


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def release_url(name):
    return os.environ.get('SLICE2CCF_MODEL_URL') or f'https://github.com/{REPO}/releases/download/{RELEASE}/{name}'


def _token():
    return next((os.environ[v] for v in TOKEN_VARS if os.environ.get(v)), None)


def _request(url, token=None, accept=None):
    req = urllib.request.Request(url, headers={'User-Agent': AGENT, **({'Accept': accept} if accept else {})})
    if token:
        # not forwarded when GitHub redirects the download to its storage host
        req.add_unredirected_header('Authorization', f'Bearer {token}')
    return urllib.request.urlopen(req, timeout=120)


def _open(name):
    """The model file as an open HTTP response: through the GitHub API when a token is set (works for private
    repositories), else from the public release URL (or SLICE2CCF_MODEL_URL)."""
    token = _token()
    if token and not os.environ.get('SLICE2CCF_MODEL_URL'):
        api = f'https://api.github.com/repos/{REPO}/releases/tags/{RELEASE}'
        with _request(api, token, 'application/vnd.github+json') as r:
            assets = json.load(r).get('assets', [])
        asset = next((a for a in assets if a.get('name') == name), None)
        if asset is None:
            raise FileNotFoundError(f'release {RELEASE} of {REPO} has no asset {name!r}')
        return _request(asset['url'], token, 'application/octet-stream'), f'{REPO} release {RELEASE} (GitHub API)'
    url = release_url(name)
    return _request(url), url


def download(path):
    """Download a released model file to `path` (verified before it is moved into place)."""
    path = Path(path)
    info = MODELS[path.name]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.part')
    try:
        resp, src = _open(path.name)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            raise RuntimeError(
                f'could not download the segmentation model {path.name} (HTTP {e.code}) from {release_url(path.name)}. '
                f'Download it yourself and copy it to {path} (it is checked against its SHA256), or point '
                f'SLICE2CCF_MODEL_URL to a copy. If {REPO} is private, set SLICE2CCF_GITHUB_TOKEN (or GH_TOKEN / '
                f'GITHUB_TOKEN) to a token that can read it.') from e
        raise
    log.info('downloading the segmentation model %s (%.0f MB, once) from %s', path.name, info['bytes'] / 1e6, src)
    h, n = hashlib.sha256(), 0
    try:
        with resp, open(tmp, 'wb') as fh:
            for b in iter(lambda: resp.read(1 << 20), b''):
                fh.write(b)
                h.update(b)
                n += len(b)
        if h.hexdigest() != info['sha256']:
            raise RuntimeError(f'{path.name}: downloaded {n} bytes with SHA256 {h.hexdigest()}, expected '
                               f'{info["sha256"]} ({info["bytes"]} bytes)')
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    log.info('segmentation model saved to %s', path)
    return path


def ensure_model(path):
    """Path of a usable model file: downloaded when absent. A released file name with another SHA256 is an error
    (delete the file to download it again); other file names are used unchecked, with a warning."""
    path = Path(path)
    info = MODELS.get(path.name)
    if path.exists():
        if info is None:
            log.warning('%s is not a released model file; it is used unchecked', path)
        else:
            got = sha256(path)
            if got != info['sha256']:
                raise RuntimeError(f'{path}: SHA256 {got} differs from the released file ({info["sha256"]}); '
                                   f'delete it to download it again')
        return path
    if info is None:
        raise FileNotFoundError(f'segmentation model not found: {path}')
    return download(path)
