import os
from pathlib import Path

import pytest

DATA = Path(__file__).parent / 'data'


@pytest.fixture(scope='session')
def atlas_dir():
    """The atlas cache; tests marked `atlas` are skipped when it has not been built yet."""
    from slice2ccf.atlas import _cache_complete, default_atlas_dir
    d = default_atlas_dir()
    if not _cache_complete(d, 25):
        pytest.skip(f'no atlas cache in {d} (run `slice2ccf atlas download`)')
    return d


@pytest.fixture(scope='session')
def n_workers():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1
