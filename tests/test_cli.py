import pytest

from slice2ccf.cli import build_parser


def test_register_args():
    a = build_parser().parse_args(['register', 'a.czi', 'b.czi', '-o', 'out', '--kind', 'hemi', '-c', 'AF647',
                                   '--no-deepslice', '-j', '4'])
    assert a.images == ['a.czi', 'b.czi'] and a.kind == 'hemi' and a.channel == 'AF647'
    assert a.no_deepslice and a.threads == 4 and a.measure == 'all'


def test_kind_is_checked():
    with pytest.raises(SystemExit):
        build_parser().parse_args(['register', 'a.czi', '-o', 'out', '--kind', 'sagittal'])


def test_atlas_args():
    a = build_parser().parse_args(['atlas', 'download', '--res', '25'])
    assert a.action == 'download' and a.res == [25]


def test_register_series_args():
    a = build_parser().parse_args(['register-series', 'a_s001.czi', 'a_s002.czi', '-o', 'out', '--spacing-um', '120',
                                   '--indices', '1,3', '-k', 'hemi'])
    assert a.images == ['a_s001.czi', 'a_s002.czi'] and a.spacing_um == 120.0 and a.indices == '1,3'
    assert a.kind == 'hemi' and a.func.__name__ == 'cmd_register_series'
