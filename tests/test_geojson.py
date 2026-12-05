import numpy as np
import pytest

from slice2ccf.export import hemisphere, polygons_for, qupath_geojson, to_full_res


def test_rectangle_polygon_on_pixel_edges():
    """Edges lie on pixel edges; marching squares cuts each convex corner by 1/8 px^2."""
    m = np.zeros((40, 30), bool)
    m[10:20, 5:15] = True
    (p,) = polygons_for(m, simplify=0)
    assert p.bounds == pytest.approx((4.5, 9.5, 14.5, 19.5))
    assert p.area == pytest.approx(100.0 - 4 / 8)


def test_full_res_transform_hits_pixel_edges():
    """Working pixel k covers full-resolution pixels [k * s, (k + 1) * s) (QuPath: pixel j spans [j, j+1))."""
    m = np.zeros((40, 30), bool)
    m[10:20, 5:15] = True
    (p,) = polygons_for(m, simplify=0)
    sy, sx = 14.488333, 14.492936          # 12mo test section: full-res px per 10 um px
    g = to_full_res(p, (sy, sx))
    assert g.bounds == pytest.approx((5 * sx, 10 * sy, 15 * sx, 20 * sy))
    assert g.area == pytest.approx((100 - 4 / 8) * sx * sy)


def test_polygon_with_hole():
    m = np.zeros((30, 30), bool)
    m[5:25, 5:25] = True
    m[12:18, 12:18] = False
    (p,) = polygons_for(m, simplify=0)
    assert len(p.interiors) == 1
    assert p.area == pytest.approx(m.sum())


def test_separate_pieces():
    m = np.zeros((30, 30), bool)
    m[2:6, 2:6] = True
    m[20:25, 20:28] = True
    ps = polygons_for(m, simplify=0)
    assert sorted(round(p.area) for p in ps) == [16, 40]


def test_geojson_features_and_hemispheres():
    lab = np.zeros((50, 60), np.uint32)
    lab[10:40, 5:55] = 382          # CA1
    lab[20:30, 20:40] = 10703       # DG-mo
    ml = np.tile(np.linspace(5000, 6400, 60), (50, 1))       # midline 5700 at column ~30
    hemi = hemisphere(ml)
    st = {382: {'acronym': 'CA1', 'color': '7ED04B'}, 10703: {'acronym': 'DG-mo', 'color': '66A83D'}}
    gj = qupath_geojson(lab, hemi, st, (10.0, 10.0))
    names = sorted(f['properties']['name'] for f in gj['features'])
    assert names == ['L: CA1', 'L: DG-mo', 'R: CA1', 'R: DG-mo']
    from shapely.geometry import shape
    area = sum(shape(f['geometry']).area for f in gj['features'] if f['properties']['classification']['name'] == 'CA1')
    assert area == pytest.approx(((lab == 382).sum()) * 100, rel=0.02)     # simplification moves edges slightly
    f0 = gj['features'][0]
    assert f0['properties']['objectType'] == 'annotation' and f0['properties']['isLocked']
    assert len(f0['properties']['classification']['color']) == 3
    for f in gj['features']:
        x0, y0, x1, y1 = shape(f['geometry']).bounds
        assert x0 >= 0 and y0 >= 0 and x1 <= 60 * 10 and y1 <= 50 * 10
