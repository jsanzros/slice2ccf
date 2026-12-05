"""End-to-end registration of a real section.

By default the demo section in examples/ (DAPI, whole section) is registered, and its final AP must lie within
50 um of the value this release gives on the CPU or on the GPU (the two differ: the refinement can reach another
optimum under last-bit differences; other GPUs and thread counts may differ too). SLICE2CCF_TEST_IMAGE registers
another image instead (optional SLICE2CCF_TEST_KIND, SLICE2CCF_TEST_CHANNEL, SLICE2CCF_TEST_EXPECT_AP_UM), and
SLICE2CCF_TEST_OUT keeps the output folder. Skipped when there is no image or no atlas cache (`slice2ccf atlas
download`); the segmentation model is downloaded on first use.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

DEMO = Path(__file__).resolve().parents[1] / 'examples' / 'demo_section_dapi.ome.tif'
DEMO_EXPECT_AP_UM = {'cpu': 7019.0, 'cuda': 6959.5}  # 16 and 4 CPU threads alike; P100 GPU
IMAGE = os.environ.get('SLICE2CCF_TEST_IMAGE') or (str(DEMO) if DEMO.exists() else None)


@pytest.mark.e2e
@pytest.mark.atlas
@pytest.mark.skipif(not IMAGE, reason='no section image (examples/ is missing and SLICE2CCF_TEST_IMAGE is not set)')
def test_register_real_section(tmp_path, atlas_dir, n_workers):
    import tifffile
    from slice2ccf.cli import main
    out = Path(os.environ.get('SLICE2CCF_TEST_OUT') or tmp_path / 'out')
    kind = os.environ.get('SLICE2CCF_TEST_KIND', 'whole')
    main(['register', IMAGE, '--out', str(out), '--kind', kind, '--channel',
          os.environ.get('SLICE2CCF_TEST_CHANNEL', 'DAPI'), '--threads', str(n_workers)])
    rep = json.loads((out / 'report.json').read_text())
    for f in ('labels.tif', 'ccf.tif', 'regions.csv', 'regions_qupath.geojson', 'pose.json', 'qc/overview.png',
              'qc/steps.png', 'qc/atlas.png', 'qc/candidates.png'):
        assert (out / f).exists(), f
    qn = json.loads(Path(rep['quicknii']['json']).read_text())
    assert qn['target'] == 'ABA_Mouse_CCFv3_2017_25um.cutlas' and len(qn['slices'][0]['anchoring']) == 9
    lab = tifffile.imread(out / 'labels.tif')
    ccf = tifffile.imread(out / 'ccf.tif')
    assert lab.shape == ccf.shape[1:] and lab.dtype == np.uint32 and (lab > 0).mean() > 0.2
    assert len(rep['candidates']) >= 2
    gj = json.loads((out / 'regions_qupath.geojson').read_text())
    assert len(gj['features']) > 20
    from slice2ccf.atlas import load_structures
    st = load_structures(rep['atlas']['dir'])
    # no main regions: the fitted atlas only
    for f in ('labels_coarse.tif', 'coarse_classes.csv', 'regions_coarse.csv', 'regions_coarse_qupath.geojson',
              'qc/coarse.png'):
        assert not (out / f).exists(), f
    assert 'coarse' not in rep
    from slice2ccf.dl.section import section_mask
    tissue = tifffile.imread(out / 'intermediate' / 'tissue_mask.tif') > 0
    from scipy import ndimage as ndi
    assert not lab[~section_mask(lab, tissue)].any()           # no fitted label off the section
    vr = tifffile.imread(out / 'intermediate' / 'ventricle_relabelled.tif')
    v = rep['labels']['ventricles']
    assert set(np.unique(vr)) <= {0, 1, 2, 3, 4, 5} and (vr == 1).sum() == v['grown_px']
    assert (vr == 2).sum() == v['removed_px'] and (vr == 3).sum() == v['plexus_px']
    from slice2ccf.dl import classes as C
    from slice2ccf.dl import ventricles as V
    from slice2ccf.pose import ML_MID
    assert not np.isin(lab, V.LUMEN_IDS).any()                 # labels.tif names no ventricle
    lumen = np.isin(vr, (1, V.LUMEN_KEPT))                     # where the lumen is: relabelled, or the atlas's own
    hole = vr == 4                                             # big holes (dl/holes.py)
    h = rep['labels']['holes']
    assert lumen.sum() == v['lumen_px'] and hole.sum() == h['emptied_px'] and h['edge_px'] <= h['emptied_px']
    assert not lab[lumen | hole].any()                         # no label on the lumen or in big holes
    chpl = lab == V.CHPL_ID
    assert chpl[vr == 3].all()                                 # relabelled plexus is chpl
    assert all(C.allen_to_class(int(s), st) != 'VS' for s in np.unique(lab[vr == 2]))   # removed ones a region's
    net_vs = tifffile.imread(out / 'intermediate' / 'segmentation_classes.tif') == C.CID['VS']
    # dark as the ventricle step saw it (the lumen labelled)
    dark = V.ventricle_dark(tifffile.imread(out / 'intermediate' / 'registration_channel.tif'),
                            np.where(lumen, V.LUMEN_IDS[0], lab), net_vs, rep['input']['mask_log_threshold'])
    midline = np.abs(ccf[2] - ML_MID) <= V.MIDLINE_UM
    # grown on dark model ventricle (directly, or a pocket behind the plexus), or the V3's cavity near the midline
    assert midline[(vr == 1) & ~(dark & net_vs)].all()
    # no atlas ventricle left on tissue, but for the V3's edge (where the model reads VS, near the midline)
    on_tissue = lumen & ~dark & ~ndi.binary_fill_holes(lumen & dark)
    assert (midline & net_vs)[on_tissue].all()
    # the choroid plexus has lumen on both sides, or lies at its edge or in a gap between such plexus (8-connected, as
    # dl/ventricles.py grows it); the rest of it is tissue that the plexus and the lumen enclose
    near_both = V.between(lumen, V._half_span(float(np.mean(rep['input']['spacing_um_yx'])))) > 0
    rest = chpl & ~ndi.binary_dilation(near_both, structure=np.ones((3, 3), bool),
                                       iterations=V.PLEXUS_EDGE_PX + V.PLEXUS_GAP_PX)
    assert ndi.binary_fill_holes((chpl & ~rest) | lumen)[rest].all()
    expect = os.environ.get('SLICE2CCF_TEST_EXPECT_AP_UM')
    if expect is None and not os.environ.get('SLICE2CCF_TEST_IMAGE'):
        expect = DEMO_EXPECT_AP_UM['cuda' if rep['warp']['device'].startswith('cuda') else 'cpu']
    if expect:
        assert abs(rep['final']['ap_um'] - float(expect)) < 50, rep['final']['ap_um']
    # points: the centre of a GeoJSON region maps back into that region
    from shapely.geometry import shape
    from slice2ccf.points import map_points
    f = max(gj['features'], key=lambda f: shape(f['geometry']).area)
    pt = shape(f['geometry']).representative_point()
    r = map_points(out, [pt.x], [pt.y])
    assert st[int(r['allen_id'][0])]['acronym'] == f['properties']['classification']['name']
    # files for QuPath's ABBA extension, in a minimal project with this image
    proj = tmp_path / 'qupath_project'
    proj.mkdir()
    (proj / 'project.qpproj').write_text(json.dumps({'version': '0.7.0', 'images': [
        {'serverBuilder': {'builderType': 'uri', 'uri': Path(IMAGE).resolve().as_uri(), 'args': []},
         'entryID': 1, 'imageName': Path(IMAGE).name, 'metadata': {}}]}))
    main(['qupath-abba', str(out), str(proj)])
    qa = json.loads((out / 'qupath_abba.json').read_text())
    assert qa['entry']['id'] == 1 and qa['n_structures'] > 50 and qa['sides']
    assert qa['transform']['pixel_to_atlas_error_vs_ccf_tif']['max_um'] < 2.0
    assert (proj / 'data' / '1' / 'ABBA-RoiSet-Adult Mouse Brain - Allen Brain Atlas V3p1.zip').exists()
