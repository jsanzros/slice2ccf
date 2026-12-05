"""Segmentation classes as merges of Allen CCFv3 2017 annotation ids (plus three Nissl-derived sublabels).

The 2017 annotation has no layer labels inside CA1, CA2 and CA3 (each field is one id), and no granular/
molecular layers in the cerebellar cortex. The CA pyramidal layers are therefore derived from the Allen Nissl
volume inside each CA field (scripts/prep_atlas.py): voxels of the field brighter than the field's Otsu
threshold in that coronal plane (after 10 um smoothing) become CA1sp/CA2sp/CA3sp; the rest of the field is
"CA strata" (so, sr, slm, slu). Everything else is a pure merge of 2017 ids, decided by the ontology path.

`visible` marks classes with borders expected to show in DAPI (cell density or fiber/ventricle contrast).
The others are context classes (major divisions): the model has to infer them from position and shape,
and the atlas warp weights them less.
"""
import re

import numpy as np

# name, description, DAPI-visible border
CLASSES = [
    ('bg', 'background: outside the brain or no tissue (holes, cracks, missing tissue)', True),
    ('DG-sg', 'dentate gyrus, granule cell layer (DG-sg)', True),
    ('DG-mo', 'dentate gyrus, molecular layer (DG-mo)', True),
    ('DG-po', 'dentate gyrus, polymorph layer / hilus (DG-po)', True),
    ('CA1sp', 'CA1 pyramidal layer (Nissl-derived part of CA1)', True),
    ('CA2sp', 'CA2 pyramidal layer (Nissl-derived part of CA2)', True),
    ('CA3sp', 'CA3 pyramidal layer (Nissl-derived part of CA3)', True),
    ('CA-str', 'CA1-3 strata oriens/radiatum/lacunosum-moleculare/lucidum (rest of CA1, CA2, CA3)', True),
    ('HPFo', 'other hippocampal formation: SUB, ProS, PRE, POST, PAR, APr, HATA, FC, IG', False),
    ('ENT', 'entorhinal cortex, all layers (ENTl*, ENTm*)', False),
    ('L1', 'isocortex layer 1', True),
    ('L2/3', 'isocortex layer 2/3', True),
    ('L4', 'isocortex layer 4', True),
    ('L5', 'isocortex layer 5', True),
    ('L6a', 'isocortex layer 6a', True),
    ('L6b', 'isocortex layer 6b', True),
    ('OLFctx', 'olfactory cortex: PIR, AON, TT, DP, NLOT, COA, PAA, TR', False),
    ('OB', 'olfactory bulb: MOB, AOB', True),
    ('CTXsp', 'cortical subplate: CLA, EP, LA, BLA, BMA, PA', False),
    ('CP', 'caudoputamen', False),
    ('STRv', 'ventral striatum: ACB, FS, OT', False),
    ('LSX', 'lateral septal complex: LS, SF, SH', False),
    ('sAMY', 'striatum-like amygdalar nuclei: CEA, MEA, IA, AAA, BA', False),
    ('PAL', 'pallidum', False),
    ('TH', 'thalamus (without habenula)', False),
    ('HAB', 'medial habenula (MH)', True),
    ('HY', 'hypothalamus (without the dense nuclei)', False),
    ('DN', 'cell-dense nuclei (Allen Nissl >= 1.18x a 50 um shell): AD, TRS, STN, SO, ARH, SCH, PVH, VMH, PG, NLOT2', True),
    ('MB', 'midbrain (without SCs)', False),
    ('SCs', 'superior colliculus, sensory related (SCzo, SCsg, SCop)', True),
    ('P', 'pons (without PG)', False),
    ('MY', 'medulla', False),
    ('CBX', 'cerebellar cortex (lobules; the 2017 annotation has no cerebellar layers)', False),
    ('CBN', 'cerebellar nuclei: FN, IP, DN, VeCB', False),
    ('FT', 'fiber tracts (all descendants of "fiber tracts")', True),
    ('VS', 'ventricular system and fissures: VL, SEZ, chpl, V3, AQ, V4, c, plus "root" voxels', True),
]
NAMES = [c[0] for c in CLASSES]
N_CLASSES = len(CLASSES)
CID = {n: i for i, n in enumerate(NAMES)}
VISIBLE = np.array([c[2] for c in CLASSES])

# Cell-dense nuclei: Allen Nissl mean >= 1.18x the mean of a 50 um shell around the nucleus (fiber tracts and
# ventricles excluded) in the 25 um screen (results/atlas_prep/dense_nuclei_screen_25um.tsv), restricted to
# nuclei known to stand out in nuclear stains. Rejected by the screen: LH 0.89, MM parts 0.82-1.10, IO 1.05,
# IPN 1.05. MH (1.48) has its own class.
DENSE_NUCLEI = {'AD', 'TRS', 'STN', 'SO', 'ARH', 'SCH', 'PVH', 'VMH', 'PG', 'NLOT2'}
CA_FIELDS = ('CA1', 'CA2', 'CA3')
# extra generation labels appended after the Allen index (index len(lut) + k)
EXTRA_GEN = [('CA1sp', 'CA1'), ('CA2sp', 'CA2'), ('CA3sp', 'CA3')]

LAYER_RE = re.compile(r'(?:[Ll]ayer ?|, )(1|2/3|4|5|6a|6b)$')


def _layer(st_entry):
    m = LAYER_RE.search(st_entry['name'])
    if m:
        return m.group(1)
    a = st_entry['acronym']
    for suf in ('6a', '6b', '2/3', '1', '4', '5'):
        if a.endswith(suf):
            return suf
    return None


def allen_to_class(sid, st):
    """Class name of one Allen 2017 annotation id (CA1/CA2/CA3 -> 'CA-str'; their sp parts are extra labels)."""
    sid = int(sid)
    if sid == 0:
        return 'bg'
    e = st[sid]
    acr = e['acronym']
    path = [st[i]['acronym'] for i in e['path']]
    has = set(path)
    if sid == 997:
        return 'VS'                                  # unassigned 'root' voxels: fissures/meninges between structures
    if 'VS' in has:
        return 'VS'
    if 'fiber tracts' in has:
        return 'FT'
    if acr in ('DG-sg', 'DG-mo', 'DG-po'):
        return acr
    if acr in CA_FIELDS:
        return 'CA-str'
    if 'HPF' in has:
        return 'ENT' if 'ENT' in has else 'HPFo'
    if 'Isocortex' in has:
        lay = _layer(e)
        if lay is None:
            raise ValueError(f'isocortex label without layer: {sid} {acr} {e["name"]}')
        return {'1': 'L1', '2/3': 'L2/3', '4': 'L4', '5': 'L5', '6a': 'L6a', '6b': 'L6b'}[lay]
    if acr in DENSE_NUCLEI:
        return 'DN'
    if 'OLF' in has:
        return 'OB' if ('MOB' in has or 'AOB' in has) else 'OLFctx'
    if 'CTXsp' in has:
        return 'CTXsp'
    if 'STR' in has:
        if acr == 'CP':
            return 'CP'
        if has & {'ACB', 'FS', 'OT'}:
            return 'STRv'
        if 'LSX' in has or acr in ('LSc', 'LSr', 'LSv', 'SF', 'SH'):
            return 'LSX'
        return 'sAMY'
    if 'PAL' in has:
        return 'PAL'
    if 'TH' in has:
        return 'HAB' if acr == 'MH' else 'TH'
    if 'HY' in has:
        return 'HY'
    if 'MB' in has:
        return 'SCs' if 'SCs' in has else 'MB'
    if 'HB' in has:
        return 'P' if 'P' in has else 'MY'
    if 'CB' in has:
        return 'CBN' if 'CBN' in has else 'CBX'
    if acr in ('grey', 'CH', 'BS', 'CTX', 'CTXpl', 'CNU', 'IB'):
        raise ValueError(f'unassigned high-level label {sid} {acr}')
    raise ValueError(f'no class rule for {sid} {acr} ({"/".join(path)})')


def gen_label_table(lut, st):
    """Rows for every generation label: Allen index 0..len(lut)-1, then the three CA sp sublabels.
    Fields: gen, allen_id, acronym, class, lumen (empty space in many sections), dense (cell-dense, e.g. chpl),
    fiber (fiber tract)."""
    rows = []
    for g, sid in enumerate(lut):
        sid = int(sid)
        if sid == 0:
            rows.append(dict(gen=0, allen_id=0, acronym='outside', cls='bg', lumen=0, dense=0, fiber=0))
            continue
        e = st[sid]
        acr = e['acronym']
        path = {st[i]['acronym'] for i in e['path']}
        rows.append(dict(gen=g, allen_id=sid, acronym=acr, cls=allen_to_class(sid, st),
                         lumen=int(acr in ('VL', 'V3', 'AQ', 'V4', 'V4r', 'c', 'VS', 'root')),
                         dense=int(acr in ('chpl', 'SEZ') or acr in DENSE_NUCLEI or acr in ('MH', 'DG-sg')),
                         fiber=int('fiber tracts' in path)))
    acr2gen = {r['acronym']: r['gen'] for r in rows}
    for k, (name, field) in enumerate(EXTRA_GEN):
        rows.append(dict(gen=len(lut) + k, allen_id=st_id(st, field), acronym=name, cls=name, lumen=0, dense=1,
                         fiber=0, parent_gen=acr2gen[field]))
    return rows


def st_id(st, acr):
    for k, v in st.items():
        if v['acronym'] == acr:
            return k
    raise KeyError(acr)


def class_lut(rows):
    """gen label -> class index (uint8 array)."""
    out = np.zeros(max(r['gen'] for r in rows) + 1, np.uint8)
    for r in rows:
        out[r['gen']] = CID[r['cls']]
    return out


def allen_class_lut(st, allen_ids):
    """Allen ids (any iterable) -> class index dict, for real-section label maps (CA fields -> CA-str)."""
    return {int(s): CID[allen_to_class(int(s), st)] for s in allen_ids}


# display colours (RGB 0-1) for QC; visible classes saturated, context classes muted
_PALETTE = {
    'bg': (0, 0, 0), 'DG-sg': (1.0, 0.1, 0.1), 'DG-mo': (1.0, 0.6, 0.6), 'DG-po': (0.65, 0.0, 0.35),
    'CA1sp': (0.1, 0.9, 0.1), 'CA2sp': (0.9, 0.9, 0.1), 'CA3sp': (0.0, 0.7, 0.6), 'CA-str': (0.55, 0.8, 0.55),
    'HPFo': (0.35, 0.55, 0.35), 'ENT': (0.45, 0.6, 0.75),
    'L1': (0.95, 0.85, 0.75), 'L2/3': (0.2, 0.45, 1.0), 'L4': (0.1, 0.85, 0.95), 'L5': (0.6, 0.35, 0.95),
    'L6a': (1.0, 0.55, 0.1), 'L6b': (1.0, 0.85, 0.0),
    'OLFctx': (0.55, 0.45, 0.65), 'OB': (0.8, 0.5, 0.8), 'CTXsp': (0.55, 0.65, 0.8),
    'CP': (0.55, 0.7, 0.85), 'STRv': (0.45, 0.6, 0.75), 'LSX': (0.6, 0.75, 0.85), 'sAMY': (0.5, 0.65, 0.8),
    'PAL': (0.5, 0.55, 0.75), 'TH': (0.85, 0.55, 0.55), 'HAB': (1.0, 0.3, 0.8), 'HY': (0.85, 0.7, 0.55),
    'DN': (1.0, 0.45, 0.2), 'MB': (0.75, 0.55, 0.75), 'SCs': (0.95, 0.35, 0.95),
    'P': (0.95, 0.75, 0.55), 'MY': (0.95, 0.65, 0.65), 'CBX': (0.85, 0.85, 0.5), 'CBN': (0.75, 0.75, 0.35),
    'FT': (0.85, 0.85, 0.85), 'VS': (0.15, 0.25, 0.6),
}
PALETTE = np.array([_PALETTE[n] for n in NAMES], np.float32)
