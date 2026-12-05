"""Reading whole-section images from the major microscope vendors (README, "Input formats").

Every reader returns a `RawImage`: channel names, pixel size and a function that returns one 2D channel at a time.
`full_shape_yx` / `full_pixel_um` describe the full-resolution image (pyramid level 0). `get_channel` may read a
coarser pyramid level (`shape_yx`, `pixel_um`): the coarsest whose pixels are at most `max_level_um` (registration
works at 10 um; 0 reads full resolution). Exports (GeoJSON, ABBA/QuPath transforms) always use full-resolution pixel
coordinates.

Readers, chosen by file extension:
- tifffile: TIFF, OME-TIFF, BigTIFF, ImageJ TIFF, Hamamatsu NDPI, Aperio SVS, Leica SCN, Akoya/PerkinElmer QPTIFF and
  component-data TIFF, Philips TIFF, Zeiss LSM;
- czifile: Zeiss CZI; nd2: Nikon ND2; liffile: Leica LIF and LOF; oiffile: Olympus/Evident OIB and OIF;
- OpenCV: PNG and JPEG (they hold no pixel size);
- optional, OpenSlide (`slice2ccf[openslide]`): 3DHistech MRXS, Ventana BIF, Hamamatsu VMS;
- optional, Bio-Formats (`slice2ccf[bioformats]`, Java 11+): every other format Bio-Formats reads (Evident VSI and
  OIR, Zeiss ZVI, ...). It is also tried when a native reader fails. `SLICE2CCF_READER=bioformats` (or `openslide`)
  forces it.

Planes: the first time point, position and mosaic tile are used, and a Z stack is reduced to its maximum-intensity
projection. RGB images offer five channels: luminance, red, green, blue and max (the brightest of the three, for
fluorescence stored with a false colour); a Hamamatsu fluorescence NDPI is one channel named after its filter. A
single-channel image is used whatever channel name is asked for.

CZI notes
---------
* Zeiss ZEN often stores tiles with "ZSTD1" compression (CZI compression type 6). czifile 2019.x knows no
  zstd and silently returns zero-filled mosaics. For that version a zstd decoder is registered here (via
  imagecodecs), and tiles are read with one worker so that decoding errors surface. czifile >= 2026 reads
  zstd natively and is used through its newer API when installed.
* Only full-resolution tiles are used (pyramid tiles are skipped).
"""
import logging
import os
import re
import weakref
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)
LUMA = np.array([0.2125, 0.7154, 0.0721], np.float32)
RGB_NAMES = ['luminance', 'red', 'green', 'blue', 'max']


class MissingPixelSize(ValueError):
    pass


@dataclass
class RawImage:
    path: Path
    channel_names: list
    pixel_um: tuple                    # (dy, dx) of the arrays returned by get_channel
    shape_yx: tuple                    # size of the arrays returned by get_channel
    get_channel: Callable              # index -> 2D array
    meta: dict = field(default_factory=dict)
    full_shape_yx: tuple = None        # full-resolution (level 0) size; defaults to shape_yx
    full_pixel_um: tuple = None

    def __post_init__(self):
        self.path = Path(self.path)
        self.shape_yx = tuple(int(v) for v in self.shape_yx)
        self.pixel_um = tuple(float(v) for v in self.pixel_um)
        if self.full_shape_yx is None:
            self.full_shape_yx = self.shape_yx
        if self.full_pixel_um is None:
            self.full_pixel_um = self.pixel_um
        self.full_shape_yx = tuple(int(v) for v in self.full_shape_yx)
        self.full_pixel_um = tuple(float(v) for v in self.full_pixel_um)

    def channel_index(self, channel):
        """Channel by name (exact, case-insensitive), index ("0", 1), or unique name substring. A single-channel
        image returns its only channel."""
        names = [str(n) for n in self.channel_names]
        low = [n.lower() for n in names]
        c = str(channel).strip()
        if c.lower() in low:
            return low.index(c.lower())
        if isinstance(channel, (int, np.integer)) or c.isdigit():
            i = int(c)
            if not 0 <= i < len(names):
                raise ValueError(f'channel index {i} out of range; channels in {self.path.name}: {names}')
            return i
        hits = [i for i, n in enumerate(low) if c.lower() in n]
        if len(hits) == 1:
            return hits[0]
        if len(names) == 1:
            log.warning('%s has one channel (%r); it is used as %r', self.path.name, names[0], c)
            return 0
        raise ValueError(f'channel {channel!r} not found (or ambiguous); channels in {self.path.name}: {names}')

    def set_pixel_size(self, um):
        f = float(um) / self.full_pixel_um[1]
        self.full_pixel_um = (float(um), float(um))
        self.pixel_um = (self.pixel_um[0] * f, self.pixel_um[1] * f)


# ----------------------------------------------------------------------------- shared helpers
def _resolve_px(name, px_meta, override):
    """Full-resolution (dy, dx) um: --pixel-size wins (with a warning when it disagrees with the file); without
    either, a MissingPixelSize error asks for --pixel-size."""
    ok = px_meta is not None and all(v is not None and np.isfinite(v) and v > 0 for v in px_meta)
    if override is not None:
        if ok and abs(px_meta[1] - override) / override > 0.01:
            log.warning('--pixel-size %.4g um overrides the file metadata (%.4g um)', override, px_meta[1])
        return float(override), float(override)
    if not ok:
        raise MissingPixelSize(f'{name}: no pixel size in the file metadata; pass --pixel-size (um/px)')
    return float(px_meta[0]), float(px_meta[1])


def _pick_level(px, full_yx, level_shapes, max_level_um):
    """Index of the coarsest level whose pixels are at most max_level_um (0 for full resolution)."""
    best = 0
    if max_level_um and max_level_um > 0:
        for i, sh in enumerate(level_shapes):
            if px[1] * full_yx[1] / sh[1] <= max_level_um + 1e-9:
                best = i
    return best


def _plane(a, axes, c=None, rgb='luminance'):
    """One 2D plane of an N-d array (numpy or dask) with axes like 'TCZYX' or 'CYXS': channel c on the C axis,
    the first index of T, P, M and other axes, the maximum over Z; RGB samples (S) reduced to `rgb` (one of
    RGB_NAMES)."""
    axes = axes.upper()
    key, rest = [], []
    for ax in axes:
        if ax in 'YXZS':
            key.append(slice(None))
            rest.append(ax)
        elif ax == 'C':
            key.append(0 if c is None else int(c))
        else:
            key.append(0)
    a = a[tuple(key)]
    if 'Z' in rest:
        zi = rest.index('Z')
        a = a.max(axis=zi) if a.shape[zi] > 1 else a[(slice(None),) * zi + (0,)]
        rest.remove('Z')
    a = np.asarray(a)
    if 'S' in rest:
        si = rest.index('S')
        a = np.moveaxis(a, si, -1)
        if a.shape[-1] < 3:
            a = a[..., 0]
        elif rgb == 'luminance':
            a = a[..., :3].astype(np.float32) @ LUMA
        elif rgb == 'max':
            a = a[..., :3].max(axis=-1)
        else:
            a = a[..., ('red', 'green', 'blue').index(rgb)]
        rest.remove('S')
    if rest == ['X', 'Y']:
        a = a.T
    return a


def _to_2d(a):
    """Squeeze leading singleton axes; RGB(A) -> luminance; extra planes -> first plane."""
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[-1] in (3, 4) and a.shape[0] > 4:
        return a[..., :3].astype(np.float32) @ LUMA
    while a.ndim > 2:
        a = a[0]
    return a


# ----------------------------------------------------------------------------- CZI
def _czi_channel_names(xml):
    """Channel names: the Name of each Information/Image/Dimensions channel, else the Name another Channel element
    (display settings) gives the same Id, else its Fluor, else its Id."""
    root = ET.fromstring(xml)
    named = {c.get('Id'): c.get('Name') for c in root.iter('Channel') if c.get('Id') and c.get('Name')}
    chans = root.findall('.//Metadata/Information/Image/Dimensions/Channels/Channel')
    return [c.get('Name') or named.get(c.get('Id')) or (c.findtext('Fluor') or '').strip() or c.get('Id')
            for c in chans]


def _czi_pixel_um(xml):
    root = ET.fromstring(xml)
    d = {}
    for e in root.findall('.//Metadata/Scaling/Items/Distance'):
        v = e.find('Value')
        if v is not None and v.text:
            d[e.get('Id')] = float(v.text) * 1e6
    return (d['Y'], d['X']) if 'X' in d and 'Y' in d else None


def zstd1_decode(data, dtype='<u2'):
    """Zeiss 'ZSTD1' subblock payload: [header size, (chunk id 1, flags)] + zstd stream.
    flags bit 0 = hi/lo byte packing (low bytes of all pixels first, then the high bytes; 16-bit only)."""
    import imagecodecs
    data = bytes(data)
    hs = data[0]
    hilo = hs >= 3 and data[1] == 1 and (data[2] & 1) == 1
    out = np.frombuffer(imagecodecs.zstd_decode(data[hs:]), np.uint8)
    if hilo:
        n = out.size // 2
        tmp = np.empty(out.size, np.uint8)
        tmp[0::2], tmp[1::2] = out[:n], out[n:]
        out = tmp
    return out.view(dtype)


def _legacy_czifile(czifile):
    return not hasattr(czifile, 'CziImage')


def _read_czi_legacy(path, czifile, pixel_um):
    """czifile 2019.x: register zstd decoders for this file's pixel type, read full-resolution tiles."""
    import imagecodecs
    with czifile.CziFile(str(path)) as czi:
        xml = czi.metadata()
        names = _czi_channel_names(xml)
        px = _resolve_px(Path(path).name, _czi_pixel_um(xml), pixel_um)
        ents = czi.filtered_subblock_directory
        full = [de for de in ents
                if all(s == t for a, s, t in zip(de.axes, de.stored_shape, de.shape) if a in 'XY')]
        if full and len(full) < len(ents):
            czi.filtered_subblock_directory = full          # lazy attribute: set before shape/start are read
        dtype = np.dtype(czi.dtype)
        if dtype.kind != 'u' or dtype.itemsize not in (1, 2):
            raise ValueError(f'unsupported CZI pixel type {dtype}')
        dt = '<u2' if dtype.itemsize == 2 else 'u1'
        czifile.czifile.DECOMPRESS[5] = lambda d: np.frombuffer(imagecodecs.zstd_decode(bytes(d)), dt)
        czifile.czifile.DECOMPRESS[6] = lambda d: zstd1_decode(d, dt)
        axes = czi.axes
        arr = czi.asarray(max_workers=1)   # one worker: czifile's thread pool would swallow decoding errors
    nc = dict(zip(axes, arr.shape)).get('C', 1)
    if not _plane(arr, axes, 0)[::50, ::50].any():
        raise ValueError(f'{path}: decoded mosaic is all zeros (unsupported compression?)')
    if len(names) != nc:
        names = [f'C{i}' for i in range(nc)]
    sh = dict(zip(axes, arr.shape))
    return RawImage(Path(path), names, px, (sh['Y'], sh['X']), lambda i: _plane(arr, axes, i),
                    {'format': 'czi', 'reader': f'czifile {getattr(czifile, "__version__", "?")} + zstd decoder'})


def _read_czi_modern(path, czifile, pixel_um):
    """czifile >= 2026: native zstd; scenes merged into one mosaic; full resolution."""
    czi = czifile.CziFile(str(path))
    xml = czi.metadata()
    names = _czi_channel_names(xml)
    px = _resolve_px(Path(path).name, _czi_pixel_um(xml), pixel_um)
    keys = list(czi.scenes.keys())
    img = czi.scenes() if len(keys) > 1 else czi.scenes[keys[0]]
    sizes = dict(img.sizes)
    nc = sizes.get('C', 1)
    if len(names) != nc:
        names = list(getattr(img, 'channels', None) or [f'C{i}' for i in range(nc)])
    sel = {k: 0 for k in sizes if k not in ('C', 'Y', 'X', 'S', 'Z')}

    def get(i):
        kw = dict(sel)
        if 'C' in sizes:
            kw['C'] = i
        sub = img(**kw)
        a = sub.asarray(fillvalue=0)
        return _plane(a, ''.join(k for k in sub.sizes), None)

    return RawImage(Path(path), names, px, (sizes['Y'], sizes['X']), get,
                    {'format': 'czi', 'reader': f'czifile {getattr(czifile, "__version__", "?")}'})


def read_czi(path, pixel_um=None, max_level_um=2.5):
    import czifile
    if _legacy_czifile(czifile):
        return _read_czi_legacy(path, czifile, pixel_um)
    return _read_czi_modern(path, czifile, pixel_um)


# ----------------------------------------------------------------------------- TIFF family
_UNIT_UM = {'µm': 1.0, 'um': 1.0, 'micron': 1.0, 'microns': 1.0, 'micrometer': 1.0, 'nm': 1e-3, 'mm': 1e3,
            'cm': 1e4, 'm': 1e6}
TIFF_EXT = ('.tif', '.tiff', '.btf', '.tf2', '.tf8', '.ndpi', '.svs', '.scn', '.qptiff', '.lsm')


def _ome_info(ome_xml):
    root = ET.fromstring(ome_xml)
    ns = {'ome': root.tag.split('}')[0].strip('{')} if root.tag.startswith('{') else None
    pix = root.find('.//ome:Image/ome:Pixels', ns) if ns else root.find('.//Image/Pixels')
    if pix is None:
        return None, None
    chans = pix.findall('ome:Channel', ns) if ns else pix.findall('Channel')
    names = [c.get('Name') or c.get('ID') for c in chans]
    px = None
    if pix.get('PhysicalSizeX') and pix.get('PhysicalSizeY'):
        ux = _UNIT_UM.get(pix.get('PhysicalSizeXUnit', 'µm'))
        uy = _UNIT_UM.get(pix.get('PhysicalSizeYUnit', 'µm'))
        if ux and uy:
            px = (float(pix.get('PhysicalSizeY')) * uy, float(pix.get('PhysicalSizeX')) * ux)
    return names, px


def _resolution_px(page):
    """Pixel size from the TIFF resolution tags (inch or cm). Values of 50 um and more (72, 96 or 300 dpi defaults)
    are not microscope pixel sizes and count as missing."""
    tags = page.tags
    xr, yr, unit = tags.get('XResolution'), tags.get('YResolution'), tags.get('ResolutionUnit')
    if xr is None or yr is None:
        return None
    per = {2: 25400.0, 3: 10000.0}.get(int(unit.value) if unit is not None else 2)
    try:
        fx, fy = xr.value[0] / xr.value[1], yr.value[0] / yr.value[1]
    except (TypeError, ZeroDivisionError, IndexError):
        return None
    if per is None or fx <= 0 or fy <= 0:
        return None
    px = (per / fy, per / fx)
    return px if px[1] < 50.0 else None


def _xml_ns(root):
    return {'s': root.tag.split('}')[0].strip('{')} if root.tag.startswith('{') else None


def _scn_info(xml, series):
    """Leica SCN: the image matching the series (by name, else the largest), its channel names and pixel size
    (view size in nm over pixel count)."""
    root = ET.fromstring(xml)
    ns = _xml_ns(root)
    images = root.findall('.//s:image', ns) if ns else root.findall('.//image')
    if not images:
        return None, None

    def area(im):
        p = im.find('s:pixels', ns) if ns else im.find('pixels')
        return float(p.get('sizeX', 0)) * float(p.get('sizeY', 0)) if p is not None else 0.0

    named = [im for im in images if im.get('name') and im.get('name') == getattr(series, 'name', None)]
    im = named[0] if named else max(images, key=area)
    pix = im.find('s:pixels', ns) if ns else im.find('pixels')
    view = im.find('s:view', ns) if ns else im.find('view')
    px = None
    if pix is not None and view is not None and pix.get('sizeX') and view.get('sizeX'):
        dx = float(view.get('sizeX')) / 1000.0 / float(pix.get('sizeX'))
        dy = float(view.get('sizeY')) / 1000.0 / float(pix.get('sizeY')) if pix.get('sizeY') else dx
        px = (dy, dx)
    chans = im.findall('.//s:channelSettings/s:channel', ns) if ns else im.findall('.//channelSettings/channel')
    names = [c.get('name') for c in sorted(chans, key=lambda c: int(c.get('index', 0)))] or None
    return names, px


def _qpi_names(pages):
    """Akoya/PerkinElmer QPI: each channel page's XML description names its marker (<Name>, else <Biomarker>)."""
    out = []
    for pg in pages:
        d = re.sub(r'^\s*<\?xml[^>]*\?>', '', getattr(pg, 'description', '') or '')
        try:
            root = ET.fromstring(d)
            out.append((root.findtext('Name') or root.findtext('Biomarker') or '').strip() or None)
        except ET.ParseError:
            out.append(None)
    return out


def _philips_px(xml):
    m = re.search(r'DICOM_PIXEL_SPACING"[^>]*>\s*&quot;?([0-9.eE+-]+)&quot;?\s+&quot;?([0-9.eE+-]+)', xml) or \
        re.search(r'DICOM_PIXEL_SPACING"[^>]*>\s*"?([0-9.eE+-]+)"?\s+"?([0-9.eE+-]+)', xml)
    return (float(m.group(1)) * 1e3, float(m.group(2)) * 1e3) if m else None


def _yx(series):
    sh = dict(zip(series.axes.upper(), series.shape))
    return sh.get('Y', 0), sh.get('X', 0)


def read_tiff(path, pixel_um=None, max_level_um=2.5):
    """TIFF and the TIFF-based slide formats (tifffile). The main series is the OME series, else the largest."""
    import tifffile
    tf = tifffile.TiffFile(str(path))
    if tf.is_ome:
        s = tf.series[0]
    else:
        s = max(tf.series, key=lambda x: _yx(x)[0] * _yx(x)[1])
    axes = s.axes.upper()
    names, px, fmt = None, None, 'tiff'
    if tf.is_ome and tf.ome_metadata:
        names, px = _ome_info(tf.ome_metadata)
        fmt = 'ome-tiff'
    elif tf.is_imagej and tf.imagej_metadata:
        unit = str(tf.imagej_metadata.get('unit', '')).replace('\\u00B5', 'µ')
        tags = tf.pages[0].tags
        xr, yr = tags.get('XResolution'), tags.get('YResolution')
        if unit in _UNIT_UM and xr is not None and yr is not None:
            fx, fy = xr.value[1] / xr.value[0], yr.value[1] / yr.value[0]
            px = (fy * _UNIT_UM[unit], fx * _UNIT_UM[unit])
        fmt = 'imagej-tiff'
    elif getattr(tf, 'is_svs', False):
        m = re.search(r'MPP\s*=\s*([0-9.]+)', tf.pages[0].description or '')
        px = (float(m.group(1)), float(m.group(1))) if m else None
        fmt = 'svs'
    elif getattr(tf, 'is_scn', False):
        names, px = _scn_info(tf.scn_metadata, s)
        fmt = 'scn'
    elif getattr(tf, 'is_philips', False):
        px = _philips_px(tf.philips_metadata or '')
        fmt = 'philips-tiff'
    elif getattr(tf, 'is_lsm', False):
        md = tf.lsm_metadata or {}
        if md.get('VoxelSizeX') and md.get('VoxelSizeY'):
            px = (float(md['VoxelSizeY']) * 1e6, float(md['VoxelSizeX']) * 1e6)
        cn = (md.get('ChannelColors') or {}).get('ColorNames')
        names = list(cn) if cn else None
        fmt = 'lsm'
    if getattr(tf, 'is_ndpi', False):
        fmt = 'ndpi'
    if getattr(tf, 'is_qpi', False):
        fmt = 'qptiff'
    keyframe = s.pages[0] if s.pages and s.pages[0] is not None else tf.pages[0]
    if px is None:
        px = _resolution_px(getattr(keyframe, 'keyframe', keyframe))
    px = _resolve_px(Path(path).name, px, pixel_um)
    levels = list(getattr(s, 'levels', None) or [s])
    full = _yx(s)
    li = _pick_level(px, full, [_yx(lv) for lv in levels], max_level_um)
    level = levels[li]
    lyx = _yx(level)
    lpx = (px[0] * full[0] / lyx[0], px[1] * full[1] / lyx[1])
    sh = dict(zip(axes, s.shape))
    cax = 'C' if 'C' in axes else ('I' if 'I' in axes and 'S' not in axes else None)
    nc = sh.get(cax, 1) if cax else 1
    if fmt == 'qptiff' and cax:
        qn = _qpi_names(list(level.pages)[:nc])
        names = qn if all(qn) else names
    rgb = 'S' in axes and sh['S'] in (3, 4) and cax is None
    ndpi_fl = None
    if fmt == 'ndpi':
        t = tf.pages[0].tags.get(65434)                 # NDPI filter / channel name; set for fluorescence scans
        ndpi_fl = str(t.value).strip() if t is not None and str(t.value).strip() else None
    if rgb and ndpi_fl:
        names = [ndpi_fl]
    elif rgb:
        names = list(RGB_NAMES)
    elif not names or len(names) != nc:
        names = [f'C{i}' for i in range(nc)]
    pax = axes.replace('I', 'C') if cax == 'I' else axes
    pages = list(level.pages)
    per_page = cax is not None and pax.index('C') == 0 and len(pages) == nc and pax[1:] in ('YX', 'YXS')
    cache = {}

    def get(i):
        if per_page:
            return _plane(np.asarray(pages[i].asarray()), pax[1:], None)
        if 'a' not in cache:
            cache['a'] = level.asarray()
        if rgb:
            return _plane(cache['a'], pax, None, 'max' if ndpi_fl else RGB_NAMES[i])
        return _plane(cache['a'], pax, i)

    img = RawImage(Path(path), names, lpx, lyx, get,
                   {'format': fmt, 'reader': f'tifffile {tifffile.__version__}', 'axes': axes, 'pyramid_level': li},
                   full, px)
    weakref.finalize(img, tf.close)
    return img


# ----------------------------------------------------------------------------- Nikon ND2
def read_nd2(path, pixel_um=None, max_level_um=2.5):
    import nd2
    f = nd2.ND2File(str(path))
    sizes = dict(f.sizes)
    axes = ''.join(sizes)
    md = f.metadata
    chans = list(getattr(md, 'channels', None) or [])
    names = [c.channel.name for c in chans]
    px_meta = None
    if chans:
        vol = chans[0].volume
        cal = getattr(vol, 'axesCalibrated', None)
        step = getattr(vol, 'axesCalibration', None)
        if step and (cal is None or (cal[0] and cal[1])):
            px_meta = (float(step[1]), float(step[0]))
    px = _resolve_px(Path(path).name, px_meta, pixel_um)
    nc = sizes.get('C', 1)
    rgb = 'S' in sizes and 'C' not in sizes
    if rgb:
        names = list(RGB_NAMES)
    elif len(names) != nc:
        names = [f'C{i}' for i in range(nc)]
    arr = f.to_dask()

    def get(i):
        return _plane(arr, axes, None, RGB_NAMES[i]) if rgb else _plane(arr, axes, i)

    img = RawImage(Path(path), names, px, (sizes['Y'], sizes['X']), get,
                   {'format': 'nd2', 'reader': f'nd2 {getattr(nd2, "__version__", "?")}', 'axes': axes})
    weakref.finalize(img, f.close)
    return img


# ----------------------------------------------------------------------------- Leica LIF / LOF
def read_lif(path, pixel_um=None, max_level_um=2.5):
    """Leica LIF and LOF (liffile). A LIF holds many images: the largest (by Y x X) is used."""
    import liffile
    lif = liffile.LifFile(str(path))
    images = [im for im in lif.images]
    if not images:
        raise ValueError(f'{Path(path).name}: no image in the file')
    im = max(images, key=lambda m: int(m.sizes.get('Y', 0)) * int(m.sizes.get('X', 0)))
    sizes = dict(im.sizes)
    axes = ''.join(im.dims).upper()
    if int(sizes.get('M', 1)) > 1:
        log.warning('%s: %r holds %d mosaic tiles that are not merged; tile 0 is used (export a merged image from '
                    'LAS X)', Path(path).name, im.name, int(sizes['M']))
    px_meta = None
    try:
        cy, cx = np.asarray(im.coords['Y'], float), np.asarray(im.coords['X'], float)
        if cy.size > 1 and cx.size > 1:
            px_meta = (abs(cy[1] - cy[0]) * 1e6, abs(cx[1] - cx[0]) * 1e6)      # liffile coordinates are in meters
    except (KeyError, TypeError):
        pass
    px = _resolve_px(Path(path).name, px_meta, pixel_um)
    nc = int(sizes.get('C', 1))
    names = None
    try:
        names = [str(v) for v in np.asarray(im.coords['C']).tolist()]
    except (KeyError, TypeError):
        pass
    rgb = 'S' in sizes and 'C' not in sizes
    if rgb:
        names = list(RGB_NAMES)
    elif not names or len(names) != nc:
        names = [f'C{i}' for i in range(nc)]
    cache = {}

    def get(i):
        if 'a' not in cache:
            cache['a'] = im.asarray()
        return _plane(cache['a'], axes, None, RGB_NAMES[i]) if rgb else _plane(cache['a'], axes, i)

    if len(images) > 1:
        log.info('%s: %d images; using %r (%d x %d px)', Path(path).name, len(images), im.name, sizes.get('X', 0),
                 sizes.get('Y', 0))
    img = RawImage(Path(path), names, px, (sizes['Y'], sizes['X']), get,
                   {'format': 'lif', 'reader': f'liffile {getattr(liffile, "__version__", "?")}', 'axes': axes,
                    'image': im.name})
    weakref.finalize(img, lif.close)
    return img


# ----------------------------------------------------------------------------- Olympus OIB / OIF
def _oif_float(v):
    """OIF settings numbers: plain, or written with a decimal comma ('0,207.0' = 0.207, '211,761.0' = 211.761)."""
    if isinstance(v, (int, float)):
        return float(v)
    t = str(v).strip().strip('"')
    try:
        return float(t)
    except ValueError:
        m = re.fullmatch(r'(-?\d+),(\d+)(\.0*)?', t)
        if m:
            return float(f'{m.group(1)}.{m.group(2)}')
        return float(t.replace(',', '.'))


def read_oif(path, pixel_um=None, max_level_um=2.5):
    import oiffile
    f = oiffile.OifFile(str(path))
    axes = f.axes.upper()
    sh = dict(zip(axes, f.shape))
    m = f.mainfile
    px_meta = None
    ref = m.get('Reference Image Parameter', {})
    try:
        wu = _UNIT_UM.get(str(ref.get('WidthUnit', 'um')).strip('"').lower(), 1.0)
        hu = _UNIT_UM.get(str(ref.get('HeightUnit', 'um')).strip('"').lower(), 1.0)
        px_meta = (_oif_float(ref['HeightConvertValue']) * hu, _oif_float(ref['WidthConvertValue']) * wu)
    except (KeyError, TypeError, ValueError):
        pass
    px = _resolve_px(Path(path).name, px_meta, pixel_um)
    nc = sh.get('C', 1)
    names = []
    for i in range(1, nc + 1):
        sec = m.get(f'Channel {i} Parameters', {})
        names.append(str(sec.get('DyeName') or sec.get('ChannelName') or f'C{i - 1}').strip('"'))
    if len(names) != nc:
        names = [f'C{i}' for i in range(nc)]
    cache = {}

    def get(i):
        if 'a' not in cache:
            cache['a'] = f.asarray()
        return _plane(cache['a'], axes, i)

    img = RawImage(Path(path), names, px, (sh['Y'], sh['X']), get,
                   {'format': 'oif', 'reader': f'oiffile {getattr(oiffile, "__version__", "?")}', 'axes': axes})
    weakref.finalize(img, f.close)
    return img


# ----------------------------------------------------------------------------- PNG / JPEG
def read_plain(path, pixel_um=None, max_level_um=2.5):
    import cv2
    px = _resolve_px(Path(path).name, None, pixel_um)
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError(f'cannot read {path}')
    if a.ndim == 3:
        rgb = a[..., :3][..., ::-1]
        return RawImage(Path(path), list(RGB_NAMES), px, rgb.shape[:2],
                        lambda i: _plane(rgb, 'YXS', None, RGB_NAMES[i]), {'format': Path(path).suffix.lower().lstrip('.')})
    return RawImage(Path(path), ['luminance'], px, a.shape, lambda i: a,
                    {'format': Path(path).suffix.lower().lstrip('.')})


# ----------------------------------------------------------------------------- OpenSlide (optional)
OPENSLIDE_EXT = ('.mrxs', '.bif', '.vms', '.vmu')


def read_openslide(path, pixel_um=None, max_level_um=2.5):
    try:
        import openslide
    except ImportError as e:
        raise ImportError(f'{Path(path).name}: this format is read with OpenSlide: pip install "slice2ccf[openslide]"') from e
    s = openslide.OpenSlide(str(path))
    mx = s.properties.get(openslide.PROPERTY_NAME_MPP_X)
    my = s.properties.get(openslide.PROPERTY_NAME_MPP_Y)
    px = _resolve_px(Path(path).name, (float(my), float(mx)) if mx and my else None, pixel_um)
    full = (s.dimensions[1], s.dimensions[0])
    shapes = [(h, w) for w, h in s.level_dimensions]
    li = _pick_level(px, full, shapes, max_level_um)
    lyx = shapes[li]
    lpx = (px[0] * full[0] / lyx[0], px[1] * full[1] / lyx[1])
    cache = {}

    def get(i):
        if 'a' not in cache:
            cache['a'] = np.asarray(s.read_region((0, 0), li, (lyx[1], lyx[0])))
        return _plane(cache['a'], 'YXS', None, RGB_NAMES[i])

    return RawImage(Path(path), list(RGB_NAMES), lpx, lyx, get,
                    {'format': s.properties.get('openslide.vendor', 'openslide'),
                     'reader': f'openslide {getattr(openslide, "__version__", "?")}', 'pyramid_level': li}, full, px)


# ----------------------------------------------------------------------------- Bio-Formats (optional)
def _use_system_java():
    """Bio-Formats runs in the JVM that scyjava starts. With JAVA_HOME set, that Java is used instead of one scyjava
    would download."""
    jh = os.environ.get('JAVA_HOME')
    if not jh or not (Path(jh) / 'bin' / 'java').exists():
        return
    try:
        import scyjava
        if not scyjava.jvm_started():
            scyjava.config.set_java_constraints(fetch='never')
    except Exception as e:                           # an older scyjava: it keeps its own choice
        log.debug('scyjava java constraints not set: %s', e)


def read_bioformats(path, pixel_um=None, max_level_um=2.5):
    """Any format Bio-Formats reads (bioio-bioformats; Java 11+). The largest series is used."""
    try:
        import bioio_bioformats
        from bioio import BioImage
        _use_system_java()
    except ImportError as e:
        raise ImportError(f'{Path(path).name}: reading this format needs Bio-Formats: pip install '
                          f'"slice2ccf[bioformats]" (and Java 11 or newer)') from e
    img = BioImage(str(path), reader=bioio_bioformats.Reader)
    scenes = list(img.scenes)
    best, area = None, -1
    for sc in scenes:
        try:
            img.set_scene(sc)
            a = int(img.dims.Y) * int(img.dims.X)
        except Exception as e:                       # some label/macro series fail in Bio-Formats
            log.info('%s: Bio-Formats series %r skipped (%s)', Path(path).name, sc, e)
            continue
        if a > area:
            best, area = sc, a
    if best is None:
        raise ValueError(f'{Path(path).name}: Bio-Formats could not open any series')
    img.set_scene(best)
    pps = img.physical_pixel_sizes
    px = _resolve_px(Path(path).name, (pps.Y, pps.X) if pps.Y and pps.X else None, pixel_um)
    full = (int(img.dims.Y), int(img.dims.X))
    levels = list(getattr(img, 'resolution_levels', None) or (0,))
    shapes = []
    for lv in levels:
        img.set_resolution_level(lv)
        shapes.append((int(img.dims.Y), int(img.dims.X)))
    li = _pick_level(px, full, shapes, max_level_um)
    img.set_resolution_level(levels[li])
    lyx = shapes[li]
    lpx = (px[0] * full[0] / lyx[0], px[1] * full[1] / lyx[1])
    order = img.dims.order
    sizes = {ax: int(getattr(img.dims, ax)) for ax in order}
    nc = sizes.get('C', 1)
    names = [str(c) for c in (img.channel_names or [])]
    rgb = sizes.get('S', 1) in (3, 4) and nc == 1
    if rgb:
        names = list(RGB_NAMES)
    elif len(names) != nc:
        names = [f'C{i}' for i in range(nc)]
    data = img.get_image_dask_data(order)

    def get(i):
        return _plane(data, order, None, RGB_NAMES[i]) if rgb else _plane(data, order, i)

    return RawImage(Path(path), names, lpx, lyx, get,
                    {'format': 'bioformats', 'reader': f'bioio-bioformats {getattr(bioio_bioformats, "__version__", "?")}',
                     'series': str(best), 'pyramid_level': li}, full, px)


# ----------------------------------------------------------------------------- dispatch
def _available(module):
    import importlib.util
    return importlib.util.find_spec(module) is not None


def _native(name):
    if name.endswith('.czi'):
        return read_czi
    if name.endswith(TIFF_EXT):
        return read_tiff
    if name.endswith('.nd2'):
        return read_nd2
    if name.endswith(('.lif', '.lof')):
        return read_lif
    if name.endswith(('.oib', '.oif')):
        return read_oif
    if name.endswith(('.png', '.jpg', '.jpeg')):
        return read_plain
    return None


def read_image(path, pixel_um=None, max_level_um=2.5, reader=None):
    """Open a section image of any supported format. `pixel_um` overrides or supplies the full-resolution pixel
    size; `max_level_um` picks the pyramid level (0 = full resolution); `reader` (or $SLICE2CCF_READER): 'auto',
    'bioformats' or 'openslide'."""
    p = Path(path)
    name = p.name.lower()
    reader = (reader or os.environ.get('SLICE2CCF_READER') or 'auto').lower()
    if reader == 'bioformats':
        return read_bioformats(p, pixel_um, max_level_um)
    if reader == 'openslide':
        return read_openslide(p, pixel_um, max_level_um)
    if reader != 'auto':
        raise ValueError(f'unknown reader {reader!r} (auto, bioformats, openslide)')
    native = _native(name)
    if native is not None:
        try:
            return native(p, pixel_um, max_level_um)
        except (MissingPixelSize, FileNotFoundError):
            raise
        except Exception as e:
            if not _available('bioio_bioformats'):
                raise
            log.warning('%s: the native reader failed (%s); trying Bio-Formats', p.name, e)
            return read_bioformats(p, pixel_um, max_level_um)
    if name.endswith(OPENSLIDE_EXT) and _available('openslide'):
        return read_openslide(p, pixel_um, max_level_um)
    if _available('bioio_bioformats'):
        return read_bioformats(p, pixel_um, max_level_um)
    extra = 'slice2ccf[openslide]' if name.endswith(OPENSLIDE_EXT) else 'slice2ccf[bioformats] (Java 11+)'
    raise ValueError(f'{p.name}: no reader for this format is installed. Install {extra}, or convert the image to '
                     f'OME-TIFF (README, "Input formats").')


# ----------------------------------------------------------------------------- conversion
def _down2(a):
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    b = a[:h, :w].astype(np.float32).reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    if np.issubdtype(a.dtype, np.integer):
        b = np.clip(np.rint(b), np.iinfo(a.dtype).min, np.iinfo(a.dtype).max).astype(a.dtype)
    return b.astype(a.dtype, copy=False)


def write_ome_pyramid(path, a, pixel_um_yx, channel_name, tile=512, min_size=1024):
    """One 2D channel as a tiled, deflate-compressed, pyramidal OME-TIFF (BigTIFF): level 0 at the given pixel size,
    then 2x averages down to `min_size` px, as SubIFDs."""
    import tifffile
    a = np.ascontiguousarray(a)
    levels = []
    b = a
    while max(b.shape) > min_size and min(b.shape) >= 2:
        b = _down2(b)
        levels.append(b)
    opts = dict(photometric='minisblack', tile=(tile, tile), compression='zlib', compressionargs={'level': 6},
                resolutionunit='CENTIMETER')
    if np.issubdtype(a.dtype, np.integer):
        opts['predictor'] = True
    dy, dx = pixel_um_yx
    meta = {'axes': 'YX', 'PhysicalSizeX': dx, 'PhysicalSizeY': dy, 'PhysicalSizeXUnit': 'µm',
            'PhysicalSizeYUnit': 'µm', 'Channel': {'Name': [str(channel_name)]}}
    with tifffile.TiffWriter(str(path), bigtiff=True, ome=True) as tw:
        tw.write(a, subifds=len(levels), metadata=meta, resolution=(1e4 / dx, 1e4 / dy), **opts)
        for k, b in enumerate(levels, start=1):
            f = 2 ** k
            tw.write(b, subfiletype=1, resolution=(1e4 / (dx * f), 1e4 / (dy * f)), **opts)
    return len(levels) + 1


def convert(src, out, channel='DAPI', pixel_um=None, max_pixel_um=0.0, reader=None, overwrite=False):
    """The registration channel of any readable image as a pyramidal OME-TIFF (`slice2ccf convert`). Full
    resolution unless `max_pixel_um` asks for the coarsest pyramid level at most that size. Returns a summary."""
    out = Path(out)
    if out.exists() and not overwrite:
        raise FileExistsError(f'{out} exists (pass --overwrite)')
    raw = read_image(src, pixel_um, max_level_um=max_pixel_um or 0.0, reader=reader)
    ci = raw.channel_index(channel)
    a = np.asarray(raw.get_channel(ci))
    if a.dtype == np.float64:
        a = a.astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.part')
    n = write_ome_pyramid(tmp, a, raw.pixel_um, raw.channel_names[ci])
    tmp.replace(out)
    return {'input': str(src), 'output': str(out), 'channel': str(raw.channel_names[ci]), 'shape_yx': list(a.shape),
            'pixel_um': list(raw.pixel_um), 'levels': n, 'dtype': str(a.dtype), 'reader': raw.meta}


def safe_name(s):
    return re.sub(r'[^A-Za-z0-9._-]+', '_', str(s)).strip('_') or 'section'
