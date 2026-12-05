"""From a raw section image to the working images: channels at ~10 um/px, tissue mask, focus map."""
import logging
import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from .readers import RawImage, read_image, safe_name

log = logging.getLogger(__name__)
WORK_UM = 10.0


@dataclass
class Section:
    name: str
    path: str
    kind: str                       # 'whole' or 'hemi'
    reg_channel: str
    channels: dict                  # channel name -> float32 image on the working grid
    spacing_um_yx: tuple            # exact pixel spacing of the working grid
    scale_full_per_px_yx: tuple     # full-resolution pixels per working pixel
    full_shape_yx: tuple
    full_pixel_um: tuple
    mask: np.ndarray                # tissue mask (bool), holes filled
    mask_threshold: float           # Otsu threshold on smoothed log intensity
    focus: np.ndarray = None        # log10 focus metric on the working grid (optional)
    info: dict = field(default_factory=dict)

    @property
    def reg(self):
        return self.channels[self.reg_channel]

    @property
    def shape(self):
        return self.mask.shape

    def centre_um(self):
        yy, xx = np.nonzero(self.mask)
        return (xx.mean() * self.spacing_um_yx[1], yy.mean() * self.spacing_um_yx[0])


def downsample_to(img, pixel_um, full_shape_yx, full_pixel_um, um=WORK_UM):
    """Area-average `img` (pixel size `pixel_um`) to ~`um` per pixel. Returns (image, spacing_um_yx,
    scale_full_per_px_yx); spacing and scale refer to the full-resolution image."""
    import cv2
    H, W = img.shape
    h = max(1, int(round(full_shape_yx[0] * full_pixel_um[0] / um)))
    w = max(1, int(round(full_shape_yx[1] * full_pixel_um[1] / um)))
    a = img.astype(np.float32, copy=False)
    k = int(max(1, min(H / h, W / w) // 2))
    if max(H, W) > 32000 and k > 1:            # very large images: exact k x k block means first
        Hk, Wk = (H // k) * k, (W // k) * k
        a = a[:Hk, :Wk].reshape(Hk // k, k, Wk // k, k).mean(axis=(1, 3), dtype=np.float32)
    small = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    Hf, Wf = full_shape_yx
    spacing = (Hf * full_pixel_um[0] / h, Wf * full_pixel_um[1] / w)
    return small.astype(np.float32), spacing, (Hf / h, Wf / w)


def tissue_mask(img10):
    """Tissue mask on the ~10 um image: smooth, Otsu on log intensity, clean up, keep big pieces, fill holes."""
    from skimage import filters, morphology
    im = ndi.gaussian_filter(np.log1p(np.maximum(img10, 0).astype(np.float32)), 2)
    t = filters.threshold_otsu(im)
    m = im > t
    m = morphology.binary_opening(m, morphology.disk(2))
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        keep = np.flatnonzero(sizes >= 0.02 * sizes.max()) + 1   # drop debris < 2% of the largest piece
        m = np.isin(lab, keep)
    m = ndi.binary_fill_holes(morphology.binary_closing(m, morphology.disk(5)))
    return m, float(t)


def norm_section(img, mask, lo=1.0, hi=99.5):
    """Scale to [0, 1]: percentiles inside the tissue, floor at the background median."""
    a, b = np.percentile(img[mask], [lo, hi])
    bg = np.median(img[~mask]) if (~mask).any() else a
    a = max(a, bg)
    return np.clip((img - a) / (b - a), 0, 1).astype(np.float32)


def downsample(img, f):
    """Area-average by a factor f (used for the 25 um search images)."""
    import cv2
    h, w = img.shape
    return cv2.resize(img.astype(np.float32), (max(1, int(round(w / f))), max(1, int(round(h / f)))),
                      interpolation=cv2.INTER_AREA)


FOCUS_LOG10_THRESHOLD = -3.3     # in-focus threshold chosen on 10x/0.45 DAPI scans at 0.69 um/px


def focus_map(full, pixel_um, mask10, ref_pixel_um=0.69, block_um=44.0):
    """Sharpness per block of the full-resolution nuclear channel: mean(LoG^2) / (mean - background)^2,
    i.e. fine-detail energy relative to brightness (blur removes nuclear detail but keeps the mean).
    LoG width and block size are fixed in micrometres (1 px and 64 px at 0.69 um/px, where the in-focus
    threshold FOCUS_LOG10_THRESHOLD was chosen on one microscope). Returns (log10 metric per block, block px)."""
    import cv2
    d = full.astype(np.float32)
    H, W = d.shape
    sigma = max(0.5, ref_pixel_um / pixel_um)
    B = max(8, int(round(block_um / pixel_um)))
    tissue = cv2.resize(mask10.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    out = tissue[::8, ::8] == 0
    bg = float(np.median(d[::8, ::8][out])) if out.any() else float(np.percentile(d[::8, ::8], 5))
    del tissue, out
    lg = ndi.gaussian_laplace(d, sigma) ** 2

    def block_mean(a):
        h, w = (a.shape[0] // B) * B, (a.shape[1] // B) * B
        return a[:h, :w].reshape(h // B, B, w // B, B).mean(axis=(1, 3))

    m_log = block_mean(lg)
    del lg
    m_int = block_mean(d) - bg
    with np.errstate(divide='ignore'):
        return np.log10(m_log / np.maximum(m_int, 5.0) ** 2).astype(np.float32), B


def prepare_section(path, channel='DAPI', kind='whole', pixel_um=None, measure='all', name=None,
                    invert=False, focus=True):
    """Read an image and build the working-resolution Section. `measure`: channels to keep for the region
    table ('all', or a list of names/indices); the registration channel is always kept."""
    t0 = time.time()
    if kind not in ('whole', 'hemi'):
        raise ValueError("kind must be 'whole' or 'hemi'")
    raw = read_image(path, pixel_um)
    ri = raw.channel_index(channel)
    if measure == 'all' or measure is None:
        mi = list(range(len(raw.channel_names)))
    else:
        mi = [raw.channel_index(c) for c in measure]
    mi = [ri] + [i for i in mi if i != ri]            # registration channel first (mask, focus)
    chans, spacing, scale, stats = {}, None, None, {}
    mask = thr = fmap = None
    for i in mi:
        full = raw.get_channel(i)
        nm = str(raw.channel_names[i])
        stats[nm] = {'dtype': str(full.dtype), 'min': float(full.min()), 'max': float(full.max()),
                     'p50': float(np.percentile(full[::7, ::7], 50)), 'p99.9': float(np.percentile(full[::7, ::7], 99.9))}
        small, spacing, scale = downsample_to(full, raw.pixel_um, raw.full_shape_yx, raw.full_pixel_um)
        if i == ri:
            if invert:
                small = float(small.max()) - small
            mask, thr = tissue_mask(small)
            if not mask.any():
                raise ValueError('no tissue found in the registration channel')
            if focus and not invert:
                fb, B = focus_map(full, raw.pixel_um[1], mask)
                H10, W10 = mask.shape
                f = raw.full_shape_yx[1] / raw.shape_yx[1]      # full-res px per data px (pyramid levels)
                rr = np.clip(((np.arange(H10) + 0.5) * scale[0] / f / B).astype(int), 0, fb.shape[0] - 1)
                cc = np.clip(((np.arange(W10) + 0.5) * scale[1] / f / B).astype(int), 0, fb.shape[1] - 1)
                fmap = fb[np.ix_(rr, cc)]
        chans[nm] = small
        del full
    reg_name = str(raw.channel_names[ri])
    sec = Section(name=safe_name(name or raw.path.name.split('.')[0]), path=str(raw.path), kind=kind,
                  reg_channel=reg_name, channels=chans, spacing_um_yx=tuple(spacing), scale_full_per_px_yx=tuple(scale),
                  full_shape_yx=tuple(raw.full_shape_yx), full_pixel_um=tuple(raw.full_pixel_um), mask=mask,
                  mask_threshold=thr, focus=fmap)
    yy, xx = np.nonzero(mask)
    sec.info = {'channels_in_file': [str(c) for c in raw.channel_names], 'reader': raw.meta,
                'full_shape_yx': list(raw.full_shape_yx), 'full_pixel_um': list(raw.full_pixel_um),
                'read_pixel_um': list(raw.pixel_um), 'working_shape_yx': list(mask.shape),
                'spacing_um_yx': list(spacing), 'scale_full_per_px_yx': list(scale), 'channel_stats': stats,
                'tissue_area_mm2': float(mask.sum() * spacing[0] * spacing[1] / 1e6),
                'tissue_bbox_yx': [int(yy.min()), int(yy.max()), int(xx.min()), int(xx.max())],
                'mask_log_threshold': thr, 'inverted': bool(invert), 'prep_s': time.time() - t0}
    log.info('%s: %d channels %s, full %s px at %.3f um, working %s px at %.2f um, tissue %.1f mm2 (%.0fs)',
             sec.name, len(raw.channel_names), [str(c) for c in raw.channel_names], raw.full_shape_yx,
             raw.full_pixel_um[1], mask.shape, spacing[1], sec.info['tissue_area_mm2'], time.time() - t0)
    return sec
