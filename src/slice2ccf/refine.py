"""In-plane refinement (ABBA's "elastix affine + B-spline" step) from a pose, at the working resolution.

Atlas images are resampled onto the section grid through the pose ("pre-aligned"), then elastix registers
the section (fixed) to the atlas images (moving): affine, then B-spline. Multi-metric elastix terms:
  * Mattes MI between the section and the moving intensity image: the Allen Nissl ('nissl'), or the atlas
    labels painted with the section's own mean intensity per region ('labelmean'; the information the
    eta^2 search uses), or both
  * mean squares between the smoothed tissue mask and the smoothed atlas brain mask (weight mask_w), meant to
    keep the outline matched so the B-spline cannot pull the atlas off the tissue (a safeguard: on the
    prototype tuning runs, removing it changed the DG contrast by 0.014 or less)
  * a bending-energy penalty on the B-spline (weight bend_w)
Composing the elastix displacement with the pose gives the per-pixel map section -> CCF (AP, DV, ML).

ABBA-like settings (`ABBA_LIKE`): Nissl MI only, a 0.5 mm grid at 10 um, no mask term and no bending penalty.
They are not ABBA's defaults, which are affine at 40 um then a B-spline at 20 um with 10 control points. With
them, boundaries moved by 230-600 um (p95) on the test sections and good poses got worse (docs/METHOD.md).
"""
import logging
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .qc import nmi

log = logging.getLogger(__name__)

DEFAULTS = {'moving': 'labelmean', 'grid_mm': 0.6, 'mask_w': 2.0, 'bend_w': 5.0, 'iters': 1, 'nissl_w': 1.0}
NISSL = {**DEFAULTS, 'moving': 'nissl'}
ABBA_LIKE = {**DEFAULTS, 'moving': 'nissl', 'grid_mm': 0.5, 'mask_w': 0.0, 'bend_w': 0.0}
RIM_PX = 30                  # 300 um background rim at 10 um/px


def _itk():
    import itk
    return itk


def to_itk(a, sp_mm):
    itk = _itk()
    im = itk.image_from_array(np.ascontiguousarray(a.astype(np.float32)))
    im.SetSpacing([float(sp_mm[1]), float(sp_mm[0])])
    im.SetOrigin([0.0, 0.0])
    return im


def write_parameter_map(pm, path):
    """Write an elastix parameter map in elastix's text format (numbers bare, everything else quoted)."""
    def fmt(v):
        try:
            float(v)
            return v
        except ValueError:
            return f'"{v}"'
    with open(path, 'w') as fh:
        for k in sorted(pm.keys()):
            fh.write(f'({k} ' + ' '.join(fmt(v) for v in pm[k]) + ')\n')


def make_map(po, kind, n_pairs, metrics, weights, grid_mm=None, max_iter=1000, samples=8000):
    if kind == 'affine':
        pm = po.GetDefaultParameterMap('affine', 4)
    else:
        pm = po.GetDefaultParameterMap('bspline', 3, float(grid_mm))
    pm['AutomaticTransformInitialization'] = ['false']
    pm['MaximumNumberOfIterations'] = [str(int(max_iter))]
    pm['NumberOfSpatialSamples'] = [str(int(samples))]
    pm['NumberOfHistogramBins'] = ['32']
    pm['ErodeMask'] = ['false']
    pm['WriteResultImage'] = ['false']
    if len(metrics) > 1:
        pm['Registration'] = ['MultiMetricMultiResolutionRegistration']
    pm['FixedImagePyramid'] = ['FixedSmoothingImagePyramid'] * n_pairs
    pm['MovingImagePyramid'] = ['MovingSmoothingImagePyramid'] * n_pairs
    pm['Interpolator'] = ['BSplineInterpolator'] * n_pairs
    pm['ImageSampler'] = ['RandomCoordinate'] * n_pairs
    pm['Metric'] = list(metrics)
    for i, wgt in enumerate(weights):
        pm[f'Metric{i}Weight'] = [str(wgt)]
    return pm


class Context:
    """Everything that does not depend on the elastix settings (computed once per section and pose)."""

    def __init__(self, fixed, mask, spacing_um_yx, pose, atlas):
        self.atl = atlas
        self.fixed = fixed                      # section image scaled to [0, 1]
        self.mask = mask
        self.sp_um = tuple(spacing_um_yx)
        self.sp_mm = [s / 1000.0 for s in self.sp_um]
        self.H, self.W = fixed.shape
        self.pose = pose
        rr, cc = np.mgrid[0:self.H, 0:self.W]
        self.x_um, self.y_um = cc.ravel() * self.sp_um[1], rr.ravel() * self.sp_um[0]
        ap, dv, ml = pose.to_ccf(self.x_um, self.y_um)
        self.mov_nissl = atlas.sample_nissl(ap, dv, ml).reshape(self.H, self.W)
        self.lab_lin = atlas.label_ids(ap, dv, ml).reshape(self.H, self.W)
        self.ev = ndi.binary_dilation(mask, iterations=RIM_PX)            # 300 um rim of background included
        self.fix_mask_s = ndi.gaussian_filter(mask.astype(np.float32), 2)
        self.mov_mask_s = ndi.gaussian_filter((self.lab_lin > 0).astype(np.float32), 2)

    def ccf_at(self, xu, yu):
        return self.pose.to_ccf(xu, yu)

    def labelmean_image(self, lab_section):
        """Atlas labels of the moving (pre-aligned) frame painted with the section's mean intensity per
        label, the means taken over section pixels carrying that label in `lab_section` (0 outside the brain)."""
        lab = self.lab_lin
        sel = self.ev
        u, inv = np.unique(lab_section[sel], return_inverse=True)
        means = np.bincount(inv, weights=self.fixed[sel]) / np.bincount(inv)
        lut = dict(zip(u.tolist(), means.tolist()))
        lut[0] = 0.0
        uu, ii = np.unique(lab, return_inverse=True)
        img = np.array([lut.get(v, 0.0) for v in uu.tolist()], np.float32)[ii].reshape(lab.shape)
        return ndi.gaussian_filter(img, 1.0)


def run_setting(ctx, s, log_dir=None, log_tag='x'):
    """Affine, then affine + B-spline, with settings s; returns CCF coords, labels and metrics per step.
    With s['iters'] > 1 the label-mean image is repainted from the latest labels and the registration redone."""
    s = {**DEFAULTS, **s}
    lab_cur = ctx.lab_lin
    res = None
    for it in range(int(s.get('iters', 1))):
        res = _run_once(ctx, s, lab_cur, log_dir, f'{log_tag}_it{it}')
        lab_cur = res['bspline']['labels']
    res['metrics']['iters'] = int(s.get('iters', 1))
    res['settings'] = s
    return res


def _run_once(ctx, s, lab_for_means, log_dir, log_tag):
    itk = _itk()
    atl = ctx.atl
    t0 = time.time()
    pairs, metrics, weights = [], [], []
    if s['moving'] in ('labelmean', 'both'):
        pairs.append((to_itk(ctx.fixed, ctx.sp_mm), to_itk(ctx.labelmean_image(lab_for_means), ctx.sp_mm)))
        metrics.append('AdvancedMattesMutualInformation')
        weights.append(1.0)
    if s['moving'] in ('nissl', 'both'):
        pairs.append((to_itk(ctx.fixed, ctx.sp_mm), to_itk(ctx.mov_nissl, ctx.sp_mm)))
        metrics.append('AdvancedMattesMutualInformation')
        weights.append(float(s.get('nissl_w', 1.0)))
    if not pairs:
        raise ValueError(f"unknown moving image {s['moving']!r}")
    if s['mask_w'] > 0:
        pairs.append((to_itk(ctx.fix_mask_s, ctx.sp_mm), to_itk(ctx.mov_mask_s, ctx.sp_mm)))
        metrics.append('AdvancedMeanSquares')
        weights.append(s['mask_w'])
    pairs_bs, metrics_bs, weights_bs = list(pairs), list(metrics), list(weights)
    if s['bend_w'] > 0:          # the penalty occupies an image-pair slot too; reuse the first pair
        pairs_bs.append(pairs[0])
        metrics_bs.append('TransformBendingEnergyPenalty')
        weights_bs.append(s['bend_w'])
    it = {'max_iter': s.get('max_iter', 1000), 'samples': s.get('samples', 8000)}   # elastix effort (tests use less)
    fmask = itk.image_from_array(ctx.ev.astype(np.uint8))
    fmask.SetSpacing([float(ctx.sp_mm[1]), float(ctx.sp_mm[0])])
    res = {'metrics': {'nmi_nissl_linear': nmi(ctx.fixed[ctx.ev], ctx.mov_nissl[ctx.ev]),
                       'outside_frac_linear': float((ctx.lab_lin[ctx.mask] == 0).mean())}}
    for name in ('affine', 'bspline'):
        po = itk.ParameterObject.New()
        if name == 'affine':
            use = pairs
            po.AddParameterMap(make_map(po, 'affine', len(use), metrics, weights, **it))
        else:
            use = pairs_bs
            # the affine stage inside the B-spline run sees the same pairs; the penalty slot gets weight 0 there
            m_aff = metrics + ['AdvancedMattesMutualInformation'] * (len(use) - len(pairs))
            w_aff = weights + [0.0] * (len(use) - len(pairs))
            po.AddParameterMap(make_map(po, 'affine', len(use), m_aff, w_aff, **it))
            po.AddParameterMap(make_map(po, 'bspline', len(use), metrics_bs, weights_bs, s['grid_mm'], **it))
        reg = itk.ElastixRegistrationMethod.New(use[0][0], use[0][1])
        for f, m in use[1:]:
            reg.AddFixedImage(f)
            reg.AddMovingImage(m)
        reg.SetParameterObject(po)
        reg.SetFixedMask(fmask)
        reg.SetLogToConsole(False)
        if log_dir is not None:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            reg.SetLogToFile(True)
            reg.SetOutputDirectory(str(log_dir))
            reg.SetLogFileName(f'elastix_{log_tag}_{name}.log')
        reg.UpdateLargestPossibleRegion()
        tp = reg.GetTransformParameterObject()
        with tempfile.TemporaryDirectory(prefix='slice2ccf_transformix_') as td:     # transformix writes a file
            dfield = itk.array_from_image(itk.transformix_deformation_field(use[0][1], tp, output_directory=td))
        # dfield: (H, W, 2) in mm, (dx, dy)
        xm = ctx.x_um + dfield[..., 0].ravel() * 1000.0
        ym = ctx.y_um + dfield[..., 1].ravel() * 1000.0
        a2, d2, m2 = ctx.ccf_at(xm, ym)
        wn = atl.sample_nissl(a2, d2, m2).reshape(ctx.H, ctx.W)
        lab = atl.label_ids(a2, d2, m2).reshape(ctx.H, ctx.W)
        disp = np.hypot(dfield[..., 0], dfield[..., 1])[ctx.mask] * 1000.0
        res['metrics'][f'nmi_nissl_{name}'] = nmi(ctx.fixed[ctx.ev], wn[ctx.ev])
        res['metrics'][f'displacement_um_{name}'] = {'median': float(np.median(disp)),
                                                     'p95': float(np.percentile(disp, 95)), 'max': float(disp.max())}
        res['metrics'][f'outside_frac_{name}'] = float((lab[ctx.mask] == 0).mean())
        res[name] = {'ccf': (a2, d2, m2), 'nissl': wn, 'labels': lab, 'tp': tp,
                     'disp_um': (dfield[..., 0] * 1000.0, dfield[..., 1] * 1000.0)}
    res['metrics']['runtime_s'] = time.time() - t0
    return res
