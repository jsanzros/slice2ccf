"""elastix refinement on an analytic stand-in atlas (no atlas download needed)."""
import os

import numpy as np
import pytest

itk = pytest.importorskip('itk')
itk.MultiThreaderBase.SetGlobalDefaultNumberOfThreads(min(4, os.cpu_count() or 1))

from slice2ccf.pose import PARAMS, Pose  # noqa: E402
from slice2ccf.refine import ABBA_LIKE, DEFAULTS, NISSL, Context, run_setting  # noqa: E402

RADII = (800.0, 1400.0, 2000.0)


class RingAtlas:
    """Concentric regions around (DV 4000, ML 5700) with ids 10, 20, 30; 'Nissl' is bright in the middle ring."""

    @staticmethod
    def _r(dv, ml):
        return np.hypot(np.asarray(dv) - 4000.0, np.asarray(ml) - 5700.0)

    def label_ids(self, ap, dv, ml):
        r = self._r(dv, ml)
        return np.select([r < RADII[0], r < RADII[1], r < RADII[2]], [10, 20, 30], 0).astype(np.uint32)

    def sample_nissl(self, ap, dv, ml):
        lab = self.label_ids(ap, dv, ml)
        return np.select([lab == 10, lab == 20, lab == 30], [0.3, 0.9, 0.5], 0.0).astype(np.float32)


def section(shift_um, sp=20.0, n=240):
    """A section rendered from the ring atlas, and a pose that is off by `shift_um` along x."""
    rr, cc = np.mgrid[0:n, 0:n]
    centre = (n / 2 * sp, n / 2 * sp)
    truth = Pose(dict(zip(PARAMS, [7000.0, 0, 0, 0, 0, 0, 0, 5700.0, 4000.0])), False, centre)
    atl = RingAtlas()
    ap, dv, ml = truth.to_ccf(cc.ravel() * sp, rr.ravel() * sp)
    img = atl.sample_nissl(ap, dv, ml).reshape(n, n)
    img = img + np.random.default_rng(0).normal(0, 0.03, img.shape).astype(np.float32)
    mask = atl.label_ids(ap, dv, ml).reshape(n, n) > 0
    lab_true = atl.label_ids(ap, dv, ml).reshape(n, n)
    start = truth.copy(tm=5700.0 + shift_um)
    return np.clip(img, 0, 1).astype(np.float32), mask, (sp, sp), start, lab_true


@pytest.mark.parametrize('settings', [DEFAULTS, NISSL, ABBA_LIKE], ids=['labelmean', 'nissl', 'abba_like'])
def test_refinement_recovers_a_shift(settings, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                        # transformix must not write into the working directory
    img, mask, sp, start, lab_true = section(120.0)
    ctx = Context(img, mask, sp, start, RingAtlas())
    res = run_setting(ctx, {**settings, 'max_iter': 150, 'samples': 2000})
    lab = res['bspline']['labels']
    assert lab.shape == img.shape and lab.dtype == np.uint32
    acc_lin = (ctx.lab_lin[mask] == lab_true[mask]).mean()
    acc_fin = (lab[mask] == lab_true[mask]).mean()
    assert acc_fin > acc_lin + 0.02, (acc_lin, acc_fin)
    dx, dy = res['bspline']['disp_um']
    assert np.isfinite(dx).all() and np.isfinite(dy).all()
    assert os.listdir(tmp_path) == []
