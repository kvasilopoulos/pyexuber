"""cv.py can't be checked bit-for-bit against R (different RNGs -- see
sim.py's module docstring), so these check shapes and statistical sanity
(monotonic quantiles, GSADF cv >= ADF cv) rather than exact values.
lag_select()/adf_res() (deterministic, no RNG) ARE checked bit-for-bit --
see test_lagselect.py."""

import numpy as np
import pytest

from exuber._lagselect import adf_res
from exuber.cv import (
    _wb_dgp_hlst,
    _wb_dgp_ps,
    radf_mc_cv,
    radf_mc_distr,
    radf_sb_cv,
    radf_sb_distr,
    radf_wb_cv,
    radf_wb_distr,
    radf_wb_ps_cv,
    radf_wb_ps_distr,
)
from exuber.radf import psy_minw


def test_radf_mc_cv_shapes_and_monotonic_quantiles():
    n = 80
    minw = psy_minw(n)
    cv = radf_mc_cv(n, nrep=200, seed=1)

    assert cv.adf_cv.shape == (3,)
    assert cv.sadf_cv.shape == (3,)
    assert cv.gsadf_cv.shape == (3,)
    n_minw = n - minw
    assert cv.badf_cv.shape == (n_minw, 3)
    assert cv.bsadf_cv.shape == (n_minw, 3)

    for arr in (cv.adf_cv, cv.sadf_cv, cv.gsadf_cv):
        assert np.all(np.diff(arr) >= 0)  # 90% <= 95% <= 99%
    assert np.all(np.diff(cv.bsadf_cv, axis=1) >= 0)

    # PWY asymptotic constants, constant across the window
    np.testing.assert_allclose(cv.badf_cv, np.tile([-0.44, -0.08, 0.6], (n_minw, 1)))


def test_radf_mc_distr_shapes():
    n = 60
    distr = radf_mc_distr(n, nrep=150, seed=2)
    assert distr.adf_distr.shape == (150,)
    assert distr.sadf_distr.shape == (150,)
    assert distr.gsadf_distr.shape == (150,)


def test_radf_wb_cv_shapes_multiseries():
    rng = np.random.default_rng(0)
    n, nc = 70, 2
    data = np.cumsum(rng.normal(size=(n, nc)), axis=0)
    minw = psy_minw(n)

    cv = radf_wb_cv(data, nboot=80, seed=3)

    assert cv.adf_cv.shape == (nc, 3)
    assert cv.gsadf_cv.shape == (nc, 3)
    pointer = n - minw
    assert cv.bsadf_cv.shape == (pointer, 3, nc)
    for j in range(nc):
        for arr in (cv.adf_cv[j], cv.sadf_cv[j], cv.gsadf_cv[j]):
            assert np.all(np.diff(arr) >= 0)


def test_radf_wb_distr_shapes():
    rng = np.random.default_rng(0)
    n = 50
    data = np.cumsum(rng.normal(size=n))
    distr = radf_wb_distr(data, nboot=60, seed=4)
    assert distr.gsadf_distr.shape == (60, 1)


def test_radf_wb_ps_cv_shapes_and_monotonic_quantiles():
    rng = np.random.default_rng(1)
    n = 60
    data = np.cumsum(rng.normal(size=n))
    minw = psy_minw(n)

    cv = radf_wb_ps_cv(data, minw=minw, nboot=80, adflag=0, seed=7)

    assert cv.adf_cv.shape == (1, 3)
    assert cv.gsadf_cv.shape == (1, 3)
    pointer = n - minw
    assert cv.bsadf_cv.shape == (pointer, 3, 1)
    assert np.all(np.diff(cv.gsadf_cv.ravel()) >= 0)


def test_radf_wb_ps_cv_type_aic_selects_lag():
    rng = np.random.default_rng(2)
    n = 60
    data = np.cumsum(rng.normal(size=n))
    # adflag is the max_lag searched when type != "fixed"
    cv = radf_wb_ps_cv(data, nboot=30, adflag=4, type="aic", seed=8)
    assert cv.method == "Wild Bootstrap (Phillips-Shi)"


def test_radf_wb_ps_cv_tb_mode_collapses_badf_bsadf():
    rng = np.random.default_rng(3)
    n = 60
    data = np.cumsum(rng.normal(size=n))
    minw = psy_minw(n)
    tb = minw + 10

    cv = radf_wb_ps_cv(data, minw=minw, nboot=40, adflag=0, tb=tb, seed=9)

    pointer_full = n - minw
    assert cv.badf_cv.shape == (pointer_full, 3, 1)
    np.testing.assert_allclose(cv.badf_cv[0, :, 0], cv.sadf_cv[0, :])
    np.testing.assert_allclose(cv.bsadf_cv[0, :, 0], cv.gsadf_cv[0, :])


@pytest.mark.parametrize("adflag", [0, 2])
@pytest.mark.parametrize("tb", [None, 40])
def test_wb_dgp_ps_is_eq19(adflag, tb):
    """Step 2 of Phillips & Shi (2020), written out independently: every
    period is drawn, and the residuals come from the whole sample also with tb."""
    y = np.cumsum(np.random.default_rng(4).normal(size=80))
    fit = adf_res(y, adflag=adflag)
    ours = _wb_dgp_ps(y, fit, np.random.default_rng(9), tb)

    rng = np.random.default_rng(9)
    dy = np.diff(y)
    nr = len(dy) if tb is None else tb - 1
    idx = rng.integers(0, len(fit.res), size=nr - adflag)
    w = rng.normal(size=nr - adflag)
    dyb = np.concatenate((dy[:adflag], np.zeros(nr - adflag)))
    for i in range(adflag, nr):
        lags = sum(fit.beta[1 + k] * dyb[i - 1 - k] for k in range(adflag))
        dyb[i] = lags + w[i - adflag] * fit.res[idx[i - adflag]]
    np.testing.assert_allclose(ours, np.cumsum(np.concatenate(([y[0]], dyb))))
    assert len(ours) == (tb if tb is not None else len(y))
    assert ours[-1] != ours[-2]


def test_wb_dgp_ps_selected_lag_below_adflag():
    """With aic/bic the AR order is the selected lag, which can be below adflag."""
    y = np.cumsum(np.random.default_rng(1).normal(size=100))
    fit = adf_res(y, adflag=4, type="bic")
    assert len(fit.beta) - 1 < 4
    ystar = _wb_dgp_ps(y, fit, np.random.default_rng(2), None)
    assert len(ystar) == len(y)


def test_radf_wb_ps_cv_lagged_statistics_match_radf():
    """The bootstrap statistics use adflag lags, so the sequences are as long as
    those of radf(lag=adflag)."""
    from exuber.radf import radf

    data = np.cumsum(np.random.default_rng(6).normal(size=80))
    rd = radf(data, lag=2)
    cv = radf_wb_ps_cv(data, nboot=20, adflag=2, seed=1)
    assert cv.lag == 2
    assert cv.bsadf_cv.shape[0] == rd.bsadf.shape[0]
    cv_tb = radf_wb_ps_cv(data, nboot=20, adflag=2, tb=50, seed=1)
    assert cv_tb.badf_cv.shape[0] == rd.badf.shape[0]


def test_radf_wb_ps_distr_shapes():
    rng = np.random.default_rng(4)
    n = 45
    data = np.cumsum(rng.normal(size=n))
    distr = radf_wb_ps_distr(data, nboot=50, adflag=0, seed=10)
    assert distr.gsadf_distr.shape == (50, 1)


def test_radf_sb_cv_shapes_lag_zero():
    rng = np.random.default_rng(5)
    n = 70
    data = np.cumsum(rng.normal(size=n))
    minw = psy_minw(n)

    sb = radf_sb_cv(data, minw=minw, lag=0, nboot=40, seed=11)

    pointer = n - minw
    assert sb.bsadf_panel_cv.shape == (pointer, 3)
    assert sb.gsadf_panel_cv.shape == (3,)
    assert np.all(np.diff(sb.gsadf_panel_cv) >= 0)


def test_radf_sb_cv_shapes_lag_gt_zero():
    """Regression test for the off-by-one bug found in exuber's own R
    R/radf_sb.R (initmat[j, lag:1] one element short for lag > 0, see
    cv.py's _radf_sb docstring): bsadf_panel_cv must have the full
    (nr - minw - lag) rows, not (nr - minw - lag - lag)."""
    rng = np.random.default_rng(6)
    n = 70
    data = np.cumsum(rng.normal(size=n))
    minw = psy_minw(n)
    lag = 2

    sb = radf_sb_cv(data, minw=minw, lag=lag, nboot=30, seed=12)

    expected_pointer = n - minw - lag
    assert sb.bsadf_panel_cv.shape == (expected_pointer, 3)
    assert sb.lag == lag


def test_radf_sb_cv_type_fixed_matches_explicit_default():
    rng = np.random.default_rng(7)
    n = 60
    data = np.cumsum(rng.normal(size=n))

    a = radf_sb_cv(data, lag=1, nboot=25, seed=13)
    b = radf_sb_cv(data, lag=1, type="fixed", nboot=25, seed=13)
    np.testing.assert_array_equal(a.gsadf_panel_cv, b.gsadf_panel_cv)
    np.testing.assert_array_equal(a.bsadf_panel_cv, b.bsadf_panel_cv)


@pytest.mark.parametrize("lag", [0, 1])
def test_radf_sb_cv_version_of_the_paper(lag):
    """Appendix B of Pavlidis et al. (2016): a sieve of order `lag`, no centering."""
    data = np.cumsum(np.random.default_rng(5).normal(size=(80, 2)), axis=0)
    paper = radf_sb_cv(data, lag=lag, nboot=40, seed=1, extra_lag=0, center=False)
    default = radf_sb_cv(data, lag=lag, nboot=40, seed=1)
    assert paper.bsadf_panel_cv.shape == default.bsadf_panel_cv.shape
    assert not np.allclose(paper.gsadf_panel_cv, default.gsadf_panel_cv)
    with pytest.raises(ValueError, match="extra_lag"):
        radf_sb_cv(data, extra_lag=-1)


def test_radf_sb_intercept_carries_the_drift():
    """intercept=False leaves the drift of the data out of the bootstrap."""
    e = np.random.default_rng(5).normal(size=(80, 3))
    data = np.cumsum(0.5 + e, axis=0)
    kept = radf_sb_distr(data, nboot=200, seed=9).gsadf_panel_distr
    dropped = radf_sb_distr(data, nboot=200, seed=9, intercept=False).gsadf_panel_distr
    assert np.median(kept) - np.median(dropped) > 0.3


def test_radf_sb_distr_shapes():
    rng = np.random.default_rng(8)
    n = 55
    data = np.cumsum(rng.normal(size=n))
    distr = radf_sb_distr(data, lag=0, nboot=30, seed=14)
    assert distr.gsadf_panel_distr.shape == (30,)


def test_dist_skew_multiplier_moments():
    """Hafner (2020), Step 1: w = u/sqrt(2) + (v^2-1)/2 should have
    E[w]=0, E[w^2]=1, E[w^3]=1 (checked directly, not through the bubble
    statistic, since only the multiplier construction itself is a fixed,
    RNG-agnostic target)."""
    rng = np.random.default_rng(1)
    n = 500_000
    u = rng.normal(size=n)
    v = rng.normal(size=n)
    w = u / np.sqrt(2) + (v**2 - 1) / 2
    assert w.mean() == pytest.approx(0.0, abs=0.02)
    assert (w**2).mean() == pytest.approx(1.0, abs=0.02)
    assert (w**3).mean() == pytest.approx(1.0, abs=0.05)


def test_dist_skew_false_is_unaffected():
    """A purely additive option -- dist_skew=False (the default) must
    reproduce the pre-change DGP bit-for-bit for the same seed."""
    y = np.cumsum(np.random.default_rng(5).normal(size=60))
    r1 = _wb_dgp_hlst(y, False, np.random.default_rng(5))
    r2 = _wb_dgp_hlst(y, False, np.random.default_rng(5), dist_skew=False)
    np.testing.assert_array_equal(r1, r2)


def test_dist_rad_and_dist_skew_mutually_exclusive():
    data = np.cumsum(np.random.default_rng(0).normal(size=40))
    with pytest.raises(ValueError):
        radf_wb_cv(data, nboot=5, dist_rad=True, dist_skew=True)
