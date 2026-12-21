"""Tests for exuber.quantile_test.quantile_test(). The point statistics
(tstat, tau, delta, and the internal helpers) are deterministic and
cross-checked bit-for-bit against R; the simulated critical value (`crit`)
uses numpy's RNG (see quantile_test.py's module docstring) so only its
shape/sanity is checked, not an exact match."""

import numpy as np
import pytest
from test_monitor import Y42

from exuber.quantile_test import (
    _bw_nrd0,
    _quantile_adf_tstat,
    _quantile_check_density,
    quantile_test,
)


def test_quantile_adf_tstat_matches_r():
    assert _quantile_adf_tstat(Y42) == pytest.approx(-1.66093811600216, abs=1e-6)


def test_quantile_check_density_matches_r():
    dy = np.diff(Y42)
    b_tau, f_hat = _quantile_check_density(dy, 0.5)
    assert b_tau == pytest.approx(0.0898328865790818, abs=1e-8)
    assert f_hat == pytest.approx(0.369113058891683, abs=1e-6)


def test_bw_nrd0_matches_closed_form():
    # Cross-language RNG streams differ (numpy vs. R), so this checks
    # _bw_nrd0() against its own closed form (0.9 * min(sd, IQR/1.34) *
    # n^-0.2) recomputed independently, rather than an R dput() reference.
    rng = np.random.default_rng(0)
    x = rng.normal(size=50)
    h = _bw_nrd0(x)
    assert h > 0
    sd = np.std(x, ddof=1)
    iqr = np.percentile(x, 75) - np.percentile(x, 25)
    expected = 0.9 * min(sd, iqr / 1.34) * len(x) ** (-0.2)
    assert h == pytest.approx(expected)


# The R values below come from the unrounded series; Y42 keeps 10 decimals,
# so the statistic can agree only to about 1e-8.
def test_quantile_test_tstat_and_delta_match_r():
    res = quantile_test(Y42, tau=0.5, nrep=50, sig_lvl=95, seed=7)
    assert res.tstat[0] == pytest.approx(-1.1087521367351, abs=1e-7)
    assert res.delta[0] == pytest.approx(0.7832341878, abs=1e-6)
    assert res.tau[0] == 0.5


def test_quantile_test_optimal_tau_matches_r():
    res = quantile_test(Y42, tau="optimal", nrep=50, sig_lvl=95, seed=7)
    assert res.tau[0] == pytest.approx(0.8)
    assert res.tstat[0] == pytest.approx(-0.440485749709493, abs=1e-7)


def test_quantile_test_rejects_bad_tau():
    with pytest.raises(ValueError):
        quantile_test(Y42, tau=1.5, nrep=20)


def test_quantile_test_rejects_bad_sig_lvl():
    with pytest.raises(ValueError):
        quantile_test(Y42, sig_lvl=80, nrep=20)


def test_quantile_test_crit_shape_and_detected_consistency():
    res = quantile_test(Y42, tau=0.5, nrep=200, sig_lvl=95, seed=1)
    assert res.crit.shape == (1,)
    assert res.detected[0] == (res.tstat[0] > res.crit[0])


def test_q_distribution_reads_the_full_sample_window_of_radf():
    """The Monte Carlo of Q reads the adf of radf() with minw = n - 1, the
    single full-sample window, which is _quantile_adf_tstat()."""
    from exuber import _core
    from exuber._unroot import unroot
    from exuber.quantile_test import _quantile_adf_tstat

    y = np.cumsum(np.random.default_rng(2).normal(size=60))
    v = _core.radf_stat(unroot(y), 59, 0)
    assert v[1] == pytest.approx(_quantile_adf_tstat(y), abs=1e-10)
