"""Tests for exuber.monitor.monitor_cusum(). Fully deterministic (no
bootstrap/RNG at all), so every case here is cross-checked bit-for-bit
against R -- see docs/replication/monitoring/radf_cusum*_validation.py
for the reproduction commands."""

import numpy as np
import pytest
from test_monitor import Y42

from exuber.monitor_cusum import (
    _cusumv_spot_vol,
    _hb_cusum_finite_q,
    _one_sided_kernel_spot_vol,
    monitor_cusum,
)


def test_hb_cusum_finite_table_lookup():
    # exuber/R/monitor_cusum.R's hb_cusum_finite_table, Table 8(i).
    assert _hb_cusum_finite_q(95, 40, 2) == pytest.approx(1.43)  # n snaps to 50
    assert _hb_cusum_finite_q(95, 100, 2) == pytest.approx(1.51)
    assert _hb_cusum_finite_q(90, 20, 10) == pytest.approx(2.02)


def test_hb_cusum_finite_table_lookup_with_drift():
    # Table 8(ii), as in exuber's tests/testthat/test-cusum.R.
    assert _hb_cusum_finite_q(95, 100, 2, drift=True) == pytest.approx(1.45)
    assert _hb_cusum_finite_q(99, 50, 10, drift=True) == pytest.approx(5.62)
    assert _hb_cusum_finite_q(90, 20, 5, drift=True) == pytest.approx(1.60)


def test_hb_cusum_finite_invalid_sig_lvl_raises():
    with pytest.raises(ValueError):
        _hb_cusum_finite_q(93, 50, 2)


def test_cusum_stat_path_matches_brute_force():
    # Independent brute-force cross-check: recompute sigma_hat_t^2 and S_t
    # via separate diff()/sum() calls per monitoring point, mirroring
    # docs/monitoring.md's own "formula-exact check" for this statistic.
    y = Y42
    t_star = 40
    dy = np.diff(y)
    expected_s, expected_b = [], []
    for t in range(t_star, len(y)):
        sigma2 = np.sum(dy[:t] ** 2) / t
        s_t = (y[t] - y[t_star - 1]) / np.sqrt(sigma2)
        c_t = np.sqrt(4.6 + np.log((t + 1) / t_star))
        expected_s.append(s_t)
        expected_b.append(c_t * np.sqrt(t + 1))

    res = monitor_cusum(y, r_star=0.5, b_alpha=4.6, boundary="asymptotic")
    np.testing.assert_allclose(res.stat[:, 0], expected_s, atol=1e-10)
    np.testing.assert_allclose(res.boundary[:, 0], expected_b, atol=1e-10)


def test_monitor_cusum_standard_matches_r():
    res = monitor_cusum(Y42, r_star=0.5, b_alpha=4.6, boundary="asymptotic")
    assert res.t_star == 40
    np.testing.assert_allclose(
        res.stat[-5:, 0],
        [3.6727107022, 4.4016203054, 4.8602235379, 4.0370328378, 3.0016493394],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        res.boundary[-5:, 0],
        [19.9594813397, 20.1153995614, 20.2704388473, 20.4246151364, 20.5779438828],
        atol=1e-8,
    )
    assert np.isnan(res.alarm[0])


def test_cusum_stat_path_drift_matches_brute_force():
    # The recursive residuals of Homm & Breitung (p. 212, Section 4.4),
    # recomputed with a loop per difference and per monitoring point.
    rng = np.random.default_rng(2)
    y = np.cumsum(0.3 + rng.normal(size=80))
    t_star = 30
    dy = np.diff(y)
    w = np.zeros(len(dy))
    for i in range(1, len(dy)):
        w[i] = np.sqrt(i / (i + 1)) * (dy[i] - dy[:i].mean())
    expected = [w[t_star - 1 : t].sum() / dy[:t].std(ddof=1) for t in range(t_star, len(y))]

    res = monitor_cusum(y, r_star=t_star / len(y), drift=True)
    assert res.t_star == t_star
    np.testing.assert_allclose(res.stat[:, 0], expected, atol=1e-10)


def test_monitor_cusum_drift_matches_r():
    res = monitor_cusum(Y42, r_star=0.5, drift=True)
    np.testing.assert_allclose(
        res.stat[-5:, 0],
        [4.7783574728, 5.4905357938, 5.9291585524, 5.0909028869, 4.0519553872],
        atol=1e-8,
    )
    assert np.isnan(res.alarm[0])


def test_monitor_cusum_drift_does_not_depend_on_the_drift():
    rng = np.random.default_rng(3)
    y = np.cumsum(rng.normal(size=120))
    a = monitor_cusum(y, drift=True)
    b = monitor_cusum(y + 0.5 * np.arange(1, 121), drift=True)
    np.testing.assert_allclose(a.stat, b.stat, atol=1e-10)
    assert "drift" in repr(b)
    with pytest.raises(ValueError, match="type='standard'"):
        monitor_cusum(y, type="kernel", drift=True)
    # n = 24 snaps to 20, k = 5.
    res = monitor_cusum(y, r_star=0.2, boundary="finite", drift=True)
    assert res.b_alpha == pytest.approx(2.47)


def test_monitor_cusum_finite_boundary_matches_r():
    res = monitor_cusum(Y42, r_star=0.5, boundary="finite", sig_lvl=95)
    assert res.b_alpha == pytest.approx(1.43)
    np.testing.assert_allclose(
        res.stat[-5:, 0],
        [3.6727107022, 4.4016203054, 4.8602235379, 4.0370328378, 3.0016493394],
        atol=1e-8,
    )


def test_monitor_cusum_kernel_matches_r():
    res = monitor_cusum(Y42, r_star=0.5, type="kernel", h=20, kernel="gaussian")
    np.testing.assert_allclose(
        res.stat[-5:, 0],
        [3.6106940066, 4.5703399658, 5.1419655824, 4.0068639811, 2.5483222401],
        atol=1e-8,
    )
    assert np.isnan(res.alarm[0])


def test_one_sided_kernel_spot_vol_leaves_out_the_current_difference():
    # AHLTZ Assumption 3: K(0) = K(1) = 0, so only lags 1..N-1 get weight.
    rng = np.random.default_rng(0)
    dy = rng.normal(size=50)
    bw = 10
    sigma2 = _one_sided_kernel_spot_vol(dy, bw)
    assert np.all(np.isnan(sigma2[:bw]))
    k = np.exp(-((np.arange(1, bw) / bw) ** 2) / 2)
    brute = [np.sum(k * dy[j - np.arange(1, bw)] ** 2) / k.sum() for j in range(bw, 50)]
    np.testing.assert_allclose(sigma2[bw:], brute, rtol=1e-12)
    dy2 = dy.copy()
    dy2[30] += 100.0
    sigma2_2 = _one_sided_kernel_spot_vol(dy2, bw)
    np.testing.assert_allclose(sigma2[:31], sigma2_2[:31])


def test_cusumv_spot_vol_minimises_the_local_cross_validation_criterion():
    rng = np.random.default_rng(1)
    dy = rng.normal(size=120) * np.repeat([1.0, 3.0], 60)
    h = 8
    sigma2, bw = _cusumv_spot_vol(dy, h, "gaussian")
    assert np.all(np.isnan(sigma2[: 2 * h - 1]))
    s2 = {n: _one_sided_kernel_spot_vol(dy, n) for n in range(2, h + 1)}
    for j in range(2 * h - 1, 120):
        cv = [
            np.mean((s2[n][j - h + 1 : j + 1] - dy[j - h + 1 : j + 1] ** 2) ** 2)
            for n in range(2, h + 1)
        ]
        n_best = 2 + int(np.argmin(cv))
        assert bw[j] == n_best
        assert sigma2[j] == pytest.approx(s2[n_best][j], rel=1e-12)


def test_monitor_cusum_alarm_never_before_t_star():
    rng = np.random.default_rng(1)
    for _ in range(10):
        y = np.cumsum(rng.normal(size=150))
        res = monitor_cusum(y, r_star=0.5)
        if not np.isnan(res.alarm[0]):
            assert res.alarm[0] >= res.t_star


def test_monitor_cusum_rejects_bad_args():
    with pytest.raises(ValueError):
        monitor_cusum(Y42, boundary="bogus")
    with pytest.raises(ValueError):
        monitor_cusum(Y42, type="bogus")
    with pytest.raises(ValueError):
        monitor_cusum(Y42, kernel="bogus")
    with pytest.raises(ValueError, match=r"at least 2 \* h"):
        monitor_cusum(Y42, r_star=0.25, type="kernel", h=20)
    with pytest.raises(ValueError, match="at least 2"):
        monitor_cusum(Y42, r_star=0.5, type="kernel", h=1)
