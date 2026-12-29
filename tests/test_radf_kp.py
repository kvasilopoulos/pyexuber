"""Tests for exuber.radf_kp -- the kernel-purge test. Port of exuber's
R/radf_kp.R; see docs/volatility-robustness.md (root repo) for the
source paper.

Formula-exact reference numbers below were produced by feeding the SAME
deterministic input series to both R and this port (no RNG involved at
the formula level, so results agree to numpy/R floating-point precision,
not just approximately) -- see
docs/replication/volatility-robustness/radf_kp_validation.py (root repo)
for the fuller narrative version and the exact R commands used.

radf_kp()'s own test needs exuber._core (the compiled extension) since
it calls radf() internally -- like test_radf.py, it fails to run on a
machine without the extension built, and only runs on CI.
kernel_spot_vol() itself (exuber._kernel_vol, shared with radf_sbz.py)
is pure Python and tested here directly since it feeds kernel_purge()'s
own reference numbers below.
"""

import numpy as np
import pytest

from exuber._kernel_vol import kernel_spot_vol
from exuber.radf_kp import _kp_weights, kernel_purge, radf_kp, radf_kp_cv, radf_kp_union

# set.seed(7); y <- round(cumsum(rnorm(40)), 8)
Y_VEC = np.array(
    [
        2.28724716, 1.09047548, 0.39618297, -0.01610998, -0.98678332, -1.93406327,
        -1.18592393, -1.30287915, -1.15022153, 1.03975658, 1.39674281, 4.11349459,
        6.39494652, 6.71896706, 8.61503413, 9.08271464, 8.18891391, 7.88158561,
        7.87676319, 8.86492734, 9.7046777, 10.41001953, 11.71598425, 10.32798804,
        11.6009049, 11.78509767, 12.53737757, 13.12912262, 12.14607002, 11.87000607,
        10.99915505, 11.7178656, 11.82851848, 11.75005171, 11.32956125, 10.76743537,
        11.76494882, 10.65981876, 10.51753093, 10.83252583,
    ]
)
MINW = 10

R_KSV_SIGMA2 = np.array(
    [
        0.4959746477, 0.5312260867, 0.5716433342, 0.6169370612, 0.6874127672,
        0.8412310930, 1.1577525057, 1.6723606201, 2.3107950220, 2.8881768207,
        3.1903140074, 3.0969314316, 2.6568967882, 2.0450515634, 1.4477027141,
        0.9864934574, 0.7115504863, 0.6200852851, 0.6744228299, 0.8193921797,
        0.9912734704, 1.1188219752, 1.1404876822, 1.0422514405, 0.8736254828,
        0.7103030842, 0.5977433306, 0.5317693774, 0.4823425959, 0.4254286845,
        0.3600372811, 0.3091871957, 0.3044556076, 0.3582846686, 0.4454091397,
        0.5159624129, 0.5322132895, 0.4917189956, 0.4177513067,
    ]
)
R_KSV_H = 0.0533043701

R_PURGED = np.array(
    [
        -1.7873025622, -2.7815277011, -3.3347316743, -4.5671929336, -5.7535320421,
        -4.8328468384, -4.9568680837, -4.8312994075, -3.3989648256, -3.1994688263,
        -1.7867645834, -0.5703660507, -0.3766526498, 0.9732799329, 1.3858598183,
        0.3777725907, -0.0501407948, -0.0571310824, 1.2267423867, 2.1748043745,
        2.8717529025, 4.0401985161, 2.8275287339, 4.0251706963, 4.2266895665,
        5.1809673847, 5.9841391137, 4.6283810407, 4.2390555386, 2.9405290986,
        4.1438219706, 4.3633073113, 4.1957073655, 3.4324194005, 2.6141599989,
        3.8927306251, 2.4765274358, 2.2724582562, 2.8167023625,
    ]
)

R_KP_ADF = -0.9285832329
R_KP_SADF = 0.6113330426
R_KP_GSADF = 0.8288627249


def test_kernel_spot_vol_matches_r():
    sigma2, h = kernel_spot_vol(Y_VEC, kernel="gaussian")
    np.testing.assert_allclose(sigma2, R_KSV_SIGMA2, atol=1e-4)
    assert h == pytest.approx(R_KSV_H, abs=1e-6)


def test_kernel_purge_matches_r():
    purged = kernel_purge(Y_VEC, kernel="gaussian")
    np.testing.assert_allclose(purged, R_PURGED, atol=1e-4)


def test_radf_kp_matches_r():
    """Needs exuber._core (radf_kp() calls radf() internally) -- runs on
    CI only, like test_radf.py's own golden-fixture tests."""
    res = radf_kp(Y_VEC, minw=MINW)
    assert res.adf[0] == pytest.approx(R_KP_ADF, abs=1e-4)
    assert res.sadf[0] == pytest.approx(R_KP_SADF, abs=1e-4)
    assert res.gsadf[0] == pytest.approx(R_KP_GSADF, abs=1e-4)


# radf_kp(Y_VEC, minw = 10, intercept = FALSE) in R.
R_KP0_STATS = [-0.6838533897, 0.2964011301, 1.5554527264]  # adf, sadf, gsadf
R_KP0_BADF_TAIL = [-0.7125242877, -0.7415089846, -0.6838533897]
R_KP0_BSADF_TAIL = [-0.3817531961, -0.4181024481, -0.3460032404]


def test_radf_kp_no_intercept_matches_r():
    res = radf_kp(Y_VEC, minw=MINW, intercept=False)
    assert res.n == 40
    assert res.badf.shape == (30, 1)
    np.testing.assert_allclose([res.adf[0], res.sadf[0], res.gsadf[0]], R_KP0_STATS, atol=1e-8)
    np.testing.assert_allclose(res.badf[-3:, 0], R_KP0_BADF_TAIL, atol=1e-8)
    np.testing.assert_allclose(res.bsadf[-3:, 0], R_KP0_BSADF_TAIL, atol=1e-8)
    with pytest.raises(TypeError):
        radf_kp(Y_VEC, intercept=None)


def test_radf_kp_no_intercept_matches_brute_force():
    # The no-intercept DF t-statistic of the paper on the raw purged series,
    # window by window, as in exuber's tests/testthat/test-kp.R.
    rng = np.random.default_rng(5)
    y = np.cumsum(rng.normal(size=40))
    z = np.concatenate(([0.0], kernel_purge(y)))

    def tstat(a: int, b: int) -> float:  # window z[a..b], 0-indexed
        xlag, dx = z[a:b], np.diff(z[a : b + 1])
        beta = xlag @ dx / (xlag @ xlag)
        resid = dx - beta * xlag
        return beta / np.sqrt(resid @ resid / (len(dx) - 1) / (xlag @ xlag))

    ends = range(8, len(z))
    res = radf_kp(y, minw=8, intercept=False)
    np.testing.assert_allclose(res.badf[:, 0], [tstat(0, b) for b in ends], atol=1e-10)
    np.testing.assert_allclose(
        res.bsadf[:, 0], [max(tstat(a, b) for a in range(b - 7)) for b in ends], atol=1e-10
    )


def test_radf_kp_cv():
    from exuber.cv import radf_mc_cv
    from exuber.datestamp import datestamp

    np.testing.assert_allclose(
        radf_kp_cv(60, nrep=50, seed=1).gsadf_cv, radf_mc_cv(60, nrep=50, seed=1).gsadf_cv
    )
    res = radf_kp(Y_VEC, minw=MINW, intercept=False)
    cv = radf_kp_cv(res.n, minw=MINW, nrep=100, intercept=False, seed=1)
    assert cv.method == "Kernel-Purged MC"
    assert cv.bsadf_cv.shape[0] == res.bsadf.shape[0]
    datestamp(res, cv)


def test_kp_weights_reproduce_kernel_spot_vol():
    rng = np.random.default_rng(3)
    y = np.cumsum(rng.normal(size=61))
    for kernel in ("gaussian", "uniform"):
        for h in (0.1 * 60 ** (-0.25), 0.002):
            w = _kp_weights(60, kernel, h)
            sigma2, _ = kernel_spot_vol(y, kernel=kernel, h=h)
            np.testing.assert_allclose(w @ np.diff(y)[1:] ** 2, sigma2, rtol=1e-12)


def test_kp_weights_match_r():
    # exuber:::kp_weights(39L, "gaussian", 0.1 * 39^(-0.25))[c(1, 20, 39), c(1, 19, 38)]
    w = _kp_weights(39, "gaussian", 0.1 * 39 ** (-0.25))
    np.testing.assert_allclose(
        w[np.ix_([0, 19, 38], [0, 18, 37])],
        [[0.559364976719, 0, 0], [0, 0.255629876701, 0], [0, 0, 0.407173931498]],
        atol=1e-12,
    )


def test_radf_kp_union_combines_its_statistics():
    u = radf_kp_union(Y_VEC, minw=MINW, nrep=50, seed=1)
    # The observed statistics are deterministic: R gives 0.8288627249 and 1.5554527264.
    assert u.psy[0] == pytest.approx(R_KP_GSADF, abs=1e-8)
    assert u.psy_star[0] == pytest.approx(R_KP0_STATS[2], abs=1e-8)
    assert u.ratio == pytest.approx(u.psy_star_cv[1] / u.psy_cv[1])
    np.testing.assert_allclose(u.upsy, np.maximum(u.ratio * u.psy, u.psy_star))
    again = radf_kp_union(Y_VEC, minw=MINW, nrep=50, seed=1)
    np.testing.assert_array_equal(u.upsy_cv, again.upsy_cv)
    assert "radf_kp_union" in repr(u)
    with pytest.raises(ValueError):
        radf_kp_union(Y_VEC, minw=38)


def test_radf_kp_union_reproduces_table_i_at_t_200():
    # Table I of Harvey, Leybourne, Taylor & Zu (2024), T = 200, 10/5/1%.
    y = np.cumsum(np.random.default_rng(0).normal(size=200))
    u = radf_kp_union(y, minw=20, nrep=1000, seed=42)
    np.testing.assert_allclose(u.psy_cv, [1.608, 1.789, 2.140], atol=0.1)
    np.testing.assert_allclose(u.psy_star_cv, [3.226, 3.595, 4.330], atol=0.1 * 4.33)
    np.testing.assert_allclose(u.upsy_cv, [3.468, 3.804, 4.589], atol=0.1 * 4.589)
