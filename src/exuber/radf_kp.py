"""Kernel-purge test (Harvey, Leybourne, Taylor & Zu 2024). Ported from
exuber's R/radf_kp.R. See docs/volatility-robustness.md (root repo) for the
formulas, the papers and the independent validation of this port.

Random numbers. radf_kp_cv() runs the Monte Carlo of radf_mc_cv() or of
radf_tt_cv() in exubercore. radf_kp_union() draws its random walks with
numpy's Generator. In both cases the same `seed` gives different draws than
in R.
"""

from dataclasses import dataclass

import numpy as np

from exuber import _print as p
from exuber._gls_dfstat import TRANSFORM_NONE, _grid_to_radf_result, _mc_cv_grid, gls_dfstat_grid
from exuber._kernel_vol import kernel_spot_vol
from exuber.cv import PCNT, RadfCv, radf_mc_cv
from exuber.radf import RadfResult, _to_2d_array, psy_minw, radf


def kernel_purge(y: np.ndarray, kernel: str = "gaussian", h: float | None = None) -> np.ndarray:
    """Kernel-purged transform (eq. 4-5): x_t = cumsum(Delta y_t /
    sigma_hat_t). Feed the result to `radf()`. The null distribution of the purged
    statistic is proven identical to the standard homoskedastic GSADF null
    (Theorem 2 and Remark 3.2 of Harvey, Leybourne, Taylor & Zu 2024), so no
    new critical-value machinery is needed."""
    y = np.asarray(y, dtype=float)
    tn = len(y) - 1
    h = h if h is not None else 0.1 * tn ** (-0.25)
    sigma2, _ = kernel_spot_vol(y, kernel=kernel, h=h)
    return np.cumsum(np.diff(y) / np.sqrt(sigma2))


def _kp_noint(x: np.ndarray, minw: int) -> dict:
    """PSY*_sigma: the no-intercept recursive DF on the purged series `x` with
    a zero first value. radf_gls() subtracts the first observation, which is
    then zero, so every window that starts at the second observation or later
    is the regression of the paper on the raw x_t (Delta x_t on x_{t-1})."""
    return gls_dfstat_grid(np.concatenate(([0.0], x)), minw)


def _kp_gsadf(x: np.ndarray, minw: int) -> tuple[float, float]:
    """GSADF of PSY_sigma and of PSY*_sigma on one purged series."""
    return float(radf(x, minw=minw).gsadf[0]), _kp_noint(x, minw)["gsadf"]


def _kp_weights(tn: int, kernel: str, h: float) -> np.ndarray:
    """The weights of nw_spot_vol() for a fixed bandwidth as a matrix, so that
    W @ e[1:] ** 2 is its sigma2 for any e of length tn. radf_kp_union()
    purges every simulated path with the same weights."""
    t = np.arange(1, tn + 1) / tn
    s = np.arange(2, tn + 1) / tn
    u = (s[None, :] - t[:, None]) / h
    w = np.exp(-0.5 * u**2) if kernel == "gaussian" else (np.abs(u) <= 1) / 2
    w[w.sum(axis=1) <= 0] = 1.0  # nw_spot_vol() falls back to mean(e2)
    return w / w.sum(axis=1, keepdims=True)


def radf_kp(
    data,
    minw: int | None = None,
    kernel: str = "gaussian",
    h: float | None = None,
    intercept: bool = True,
) -> RadfResult:
    """Kernel-purged heteroskedasticity-robust PSY test, Harvey, Leybourne,
    Taylor & Zu (2024): "purges" unconditional heteroskedasticity by
    cumulating the series' first differences after dividing each by a
    kernel spot-volatility estimate, then runs the recursive Dickey-Fuller
    test on the purged series, with an intercept (PSY_sigma in the paper, the
    default) or without one (`intercept=False`, PSY*_sigma).

    The null limit of each purged statistic is the one the same statistic has
    for a random walk with constant volatility (Theorem 2 and Remark 3.2).
    With an intercept that is the standard GSADF null, so `radf_mc_cv()`
    applies to the result. Without an intercept it is the null of the
    no-intercept regression, which `radf_kp_cv(intercept=False)` simulates.
    Neither version dominates the other in power, and the authors recommend
    their union, which `radf_kp_union()` computes.

    With an intercept the result is `radf()` on the purged series, which has
    one observation fewer than the data. Without an intercept the purged
    series starts at zero and has the length of the data.

    Settings of the authors: a minimum window of 10% of the sample, a Gaussian
    kernel with `h = 0.1 * T ** -0.25` and no lags, which is `radf_kp(y,
    minw=int(0.1 * n))`. The default minimum window here is `psy_minw(n)`. The
    authors compare the statistic with finite-sample critical values simulated
    for the purged series (Table I). For `gsadf` at the 5% level they are
    1.828 for 100 observations, 1.789 for 200 and 1.935 for 400 with an
    intercept, and 4.158, 3.595 and 3.446 without one. The values of
    `radf_mc_cv()` and `radf_kp_cv()` come from random walks that are not
    purged. They are the same in the limit and higher in samples of this size,
    so the test is conservative with them. `radf_kp_union()` simulates purged
    random walks and reproduces the values of Table I.
    """
    if not isinstance(intercept, bool):
        raise TypeError("intercept must be True or False")
    x, columns = _to_2d_array(data)
    nr, nc = x.shape
    purged = np.column_stack([kernel_purge(x[:, j], kernel=kernel, h=h) for j in range(nc)])

    if intercept:
        result = radf(purged, minw=minw)
        result.series_names = columns
        return result

    minw = minw if minw is not None else psy_minw(nr)
    if minw <= 2:
        raise ValueError("minw must be an integer greater than 2")
    z = np.vstack([np.zeros((1, nc)), purged])
    return _grid_to_radf_result(z, minw, columns, lambda col: col)


def radf_kp_cv(
    n: int,
    minw: int | None = None,
    nrep: int = 2000,
    intercept: bool = True,
    seed: int | None = None,
) -> RadfCv:
    """Monte Carlo critical values for `radf_kp()`. With an intercept they are
    those of `radf_mc_cv()`. Without one they are the quantiles of the
    no-intercept recursive Dickey-Fuller statistic on a Gaussian random walk,
    which by Theorem 2 of Harvey, Leybourne, Taylor & Zu (2024) is the null
    limit of PSY*_sigma. Pass the `n` of the result of `radf_kp()` called
    with the same `intercept`.

    The random walks are not purged, so in samples of a few hundred
    observations the values are higher than those of the purged statistic and
    the test is conservative (see `radf_kp()`). `radf_kp_union()` simulates
    purged random walks.
    """
    if not isinstance(intercept, bool):
        raise TypeError("intercept must be True or False")
    if intercept:
        return radf_mc_cv(n, minw=minw, nrep=nrep, seed=seed)
    return _mc_cv_grid(n, minw, nrep, seed, TRANSFORM_NONE, method="Kernel-Purged MC")


@dataclass
class RadfKpUnion:
    """Output of `radf_kp_union()`: the statistics PSY_sigma, PSY*_sigma and
    UPSY_sigma of each series, their critical values at the 10%, 5% and 1%
    levels, which are the same for every series, and their Monte Carlo
    p-values. Not a `RadfResult`, because the union needs the joint
    simulation. See the docstring of `radf_kp_union()`."""

    psy: np.ndarray
    psy_star: np.ndarray
    upsy: np.ndarray
    psy_cv: np.ndarray
    psy_star_cv: np.ndarray
    upsy_cv: np.ndarray
    p_psy: np.ndarray
    p_psy_star: np.ndarray
    p_upsy: np.ndarray
    ratio: float
    minw: int
    n: int
    iter: int
    kernel: str
    series_names: list[str] | None = None

    def __repr__(self) -> str:
        return p.show(
            p.rule(f"radf_kp_union (minw = {self.minw}, nrep = {self.iter})"),
            p.table({
                "series": p.names(self.series_names, len(self.psy)),
                "PSY": self.psy, "PSY_star": self.psy_star, "UPSY": self.upsy,
                "p_PSY": self.p_psy, "p_PSY_star": self.p_psy_star, "p_UPSY": self.p_upsy,
            }),
        )


def radf_kp_union(
    data,
    minw: int | None = None,
    kernel: str = "gaussian",
    h: float | None = None,
    nrep: int = 2000,
    seed: int | None = None,
) -> RadfKpUnion:
    """Union-of-rejections kernel-purged PSY test UPSY_sigma of Harvey,
    Leybourne, Taylor & Zu (2024, Section 5), which the authors recommend. It
    rejects the null hypothesis of a unit root when either the kernel-purged
    statistic with an intercept (PSY_sigma) or the one without (PSY*_sigma) is
    large, with a common scaling that keeps the size of the combined test at
    the chosen level. In the simulations of the paper its power is within
    0.04 of the better of the two statistics in every setting.

    The union statistic is UPSY_sigma = max((cv* / cv) PSY_sigma, PSY*_sigma),
    where cv and cv* are the 5% critical values of the two statistics. The
    function simulates all three null distributions from the same Gaussian
    random walks, each purged as the data are. The paper writes the scaling as
    the inverse ratio applied to PSY*_sigma, which gives the same decision. We
    use the scale of PSY*_sigma because Table I of the paper reports the
    critical values of the union on that scale.

    Settings of the authors: a minimum window of 10% of the sample, a Gaussian
    kernel with `h = 0.1 * T ** -0.25`, no lags and 2000 replications, which is
    `radf_kp_union(y, minw=int(0.1 * n))`. The default minimum window here is
    `psy_minw(n)`. The paper scales with the ratio of critical values at the
    level of the test, and this function always uses the ratio at the 5%
    level. In the limit the ratio is 1.588, 1.574 and 1.552 at the 10%, 5% and
    1% levels (Table I), so the choice matters little. The paper writes the
    scaling with asymptotic critical values, while its finite-sample critical
    values of the union match the ratio of the finite-sample ones, and the
    function uses those. In exuber's checks with 2000 replications and the
    settings of the authors this gives 3.801 and 3.616 at the 5% level for 200
    and 400 observations, against 3.804 and 3.598 in Table I. On 1000 random
    walks of 200 observations for each of the eight volatility paths of the
    paper the union rejected between 5.4% and 6.2% at the 5% level. With an
    abrupt tripling of the volatility at mid-sample the union and PSY_sigma
    rejected 7.2%.
    """
    x, columns = _to_2d_array(data)
    if np.isnan(x).any():
        raise ValueError("data must not contain missing values")
    n, nc = x.shape
    minw = minw if minw is not None else psy_minw(n)
    if minw <= 2:
        raise ValueError("minw must be an integer greater than 2")
    if nrep <= 2:
        raise ValueError("nrep must be an integer greater than 2")
    if minw >= n - 2:
        raise ValueError("minw should be smaller than the number of observations minus two")

    obs = np.array([_kp_gsadf(kernel_purge(x[:, j], kernel, h), minw) for j in range(nc)])
    psy, psy_star = obs[:, 0], obs[:, 1]

    # Null paths: the n - 1 first differences of Gaussian random walks, purged
    # as kernel_purge() does.
    tn = n - 1
    w = _kp_weights(tn, kernel, h if h is not None else 0.1 * tn ** (-0.25))
    e = np.random.default_rng(seed).standard_normal((tn, nrep))
    paths = np.cumsum(e / np.sqrt(w @ e[1:] ** 2), axis=0)
    sims = np.array([_kp_gsadf(paths[:, r], minw) for r in range(nrep)])

    psy_cv = np.nanquantile(sims[:, 0], PCNT)
    psy_star_cv = np.nanquantile(sims[:, 1], PCNT)
    ratio = float(psy_star_cv[1] / psy_cv[1])
    upsy_sims = np.maximum(ratio * sims[:, 0], sims[:, 1])
    upsy = np.maximum(ratio * psy, psy_star)

    def pval(stat: np.ndarray, null: np.ndarray) -> np.ndarray:
        return np.array([np.mean(null > s) for s in stat])

    return RadfKpUnion(
        psy=psy, psy_star=psy_star, upsy=upsy,
        psy_cv=psy_cv, psy_star_cv=psy_star_cv, upsy_cv=np.nanquantile(upsy_sims, PCNT),
        p_psy=pval(psy, sims[:, 0]), p_psy_star=pval(psy_star, sims[:, 1]),
        p_upsy=pval(upsy, upsy_sims),
        ratio=ratio, minw=minw, n=n, iter=nrep, kernel=kernel, series_names=columns,
    )
