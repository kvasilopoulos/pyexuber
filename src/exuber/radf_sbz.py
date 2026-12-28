"""SBZ: WLS and kernel-volatility bubble test (Harvey, Leybourne & Zu 2019).
Ported from exuber's R/radf_sbz.R. See docs/volatility-robustness.md (root
repo) for the formulas, the papers and the independent validation of this
port.

Random numbers. radf_sbz_cv() and radf_sbz_union() run their bootstrap in
exubercore's radf_wb_wls(), which the R functions of the same names also
call. As for the other simulations (see the module docstring of cv.py),
`seed` seeds numpy's Generator, which draws the integer seed of the loop, so
the same `seed` gives different draws than in R.
"""

from dataclasses import dataclass

import numpy as np

from exuber import _core
from exuber import _print as p
from exuber._kernel_vol import kernel_spot_vol
from exuber._unroot import unroot
from exuber.cv import _ALL_THREADS, PCNT, RadfCv, _sim_seed
from exuber.radf import RadfResult, _to_2d_array, psy_minw


def wls_dfstat_grid(y: np.ndarray, sigma2: np.ndarray, minw: int) -> dict:
    """Feasible BZ statistic family (supBZ), Harvey, Leybourne & Zu
    (2019): a WLS (1/sigma2-weighted) no-intercept recursive
    Dickey-Fuller statistic on the GLS-demeaned series. `sigma2` has
    length len(y) - 1, one spot-variance estimate per differenced
    observation. It runs in exubercore's radf_wls(), which returns the
    layout of radf(): badf, adf, sadf, gsadf, bsadf."""
    y = np.asarray(y, dtype=float)
    v = _core.radf_wls(y, np.asarray(sigma2, dtype=float), minw)
    total = len(y) - minw
    return {
        "badf": v[:total],
        "bsadf": v[total + 3 :],
        "adf": float(v[total]),
        "sadf": float(v[total + 1]),
        "gsadf": float(v[total + 2]),
    }


def radf_sbz(
    data, minw: int | None = None, kernel: str = "gaussian", h: float | None = None
) -> RadfResult:
    """WLS/kernel-volatility bubble statistic (supBZ), Harvey, Leybourne &
    Zu (2019). Pair with `radf_sbz_cv()` for critical values, or
    `radf_sbz_union()` for the paper's own union-of-rejections test
    against the classic supDF statistic.

    Settings of the authors: a minimum window of 10% of the sample, a Gaussian
    kernel, a bandwidth chosen by leave-one-out cross-validation between
    1/(2T) and 1/6, no intercept and no lags. The call is `radf_sbz(y,
    minw=int(0.1 * n))`, and their statistic is `sadf`. The default minimum
    window here is `psy_minw(n)`.
    """
    x, columns = _to_2d_array(data)
    nr, nc = x.shape
    minw = minw if minw is not None else psy_minw(nr)
    n_minw = nr - minw

    adf = np.empty(nc)
    sadf = np.empty(nc)
    gsadf = np.empty(nc)
    badf = np.empty((n_minw, nc))
    bsadf = np.empty((n_minw, nc))
    for j in range(nc):
        sigma2, _ = kernel_spot_vol(x[:, j], kernel=kernel, h=h)
        res = wls_dfstat_grid(x[:, j], sigma2, minw)
        badf[:, j] = res["badf"]
        bsadf[:, j] = res["bsadf"]
        adf[j] = res["adf"]
        sadf[j] = res["sadf"]
        gsadf[j] = res["gsadf"]

    bsadf_panel = bsadf.mean(axis=1)
    gsadf_panel = float(bsadf_panel.max())
    return RadfResult(
        adf=adf, badf=badf, sadf=sadf, bsadf=bsadf, gsadf=gsadf,
        bsadf_panel=bsadf_panel, gsadf_panel=gsadf_panel,
        minw=minw, lag=0, n=nr, series_names=columns, data=x.copy(),
    )


def radf_sbz_cv(
    data,
    minw: int | None = None,
    nboot: int = 499,
    kernel: str = "gaussian",
    h: float | None = None,
    seed: int | None = None,
) -> RadfCv:
    """Wild bootstrap (HLST 2016, the same algorithm as `radf_wb_cv()`)
    critical values for the supBZ statistic of `radf_sbz()`. The null
    distribution of supBZ depends on the WLS weighting, so it needs its own
    data-dependent critical values. The sign-based and STADF tests are
    pivotal and do not.

    Settings of the authors: normal multipliers, 499 draws and a minimum
    window of 10% of the sample, which is `radf_sbz_cv(y, minw=int(0.1 * n))`.
    The default minimum window here is `psy_minw(n)`.
    """
    x, columns = _to_2d_array(data)
    nr, nc = x.shape
    minw = minw if minw is not None else psy_minw(nr)
    n_minw = nr - minw
    rng = np.random.default_rng(seed)

    adf_cv = np.empty((nc, 3))
    sadf_cv = np.empty((nc, 3))
    gsadf_cv = np.empty((nc, 3))
    badf_cv = np.empty((n_minw, 3, nc))
    bsadf_cv = np.empty((n_minw, 3, nc))

    for j in range(nc):
        yj = x[:, j]
        sigma2, _ = kernel_spot_vol(yj, kernel=kernel, h=h)

        # exubercore's radf_wb_wls(): the paths of radf_wb_cv() (normal
        # multipliers), each scored with radf_wls() on the data's sigma2.
        boot = _core.sim_wb_wls(yj, sigma2, minw, nboot, False, _sim_seed(rng), _ALL_THREADS)

        adf_cv[j] = np.quantile(boot[n_minw], PCNT)
        sadf_cv[j] = np.quantile(boot[n_minw + 1], PCNT)
        gsadf_cv[j] = np.quantile(boot[n_minw + 2], PCNT)
        badf_cv[:, :, j] = np.quantile(boot[:n_minw], PCNT, axis=1).T
        bsadf_cv[:, :, j] = np.quantile(boot[n_minw + 3 :], PCNT, axis=1).T

    return RadfCv(
        adf_cv=adf_cv, sadf_cv=sadf_cv, gsadf_cv=gsadf_cv,
        badf_cv=badf_cv, bsadf_cv=bsadf_cv,
        method="Wild Bootstrap (SBZ)", minw=minw, n=nr, iter=nboot,
        series_names=columns,
    )


@dataclass
class RadfSbzUnion:
    """Output of `radf_sbz_union()`: paired supDF/supBZ/U statistics,
    critical values and bootstrap p-values, one entry per series. Not a
    `RadfResult`, because the value of U needs the joint bootstrap. See the
    docstring of `radf_sbz_union()`."""

    supDF: np.ndarray
    supBZ: np.ndarray
    U: np.ndarray
    supDF_cv: np.ndarray
    supBZ_cv: np.ndarray
    U_cv: np.ndarray
    p_supDF: np.ndarray
    p_supBZ: np.ndarray
    p_U: np.ndarray
    minw: int
    n: int
    iter: int
    series_names: list[str] | None = None

    def __repr__(self) -> str:
        return p.show(
            p.rule(f"radf_sbz_union (minw = {self.minw}, nboot = {self.iter})"),
            p.table({
                "series": p.names(self.series_names, len(self.supDF)),
                "supDF": self.supDF, "supBZ": self.supBZ, "U": self.U,
                "p_supDF": self.p_supDF, "p_supBZ": self.p_supBZ, "p_U": self.p_U,
            }),
        )


def radf_sbz_union(
    data,
    minw: int | None = None,
    nboot: int = 499,
    kernel: str = "gaussian",
    h: float | None = None,
    seed: int | None = None,
) -> RadfSbzUnion:
    """SBZ weighted-least-squares bubble test with union-of-rejections,
    Harvey, Leybourne & Zu (2019): runs the HLST (2016) wild bootstrap
    *jointly* on the classic sup-ADF statistic (supDF) and the WLS/
    kernel-volatility statistic (supBZ), and combines them into the
    union statistic `U := max(supDF, (qDF/qBZ) * supBZ)`, using the
    bootstrap's own 95% quantiles for the qDF/qBZ scaling ratio (the
    paper's Section 2.3). The joint bootstrap draw is required for the
    union's size guarantee (Theorem 3) to hold, which is why this stays
    one bundled function and not a statistic and critical-value pair. For the
    supBZ-only route, see `radf_sbz()` and `radf_sbz_cv()`.

    Settings of the authors: `radf_sbz_union(y, minw=int(0.1 * n))`, with 499
    draws. The default minimum window here is `psy_minw(n)`. The paper scales
    supBZ with the ratio of critical values at the level of the test. This
    function always uses the ratio at the 5% level, so the versions for 10%
    and 1% are not available.
    """
    x, columns = _to_2d_array(data)
    nr, nc = x.shape
    minw = minw if minw is not None else psy_minw(nr)
    rng = np.random.default_rng(seed)
    pcnt_arr = np.array(PCNT)

    supDF_cv = np.empty((nc, 3))
    supBZ_cv = np.empty((nc, 3))
    U_cv = np.empty((nc, 3))
    p_supDF = np.empty(nc)
    p_supBZ = np.empty(nc)
    p_U = np.empty(nc)
    supDF_obs = np.empty(nc)
    supBZ_obs = np.empty(nc)
    U_obs = np.empty(nc)

    for j in range(nc):
        yj = x[:, j]
        sigma2, _ = kernel_spot_vol(yj, kernel=kernel, h=h)

        # Classic supDF via exubercore's own radf() engine, the same
        # pointer/statistic-slot convention _radf_wb_hlst() (cv.py) uses.
        yxmat = unroot(yj)
        pointer = nr - minw
        result = _core.radf_stat(yxmat, minw, 0)
        supDF_obs[j] = result[pointer + 1]  # sadf slot
        supBZ_obs[j] = wls_dfstat_grid(yj, sigma2, minw)["sadf"]

        # One set of bootstrap paths scored twice, by radf_wls() (supBZ)
        # and by radf() (supDF, the extra last row), in exubercore's
        # radf_wb_wls().
        boot = _core.sim_wb_wls(yj, sigma2, minw, nboot, True, _sim_seed(rng), _ALL_THREADS)
        boot_bz = boot[pointer + 1]
        boot_df = boot[-1]

        supDF_cv[j] = np.quantile(boot_df, pcnt_arr)
        supBZ_cv[j] = np.quantile(boot_bz, pcnt_arr)
        p_supDF[j] = np.mean(boot_df > supDF_obs[j])
        p_supBZ[j] = np.mean(boot_bz > supBZ_obs[j])

        ratio = supDF_cv[j, 1] / supBZ_cv[j, 1]  # index 1 == 95%
        U_boot = np.maximum(boot_df, ratio * boot_bz)
        U_obs[j] = max(supDF_obs[j], ratio * supBZ_obs[j])
        U_cv[j] = np.quantile(U_boot, pcnt_arr)
        p_U[j] = np.mean(U_boot > U_obs[j])

    return RadfSbzUnion(
        supDF=supDF_obs, supBZ=supBZ_obs, U=U_obs,
        supDF_cv=supDF_cv, supBZ_cv=supBZ_cv, U_cv=U_cv,
        p_supDF=p_supDF, p_supBZ=p_supBZ, p_U=p_U,
        minw=minw, n=nr, iter=nboot, series_names=columns,
    )
