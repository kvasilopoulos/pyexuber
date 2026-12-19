"""Monte Carlo and bootstrap critical values. This module ports exuber's
R/radf_mc.R, R/radf_wb.R (both the HLST and the Phillips-Shi wild bootstrap
variants) and R/radf_sb.R (the sieve bootstrap).

Random numbers. The module uses numpy's Generator and not R's generator, so
a given `seed` does not reproduce the draws of the R functions with the same
names. See the RNG design note of exubercore and the module docstring of
sim.py. lag_select() and adf_res() (_lagselect.py) are the exception. They
are deterministic, use no random numbers, and we verified them bit for bit
against R in docs/replication/volatility-robustness/radf_wb_ps_validation.R.
"""

from dataclasses import dataclass

import numpy as np

from exuber import _print as p
from exuber._lagselect import AdfRes, adf_res, lag_select
from exuber._unroot import _embed, unroot
from exuber.radf import _to_2d_array, psy_minw

PCNT = (0.9, 0.95, 0.99)
_SIG = [90, 95, 99]


def _iter_name(method: str) -> str:
    """R labels Monte Carlo replications nrep and bootstrap ones nboot."""
    return "nboot" if "Bootstrap" in method else "nrep"


@dataclass
class RadfCv:
    adf_cv: np.ndarray
    sadf_cv: np.ndarray
    gsadf_cv: np.ndarray
    badf_cv: np.ndarray
    bsadf_cv: np.ndarray
    method: str
    minw: int
    n: int
    iter: int
    lag: int = 0
    series_names: list[str] | None = None

    def __repr__(self) -> str:
        adf, sadf, gsadf = (np.asarray(a) for a in (self.adf_cv, self.sadf_cv, self.gsadf_cv))
        it = _iter_name(self.method)
        head = p.rule(f"{self.method} (minw = {self.minw}, {it} = {self.iter})")
        if adf.ndim == 1:  # one set shared by every series (Monte Carlo)
            return p.show(head, p.table({"sig": _SIG, "adf": adf, "sadf": sadf, "gsadf": gsadf}))
        nm = p.names(self.series_names, adf.shape[0])
        # R's tidy() order: every series at 90, then at 95, then at 99
        return p.show(head, p.table({
            "id": nm * 3, "sig": np.repeat(_SIG, len(nm)),
            "adf": adf.T.ravel(), "sadf": sadf.T.ravel(), "gsadf": gsadf.T.ravel(),
        }))


@dataclass
class RadfDistr:
    adf_distr: np.ndarray
    sadf_distr: np.ndarray
    gsadf_distr: np.ndarray
    method: str
    minw: int
    n: int
    iter: int


@dataclass
class RadfSbCv:
    """radf_sb_cv()'s output shape: panel-only. It takes the
    cross-sectional mean of the per-series BSADF paths and then the
    quantiles of that mean and of its maximum. Unlike RadfCv, it has no
    per-series adf_cv, sadf_cv or badf_cv."""

    gsadf_panel_cv: np.ndarray
    bsadf_panel_cv: np.ndarray
    method: str
    minw: int
    n: int
    iter: int
    lag: int
    series_names: list[str] | None = None

    def __repr__(self) -> str:
        head = p.rule(f"{self.method} (minw = {self.minw}, nboot = {self.iter}, lag = {self.lag})")
        return p.show(head, p.table({
            "id": ["panel"] * 3, "sig": _SIG, "gsadf_panel": self.gsadf_panel_cv,
        }))


@dataclass
class RadfSbDistr:
    gsadf_panel_distr: np.ndarray
    method: str
    minw: int
    n: int
    iter: int
    lag: int


# -- Monte Carlo ------------------------------------------------------------


def _radf_mc(n: int, minw: int | None = None, nrep: int = 1000, seed: int | None = None) -> dict:
    from . import _core  # lazy: see radf.py's radf() for why

    minw = minw if minw is not None else psy_minw(n)
    rng = np.random.default_rng(seed)
    n_minw = n - minw

    adf = np.empty(nrep)
    sadf = np.empty(nrep)
    gsadf = np.empty(nrep)
    badf = np.empty((n_minw, nrep))
    bsadf = np.empty((n_minw, nrep))

    for i in range(nrep):
        y = np.cumsum(rng.normal(size=n))
        yxmat = unroot(y)
        result = _core.radf_stat(yxmat, minw, 0)
        badf[:, i] = result[:n_minw]
        adf[i] = result[n_minw]
        sadf[i] = result[n_minw + 1]
        gsadf[i] = result[n_minw + 2]
        bsadf[:, i] = result[n_minw + 3 :]

    return {"adf": adf, "sadf": sadf, "gsadf": gsadf, "badf": badf, "bsadf": bsadf, "minw": minw}


def radf_mc_cv(
    n: int, minw: int | None = None, nrep: int = 1000, seed: int | None = None
) -> RadfCv:
    """Monte Carlo critical values for the recursive unit root tests."""
    r = _radf_mc(n, minw, nrep, seed)

    adf_cv = np.quantile(r["adf"], PCNT)
    sadf_cv = np.quantile(r["sadf"], PCNT)
    gsadf_cv = np.quantile(r["gsadf"], PCNT)

    # BSADF cv: quantiles (across replications) of the cumulative max of the
    # BADF path. This matches R's apply(badf, 2, cummax) |> apply(1, quantile).
    bsadf_cv = np.quantile(np.maximum.accumulate(r["badf"], axis=0), PCNT, axis=1).T

    # The BADF cv is not simulated. exuber hardcodes the PWY asymptotic values
    # here, constant across the window, and the R source does the same.
    asy_adf_crit = np.array([-0.44, -0.08, 0.6])
    badf_cv = np.tile(asy_adf_crit, (r["badf"].shape[0], 1))

    return RadfCv(
        adf_cv=adf_cv, sadf_cv=sadf_cv, gsadf_cv=gsadf_cv, badf_cv=badf_cv, bsadf_cv=bsadf_cv,
        method="Monte Carlo", minw=r["minw"], n=n, iter=nrep,
    )


def radf_mc_distr(
    n: int, minw: int | None = None, nrep: int = 1000, seed: int | None = None
) -> RadfDistr:
    """Monte Carlo distribution of the ADF/SADF/GSADF statistics."""
    r = _radf_mc(n, minw, nrep, seed)
    return RadfDistr(
        adf_distr=r["adf"], sadf_distr=r["sadf"], gsadf_distr=r["gsadf"],
        method="Monte Carlo", minw=r["minw"], n=n, iter=nrep,
    )


# -- Wild bootstrap (Harvey, Leybourne, Sollis & Taylor 2016) ---------------


def _wb_dgp_hlst(
    y: np.ndarray, dist_rad: bool, rng: np.random.Generator, dist_skew: bool = False
) -> np.ndarray:
    dy = np.diff(y)
    nr = len(dy)
    if dist_skew:
        # Hafner (2020), Step 1: w = u/sqrt(2) + (v^2-1)/2, u,v ~ iid N(0,1)
        # independent. Then E[w]=0, E[w^2]=1 and E[w^3]=1, so w is a fixed
        # right-skewed multiplier for series with right-skewed return
        # distributions (crypto in the source paper). dist_rad uses a
        # symmetric two-point multiplier instead.
        u = rng.normal(size=nr)
        v = rng.normal(size=nr)
        w = u / np.sqrt(2) + (v**2 - 1) / 2
    elif dist_rad:
        w = rng.choice([-1.0, 1.0], size=nr)
    else:
        w = rng.normal(size=nr)
    estar = np.cumsum(w * dy)
    return np.concatenate(([0.0], estar))


def _radf_wb_hlst(
    data,
    minw: int | None = None,
    nboot: int = 500,
    dist_rad: bool = False,
    dist_skew: bool = False,
    seed: int | None = None,
) -> dict:
    if dist_rad and dist_skew:
        raise ValueError("only one of 'dist_rad' and 'dist_skew' may be True")

    from . import _core  # lazy: see radf.py's radf() for why

    y, columns = _to_2d_array(data)
    nr, nc = y.shape
    minw = minw if minw is not None else psy_minw(nr)
    pointer = nr - minw
    rng = np.random.default_rng(seed)

    adf = np.empty((nboot, nc))
    sadf = np.empty((nboot, nc))
    gsadf = np.empty((nboot, nc))
    badf = np.empty((pointer, nboot, nc))
    bsadf = np.empty((pointer, nboot, nc))

    for j in range(nc):
        for i in range(nboot):
            ystar = _wb_dgp_hlst(y[:, j], dist_rad, rng, dist_skew)
            yxmat = unroot(ystar)
            result = _core.radf_stat(yxmat, minw, 0)
            badf[:, i, j] = result[:pointer]
            adf[i, j] = result[pointer]
            sadf[i, j] = result[pointer + 1]
            gsadf[i, j] = result[pointer + 2]
            bsadf[:, i, j] = result[pointer + 3 :]

    return {
        "adf": adf, "sadf": sadf, "gsadf": gsadf, "badf": badf, "bsadf": bsadf,
        "minw": minw, "n": nr, "series_names": columns,
    }


def radf_wb_cv(
    data,
    minw: int | None = None,
    nboot: int = 500,
    dist_rad: bool = False,
    dist_skew: bool = False,
    seed: int | None = None,
) -> RadfCv:
    """Wild bootstrap critical values (Harvey, Leybourne, Sollis & Taylor 2016).

    `dist_skew=True` uses Hafner (2020)'s fixed right-skewed multiplier
    distribution (`w = u/sqrt(2) + (v^2-1)/2`, u,v iid N(0,1)) instead of
    the default standard normal or (`dist_rad=True`) Rademacher one. It is
    appropriate when the return distribution of the series is notably
    right-skewed, for example cryptocurrency returns, which are the
    application in the paper. At most one of `dist_rad`/`dist_skew` may be True.
    """
    r = _radf_wb_hlst(data, minw, nboot, dist_rad, dist_skew, seed)

    adf_cv = np.quantile(r["adf"], PCNT, axis=0).T
    sadf_cv = np.quantile(r["sadf"], PCNT, axis=0).T
    gsadf_cv = np.quantile(r["gsadf"], PCNT, axis=0).T
    badf_cv = np.moveaxis(np.quantile(r["badf"], PCNT, axis=1), 0, 1)
    bsadf_cv = np.moveaxis(np.quantile(r["bsadf"], PCNT, axis=1), 0, 1)

    return RadfCv(
        adf_cv=adf_cv, sadf_cv=sadf_cv, gsadf_cv=gsadf_cv, badf_cv=badf_cv, bsadf_cv=bsadf_cv,
        method="Wild Bootstrap", minw=r["minw"], n=r["n"], iter=nboot,
        series_names=r["series_names"],
    )


def radf_wb_distr(
    data,
    minw: int | None = None,
    nboot: int = 500,
    dist_rad: bool = False,
    dist_skew: bool = False,
    seed: int | None = None,
) -> RadfDistr:
    """Wild bootstrap distribution of the ADF/SADF/GSADF statistics. See
    `radf_wb_cv()` for `dist_skew`."""
    r = _radf_wb_hlst(data, minw, nboot, dist_rad, dist_skew, seed)
    return RadfDistr(
        adf_distr=r["adf"], sadf_distr=r["sadf"], gsadf_distr=r["gsadf"],
        method="Wild Bootstrap", minw=r["minw"], n=r["n"], iter=nboot,
    )


# -- Wild bootstrap, Phillips & Shi (2020) variant ---------------------------


def _wb_dgp_ps(
    y: np.ndarray, fit: AdfRes, rng: np.random.Generator, tb: int | None
) -> np.ndarray:
    """One bootstrap series from Step 2 of Phillips & Shi (2020), eq. 19, as
    R's radf_wb_dgp_ps() builds it: dy*_t = sum_j phi_j dy*_{t-j} + w_t e_l,
    with w_t ~ N(0,1), e_l drawn with replacement from all the residuals of
    the full-sample null fit, and initial values from the data. The AR order
    is the fitted one (adflag, or the lag aic/bic selected). The series has
    tb observations when tb is given, else as many as y."""
    phi, eps = fit.beta[1:], fit.res
    p = len(phi)
    dy = np.diff(y)
    nr = len(dy) if tb is None else tb - 1

    r_n = rng.integers(0, len(eps), size=nr - p)
    wn = rng.normal(size=nr - p)

    dyb = np.zeros(nr)
    dyb[:p] = dy[:p]
    for i in range(p, nr):
        ar = float(phi @ dyb[i - p : i][::-1]) if p > 0 else 0.0
        dyb[i] = ar + wn[i - p] * eps[r_n[i - p]]

    return np.cumsum(np.concatenate(([y[0]], dyb)))


def _radf_wb_ps(
    data,
    minw: int | None = None,
    nboot: int = 500,
    adflag: int = 0,
    type: str = "fixed",
    tb: int | None = None,
    seed: int | None = None,
) -> dict:
    from . import _core  # lazy: see radf.py's radf() for why

    y, columns = _to_2d_array(data)
    nr_full, nc = y.shape
    minw = minw if minw is not None else psy_minw(nr_full)
    nr = tb if tb is not None else nr_full
    # The bootstrap statistics use adflag lags, as radf(lag=adflag) does on
    # the data (Step 3 of Phillips & Shi 2020), so the sequences are as long.
    pointer = nr - minw - adflag
    rng = np.random.default_rng(seed)

    adf = np.empty((nboot, nc))
    sadf = np.empty((nboot, nc))
    gsadf = np.empty((nboot, nc))
    badf = np.empty((pointer, nboot, nc))
    bsadf = np.empty((pointer, nboot, nc))

    for j in range(nc):
        # adf_res() is deterministic in y[:, j], so we fit it once and reuse
        # it across bootstrap draws. R recomputes it at every draw and gets
        # the same result.
        fit = adf_res(y[:, j], adflag=adflag, type=type)
        for i in range(nboot):
            ystar = _wb_dgp_ps(y[:, j], fit, rng, tb)
            yxmat = unroot(ystar, lag=adflag)
            result = _core.radf_stat(yxmat, minw, adflag)
            badf[:, i, j] = result[:pointer]
            adf[i, j] = result[pointer]
            sadf[i, j] = result[pointer + 1]
            gsadf[i, j] = result[pointer + 2]
            bsadf[:, i, j] = result[pointer + 3 :]

    return {
        "adf": adf, "sadf": sadf, "gsadf": gsadf, "badf": badf, "bsadf": bsadf,
        "minw": minw, "n": nr_full, "lag": adflag, "pointer": pointer,
        "series_names": columns,
    }


def radf_wb_ps_cv(
    data,
    minw: int | None = None,
    nboot: int = 500,
    adflag: int = 0,
    type: str = "fixed",
    tb: int | None = None,
    seed: int | None = None,
) -> RadfCv:
    """Wild bootstrap critical values, Phillips & Shi (2020) variant: fit a
    null AR model, resample its residuals. Unlike radf_wb_cv()'s HLST
    multiplier bootstrap, this supports a training-window boundary `tb`
    (what monitor() would use it for)."""
    r = _radf_wb_ps(data, minw, nboot, adflag, type, tb, seed)

    adf_cv = np.quantile(r["adf"], PCNT, axis=0).T
    sadf_cv = np.quantile(r["sadf"], PCNT, axis=0).T
    gsadf_cv = np.quantile(r["gsadf"], PCNT, axis=0).T
    badf_cv = np.moveaxis(np.quantile(r["badf"], PCNT, axis=1), 0, 1)
    bsadf_cv = np.moveaxis(np.quantile(r["bsadf"], PCNT, axis=1), 0, 1)

    if tb is not None:
        # Training-window mode: badf/bsadf cv collapse to the (constant)
        # adf/gsadf cv repeated over the full-sample pointer length.
        full_pointer = r["n"] - r["minw"] - r["lag"]
        nc = sadf_cv.shape[0]
        badf_cv = np.empty((full_pointer, 3, nc))
        bsadf_cv = np.empty((full_pointer, 3, nc))
        for i in range(nc):
            badf_cv[:, :, i] = sadf_cv[i]
            bsadf_cv[:, :, i] = gsadf_cv[i]

    return RadfCv(
        adf_cv=adf_cv, sadf_cv=sadf_cv, gsadf_cv=gsadf_cv, badf_cv=badf_cv, bsadf_cv=bsadf_cv,
        method="Wild Bootstrap (Phillips-Shi)", minw=r["minw"], n=r["n"], iter=nboot,
        lag=r["lag"], series_names=r["series_names"],
    )


def radf_wb_ps_distr(
    data,
    minw: int | None = None,
    nboot: int = 500,
    adflag: int = 0,
    type: str = "fixed",
    tb: int | None = None,
    seed: int | None = None,
) -> RadfDistr:
    """Distribution of the ADF/SADF/GSADF statistics under the Phillips &
    Shi (2020) wild bootstrap variant."""
    r = _radf_wb_ps(data, minw, nboot, adflag, type, tb, seed)
    return RadfDistr(
        adf_distr=r["adf"], sadf_distr=r["sadf"], gsadf_distr=r["gsadf"],
        method="Wild Bootstrap (Phillips-Shi)", minw=r["minw"], n=r["n"], iter=nboot,
    )


# -- Sieve bootstrap (Pavlidis et al. 2016 / Pedersen & Schuette 2020) ------


def _filter_recursive(x: np.ndarray, coefs: np.ndarray, init: np.ndarray) -> np.ndarray:
    """Port of R's stats::filter(x, coefs, method="recursive", init=init):
    y[i] = x[i] + coefs @ [y[i-1], ..., y[i-p]]. `init` is in reverse time
    order (init[0] = y[-1], the value immediately before x[0]), matching
    R's own convention for `init`."""
    p = len(coefs)
    state = list(init[:p])
    out = np.empty(len(x))
    for i, xi in enumerate(x):
        val = xi + float(np.dot(coefs, state))
        out[i] = val
        state = [val] + state[:-1]
    return out


def _radf_sb(
    data,
    minw: int | None,
    lag: int,
    nboot: int,
    type: str = "fixed",
    max_lag: int = 8,
    seed: int | None = None,
) -> dict:
    from . import _core  # lazy: see radf.py's radf() for why

    y, columns = _to_2d_array(data)
    nr, nc = y.shape
    minw = minw if minw is not None else psy_minw(nr)

    # Pedersen & Schuette (2020): automatic AIC/BIC lag selection, max
    # across the panel (radf_sb_'s bootstrap DGP loop assumes one common
    # lag order, matching radf()'s own single-`lag` API).
    if type != "fixed":
        lag = max(lag_select(y[:, j], criterion=type, max_lag=max_lag) for j in range(nc))

    pointer = nr - minw - lag

    initmat = np.zeros((nc, 1 + lag))
    resmat = np.zeros((nr - 2 - lag, nc))
    coefmat = np.zeros((nc, 2 + lag))

    for j in range(nc):
        dy = np.diff(y[:, j])
        ym = _embed(dy, lag + 2)
        design = np.column_stack([np.ones(ym.shape[0]), ym[:, 1:]])
        coef, *_ = np.linalg.lstsq(design, ym[:, 0], rcond=None)
        res = ym[:, 0] - design @ coef
        initmat[j, :] = ym[0, 1:]
        coefmat[j, :] = coef
        resmat[:, j] = res

    nres = resmat.shape[0]
    rng = np.random.default_rng(seed)

    bsadf_panel = np.empty((pointer, nboot))
    for i in range(nboot):
        # same time-resample index reused for every series in this draw,
        # preserving cross-sectional dependence (matches R's radf_sb_).
        boot_index = rng.integers(0, nres, size=nres)
        bsadf_boot = np.zeros(pointer)
        for j in range(nc):
            boot_res = resmat[boot_index, j]
            dboot_res = boot_res - boot_res.mean()
            # Prepend is initmat[j] reversed to forward-time order (R's
            # original `initmat[j, lag:1]` was short by one element for
            # lag > 0. This was a real bug, which has since been fixed upstream
            # in exuber/R/radf_sb.R as `initmat[j, (lag + 1):1]`. Here we use
            # the same full lag+1 reversal).
            prepend = initmat[j, :][::-1]
            # No intercept in the DGP: the null is a driftless unit root (as in R).
            filtered = _filter_recursive(dboot_res, coefmat[j, 1:], initmat[j, :])
            dy_boot = np.concatenate([prepend, filtered])
            y_boot = np.cumsum(np.concatenate(([y[0, j]], dy_boot)))
            yxmat_boot = unroot(y_boot, lag)
            aux_boot = _core.radf_stat(yxmat_boot, minw, lag)
            bsadf_boot += aux_boot[-pointer:]
        bsadf_panel[:, i] = bsadf_boot / nc

    gsadf_panel = bsadf_panel.max(axis=0)

    return {
        "bsadf_panel": bsadf_panel, "gsadf_panel": gsadf_panel,
        "minw": minw, "n": nr, "lag": lag, "series_names": columns,
    }


def radf_sb_cv(
    data,
    minw: int | None = None,
    lag: int = 0,
    nboot: int = 500,
    type: str = "fixed",
    max_lag: int = 8,
    seed: int | None = None,
) -> RadfSbCv:
    """Panel sieve bootstrap critical values (Pavlidis et al. 2016), with
    Pedersen & Schuette (2020)'s automatic AIC/BIC lag selection
    (`type="aic"/"bic"`) as a fix for fixed-lag size distortion under
    autocorrelated innovations."""
    r = _radf_sb(data, minw, lag, nboot, type, max_lag, seed)

    bsadf_cv = np.quantile(r["bsadf_panel"], PCNT, axis=1).T
    gsadf_cv = np.quantile(r["gsadf_panel"], PCNT)

    return RadfSbCv(
        gsadf_panel_cv=gsadf_cv, bsadf_panel_cv=bsadf_cv,
        method="Sieve Bootstrap", minw=r["minw"], n=r["n"], iter=nboot, lag=r["lag"],
        series_names=r["series_names"],
    )


def radf_sb_distr(
    data,
    minw: int | None = None,
    lag: int = 0,
    nboot: int = 500,
    type: str = "fixed",
    max_lag: int = 8,
    seed: int | None = None,
) -> RadfSbDistr:
    """Distribution of the panel GSADF statistic under the sieve
    bootstrap."""
    r = _radf_sb(data, minw, lag, nboot, type, max_lag, seed)
    return RadfSbDistr(
        gsadf_panel_distr=r["gsadf_panel"],
        method="Sieve Bootstrap", minw=r["minw"], n=r["n"], iter=nboot, lag=r["lag"],
    )
