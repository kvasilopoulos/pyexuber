"""Monte Carlo and bootstrap critical values. This module ports exuber's
R/radf_mc.R, R/radf_wb.R (both the HLST and the Phillips-Shi wild bootstrap
variants) and R/radf_sb.R (the sieve bootstrap).

Random numbers. The replications run in exubercore (sim.hpp) on every
hardware thread, each with its own random-number stream. The `seed` argument
seeds numpy's Generator, which draws the integer seed of each exubercore
loop, so a `seed` reproduces the results on any number of threads. exuber
gets its integer seeds from R's generator instead, so the same `seed` gives
different draws in the two packages, while the same integer seed passed to
exubercore gives the same numbers. lag_select() and adf_res()
(_lagselect.py) are deterministic, use no random numbers, and we verified
them bit for bit against R in
docs/replication/volatility-robustness/radf_wb_ps_validation.R.
"""

from dataclasses import dataclass

import numpy as np

from exuber import _print as p
from exuber._lagselect import AdfRes, adf_res, lag_select
from exuber._notes import departure_note
from exuber._unroot import _embed
from exuber.radf import _to_2d_array, psy_minw

PCNT = (0.9, 0.95, 0.99)
_SIG = [90, 95, 99]
_ALL_THREADS = 0  # exubercore runs the replications on every hardware thread


def _sim_seed(rng: np.random.Generator) -> int:
    """The integer seed of one exubercore simulation loop."""
    return int(rng.integers(0, 2**63))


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
    n_minw = n - minw
    # Driftless random walks y = cumsum(N(0, 1)), one column of radf()
    # statistics per replication.
    rng = np.random.default_rng(seed)
    res = _core.sim_mc(n, minw, nrep, 0, _sim_seed(rng), _ALL_THREADS)
    return {
        "adf": res[n_minw], "sadf": res[n_minw + 1], "gsadf": res[n_minw + 2],
        "badf": res[:n_minw], "bsadf": res[n_minw + 3 :], "minw": minw,
    }


def radf_mc_cv(
    n: int, minw: int | None = None, nrep: int = 1000, seed: int | None = None
) -> RadfCv:
    """Monte Carlo critical values for the recursive unit root tests.

    Settings of the authors: Phillips, Shi & Yu (2015) use 2000 replications of
    a random walk with normal errors, which is `radf_mc_cv(n, nrep=2000)`. The
    default of 1000 saves time, and the shared store behind radf_crit() has
    2000. Their random walk has a drift of 1/n in each period and this one has
    none. Phillips, Wu & Yu (2011) use a minimum window of 10% of the sample and
    10000 replications: `radf_mc_cv(n, minw=int(0.1 * n), nrep=10000)`.
    """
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

    # exubercore runs the process of _wb_dgp_hlst(): multipliers that are
    # N(0, 1) (0), Rademacher (1) or Hafner's skewed ones (2).
    dist = 2 if dist_skew else 1 if dist_rad else 0
    for j in range(nc):
        res = _core.sim_wb(y[:, j], minw, nboot, dist, _sim_seed(rng), _ALL_THREADS)
        badf[:, :, j] = res[:pointer]
        adf[:, j] = res[pointer]
        sadf[:, j] = res[pointer + 1]
        gsadf[:, j] = res[pointer + 2]
        bsadf[:, :, j] = res[pointer + 3 :]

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

    Settings of the authors: Harvey et al. use a minimum window of 10% of the
    sample, 499 draws, normal multipliers, no lags and the SADF statistic,
    which is `radf_wb_cv(y, minw=int(0.1 * n), nboot=499)`. The default
    minimum window here is `psy_minw(n)`. `dist_rad` is not in the paper.
    Hafner also uses a 10% window, with 5000 draws. That paper resamples the
    residuals of an autoregression with an intercept and computes the
    statistic with the same lags. `dist_skew=True` changes the multiplier only
    and applies it to the first differences. The rest of the procedure is not
    available.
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
        # adf_res() is deterministic in y[:, j], so it is fitted once per
        # series. exubercore then runs the process of _wb_dgp_ps().
        fit = adf_res(y[:, j], adflag=adflag, type=type)
        res = _core.sim_wb_ps(
            y[:, j], fit.beta[1:], fit.res, tb if tb is not None else 0,
            minw, adflag, nboot, _sim_seed(rng), _ALL_THREADS,
        )
        badf[:, :, j] = res[:pointer]
        adf[:, j] = res[pointer]
        sadf[:, j] = res[pointer + 1]
        gsadf[:, j] = res[pointer + 2]
        bsadf[:, :, j] = res[pointer + 3 :]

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
    (what monitor() would use it for).

    Settings of the authors: the minimum window is the default here, with 999
    draws and series that cover the minimum window plus 24 months. The lag is
    chosen by BIC with a maximum of 6 in every subsample, which is not
    available. The closest call is `radf_wb_ps_cv(y, nboot=999, adflag=6,
    type="bic", tb=minw + 24 - 1)`. The criterion then chooses the order of
    the null model only, and the bootstrap statistics have 6 lags. As in the
    paper (eq. 19), the null model has an intercept and the bootstrap series
    are built without it.
    """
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


def _radf_sb(
    data,
    minw: int | None,
    lag: int,
    nboot: int,
    type: str = "fixed",
    max_lag: int = 8,
    seed: int | None = None,
    extra_lag: int = 1,
    center: bool = True,
    intercept: bool = True,
) -> dict:
    from . import _core  # lazy: see radf.py's radf() for why

    if extra_lag < 0:
        raise ValueError("extra_lag must be non-negative")
    if extra_lag == 1 and center:
        departure_note(
            "radf_sb_cv",
            "Pavlidis et al. (2016)",
            "It centers each resample of residuals and gives the bootstrap one lag more than "
            "the test.",
            "In our simulations this brings the size close to the nominal level without loss "
            "of power.",
            "extra_lag=0, center=False",
        )
    y, columns = _to_2d_array(data)
    nr, nc = y.shape
    minw = minw if minw is not None else psy_minw(nr)

    # Pedersen & Schuette (2020): automatic AIC/BIC lag selection, max
    # across the panel (radf_sb_'s bootstrap DGP loop assumes one common
    # lag order, matching radf()'s own single-`lag` API).
    if type != "fixed":
        lag = max(lag_select(y[:, j], criterion=type, max_lag=max_lag) for j in range(nc))

    q = lag + extra_lag  # order of the sieve
    initmat = np.zeros((nc, q))
    resmat = np.zeros((nr - 1 - q, nc))
    coefmat = np.zeros((nc, q + 1))

    for j in range(nc):
        dy = np.diff(y[:, j])
        ym = _embed(dy, q + 1)
        design = np.column_stack([np.ones(ym.shape[0]), ym[:, 1:]])
        coef, *_ = np.linalg.lstsq(design, ym[:, 0], rcond=None)
        res = ym[:, 0] - design @ coef
        initmat[j, :] = ym[0, 1:]
        coefmat[j, :] = coef
        resmat[:, j] = res
    if not intercept:
        coefmat[:, 0] = 0.0

    # One replication draws a single set of residual indices for every
    # series, which keeps their cross-sectional dependence. The recursion
    # keeps the fitted intercept by default, so the bootstrap carries the drift of the
    # data, as radf() sees it (exuber 2.1.0). exubercore returns the panel
    # BSADF, the mean of the series' BSADF paths, one column per replication.
    rng = np.random.default_rng(seed)
    bsadf_panel = _core.sim_sb(
        y, resmat, coefmat, initmat, minw, lag, nboot, _sim_seed(rng), _ALL_THREADS,
        center,
    )
    gsadf_panel = bsadf_panel.max(axis=0)

    return {
        "bsadf_panel": bsadf_panel, "gsadf_panel": gsadf_panel,
        "minw": minw, "n": nr, "lag": lag, "series_names": columns,
        "method": "Sieve Bootstrap",
    }


def radf_sb_cv(
    data,
    minw: int | None = None,
    lag: int = 0,
    nboot: int = 500,
    type: str = "fixed",
    max_lag: int = 8,
    seed: int | None = None,
    extra_lag: int = 1,
    center: bool = True,
    intercept: bool = True,
) -> RadfSbCv:
    """Panel sieve bootstrap critical values (Pavlidis et al. 2016), with
    Pedersen & Schuette (2020)'s automatic AIC/BIC lag selection
    (`type="aic"/"bic"`) as a fix for fixed-lag size distortion under
    autocorrelated innovations.

    The default departs from Appendix B of Pavlidis et al. in two places, and a
    note says so once per session. With `center=True` the mean of each resample
    of residuals is subtracted: without it a panel of 5 random walks rejects
    1.3% of the time at the 5% level, and with it 4.3%. The bootstrap series
    have `lag + extra_lag` lagged differences where the paper has `lag`: when
    the differences are autocorrelated (0.3) and `lag=0`, the paper's version
    rejects 20% of the time and this one 3.2%. Power is the same or slightly
    higher. `extra_lag=0, center=False` gives the published version.

    With `intercept=True` the bootstrap series keep the intercept estimated from
    the data, which carries their drift, as Pavlidis et al. do. Pedersen &
    Schuette leave it out (`intercept=False`), and the test then rejects too
    often when the data drift: with a drift of 0.2 per period, their version
    rejects for 38% of panels of 5 random walks at the 5% level.

    Settings of the authors: Pavlidis et al. use a minimum window of 36
    observations and report results for 4 lags, which is `radf_sb_cv(data,
    minw=36, lag=4, extra_lag=0, center=False)`. Their number of draws is not
    stated. Pedersen & Schuette use BIC with a maximum lag of `int(8 * (n /
    100) ** 0.25)` and 899 draws, so the closest call is `radf_sb_cv(y,
    type="bic", max_lag=int(8 * (n / 100) ** 0.25), nboot=899, extra_lag=0,
    center=False, intercept=False)`. Their residuals come from a regression
    that includes the lagged level, which is not available.
    """
    r = _radf_sb(data, minw, lag, nboot, type, max_lag, seed, extra_lag, center, intercept)

    bsadf_cv = np.quantile(r["bsadf_panel"], PCNT, axis=1).T
    gsadf_cv = np.quantile(r["gsadf_panel"], PCNT)

    return RadfSbCv(
        gsadf_panel_cv=gsadf_cv, bsadf_panel_cv=bsadf_cv,
        method=r["method"], minw=r["minw"], n=r["n"], iter=nboot, lag=r["lag"],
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
    extra_lag: int = 1,
    center: bool = True,
    intercept: bool = True,
) -> RadfSbDistr:
    """Distribution of the panel GSADF statistic under the sieve
    bootstrap. The arguments are those of radf_sb_cv()."""
    r = _radf_sb(data, minw, lag, nboot, type, max_lag, seed, extra_lag, center, intercept)
    return RadfSbDistr(
        gsadf_panel_distr=r["gsadf_panel"],
        method=r["method"], minw=r["minw"], n=r["n"], iter=nboot, lag=r["lag"],
    )
