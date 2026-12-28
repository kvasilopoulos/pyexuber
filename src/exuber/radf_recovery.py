"""Dating of crisis origination and market recovery by reverse regression
(Phillips & Shi 2014). Ported from exuber's R/radf_recovery.R. The
methodology and validation record are in docs/dating-and-root-inference.md
in the umbrella repo. As in R, a series is dated only when the GSADF of the
reversed series rejects, and min_duration skips short runs of exceedances.
With min_duration=0 the crisis origination date f_c is biased late by short
noise runs; see the docstring of radf_recovery() and the section
"Reverse-regression recovery dating" in docs/dating-and-root-inference.md.

Indexing note. The outputs of dating_pdc(), dating_hls(), dating_hlw() and
dating_knp() are 1-indexed, but f_c and f_r of radf_recovery() are 0-indexed
positions, as in the Episode of datestamp(). They are derived directly from
the bsadf array of radf(), in the same way as in datestamp().
"""

import warnings
from dataclasses import dataclass

import numpy as np

from exuber import _print as p
from exuber.cv import _ALL_THREADS, PCNT, _sim_seed
from exuber.datestamp import SIG_IDX, _stamp
from exuber.radf import _to_2d_array, psy_minw, radf

# -- Reverse-regression recovery dating (Phillips & Shi 2014) ---------------

_RECOVERY_CAVEAT = (
    "With min_duration=0, short noise runs can move f_c. If the collapse lasts "
    "several periods, min_duration=psy_ds(n) gives a more accurate f_c; keep 0 "
    "for a sudden crash. "
    "See radf_recovery()'s docstring."
)


@dataclass
class RadfRecoveryCv:
    gsadf_cv: np.ndarray  # (3,), 90%/95%/99% of the reverse GSADF
    bsadf_cv: np.ndarray  # (n_minw, 3), columns 90%/95%/99%
    minw: int
    n: int
    iter: int
    lag: int = 0

    def __repr__(self) -> str:
        # R's print of this class fails in tidy(); this is the layout print.radf_cv()
        # gives a Monte Carlo cv, for the one overall statistic simulated here
        head = p.rule(f"Monte Carlo (reverse) (minw = {self.minw}, nrep = {self.iter})")
        return p.show(head, p.table({"sig": [90, 95, 99], "gsadf": self.gsadf_cv}))


def _radf_recovery_mc(
    n: int, minw: int | None = None, nrep: int = 1000, seed: int | None = None, lag: int = 0
) -> tuple[np.ndarray, np.ndarray, int]:
    from . import _core  # lazy: see radf.py's radf() for why

    minw = minw if minw is not None else psy_minw(n)
    n_minw = n - minw - lag
    # A reversed random walk is a random walk plus a constant, which the
    # intercept removes, so the forward Monte Carlo loop simulates the
    # reverse statistic exactly (see radf_recovery_cv()).
    rng = np.random.default_rng(seed)
    res = _core.sim_mc(n, minw, nrep, lag, _sim_seed(rng), _ALL_THREADS)
    return res[:n_minw], res[n_minw + 2], minw


def radf_recovery_cv(
    n: int, minw: int | None = None, nrep: int = 1000, seed: int | None = None, lag: int = 0
) -> RadfRecoveryCv:
    """Monte Carlo critical values for radf_recovery()'s reverse-time bsadf
    statistic. Under the null a reversed random walk is a random walk plus a
    constant, and the intercept in every window regression removes the
    constant, so the reverse statistic has the null distribution of the
    forward one and this runs radf_mc_cv()'s simulation. It returns the
    reverse GSADF critical value that gates the dating and the bsadf
    boundary in reverse time.
    """
    badf, gsadf, minw = _radf_recovery_mc(n, minw, nrep, seed, lag)
    bsadf_cv = np.quantile(np.maximum.accumulate(badf, axis=0), PCNT, axis=1).T
    gsadf_cv = np.quantile(gsadf, PCNT)
    return RadfRecoveryCv(gsadf_cv=gsadf_cv, bsadf_cv=bsadf_cv, minw=minw, n=n, iter=nrep, lag=lag)


@dataclass
class RadfRecoveryResult:
    f_c: np.ndarray  # crisis-origination date, NaN if not identified
    f_r: np.ndarray  # market-recovery date, NaN if not identified
    detected: np.ndarray
    censored: np.ndarray
    series_names: list[str] | None
    sig_lvl: int
    minw: int
    lag: int
    n: int

    def __repr__(self) -> str:
        head = p.rule(f"radf_recovery (n = {self.n}, minw = {self.minw}, level = {self.sig_lvl}%)")
        return p.show(head, p.table({
            "series": p.names(self.series_names, len(self.f_c)), "f_c": self.f_c,
            "f_r": self.f_r, "detected": self.detected, "censored": self.censored,
        }))


def _recovery_dates_from_bsadf(
    bsadf_rev: np.ndarray,
    bsadf_cv: np.ndarray,
    minw: int,
    lag: int,
    n: int,
    sig_lvl: int = 95,
    series_names: list[str] | None = None,
    min_duration: int = 0,
) -> RadfRecoveryResult:
    """Phillips & Shi (2014) eq. 8-9 crossing rule, operating on an
    already-computed reverse-time bsadf array (kept separate from
    radf_recovery() so that the crossing logic can be tested without radf()
    or the C++ extension, in the same way that datestamp() operates on a
    pre-computed RadfResult or RadfCv).

    Locates the first run of exceedances of the radf_recovery_cv()
    boundary that lasts at least min_duration periods. Its start is the
    market recovery date f_r, and the down-crossing that ends it is the
    crisis origination date f_c in the original series. The GSADF gate is
    applied by the caller. By construction f_c <= f_r whenever both are identified and
    uncensored. Positions are 0-indexed into the original
    (non-reversed) series, matching datestamp()'s Episode convention.
    """
    if sig_lvl not in SIG_IDX:
        raise ValueError("sig_lvl must be one of 90, 95, 99")
    sidx = SIG_IDX[sig_lvl]
    zadj = minw + lag
    n_minw, nc = bsadf_rev.shape
    names = series_names or [f"series{i + 1}" for i in range(nc)]

    f_c = np.full(nc, np.nan)
    f_r = np.full(nc, np.nan)
    detected = np.zeros(nc, dtype=bool)
    censored = np.zeros(nc, dtype=bool)

    for j in range(nc):
        exceed = bsadf_rev[:, j] > bsadf_cv[:, sidx]
        runs = _stamp(np.flatnonzero(exceed))
        run = next((r for r in runs if r[1] - r[0] >= max(min_duration, 1)), None)
        if run is None:
            continue
        detected[j] = True
        g_e, g_c = run
        rev_pos_e = g_e + zadj
        f_r[j] = n - 1 - rev_pos_e

        if g_c >= n_minw:
            censored[j] = True
            continue
        rev_pos_c = min(g_c + zadj, n - 1)
        f_c[j] = n - 1 - rev_pos_c

    return RadfRecoveryResult(
        f_c=f_c, f_r=f_r, detected=detected, censored=censored,
        series_names=names, sig_lvl=sig_lvl, minw=minw, lag=lag, n=n,
    )


def radf_recovery(
    data,
    minw: int | None = None,
    lag: int = 0,
    nrep: int = 1000,
    sig_lvl: int = 95,
    seed: int | None = None,
    min_duration: int = 0,
) -> RadfRecoveryResult:
    """Reverse-regression dating of crisis origination and market recovery
    (Phillips & Shi 2014). Reverses the series, runs radf()'s existing
    bsadf recursion on it, and locates the first up-crossing of
    the critical value boundary of radf_recovery_cv() (market recovery, f_r)
    followed by the next down-crossing (crisis/collapse origination in
    the original series, f_c), then maps both back to the original time
    index. f_c <= f_r always, by construction, when both are identified.

    A series is dated only when the GSADF of the reversed series exceeds
    its critical value. The date-by-date boundary is pointwise, so a random
    walk crosses it somewhere in about a quarter of samples at n=100 and
    95%, as with the forward boundary. The gate brings that back to the
    nominal level, as datestamp() does for series that do not reject.

    min_duration is the minimum duration L_T of Phillips & Shi (eq. 5-6).
    Runs of exceedances shorter than it are skipped. The default 0 applies
    eq. 8-9 literally, and psy_ds(n) gives the usual choice, log(T) rounded.
    Keep 0 for a sudden crash, as the authors advise: it gives a short run in
    reverse time, and in 2000 simulated series of 200 observations psy_ds(n)
    lowers the share that is dated from 88% to 5%. Use psy_ds(n) when the
    collapse lasts several periods. For a collapse over a tenth of the sample
    it dates 91% of the series, against 92%, and lowers the mean absolute
    error of f_c from 13.8 to 7.4 observations.

    Caveats (validation status 2026-12-03, numbers in
    docs/dating-and-root-inference.md): on synthetic collapse-then-recovery
    data f_r has a bias of a few observations. With min_duration=0, f_c is
    biased late by about 14 observations, because a short noise run in the
    recovery segment counts as the first up-crossing. With
    min_duration=psy_ds(n) the mean bias of f_c is under two observations.
    The caveat is issued as a UserWarning only for min_duration=0.

    Settings of the authors. They apply the crossing rule to every series.
    The condition that the reverse GSADF rejects is ours and cannot be
    switched off. Without it the rule dates 26.5% of random walks at the 5%
    level (n=100), and with it 4.5%. Their simulations use a minimum window
    of 24 observations for a sample of 100, no lags and critical values from
    2000 replications (`minw=24, nrep=2000`). In their application they ask
    for a minimum duration of one year and select up to 4 lags by BIC, which
    is not available.
    """
    if sig_lvl not in SIG_IDX:
        raise ValueError("sig_lvl must be one of 90, 95, 99")
    if min_duration < 0:
        raise ValueError("min_duration must be non-negative")
    if min_duration == 0:
        warnings.warn(_RECOVERY_CAVEAT, stacklevel=2)

    x, columns = _to_2d_array(data)
    n = x.shape[0]
    minw = minw if minw is not None else psy_minw(n)

    x_rev = x[::-1, :]
    rev_fit = radf(x_rev, minw=minw, lag=lag)
    cv = radf_recovery_cv(n=n, minw=minw, nrep=nrep, seed=seed, lag=lag)

    # without a rejection over the whole reversed sample the crossings are chance
    rejects = rev_fit.gsadf > cv.gsadf_cv[SIG_IDX[sig_lvl]]
    bsadf_rev = np.where(rejects, rev_fit.bsadf, -np.inf)
    return _recovery_dates_from_bsadf(
        bsadf_rev,
        cv.bsadf_cv,
        minw=minw,
        lag=lag,
        n=n,
        sig_lvl=sig_lvl,
        series_names=columns,
        min_duration=min_duration,
    )
