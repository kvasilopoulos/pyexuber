"""lbi_test() and monitor_lbi(): the locally best invariant (LBI) test of
Breitung & Diegel (2025). lbi_test() is the static, full-sample statistic,
and monitor_lbi() is its sequential monitoring extension with a
constant-boundary CUSUM. Ported from exuber's R/lbi_test.R, which also keeps
both functions in one file. Both are the cheapest detectors in this package.
They need no bootstrap and no C++, and lbi_test() does not even need a table
lookup, because its null distribution is exactly standard normal (computed
with statistics.NormalDist from the standard library, so scipy is not
needed).

Indexing convention. This differs from the R source and is consistent with
the rest of pyexuber (see datestamp.py): every "alarm" value that
monitor_lbi() returns is a 0-indexed position into the original input array.
"""

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from exuber import _print as p
from exuber._monitor_common import _assert_sig_lvl, _training_window
from exuber.radf import _to_2d_array


@dataclass
class LbiTestResult:
    stat: np.ndarray  # (nc,)
    crit: float
    detected: np.ndarray  # (nc,) bool
    n: int
    sig_lvl: float
    series_names: list[str] | None = None

    def __repr__(self) -> str:
        nm = p.names(self.series_names, len(self.stat))
        return p.show(
            p.rule(f"lbi_test (n = {self.n}, sig_lvl = {p.pct(self.sig_lvl)}%)"),
            p.table({"series": nm, "stat": self.stat, "crit": [self.crit] * len(nm),
                     "detected": self.detected}),
        )


def lbi_test(data, sig_lvl: float = 95) -> LbiTestResult:
    """Breitung & Diegel (2025)'s static locally best invariant (LBI) test
    for a bubble known/assumed to span the entire sample:
    LBI = (y_T - y_0) / (sigma_tilde * sqrt(T - 1)), sigma_tilde^2 the
    sample variance of first differences. The statistic is robust to
    heteroskedasticity by construction and has a standard normal null
    distribution, so it needs no bootstrap, no simulation and no published
    table.

    `sig_lvl` (one-sided and right-tailed, so only positive bubbles are
    detected) may be any value in [50, 100), since the critical value is a
    closed-form normal quantile.

    Settings of the authors. The default call is the test of Breitung &
    Diegel (their eq. 5). For a series with a linear trend they remove the
    mean of the first differences (Section 3.3), which is not available.
    """
    _assert_sig_lvl(sig_lvl, choices=None)
    x, columns = _to_2d_array(data)
    n, nc = x.shape

    stat = np.empty(nc)
    for j in range(nc):
        y = x[:, j]
        dy = np.diff(y)
        sigma2_tilde = np.mean(dy**2)
        stat[j] = (y[-1] - y[0]) / np.sqrt(sigma2_tilde * (n - 1))

    crit = NormalDist().inv_cdf(sig_lvl / 100)
    detected = stat > crit

    return LbiTestResult(
        stat=stat, crit=crit, detected=detected, n=n, sig_lvl=sig_lvl, series_names=columns
    )


# Breitung & Diegel (2025) Table 1 (page 7 of the rendered PDF, 1,000,000
# Monte Carlo reps at T=10,000): one-sided asymptotic critical values for
# the constant-boundary sequential detector, shared by mCUSUM (c_bar=0)
# and wCUSUM (c_bar>0) alike (their own invariance argument: the running
# max of a time-changed Brownian motion has the same distribution
# regardless of c_bar).
_BD_CUSUM_TABLE = {90: 1.64, 95: 1.95, 97.5: 2.24, 99: 2.57, 99.5: 2.80}


def _bd_cusum_q(sig_lvl: float) -> float:
    if sig_lvl not in _BD_CUSUM_TABLE:
        raise ValueError(
            f"sig_lvl must be one of {sorted(_BD_CUSUM_TABLE)} "
            "(Breitung & Diegel (2025)'s Table 1 only tabulates these significance levels)."
        )
    return _BD_CUSUM_TABLE[sig_lvl]


def _bd_cusum_weights(t_m: int, c_bar: float) -> np.ndarray:
    """eq. 12's weight function at the monitoring period's discrete
    relative positions r_j = j/T_m, j = 1, ..., T_m. c_bar=0 (mCUSUM)
    short-circuits to the flat weight 1/sqrt(T_m) directly (the paper's
    own stated closed form for that limiting case, not a numerical
    approximation of it)."""
    if c_bar == 0:
        return np.full(t_m, 1 / np.sqrt(t_m))
    r = np.arange(1, t_m + 1) / t_m
    return np.sqrt(2 * c_bar / t_m) / np.sqrt(np.exp(2 * c_bar) - 1) * np.exp(c_bar * r)


@dataclass
class MonitorLbiResult:
    stat: np.ndarray  # (n_mon, nc)
    boundary: float
    t_star: int
    alarm: np.ndarray  # (nc,), NaN where no breach occurred
    n: int
    c_bar: float
    sig_lvl: float
    series_names: list[str] | None = None

    def __repr__(self) -> str:
        header = (f"monitor_lbi (T* = {self.t_star} / {self.n}, c_bar = {p.pct(self.c_bar)}, "
                  f"b_alpha = {p.pct(self.boundary)})")
        nm = p.names(self.series_names, len(self.alarm))
        return p.show(p.rule(header), p.table({"series": nm, "alarm": self.alarm}))


def monitor_lbi(
    data, r_star: float = 0.5, c_bar: float = 0, sig_lvl: float = 95
) -> MonitorLbiResult:
    """Breitung & Diegel (2025)'s sequential (constant-boundary) extension
    of lbi_test()'s LBI statistic, for monitoring a series in real time
    when the bubble's start date is unknown: after a training window
    [0, T*) assumed free of exuberance, the (optionally exponentially
    weighted) partial sum of post-training first differences is compared
    against a constant boundary, flagging the first breach.

    `c_bar` (their eq. 12, >= 0) exponentially up-weights later (more
    bubble-like) monitoring observations. The default `0` is the
    flat-weight "mCUSUM" variant, and `2` is the value that the authors
    suggest for a retrospective test. Critical values (`sig_lvl`, one of
    90, 95, 97.5, 99 or 99.5, from Table 1 of Breitung & Diegel) are the same
    for every `c_bar`.

    sigma_tilde^2 is estimated from the training window only (their own
    Section 4.2: "the training set ... is used for estimating nuisance
    parameters such as sigma^2"), consistent with lbi_test()'s own
    training-free full-sample sigma_tilde^2 for the static case.

    Settings of the authors. For real-time monitoring (Section 4.2) they use
    either flat weights with the constant boundary, which is the default, or
    the weights of `c_bar=2.1` with a boundary proportional to the weights
    and a 5% critical value of 1.25, which is not available. `c_bar=2` with
    the constant boundary is their retrospective detector, and its small
    early weights delay the alarm in monitoring. With 200 observations, a
    training window of 100 and a root of 1.03 from observation 130, 44% of
    the series have an alarm by the end of the sample, against 41% for the
    default. In the first 20 periods of the bubble it is 0.8% against 8.7%.
    """
    if c_bar < 0:
        raise ValueError("c_bar must be >= 0")
    b_alpha = _bd_cusum_q(sig_lvl)
    x, columns = _to_2d_array(data)
    n, nc = x.shape
    t_star = _training_window(r_star, n)
    t_m = n - t_star
    w = _bd_cusum_weights(t_m, c_bar)

    stat_path = np.full((t_m, nc), np.nan)
    alarm = np.full(nc, np.nan)

    for j in range(nc):
        y = x[:, j]
        dy = np.diff(y)
        sigma2_tilde = np.mean(dy[: t_star - 1] ** 2)
        dy_mon = dy[t_star - 1 : n - 1]
        phi = np.cumsum(w * dy_mon) / np.sqrt(sigma2_tilde)
        stat_path[:, j] = phi
        breach = np.where(phi > b_alpha)[0]
        if breach.size:
            alarm[j] = t_star + breach[0]

    return MonitorLbiResult(
        stat=stat_path,
        boundary=b_alpha,
        t_star=t_star,
        alarm=alarm,
        n=n,
        c_bar=c_bar,
        sig_lvl=sig_lvl,
        series_names=columns,
    )
