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


# Critical values gamma of the rule for real-time monitoring in Section 4.2: an
# alarm when the detector exceeds gamma * w_r, with the weights of c_bar = 2.1.
# The authors publish 1.25 for the 5% level only. The others are simulated in
# docs/replication/monitoring/lbi_weighted_boundary_critical_values.py (100,000
# paths of 5000 periods), which gives 1.242 at the 5% level.
_BD_WEIGHTED_C = 2.1
_BD_WEIGHTED_TABLE = {90: 1.10, 95: 1.25, 97.5: 1.37, 99: 1.52, 99.5: 1.63}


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
    boundary: float | np.ndarray  # (n_mon,) for the weighted boundary
    t_star: int
    alarm: np.ndarray  # (nc,), NaN where no breach occurred
    n: int
    c_bar: float
    sig_lvl: float
    b_alpha: float  # the critical value that scales the boundary
    series_names: list[str] | None = None

    def __repr__(self) -> str:
        shape = "weighted" if np.ndim(self.boundary) else "constant"
        header = (f"monitor_lbi (T* = {self.t_star} / {self.n}, c_bar = {p.pct(self.c_bar)}, "
                  f"{shape} boundary, b_alpha = {p.pct(self.b_alpha)})")
        nm = p.names(self.series_names, len(self.alarm))
        return p.show(p.rule(header), p.table({"series": nm, "alarm": self.alarm}))


def monitor_lbi(
    data,
    r_star: float = 0.5,
    c_bar: float = 2.1,
    sig_lvl: float = 95,
    boundary: str = "weighted",
) -> MonitorLbiResult:
    """Breitung & Diegel (2025)'s sequential extension
    of lbi_test()'s LBI statistic, for monitoring a series in real time
    when the bubble's start date is unknown: after a training window
    [0, T*) assumed free of exuberance, the exponentially weighted partial
    sum of post-training first differences is compared against a boundary,
    flagging the first breach. The boundary is proportional to the weights
    (`boundary="weighted"`, the default) or one number (`"constant"`).

    `c_bar` (their eq. 12, >= 0) exponentially up-weights later (more
    bubble-like) monitoring observations. The default `2.1` is the value of
    the authors for real-time monitoring, and the weighted boundary has
    critical values for this value only. `0` is the flat-weight "mCUSUM"
    variant, whose weighted boundary is constant. Any other value needs
    `boundary="constant"`.

    `sig_lvl` is one of 90, 95, 97.5, 99 or 99.5. The critical values of the
    constant boundary come from Table 1 of Breitung & Diegel and are the same
    for every `c_bar`. For the weighted boundary they publish the value of
    the 5% level, 1.25. We simulated the values of the other levels: 1.10,
    1.37, 1.52 and 1.63 for 90, 97.5, 99 and 99.5.

    sigma_tilde^2 is estimated from the training window only (their own
    Section 4.2: "the training set ... is used for estimating nuisance
    parameters such as sigma^2"), consistent with lbi_test()'s own
    training-free full-sample sigma_tilde^2 for the static case.

    Settings of the authors. For real-time monitoring (Section 4.2) they use
    either the weights of `c_bar=2.1` with a boundary proportional to the
    weights, which is the default, or flat weights with the constant
    boundary, which is `c_bar=0`. `c_bar=2` with `boundary="constant"` is
    their retrospective detector, and its small early weights delay the alarm
    in monitoring. We compared the three on 5000 series of 200 observations
    with a training window of 100 and a root of 1.03 from observation 130. By
    the end of the sample 42% have an alarm with the default, 41% with flat
    weights and 44% with the retrospective detector. In the first 20 periods
    of the bubble the shares are 13.1%, 8.7% and 0.8%.
    """
    if c_bar < 0:
        raise ValueError("c_bar must be >= 0")
    if boundary not in ("weighted", "constant"):
        raise ValueError("boundary must be 'weighted' or 'constant'")
    weighted = boundary == "weighted" and c_bar > 0  # flat weights make it constant
    if weighted and c_bar != _BD_WEIGHTED_C:
        raise ValueError(
            f"the weighted boundary has critical values for c_bar={_BD_WEIGHTED_C} only; "
            "use boundary='constant' for another c_bar"
        )
    b_alpha = _bd_cusum_q(sig_lvl)  # also checks sig_lvl
    if weighted:
        b_alpha = _BD_WEIGHTED_TABLE[sig_lvl]
    x, columns = _to_2d_array(data)
    n, nc = x.shape
    t_star = _training_window(r_star, n)
    t_m = n - t_star
    w = _bd_cusum_weights(t_m, c_bar)
    # sqrt(t_m) turns the discrete weights into the paper's w_r
    bound = b_alpha * w * np.sqrt(t_m) if weighted else b_alpha

    stat_path = np.full((t_m, nc), np.nan)
    alarm = np.full(nc, np.nan)

    for j in range(nc):
        y = x[:, j]
        dy = np.diff(y)
        sigma2_tilde = np.mean(dy[: t_star - 1] ** 2)
        dy_mon = dy[t_star - 1 : n - 1]
        phi = np.cumsum(w * dy_mon) / np.sqrt(sigma2_tilde)
        stat_path[:, j] = phi
        breach = np.where(phi > bound)[0]
        if breach.size:
            alarm[j] = t_star + breach[0]

    return MonitorLbiResult(
        stat=stat_path,
        boundary=bound,
        t_star=t_star,
        alarm=alarm,
        n=n,
        c_bar=c_bar,
        sig_lvl=sig_lvl,
        b_alpha=b_alpha,
        series_names=columns,
    )
