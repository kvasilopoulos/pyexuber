"""monitor_quantile(): the QPWY and QPSY recursive quantile monitors of
Wu, Shi & Wu (2025). The statistic is the same per-window QR t-ratio as in
quantile_test(). QPWY computes it over an expanding window [0, r), which has
the shape of the `badf` sequence of radf(). QPSY also takes the supremum over
every window start, which has the shape of `bsadf`. Ported from exuber's
R/monitor_quantile.R.

The critical values come from Theorem 1 and Corollaries 1 and 2 of the paper.
Under the null, the t-ratio of each window converges to
delta*Q_{r1,r2} + sqrt(1-delta^2)*Z_{r1,r2}, where Q is the Dickey-Fuller t
functional and Z is its counterpart driven by an independent Brownian motion.
Z is N(0,1) for any single window but varies across windows. A monitoring
boundary is a functional of the whole path, so it must simulate Z as a
process. The original port drew one z for each replicate, which oversized the
test (see docs/alternative-paradigms.md). _quantile_boundary_sim() simulates
the discretized Q and Z for every window by prefix sums, at O(1) per window
and with no QR fits and no call to radf().

Indexing convention. This differs from the R source and is consistent with
the rest of pyexuber (see datestamp.py). The "alarm" value returned here is a
0-indexed position into the original input array.

Bootstrap boundary. boundary="bootstrap" implements Algorithm 1 of the paper
in place of the asymptotic limit. It resamples the centred first differences
with replacement, cumulates them into a null random walk and recomputes the
whole QPWY or QPSY path on it. The boundary is the quantile of the path
maxima over the replicates. The paper discards the first b = 100 draws to
remove the initialisation effect. The statistic regresses with an intercept,
so it does not depend on the level of the series, and with i.i.d. draws the
discarded values would change nothing, so the burn-in is left out. Each
replicate costs one full statistic path, O(T) QR fits for QPWY and O(T^2) for
QPSY.

C++. The statistic paths (an exact quantile regression on every window) and
the bootstrap replicates run in exubercore's quantile_stat_path() and
quantile_boundary_boot(), the same code that R's monitor_quantile() calls, on
every hardware thread. The statistic therefore matches R to rounding
wherever the quantile regression on a window has a unique solution.

Random numbers. The asymptotic boundary is simulated by exubercore's
quantile_boundary_mc() and the bootstrap by its quantile_boundary_boot().
`seed` seeds numpy's Generator, which draws the integer seed of either loop
(see the module docstring of cv.py), so the same `seed` gives different draws
than in R.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from exuber import _core
from exuber import _print as p
from exuber._monitor_common import _assert_sig_lvl, _quantile_narm
from exuber.cv import _ALL_THREADS, _sim_seed
from exuber.radf import _to_2d_array, psy_minw


def _qpwy_stat_path(y: np.ndarray, tau: float, r_idx: np.ndarray) -> np.ndarray:
    """QPWY_r(tau) for every window length r in `r_idx` (increasing, one apart),
    with the window fixed at [0, r) (start=0, as in the badf convention of
    radf()). The windows run in exubercore's quantile_stat_path()."""
    m = int(r_idx[0]) - 1
    path = _core.quantile_stat_path(y[: int(r_idx[-1])], tau, m, False, _ALL_THREADS)
    return path[np.asarray(r_idx) - m - 1]


def _qpsy_stat_path(y: np.ndarray, tau: float, r_idx: np.ndarray, minw: int) -> np.ndarray:
    """QPSY_r(tau, r0) for every window length r in `r_idx`, taking the supremum over
    window starts 0, ..., r - minw - 1. Every window keeps at least minw
    regression observations, which is the floor of the first window of
    QPWY."""
    path = _core.quantile_stat_path(y[: int(r_idx[-1])], tau, minw, True, _ALL_THREADS)
    return path[np.asarray(r_idx) - minw - 1]


def _quantile_boundary_sim(
    n: int, minw: int, nrep: int, delta: np.ndarray, qpsy: bool, rng: np.random.Generator
) -> np.ndarray:
    """Simulated null path suprema, (nrep, len(delta)): for each replicate,
    sup over the monitoring path of delta*Q + sqrt(1-delta^2)*Z. Windows
    are over the n-1 regression pairs (y_{t-1}, dy_t); window (lo, hi] of
    pairs <-> y[lo:hi+1], so QPWY's window [0, r) is (0, r-1] and QPSY's
    [r1, r) is (r1, r-1]. The replications run in exubercore's
    quantile_boundary_mc(), whose test suite checks them against a
    brute-force fit of every window."""
    delta = np.asarray(delta, dtype=float)
    return _core.sim_quantile_boundary(
        n, minw, nrep, delta, qpsy, _sim_seed(rng), _ALL_THREADS
    ).T


def _quantile_boundary_boot(
    y: np.ndarray, tau: float, minw: int, nrep: int, qpsy: bool, rng: np.random.Generator
) -> np.ndarray:
    """Path maxima of the i.i.d. residual bootstrap (Algorithm 1 of the paper):
    resample the centred first differences, cumulate them, and recompute the
    whole statistic path. Returns `nrep` maxima. The replicates run in
    exubercore's quantile_boundary_boot()."""
    return _core.sim_quantile_boot(
        np.asarray(y, dtype=float), tau, minw, nrep, qpsy, _sim_seed(rng), _ALL_THREADS
    )


@dataclass
class MonitorQuantileResult:
    stat: np.ndarray  # (n_mon, nc)
    boundary: np.ndarray  # (nc,), flat (supremum-calibrated, not per-r marginal)
    delta: np.ndarray  # (nc,)
    alarm: np.ndarray  # (nc,), NaN where no breach occurred
    n: int
    minw: int
    tau: float
    sig_lvl: float
    iter: int
    type: str = "qpwy"
    series_names: list[str] | None = None
    boundary_type: str = "asymptotic"

    def __repr__(self) -> str:
        head = p.rule(
            f"monitor_quantile ({self.type.upper()}, n = {self.n}, minw = {self.minw}, "
            f"tau = {p.pct(self.tau)}, sig_lvl = {p.pct(self.sig_lvl)}%, "
            f"{self.boundary_type} boundary)"
        )
        nm = p.names(self.series_names, len(self.alarm))
        return p.show(head, p.table({
            "series": nm, "alarm": self.alarm,
            "delta": np.round(self.delta, 3), "boundary": np.round(self.boundary, 3),
        }))


def monitor_quantile(
    data,
    tau: float = 0.5,
    minw: int | None = None,
    nrep: int = 500,
    sig_lvl: float = 95,
    seed: int | None = None,
    type: str = "qpwy",
    boundary: str = "asymptotic",
) -> MonitorQuantileResult:
    """Wu, Shi & Wu (2025)'s QPWY/QPSY real-time monitoring: quantile-
    regression (QR) analogues of PWY's and PSY's recursive ADF
    t-statistics, testing at a chosen conditional quantile `tau`.
    `type="qpwy"` uses the expanding window [0, r) (radf()'s own `badf`
    convention); `type="qpsy"` also sup's over every window start (`bsadf`).

    The point statistic needs real QR fits, which cost O(T) for QPWY and O(T^2)
    for QPSY. They run in exubercore on every hardware thread: QPSY takes
    under half a second per series at n = 400.

    Each series gets a single flat boundary, and not one value for each r. It is
    the quantile of the supremum of each simulated null path, built in the
    same way as sadf_cv in radf_mc_cv(), and it controls the first-crossing
    false-alarm rate.

    `boundary="asymptotic"` (the default) simulates the limiting null
    distribution. It is well sized near the median (3.5-5.0% at a nominal 5%,
    Gaussian and t3, tau = 0.5), but the small early windows oversize it away
    from the median, QPSY badly even with Gaussian data (37.5% at tau = 0.9;
    t3: 24% at tau = 0.8, 47% at 0.9; n = 100). QPWY with t3: 6.5-9% at
    tau = 0.2/0.8, 13.5% at 0.9, n = 150. These are R's numbers; see
    docs/alternative-paradigms.md. Using type="qpsy" with tau away from 0.5
    and the asymptotic boundary issues a UserWarning.

    `boundary="bootstrap"` implements Algorithm 1 of Wu, Shi & Wu: it
    resamples the centred first differences, rebuilds the whole statistic path
    on each resample and takes the quantile of the path maxima. `nrep` is then
    the number of bootstrap replicates. It follows the finite-sample null
    distribution of the statistic and so corrects the oversizing above. Each
    replicate costs a full statistic path, and the replicates run in
    exubercore on every hardware thread.

    Settings of the authors: Wu, Shi & Wu monitor at the quantile selected by
    their eq. 33, with bootstrap critical values from 199 replications (999 in
    the application). For one series the closest call is
    `monitor_quantile(y, tau=float(quantile_test(y).tau[0]),
    boundary="bootstrap", nrep=199)`. They compute a new critical value at
    every date, use an Epanechnikov kernel and, in the application, choose the
    lag by BIC at every date. None of the three is available. The default is
    `tau=0.5` because the asymptotic boundary is accurate there.

    Random numbers: the same `seed` gives different draws than in R. See the
    module docstring.
    """
    if type not in ("qpwy", "qpsy"):
        raise ValueError("type must be 'qpwy' or 'qpsy'")
    if boundary not in ("asymptotic", "bootstrap"):
        raise ValueError("boundary must be 'asymptotic' or 'bootstrap'")
    if not (0 < tau < 1):
        raise ValueError("tau must be in (0, 1)")
    _assert_sig_lvl(sig_lvl)
    x, columns = _to_2d_array(data)
    n, nc = x.shape
    minw = minw if minw is not None else psy_minw(n)
    if minw <= 2:
        raise ValueError("minw must be a positive integer greater than 2")
    r_idx = np.arange(minw + 1, n + 1)
    rng = np.random.default_rng(seed)

    stat_path = np.empty((len(r_idx), nc))
    delta = np.empty(nc)
    alarm = np.full(nc, np.nan)

    for j in range(nc):
        y = x[:, j]
        if type == "qpwy":
            stat_path[:, j] = _qpwy_stat_path(y, tau, r_idx)
        else:
            stat_path[:, j] = _qpsy_stat_path(y, tau, r_idx, minw)
        dy_full = np.diff(y)
        psi = tau - (dy_full < _quantile_narm(dy_full, tau)).astype(float)
        delta[j] = float(np.clip(np.corrcoef(dy_full, psi)[0, 1], -1, 1))

    if boundary == "asymptotic" and type == "qpsy" and abs(tau - 0.5) > 0.05:
        warnings.warn(
            "QPSY's asymptotic boundary is oversized away from the median in small samples "
            '(24% at tau = 0.8 with t3 data, n = 100, nominal 5%); use boundary="bootstrap" '
            "for a boundary that follows the finite-sample distribution, see the "
            "docstring of monitor_quantile.",
            stacklevel=2,
        )
    if boundary == "asymptotic":
        sup_u = _quantile_boundary_sim(n, minw, nrep, delta, type == "qpsy", rng)
        bound = np.array([_quantile_narm(sup_u[:, j], sig_lvl / 100) for j in range(nc)])
    else:
        bound = np.array(
            [
                _quantile_narm(
                    _quantile_boundary_boot(x[:, j], tau, minw, nrep, type == "qpsy", rng),
                    sig_lvl / 100,
                )
                for j in range(nc)
            ]
        )
    for j in range(nc):
        breach = np.where(stat_path[:, j] > bound[j])[0]
        if breach.size:
            alarm[j] = r_idx[breach[0]] - 1

    return MonitorQuantileResult(
        stat=stat_path,
        boundary=bound,
        delta=delta,
        alarm=alarm,
        n=n,
        minw=minw,
        tau=tau,
        sig_lvl=sig_lvl,
        iter=nrep,
        type=type,
        series_names=columns,
        boundary_type=boundary,
    )
