"""quantile_test(): the "global test" of Wu, Shi & Wu (2025). It is a
quantile-regression (QR) analogue of the DF t-ratio. It tests for a bubble
through the tau-th conditional quantile of y_t given y_{t-1}, instead of the
conditional mean. Ported from exuber's R/quantile_test.R. See
docs/alternative-paradigms.md, "Quantile-based detection". It is a single
static test and not a recursive scan, so it compares with the single-shot
`adf` statistic of radf() and not with its recursive `bsadf`.

QR solver. The statistic runs in exubercore's quantile_stat_path(), as in R:
an exact quantile regression with one predictor (the line through two data
points that no rotation about a data point on it improves), matched in
exubercore's tests to quantreg's rq.fit(method = "br") to 1e-13.

Random numbers. The null draws of Q come from exubercore's radf_mc(), as in
R, and the normal draws z that mix with them from numpy's Generator. `seed`
seeds that Generator, which also draws the integer seed of the exubercore
loop (see the module docstring of cv.py), so a given `seed` does not
reproduce the critical-value draws of the R function with the same name. The
point statistics (tstat and delta) are fully deterministic and match R bit
for bit.
"""

from dataclasses import dataclass

import numpy as np

from exuber import _core
from exuber import _print as p
from exuber._monitor_common import _assert_sig_lvl, _quantile_narm
from exuber.cv import _ALL_THREADS, _sim_seed
from exuber.radf import _to_2d_array


def _bw_nrd0(x: np.ndarray) -> float:
    """Port of R's stats::bw.nrd0() (the default density() bandwidth):
    0.9 * min(sd, IQR/1.34) * n^(-1/5)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    sd = np.std(x, ddof=1)
    q75, q25 = np.percentile(x, [75, 25])
    iqr = q75 - q25
    hi = min(sd, iqr / 1.34) if iqr > 0 else sd
    return 0.9 * hi * n ** (-0.2) if hi > 0 else 1.0


def _dnorm(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)


def _quantile_check_density(u: np.ndarray, tau: float) -> tuple[float, float]:
    """b_tau (the tau-th sample quantile of u) and f_hat (a kernel density
    estimate of u's density at b_tau, via a Gaussian kernel with
    bw.nrd0's bandwidth). We need both to studentize the QR coefficient, in the
    way that the residual-variance estimate of OLS studentizes the DF
    t-ratio."""
    b_tau = _quantile_narm(u, tau)
    h = _bw_nrd0(u)
    f_hat = np.mean(_dnorm((b_tau - u) / h)) / h
    return b_tau, f_hat


def _quantile_adf_tstat(y: np.ndarray) -> float:
    """Plain OLS ADF (intercept + one lag, no augmentation) t-statistic.
    It is used only to simulate the Q component of quantile_test(), which is
    the standard demeaned Dickey-Fuller t-statistic distribution.
    docs/alternative-paradigms.md verifies that it is bit for bit identical to
    the single-shot `adf` field of radf()."""
    n = len(y)
    dy = y[1:] - y[:-1]
    ylag = y[:-1]
    design = np.column_stack([np.ones(n - 1), ylag])
    beta, _, _, _ = np.linalg.lstsq(design, dy, rcond=None)
    resid = dy - design @ beta
    dof = (n - 1) - 2
    sigma2 = np.sum(resid**2) / dof
    se = np.sqrt(sigma2 * np.linalg.inv(design.T @ design)[1, 1])
    return float(beta[1] / se)


def _quantile_test_q_distribution(n: int, nrep: int, rng: np.random.Generator) -> np.ndarray:
    """Null draws of Q, the full-sample ADF t-statistic of a random walk
    (_quantile_adf_tstat()). radf() with minw = n - 1 has that one window,
    and its adf sits in row 1 of the Monte Carlo output."""
    return _core.sim_mc(n, n - 1, nrep, 0, _sim_seed(rng), _ALL_THREADS)[1]


@dataclass
class QuantileTestResult:
    tstat: np.ndarray  # (nc,)
    tau: np.ndarray  # (nc,), the tau actually used per series
    delta: np.ndarray  # (nc,)
    crit: np.ndarray  # (nc,)
    detected: np.ndarray  # (nc,) bool
    n: int
    sig_lvl: float
    iter: int
    series_names: list[str] | None = None

    def __repr__(self) -> str:
        head = p.rule(f"quantile_test (n = {self.n}, sig_lvl = {p.pct(self.sig_lvl)}%)")
        return p.show(head, p.table({
            "series": p.names(self.series_names, len(self.tstat)),
            "tau": np.round(self.tau, 3), "tstat": self.tstat, "crit": self.crit,
            "delta": np.round(self.delta, 3), "detected": self.detected,
        }))


def quantile_test(
    data,
    tau: float | str = "optimal",
    tau_grid: np.ndarray | None = None,
    nrep: int = 1000,
    sig_lvl: float = 95,
    seed: int | None = None,
) -> QuantileTestResult:
    """Wu, Shi & Wu (2025)'s "global test": a quantile-regression (QR)
    analogue of the Dickey-Fuller t-ratio, testing for explosive behavior
    at a chosen conditional quantile `tau` of y_t on y_{t-1} rather than
    at the conditional mean. A single static test (compare radf()'s
    single-shot `adf`, not its recursive `bsadf`).

    `tau = "optimal"` (default) selects the quantile minimizing the
    asymptotic variance of the QR estimator (their eq. 33) by grid search
    over `tau_grid` (default 0.2 to 0.8 in steps of 0.05, the paper's own
    recommended practical range).

    The critical value is simulated per call: the statistic's limiting
    null distribution is sqrt(1 - delta^2) * z + delta * Q, z ~ N(0, 1),
    delta a data-estimated correlation coefficient, and Q the standard
    demeaned Dickey-Fuller t-statistic distribution (simulated the same
    random-walk-plus-OLS-t-stat way radf_mc_cv() simulates its own `adf`
    critical value).

    Settings of the authors: Wu, Shi & Wu select `tau` on the default grid and
    use the same bandwidth. Their asymptotic critical values have 2000
    replications (`nrep=2000`). They estimate the density with an Epanechnikov
    kernel, where this function has a Gaussian one, and for the power results
    and the application they use bootstrap critical values. In the application
    they add up to three lags chosen by BIC. The kernel, the bootstrap and the
    lags are not available.

    Random numbers: a given `seed` does not reproduce the critical-value
    draws of R's quantile_test(). The point statistics tstat, tau and delta
    do match bit for bit.
    """
    _assert_sig_lvl(sig_lvl)
    if tau_grid is None:
        tau_grid = np.round(np.arange(0.20, 0.80 + 1e-9, 0.05), 10)
    x, columns = _to_2d_array(data)
    n, nc = x.shape
    rng = np.random.default_rng(seed)

    q_dist = _quantile_test_q_distribution(n, nrep, rng)

    tstat = np.empty(nc)
    crit = np.empty(nc)
    delta = np.empty(nc)
    tau_used = np.empty(nc)
    detected = np.empty(nc, dtype=bool)

    for j in range(nc):
        y = x[:, j]
        dy = y[1:] - y[:-1]

        tau_j: float
        if tau == "optimal":
            fhats = np.array([_quantile_check_density(dy, tt)[1] for tt in tau_grid])
            obj = (tau_grid * (1 - tau_grid)) / fhats**2
            tau_j = float(tau_grid[np.argmin(obj)])
        else:
            tau_j = float(tau)
        if not (0 < tau_j < 1):
            raise ValueError("tau must be in (0, 1) or 'optimal'.")

        # The full-sample window of the QPWY path: the quantile regression of
        # y_t on (1, y_{t-1}) and the kernel density of the differences.
        tstat_j = float(_core.quantile_stat_path(y, tau_j, n - 1, False, 1)[0])

        psi = tau_j - (dy < _quantile_narm(dy, tau_j)).astype(float)
        delta_j = float(np.clip(np.corrcoef(dy, psi)[0, 1], -1, 1))

        z = rng.normal(size=nrep)
        u = np.sqrt(1 - delta_j**2) * z + delta_j * q_dist
        crit_j = _quantile_narm(u, sig_lvl / 100)

        tstat[j] = tstat_j
        crit[j] = crit_j
        delta[j] = delta_j
        tau_used[j] = tau_j
        detected[j] = tstat_j > crit_j

    return QuantileTestResult(
        tstat=tstat,
        tau=tau_used,
        delta=delta,
        crit=crit,
        detected=detected,
        n=n,
        sig_lvl=sig_lvl,
        iter=nrep,
        series_names=columns,
    )
