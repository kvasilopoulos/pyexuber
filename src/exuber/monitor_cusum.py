"""monitor_cusum(): the CUSUM real-time monitor of Homm & Breitung (2012). Its
statistic differs structurally from the training maximum of recursive
ADF-family statistics in monitor(). It is a standardized running sum of first
differences, compared with a closed-form asymptotic boundary, and it needs no
bootstrap and no C++. Ported from exuber's R/monitor_cusum.R. The module
also includes the volatility-robust "CUSUMV" variant with a one-sided kernel
(type="kernel") of Astill, Harvey, Leybourne, Taylor & Zu (2023). Their
Corollary 1 shows that the same boundary function controls the false-alarm
rate in both cases.

Indexing convention. This differs from the R source and is consistent with
the rest of pyexuber (see datestamp.py). Every "alarm" value returned here is
a 0-indexed position into the original input array.
"""

from dataclasses import dataclass

import numpy as np

from exuber import _print as p
from exuber._monitor_common import _HB_K_GRID, _HB_N_GRID, _sig_lvl_to_beta, _training_window
from exuber.radf import _to_2d_array

# Homm & Breitung (2012) Table 8: CUSUM finite-sample boundary constant
# b_{k,alpha}, part i without drift estimation and part ii with it,
# transcribed from exuber/R/monitor_cusum.R's hb_cusum_finite_table. Same
# (n, alpha, k) grid as FLUC's Table 7.
_HB_CUSUM_FINITE_TABLE = {
    (100, 0.10): (0.92, 1.39, 1.62, 1.80, 1.92, 2.08, 2.19),
    (100, 0.05): (1.51, 2.14, 2.47, 2.73, 2.88, 3.20, 3.36),
    (100, 0.01): (2.86, 3.92, 4.57, 4.94, 5.30, 5.72, 6.02),
    (50, 0.10): (0.87, 1.31, 1.55, 1.70, 1.82, 1.97, 2.06),
    (50, 0.05): (1.43, 2.03, 2.34, 2.62, 2.80, 3.03, 3.12),
    (50, 0.01): (2.85, 3.87, 4.25, 4.77, 5.03, 5.47, 5.94),
    (20, 0.10): (0.81, 1.18, 1.43, 1.61, 1.75, 1.91, 2.02),
    (20, 0.05): (1.27, 1.96, 2.35, 2.53, 2.72, 3.00, 3.13),
    (20, 0.01): (2.61, 3.91, 4.49, 4.97, 5.16, 5.52, 5.74),
}
_HB_CUSUM_FINITE_TABLE_DRIFT = {
    (100, 0.10): (0.92, 1.38, 1.59, 1.78, 1.90, 2.06, 2.16),
    (100, 0.05): (1.45, 2.11, 2.43, 2.66, 2.80, 3.06, 3.18),
    (100, 0.01): (2.76, 3.78, 4.49, 4.84, 5.12, 5.68, 5.96),
    (50, 0.10): (0.91, 1.32, 1.56, 1.69, 1.80, 1.96, 2.08),
    (50, 0.05): (1.43, 2.03, 2.37, 2.57, 2.75, 2.99, 3.14),
    (50, 0.01): (2.71, 3.90, 4.39, 4.74, 4.97, 5.43, 5.62),
    (20, 0.10): (0.83, 1.20, 1.43, 1.60, 1.72, 1.86, 2.00),
    (20, 0.05): (1.34, 1.90, 2.24, 2.47, 2.67, 2.88, 3.02),
    (20, 0.01): (2.65, 3.76, 4.42, 4.77, 5.01, 5.53, 5.65),
}


def _hb_cusum_finite_q(sig_lvl: float, n_train: int, k: float, drift: bool = False) -> float:
    """Same lookup-and-snap convention as monitor.py's _hb_fluc_q()."""
    beta = _sig_lvl_to_beta(sig_lvl)
    n_snap = min(_HB_N_GRID, key=lambda x: abs(n_train - x))
    k_snap = min(_HB_K_GRID, key=lambda x: abs(k - x))
    table = _HB_CUSUM_FINITE_TABLE_DRIFT if drift else _HB_CUSUM_FINITE_TABLE
    return table[(n_snap, beta)][_HB_K_GRID.index(k_snap)]


def _cusum_stat_path(
    y: np.ndarray, t_star: int, b_alpha: float, drift: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """HB's CUSUM statistic (eq. 26) and boundary (eq. 29) at every
    monitoring point t = t_star, ..., n-1 (0-indexed). sigma_hat_t^2 is the
    recursive (growing) sample variance of first differences up to t,
    re-estimated as new data arrive. This is legitimate in real-time monitoring,
    because only past and current data are used at each t.

    drift=True is HB's version for a random walk with drift (p. 212 and
    Section 4.4): each difference is replaced by its recursive residual
    w_i = sqrt((i - 1) / i) * (dy_i - mean(dy_1, ..., dy_{i-1})), and
    sigma_hat_t^2 becomes the sample variance of the differences around
    their mean up to t."""
    n = len(y)
    dy = np.diff(y)
    cs_dy = np.cumsum(dy)
    cs_dy2 = np.cumsum(dy**2)

    t_idx = np.arange(t_star, n)  # 0-indexed monitoring positions
    m = t_idx  # number of differences up to y_t
    if drift:
        k = np.arange(1, len(dy))  # differences before dy[k]
        w = np.concatenate(([0.0], np.sqrt(k / (k + 1)) * (dy[1:] - cs_dy[:-1] / k)))
        cs_w = np.concatenate(([0.0], np.cumsum(w)))
        sigma2_t = (cs_dy2[m - 1] - cs_dy[m - 1] ** 2 / m) / (m - 1)
        num = cs_w[m] - cs_w[t_star - 1]
    else:
        sigma2_t = cs_dy2[m - 1] / m
        num = y[t_idx] - y[t_star - 1]
    s_t = num / np.sqrt(sigma2_t)
    c_t = np.sqrt(b_alpha + np.log((t_idx + 1) / t_star))
    boundary_t = c_t * np.sqrt(t_idx + 1)
    return s_t, boundary_t


def _one_sided_kernel_spot_vol(dy: np.ndarray, bw: int, kernel: str = "gaussian") -> np.ndarray:
    """One-sided (backward-looking) Nadaraya-Watson kernel spot-variance
    estimator of Astill, Harvey, Leybourne, Taylor & Zu (2023), eq. 7, for one
    bandwidth bw (N in the paper): sigma2_j = sum_{s=0}^{N} w_s * dy_{j-s}^2.
    Their Assumption 3 sets K(0) = K(1) = 0 (Remark 4), so the current
    difference and the one N lags back get no weight. The kernels are the
    truncated Gaussian and the rectangular kernel with their boundary values
    set to 0 (Section 2.3). NaN for the first bw differences."""
    u = np.arange(bw + 1) / bw
    w = np.exp(-(u**2) / 2) if kernel == "gaussian" else np.ones(bw + 1)
    w[[0, bw]] = 0.0
    sigma2 = np.convolve(dy**2, w / w.sum())[: len(dy)]
    sigma2[:bw] = np.nan
    return sigma2


def _cusumv_spot_vol(dy: np.ndarray, h: int, kernel: str) -> tuple[np.ndarray, np.ndarray]:
    """The bandwidth of AHLTZ's eq. 9. At each j it takes the N in 2..h that
    minimises the local cross-validation criterion, the mean of
    (sigma2_{i,N} - dy_i^2)^2 over the last h differences (ties go to the
    smaller N), and returns the estimate with that N and the N itself. The
    criterion is a leave-one-out error because K(0) = 0 keeps dy_i out of
    sigma2_{i,N}. NaN until the criterion has h values for every N, that is
    for the first 2h - 1 differences."""
    n_grid = np.arange(2, h + 1)
    sig2 = np.column_stack([_one_sided_kernel_spot_vol(dy, bw, kernel) for bw in n_grid])
    err = (sig2 - (dy**2)[:, None]) ** 2
    cs = np.cumsum(np.vstack([np.zeros(len(n_grid)), np.nan_to_num(err)]), axis=0)
    cv = (cs[h:] - cs[:-h]) / h  # cv[k] is the mean over differences k..k+h-1
    sigma2 = np.full(len(dy), np.nan)
    bw = np.full(len(dy), np.nan)
    rows = np.arange(2 * h - 1, len(dy))
    pick = np.argmin(cv[rows - h + 1], axis=1)
    sigma2[rows] = sig2[rows, pick]
    bw[rows] = n_grid[pick]
    return sigma2, bw


def _cusum_stat_path_kernel(
    y: np.ndarray, t_star: int, b_alpha: float, h: int, kernel: str
) -> tuple[np.ndarray, np.ndarray]:
    """AHLTZ's modified (volatility-robust) CUSUM statistic, eq. 6: each
    first difference standardized by its own one-sided kernel spot-variance
    estimate, with the bandwidth cross-validated at its date, before
    cumulating. Reuses cusum_stat_path()'s boundary formula unchanged (their
    Corollary 1)."""
    n = len(y)
    dy = np.diff(y)
    weighted = dy / np.sqrt(_cusumv_spot_vol(dy, h, kernel)[0])

    t_idx = np.arange(t_star, n)
    sv_t = np.cumsum(weighted[t_star - 1 :])
    c_t = np.sqrt(b_alpha + np.log((t_idx + 1) / t_star))
    boundary_t = c_t * np.sqrt(t_idx + 1)
    return sv_t, boundary_t


@dataclass
class MonitorCusumResult:
    stat: np.ndarray  # (n_mon, nc)
    boundary: np.ndarray  # (n_mon, nc)
    t_star: int
    alarm: np.ndarray  # (nc,), NaN where no breach occurred
    n: int
    b_alpha: float
    series_names: list[str] | None = None
    drift: bool = False

    def __repr__(self) -> str:
        head = p.rule(
            f"monitor_cusum (T* = {self.t_star} / {self.n}, b_alpha = {p.pct(self.b_alpha)}"
            f"{', drift' if self.drift else ''})"
        )
        nm = p.names(self.series_names, len(self.alarm))
        return p.show(head, p.table({"series": nm, "alarm": self.alarm}))


def monitor_cusum(
    data,
    r_star: float = 0.5,
    b_alpha: float = 4.6,
    boundary: str = "asymptotic",
    sig_lvl: float = 95,
    type: str = "standard",  # noqa: A002 (mirrors exuber's R argument name)
    h: int = 20,
    kernel: str = "gaussian",
    drift: bool = False,
) -> MonitorCusumResult:
    """Homm & Breitung (2012)'s CUSUM real-time monitoring: fix a training
    window [0, T*) assumed free of exuberance, then compare the
    standardized cumulative sum of post-training first differences,
    S_t = (y_t - y_{T*}) / sigma_hat_t, against a closed-form boundary
    c_t * sqrt(t), c_t = sqrt(b_alpha + log(t / T*)), flagging the first
    breach.

    `boundary = "asymptotic"` (default) uses `b_alpha` directly (HB's own
    one-sided asymptotic calibration for a 5% level, an upper bound via
    Chu, Stinchcombe & White (1996), typically conservative in finite
    samples). `boundary = "finite"` instead looks up HB's own finite-sample
    constant (their Table 8), requiring `sig_lvl` in {90, 95, 99}.

    `type = "kernel"` uses Astill, Harvey, Leybourne, Taylor & Zu (2023)'s
    volatility-robust "CUSUMV" modification: each first difference is
    standardized by its own one-sided kernel spot-variance estimate (their
    eq. 6-7) instead of a single running variance, before cumulating. The
    estimate leaves the current difference out, and its bandwidth is chosen
    at each date by cross-validation over the last `h` differences (their
    eq. 9, `h=20` as they recommend). The training window needs at least
    2 * h observations. Their
    Corollary 1 establishes the same boundary function still controls the
    false-alarm rate under time-varying volatility.

    Settings of the authors. Homm & Breitung derive `b_alpha=4.6` for the 5%
    level, but their simulations use the finite-sample constants of Table 8
    and a training window of one fifth of the sample (`boundary="finite"`,
    `r_star=0.2`). The default is the asymptotic constant because it holds
    for every training length and horizon. By default the null hypothesis
    is a random walk without drift, and an upward trend can then raise a
    false alarm.

    `drift=True` is the version of Homm & Breitung for a random walk with
    drift (p. 212 and Section 4.4). The statistic cumulates the recursive
    residuals of the first differences, each difference minus the mean of
    all earlier ones and scaled to unit variance, and divides by the
    standard deviation of the differences around their mean. A linear trend
    then leaves the statistic unchanged. `boundary="finite"` reads part ii
    of their Table 8, and the asymptotic constant is the same in both cases.
    Only `type="standard"` has this option.

    In their simulations Astill et al. replace 4.6 with 0.147 for the
    standard statistic and 0.177 for the kernel one. These values give a
    false-alarm rate of 10% by the 22nd of 36 monitoring periods after 219
    training periods, so pass them as `b_alpha` only for the same design.
    """
    if kernel not in ("gaussian", "uniform"):
        raise ValueError("kernel must be 'gaussian' or 'uniform'")
    if boundary not in ("asymptotic", "finite"):
        raise ValueError("boundary must be 'asymptotic' or 'finite'")
    if type not in ("standard", "kernel"):
        raise ValueError("type must be 'standard' or 'kernel'")

    if drift and type == "kernel":
        raise ValueError("drift=True is only available for type='standard'")

    x, columns = _to_2d_array(data)
    n, nc = x.shape
    t_star = _training_window(r_star, n)
    if type == "kernel":
        if int(h) != h or h < 2:
            raise ValueError("h must be a whole number of at least 2")
        h = int(h)
        if t_star < 2 * h:
            raise ValueError(
                f"type='kernel' needs a training window of at least 2 * h ({2 * h}) "
                "observations, so that every monitored difference has a cross-validated "
                f"variance estimate. The training window has {t_star}. Increase r_star "
                "or decrease h."
            )

    if boundary == "finite":
        b_alpha = _hb_cusum_finite_q(sig_lvl, t_star, n / t_star, drift)

    n_mon = n - t_star
    stat_path = np.full((n_mon, nc), np.nan)
    boundary_path = np.full((n_mon, nc), np.nan)
    alarm = np.full(nc, np.nan)

    for j in range(nc):
        y = x[:, j]
        if type == "kernel":
            s_t, b_t = _cusum_stat_path_kernel(y, t_star, b_alpha, h, kernel)
        else:
            s_t, b_t = _cusum_stat_path(y, t_star, b_alpha, drift)
        stat_path[:, j] = s_t
        boundary_path[:, j] = b_t
        breach = np.where(s_t > b_t)[0]
        if breach.size:
            alarm[j] = t_star + breach[0]

    return MonitorCusumResult(
        stat=stat_path,
        boundary=boundary_path,
        t_star=t_star,
        alarm=alarm,
        n=n,
        b_alpha=b_alpha,
        series_names=columns,
        drift=drift,
    )
