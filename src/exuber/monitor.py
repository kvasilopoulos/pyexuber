"""Real-time monitoring for explosive bubbles. The module implements the
training and monitoring split of Phillips & Shi (2020) with their wild
bootstrap boundary, the closed-form SADF/GSADF_{s0} boundary of Kurozumi
(2020) and the FLUC boundary of Homm & Breitung (2012). Ported from exuber's
R/monitor.R. See docs/monitoring.md for the derivations. This module keeps
only the short formula citations that are needed to read the code.

The default differs from R. R's monitor() defaults to boundary="bootstrap",
whereas here the default stays "kurozumi", which needs no simulation and is
deterministic.

Indexing convention. This differs from the R source and is consistent with
the rest of pyexuber (see datestamp.py). Every "alarm" or position value
returned here is a 0-indexed position into the original input array, so
`y[alarm]` is the first monitoring observation that breaches the boundary.
It is not an R-style 1-indexed observation count.
"""

from dataclasses import dataclass

import numpy as np

from exuber import _print as p
from exuber._monitor_common import _HB_K_GRID, _HB_N_GRID, _sig_lvl_to_beta, _training_window
from exuber.cv import radf_wb_ps_cv
from exuber.radf import RadfResult, _to_2d_array, psy_minw, radf

_SIG_IDX = {90: 0, 95: 1, 99: 2}

# Kurozumi (2020) Table 1, transcribed from exuber/R/monitor.R's
# kurozumi_table1 (which was itself transcribed from a rendered PDF page; see
# docs/monitoring.md, "Kurozumi (2020, 2021)"). Only q0_df (SADF, s0=0)
# and q04_df/q08_df (GSADF_{s0}, s0=0.4/0.8) are used here.
_KUROZUMI_SBAR = np.array([1, 1, 1, 3, 3, 3, 5, 5, 5])
_KUROZUMI_BETA = np.array([0.10, 0.05, 0.01] * 3)
_KUROZUMI_Q0_DF = np.array([0.6946, 1.0381, 1.6474, 1.0299, 1.3330, 1.8978, 1.1308, 1.4255, 1.9735])
_KUROZUMI_Q04_DF = np.array(
    [1.3969, 1.8081, 2.5927, 1.7088, 2.0737, 2.7677, 1.7988, 2.1480, 2.8276]
)
_KUROZUMI_Q08_DF = np.array(
    [1.9369, 2.3330, 3.0941, 2.1315, 2.4944, 3.2136, 2.1794, 2.5369, 3.2616]
)

# GSADF_{s0}(k)'s boundary function g_{s0}^df(k/m) = q * (a + b*log(c + k/m)).
_KUROZUMI_GSADF_ABC = {0.4: (0.76, 0.02, 0.34), 0.8: (0.73, 0.03, 0.90)}


def _kurozumi_sadf_q(sig_lvl: float, s_bar: float) -> float:
    """SADF boundary constant q_0^df, sig_lvl on the 0-100 scale, s_bar
    snapped to the nearest of Kurozumi's tabulated {1, 3, 5}."""
    beta = _sig_lvl_to_beta(sig_lvl)
    sbar_snap = min((1, 3, 5), key=lambda s: abs(s_bar - s))
    mask = (_KUROZUMI_SBAR == sbar_snap) & (np.abs(_KUROZUMI_BETA - beta) < 1e-8)
    return float(_KUROZUMI_Q0_DF[mask][0])


def _kurozumi_gsadf_q(sig_lvl: float, s_bar: float, s0: float) -> float:
    """GSADF_{s0} boundary constant, s0 snapped to the nearest of {0.4, 0.8}."""
    beta = _sig_lvl_to_beta(sig_lvl)
    sbar_snap = min((1, 3, 5), key=lambda s: abs(s_bar - s))
    s0_snap = min((0.4, 0.8), key=lambda s: abs(s0 - s))
    mask = (_KUROZUMI_SBAR == sbar_snap) & (np.abs(_KUROZUMI_BETA - beta) < 1e-8)
    return float((_KUROZUMI_Q04_DF if s0_snap == 0.4 else _KUROZUMI_Q08_DF)[mask][0])


def _kurozumi_gsadf_stat(y: np.ndarray, t_star: int, s0: float) -> np.ndarray:
    """Closed-form GSADF_{s0}(k) statistic path: max over window starts
    k1 in [0, floor(t_star*s0)) (0-indexed) of the with-intercept ADF
    t-statistic on window [k1, t], for every monitoring-period t =
    t_star, ..., n-1 (0-indexed). Same cumulative-sum-difference
    construction as exuber/R/monitor.R's kurozumi_gsadf_stat(), ported
    directly to 0-indexed numpy (prefix-sum arrays here have an extra
    leading 0, same trick as the R version)."""
    n = len(y)
    dy = np.diff(y)
    ylag = y[: n - 1]

    cs_x = np.concatenate(([0.0], np.cumsum(ylag)))
    cs_x2 = np.concatenate(([0.0], np.cumsum(ylag**2)))
    cs_y = np.concatenate(([0.0], np.cumsum(dy)))
    cs_y2 = np.concatenate(([0.0], np.cumsum(dy**2)))
    cs_xy = np.concatenate(([0.0], np.cumsum(ylag * dy)))

    k1_max = max(int(np.floor(t_star * s0)), 1)
    a_idx = np.arange(k1_max)  # window starts, 0-indexed: 0, ..., k1_max-1
    b_idx = np.arange(t_star - 1, n - 1)  # window ends (of `ylag`/`dy`), 0-indexed

    sx = cs_x[b_idx + 1, None] - cs_x[None, a_idx]
    sx2 = cs_x2[b_idx + 1, None] - cs_x2[None, a_idx]
    sy = cs_y[b_idx + 1, None] - cs_y[None, a_idx]
    sy2 = cs_y2[b_idx + 1, None] - cs_y2[None, a_idx]
    sxy = cs_xy[b_idx + 1, None] - cs_xy[None, a_idx]
    length = (b_idx[:, None] - a_idx[None, :]) + 1

    sxx_c = sx2 - sx**2 / length
    sxy_c = sxy - sx * sy / length
    syy_c = sy2 - sy**2 / length
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = sxy_c / sxx_c
        ssr = syy_c - beta * sxy_c
        sigma2 = ssr / (length - 2)
        tstat = beta / np.sqrt(sigma2 / sxx_c)

    return np.nanmax(tstat, axis=1)


# Homm & Breitung (2012) Table 7(i): FLUC boundary constant b_{k,alpha},
# transcribed from exuber/R/monitor.R's hb_fluc_table (itself transcribed
# from a rendered PDF page). It enters the boundary as
# sqrt(b_{k,alpha} + log(t/n)). Tabulated at training length n in
# {20, 50, 100}, significance level alpha in {0.10, 0.05, 0.01}, and
# horizon ratio k in {2, 3, 4, 5, 6, 8, 10}.
_HB_FLUC_TABLE = {
    (100, 0.10): (3.05, 3.60, 3.93, 4.15, 4.31, 4.48, 4.57),
    (100, 0.05): (4.50, 5.14, 5.55, 5.69, 5.89, 6.05, 6.26),
    (100, 0.01): (7.76, 8.59, 9.06, 9.48, 9.62, 9.79, 9.99),
    (50, 0.10): (2.80, 3.33, 3.62, 3.80, 3.96, 4.14, 4.27),
    (50, 0.05): (4.19, 4.80, 5.11, 5.34, 5.50, 5.72, 5.81),
    (50, 0.01): (7.30, 8.11, 8.43, 8.82, 8.86, 9.25, 9.49),
    (20, 0.10): (2.49, 3.12, 3.44, 3.65, 3.78, 3.99, 4.12),
    (20, 0.05): (3.88, 4.56, 4.86, 5.06, 5.19, 5.38, 5.52),
    (20, 0.01): (7.00, 7.84, 8.26, 8.49, 8.66, 9.12, 9.19),
}


def _hb_fluc_q(sig_lvl: float, n_train: int, k: float) -> float:
    """b_{k,alpha}, n_train snapped to the nearest of {20, 50, 100} and k
    to the nearest of {2, ..., 10}."""
    beta = _sig_lvl_to_beta(sig_lvl)
    n_snap = min(_HB_N_GRID, key=lambda x: abs(n_train - x))
    k_snap = min(_HB_K_GRID, key=lambda x: abs(k - x))
    return _HB_FLUC_TABLE[(n_snap, beta)][_HB_K_GRID.index(k_snap)]


def _fluc_stat(y: np.ndarray, t_star: int, lag: int = 0) -> np.ndarray:
    """Homm & Breitung (2012)'s FLUC statistic (eq. 27) at every monitoring
    point t = t_star, ..., n-1 (0-indexed): the expanding-window ADF
    t-statistic without an intercept, which is the statistic their Table 7(i)
    was simulated for. radf()'s badf includes an intercept, so it cannot be
    used here. The series is measured from its first observation, because a
    regression without an intercept depends on the level of the series."""
    y = y - y[0]
    dy = np.diff(y)
    rows = np.arange(lag, len(dy))
    x = np.column_stack([y[rows]] + [dy[rows - j] for j in range(1, lag + 1)])
    d = dy[rows]
    ends = np.arange(t_star, len(y)) - 1 - lag  # last regression row at each t

    xx = np.cumsum(x[:, :, None] * x[:, None, :], axis=0)[ends]
    xd = np.cumsum(x * d[:, None], axis=0)[ends]
    dd = np.cumsum(d**2)[ends]
    xx_inv = np.linalg.inv(xx)
    beta = np.einsum("tij,tj->ti", xx_inv, xd)
    sigma2 = (dd - np.sum(beta * xd, axis=1)) / (ends + 1 - (lag + 1))
    return beta[:, 0] / np.sqrt(sigma2 * xx_inv[:, 0, 0])


@dataclass
class MonitorResult:
    stat: np.ndarray  # bsadf ("bootstrap") or badf ("kurozumi", s0=0) over all of
    # radf()'s rows; (n_mon, nc) GSADF_{s0} ("kurozumi", s0>0) or FLUC statistic
    boundary: np.ndarray  # (nc,) flat, or (n_mon,) time-varying ("fluc" or s0 > 0)
    t_star: int
    alarm: np.ndarray  # (nc,), NaN where no breach occurred
    minw: int
    lag: int
    n: int
    sig_lvl: float
    boundary_type: str  # "bootstrap", "kurozumi" or "fluc"
    s0: float
    series_names: list[str] | None = None
    iter: int | None = None  # bootstrap replications; None for the closed-form boundaries

    def __repr__(self) -> str:
        # R adds q after s0, past the 80 characters the rule shows, so we leave it out
        boundary = f"kurozumi, s0 = {p.pct(self.s0)}" if self.s0 > 0 else self.boundary_type
        head = p.rule(f"monitor (T* = {self.t_star} / {self.n}, minw = {self.minw}, "
                      f"sig_lvl = {p.pct(self.sig_lvl)}%, boundary = {boundary})")
        nm = p.names(self.series_names, len(self.alarm))
        cols = {"series": nm, "alarm": self.alarm}
        if self.s0 == 0 and self.boundary_type != "fluc":  # flat; otherwise it is a path
            cols["boundary"] = self.boundary
        return p.show(head, p.table(cols))


def monitor(
    data,
    r_star: float = 0.5,
    minw: int | None = None,
    sig_lvl: float = 95,
    lag: int = 0,
    boundary: str = "kurozumi",
    s0: float = 0,
    nboot: int = 500,
    type: str = "fixed",
    seed: int | None = None,
) -> MonitorResult:
    """Real-time monitoring: fix a training window [0, T*) assumed free of
    exuberance, calibrate a boundary on it, then compare the running
    recursive statistic at each subsequent point against that fixed
    boundary, flagging the first breach.

    `boundary = "kurozumi"` (default) implements Kurozumi (2020)'s
    closed-form boundary: a published constant (his Table 1) compared
    against the `badf` sequence of radf(). This is his SADF(k) detector, the
    default, which is the case s0=0 with the window start fixed. `s0 = 0.4` or `0.8` switches to
    his GSADF_{s0}(k) generalization: the window start ranges over
    [0, floor(T*s0)) instead of being fixed at 0, compared against his
    k-varying boundary function.

    `boundary = "fluc"` implements Homm & Breitung (2012)'s FLUC detector.
    The statistic is the expanding-window ADF t-statistic without an
    intercept, computed on the series minus its first observation. It raises
    an alarm when it exceeds sqrt(b + log(t / T*)), where b is the published
    constant of their Table 7(i) for the training length and the horizon
    n / T*. The boundary rises with t. The table assumes a random walk
    without drift under the null hypothesis. It covers training lengths up to
    100, and longer training windows use the values for 100.

    `boundary = "bootstrap"` implements Phillips & Shi (2020): the
    boundary is each series' GSADF critical value from radf_wb_ps_cv() on
    the training window alone (`nboot`, `type`, `seed` are passed
    through, `lag` as its `adflag`), compared against radf()'s `bsadf`
    sequence. `nboot`/`type`/`seed` are ignored by the other boundaries.

    `sig_lvl` must be one of 90, 95, 99 (the levels both tables tabulate).

    Settings of the authors. The statistic and the critical values of the
    default are those of Kurozumi (2020), who uses s0 of 0, 0.4 and 0.8 and
    training windows of 50, 100 and 200 observations. With serially
    correlated errors he selects up to 4 lags by BIC at each date, which is
    not available, and with s0 > 0 `lag` is ignored. The default of R's
    monitor() is the bootstrap boundary of Phillips & Shi (2020). They have
    no separate training window: they fit the null model on the full sample,
    use 999 replications (`nboot=999`), control the size over a span that the
    user chooses (two years of monthly data in their application) and select
    up to 6 lags by BIC in each sub-sample. We fit the null model on the
    training window only, because a user who monitors in real time does not
    have the later data. For their procedure, pass
    radf_wb_ps_cv(y, nboot=999, tb=psy_minw(n) + 23) and radf(y) to
    datestamp(). The choice of the lag in each sub-sample is not available.
    With `boundary="fluc"` the settings are those of Homm & Breitung (2012),
    whose simulations use a training window of one fifth of the sample
    (`r_star=0.2`).
    """
    if boundary not in ("bootstrap", "kurozumi", "fluc"):
        raise ValueError("boundary must be 'bootstrap', 'kurozumi' or 'fluc'")
    x, columns = _to_2d_array(data)
    n, nc = x.shape
    minw = minw if minw is not None else psy_minw(n)
    if minw <= 2:
        raise ValueError("minw must be a positive integer greater than 2")
    t_star = _training_window(r_star, n, min_len=minw + lag + 1)

    if boundary == "fluc" or (boundary == "kurozumi" and s0 > 0):
        k_seq = np.arange(1, n - t_star + 1)
        if boundary == "fluc":
            s0 = 0
            q = _hb_fluc_q(sig_lvl, t_star, n / t_star)
            boundary_path = np.sqrt(q + np.log(1 + k_seq / t_star))
            stats = [_fluc_stat(x[:, j], t_star, lag) for j in range(nc)]
        else:
            q = _kurozumi_gsadf_q(sig_lvl, (n - t_star) / t_star, s0)
            a, b, c = _KUROZUMI_GSADF_ABC[min(_KUROZUMI_GSADF_ABC, key=lambda s: abs(s - s0))]
            boundary_path = q * (a + b * np.log(c + k_seq / t_star))
            stats = [_kurozumi_gsadf_stat(x[:, j], t_star, s0) for j in range(nc)]

        stat_path = np.column_stack(stats)
        alarm = np.full(nc, np.nan)
        for j in range(nc):
            breach = np.where(stat_path[:, j] > boundary_path)[0]
            if breach.size:
                alarm[j] = t_star + breach[0]

        return MonitorResult(
            stat=stat_path,
            boundary=boundary_path,
            t_star=t_star,
            alarm=alarm,
            minw=minw,
            lag=lag,
            n=n,
            sig_lvl=sig_lvl,
            boundary_type=boundary,
            s0=s0,
            series_names=columns,
        )

    full: RadfResult = radf(x, minw=minw, lag=lag)
    zadj = minw + lag
    mon_from = max(t_star - zadj, 0)  # 0-indexed row into badf
    pointer = full.badf.shape[0]
    mon_rows = np.arange(mon_from, pointer)

    iters = None
    if boundary == "bootstrap":
        if sig_lvl not in _SIG_IDX:
            raise ValueError("sig_lvl must be one of 90, 95, 99")
        cv = radf_wb_ps_cv(x[:t_star], minw=minw, nboot=nboot, adflag=lag, type=type,
                           tb=t_star, seed=seed)
        boundary_vec = np.asarray(cv.gsadf_cv)[:, _SIG_IDX[int(sig_lvl)]]
        stat_path = full.bsadf
        iters = nboot
    else:
        stat_path = full.badf
        boundary_vec = np.full(nc, _kurozumi_sadf_q(sig_lvl, (n - t_star) / t_star))

    alarm = np.full(nc, np.nan)
    for j in range(nc):
        breach = np.where(stat_path[mon_rows, j] > boundary_vec[j])[0]
        if breach.size:
            alarm[j] = mon_rows[breach[0]] + zadj

    return MonitorResult(
        stat=stat_path,
        boundary=boundary_vec,
        t_star=t_star,
        alarm=alarm,
        minw=minw,
        lag=lag,
        n=n,
        sig_lvl=sig_lvl,
        boundary_type=boundary,
        s0=0,
        series_names=columns,
        iter=iters,
    )
