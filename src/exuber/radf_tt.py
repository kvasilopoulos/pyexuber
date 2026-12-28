"""STADF and GSTADF, the time-transformed test for explosive bubbles under
non-stationary volatility (Kurozumi, Skrobotov & Tsarev 2024). Ported from
exuber's R/radf_tt.R. See docs/volatility-robustness.md (root repo) for the
formulas, the papers and the independent validation of this port.

Random numbers. radf_tt_cv() is simulated by exubercore's radf_gls_mc(),
which R's radf_tt_cv() also calls. As for the other simulations (see the
module docstring of cv.py), the same `seed` gives different draws than in R.
"""

import numpy as np

from exuber._gls_dfstat import TRANSFORM_NONE, _grid_to_radf_result, _mc_cv_grid
from exuber.cv import RadfCv
from exuber.radf import RadfResult, _to_2d_array, psy_minw


def variance_profile(
    y: np.ndarray, kernel: str = "uniform", h: float | None = None
) -> tuple[np.ndarray, float]:
    """Nonparametric variance profile estimate, eq. (18)-(19) of Kurozumi,
    Skrobotov & Tsarev (2024): local (Nadaraya-Watson-type) no-intercept
    kernel regression of the time-varying AR(1) coefficient, truncated
    residuals, cumulative-sum-of-squares profile. Returns (eta_grid,
    omega2); eta_grid has length Tn + 1 (Tn = len(y) - 1)."""
    if kernel not in ("uniform", "gaussian"):
        raise ValueError("kernel must be 'uniform' or 'gaussian'")
    y = np.asarray(y, dtype=float)
    yc = y - y[0]
    tn = len(yc) - 1
    dy = np.diff(yc)
    ylag = yc[:tn]

    h = h if h is not None else tn ** (-2 / 5)
    idx = np.arange(1, tn + 1)

    def kern(u: np.ndarray) -> np.ndarray:
        if kernel == "uniform":
            return (np.abs(u) <= 1).astype(float)
        return np.exp(-0.5 * u**2) / np.sqrt(2 * np.pi)

    delta = np.empty(tn)
    eps = np.empty(tn)
    for t in range(1, tn + 1):
        w = kern((idx - t) / (tn * h))
        sw_xx = np.sum(w * ylag**2)
        sw_xy = np.sum(w * ylag * dy)
        delta[t - 1] = sw_xy / sw_xx if sw_xx > 0 else 0.0
        eps[t - 1] = dy[t - 1] - delta[t - 1] * ylag[t - 1]

    # Truncation threshold psi_T (footnote 6): max local-window residual sd.
    win = max(2, round(0.1 * tn))
    n_starts = max(1, round(0.9 * tn))
    cbar = max(
        np.std(eps[a : min(a + win + 1, tn)], ddof=1)
        for a in range(n_starts)
        if min(a + win + 1, tn) - a > 1
    )
    psi_t = cbar * tn ** (1 / 7)

    eps_star = np.where(np.abs(eps) >= psi_t, 0.0, eps)
    cs = np.cumsum(eps_star**2)
    total = cs[-1]
    omega2 = total / tn
    eta_grid = np.concatenate(([0.0], cs)) / total
    return eta_grid, omega2


TT_METHOD = "Time-Transformed MC"


def _resampled_idx(y: np.ndarray, kernel: str, h: float | None) -> np.ndarray:
    """Original row (0-based) behind each transformed position."""
    eta_grid, _ = variance_profile(y, kernel=kernel, h=h)
    tn = len(y) - 1
    tgrid = np.linspace(0, 1, tn + 1)
    # Generalized inverse of the monotone, piecewise-linear eta_hat via
    # linear interpolation (exact since eta_hat is piecewise-linear on the
    # observation grid), matching R's approx(eta_grid, tgrid, xout = tgrid).
    s = np.clip(tgrid, 0.0, 1.0)
    g_of_s = np.interp(s, eta_grid, tgrid)
    return np.clip(np.round(g_of_s * tn).astype(int), 0, len(y) - 1)


def _tt_rows(tt_key: np.ndarray, minw: int) -> np.ndarray:
    """Row of a transformed-time badf/bsadf sequence (or of radf_tt_cv()'s
    boundary) that each original-time row reports; -1 where none exists yet."""
    rows = tt_key[minw:] - minw
    return np.where(rows >= 0, rows, -1)


def _take_rows(seq: np.ndarray, rows: np.ndarray) -> np.ndarray:
    out = np.full((len(rows),) + seq.shape[1:], np.nan)
    ok = rows >= 0
    out[ok] = seq[rows[ok]]
    return out


def radf_tt(
    data, minw: int | None = None, kernel: str = "uniform", h: float | None = None
) -> RadfResult:
    """Time-transformed test for explosive bubbles under non-stationary
    volatility (STADF/GSTADF), Kurozumi, Skrobotov & Tsarev (2024): the
    series is time-deformed using a nonparametric variance-profile
    estimate, after which the usual (homoskedastic) recursive sup-ADF
    critical values apply, so no bootstrap is needed. Pair it with
    `radf_tt_cv()`.

    Settings of the authors: the uniform kernel, the minimum window and the
    absence of lags are as in their simulations. The default bandwidth `T **
    (-2 / 5)` is the example of Section 4. The simulations choose it by
    leave-one-out cross-validation between `T ** -0.5` and `T ** -0.3`, which
    is not available, but `h` accepts your own value. The statistic of the
    paper (eq. 17) uses one variance estimate for the full sample, and this
    one uses the residual variance of each window. The Gaussian kernel of the
    paper is truncated at -1 and 1, and the one here is not.
    """
    x, columns = _to_2d_array(data)
    nr, nc = x.shape
    minw = minw if minw is not None else psy_minw(nr)

    idx = np.column_stack([_resampled_idx(x[:, j], kernel, h) for j in range(nc)])
    transformed = np.take_along_axis(x, idx, axis=0)
    res = _grid_to_radf_result(transformed, minw, columns, lambda col: col)

    # The recursion runs in transformed time: its row r ends at transformed
    # position minw + r, which is original row idx[minw + r]. Report each path
    # in original time so that datestamp() gives real dates. By original row t
    # the test has seen every position k with idx[k] <= t, and we show the last
    # of them. tt_key keeps that k, and datestamp() and augment_join() use it to
    # read radf_tt_cv()'s boundary, which is indexed by transformed position.
    tt_key = np.column_stack(
        [np.searchsorted(idx[:, j], np.arange(nr), side="right") - 1 for j in range(nc)]
    )
    for j in range(nc):
        rows = _tt_rows(tt_key[:, j], minw)
        res.badf[:, j] = _take_rows(res.badf[:, j], rows)
        res.bsadf[:, j] = _take_rows(res.bsadf[:, j], rows)
    res.tt_key = tt_key
    res.test, res.kernel = "radf_tt", kernel
    return res


def radf_tt_cv(
    n: int, minw: int | None = None, nrep: int = 2000, seed: int | None = None
) -> RadfCv:
    """Monte Carlo critical values for `radf_tt()`. Per Theorem 1 of
    Kurozumi, Skrobotov & Tsarev (2024), the null limiting distribution is
    pivotal (free of the volatility process), so this is simulated once
    under a plain random walk rather than per dataset. `sadf_cv` (STADF)
    can be checked against Whitehouse (2019)'s published asymptotic
    triple, quoted in the paper's footnote 4: for minw/n = 0.1, (10%, 5%,
    1%) = (2.319, 2.626, 3.223).

    Settings of the authors: they use the asymptotic values above. This
    function simulates values at the `n` you give, so use `minw=int(0.1 * n)`
    and a large `n` to approach them.
    """
    return _mc_cv_grid(n, minw, nrep, seed, TRANSFORM_NONE, method=TT_METHOD)
