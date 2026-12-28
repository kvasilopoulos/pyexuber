"""Sign-based sGSADF and s-bar-GSADF bubble tests (Harvey, Leybourne & Zu
2020). Ported from exuber's R/radf_sign.R, which also keeps sign_dm in the
same file. See docs/volatility-robustness.md (root repo) for the formulas,
the papers and the independent validation of this port.

Random numbers. The critical values are simulated by exubercore's
radf_gls_mc(), which R's radf_sign_cv() and radf_sign_dm_cv() also call. As
for the other simulations (see the module docstring of cv.py), `seed` seeds
numpy's Generator, which draws the integer seed of the loop, so the same
`seed` gives different draws than in R.
"""

import numpy as np

from exuber._gls_dfstat import (
    TRANSFORM_SIGN,
    TRANSFORM_SIGN_DEMEAN,
    _grid_to_radf_result,
    _mc_cv_grid,
)
from exuber.cv import RadfCv
from exuber.radf import RadfResult, _to_2d_array, psy_minw


def sign_transform(y: np.ndarray) -> np.ndarray:
    """C_t := sum_{i<=t} sign(Delta y_i), which is exactly invariant to the
    volatility of Delta y_t, even when that volatility varies over time."""
    y = np.asarray(y, dtype=float)
    return np.concatenate(([0.0], np.cumsum(np.sign(np.diff(y)))))


def sign_demean_transform(y: np.ndarray) -> np.ndarray:
    """HLZ (2020)'s second sign-based analogue (HLTZ 2025's s-bar):
    Ctilde_t := sum_{i=2}^t {sign(dy_i) - (i-1)^-1 * sum_{j=2}^i sign(dy_j)}
    The demeaning uses an expanding window and not a separate window for each
    statistic, so the demeaning term at each i is simply C_i / (i - 1). The
    result is an O(T) one-time transform."""
    y = np.asarray(y, dtype=float)
    s = np.sign(np.diff(y))
    n = len(s)
    cs = np.cumsum(s)
    return np.concatenate(([0.0], np.cumsum(s - cs / np.arange(1, n + 1))))


def radf_sign(data, minw: int | None = None) -> RadfResult:
    """Sign-based bubble test (sPWY/sPSY), Harvey, Leybourne & Zu (2020):
    the recursive sup-ADF statistic applied to the cumulated sign of the
    first differences. It is exactly invariant to heteroskedasticity, even when
    the volatility varies over time, so no bootstrap is needed. Pair it with
    `radf_sign_cv()`.

    Settings of the authors: a minimum window of 10% of the sample and no
    intercept, which is `radf_sign(y, minw=int(0.1 * n))` with
    `radf_sign_cv(n, minw=int(0.1 * n))`. The default minimum window here is
    `psy_minw(n)`. Their corrections for serial correlation are not available.
    The paper counts an unchanged price as a fall, and this function gives it
    the value zero.
    """
    x, columns = _to_2d_array(data)
    minw = minw if minw is not None else psy_minw(x.shape[0])
    res = _grid_to_radf_result(x, minw, columns, sign_transform)
    res.test = "radf_sign"
    return res


def radf_sign_cv(
    n: int, minw: int | None = None, nrep: int = 2000, seed: int | None = None
) -> RadfCv:
    """Monte Carlo critical values for `radf_sign()`. Per Theorem 2 of
    Harvey, Leybourne & Zu (2020), the statistic is pivotal, so we simulate it
    once under a plain random walk. `sadf_cv`/`gsadf_cv` (minw/n = 0.1) can be checked
    against the paper's Table 1 asymptotic sPWY/sPSY rows: (2.410, 2.734,
    3.248) and (2.933, 3.180, 3.655).

    Settings of the authors: 2000 replications, as here, and a minimum window
    of 10% of the sample, `minw=int(0.1 * n)`. The default minimum window here
    is `psy_minw(n)`.
    """
    return _mc_cv_grid(n, minw, nrep, seed, TRANSFORM_SIGN, method="Sign-Based MC")


def radf_sign_dm(data, minw: int | None = None) -> RadfResult:
    """Recursively demeaned sign-based bubble test (s-bar-PWY/s-bar-PSY),
    Harvey, Leybourne & Zu (2020)'s second sign-based analogue. Shares
    `radf_sign()`'s exact heteroskedasticity invariance and (per Harvey,
    Leybourne, Tatlow & Zu 2025) its level-shift robustness, under a
    strictly weaker assumption (no zero-median requirement). Pair with
    `radf_sign_dm_cv()`.

    Settings of the authors: `radf_sign_dm(y, minw=int(0.1 * n))` with
    `radf_sign_dm_cv(n, minw=int(0.1 * n))`. The default minimum window here
    is `psy_minw(n)`.
    """
    x, columns = _to_2d_array(data)
    minw = minw if minw is not None else psy_minw(x.shape[0])
    res = _grid_to_radf_result(x, minw, columns, sign_demean_transform)
    res.test = "radf_sign_dm"
    return res


def radf_sign_dm_cv(
    n: int, minw: int | None = None, nrep: int = 2000, seed: int | None = None
) -> RadfCv:
    """Monte Carlo critical values for `radf_sign_dm()`. Pivotal like
    `radf_sign_cv()`, simulated once under a plain random walk.

    Settings of the authors: 2000 replications, as here, and a minimum window
    of 10% of the sample, `minw=int(0.1 * n)`. The default minimum window here
    is `psy_minw(n)`.
    """
    return _mc_cv_grid(
        n, minw, nrep, seed, TRANSFORM_SIGN_DEMEAN, method="Sign-Based MC (demeaned)"
    )
