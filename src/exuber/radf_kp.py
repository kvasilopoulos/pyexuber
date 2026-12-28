"""Kernel-purge test (Harvey, Leybourne, Taylor & Zu 2024). Ported from
exuber's R/radf_kp.R. See docs/volatility-robustness.md (root repo) for the
formulas, the papers and the independent validation of this port.
"""

import numpy as np

from exuber._kernel_vol import kernel_spot_vol
from exuber.radf import RadfResult, _to_2d_array


def kernel_purge(y: np.ndarray, kernel: str = "gaussian", h: float | None = None) -> np.ndarray:
    """Kernel-purged transform (eq. 4-5): x_t = cumsum(Delta y_t /
    sigma_hat_t). Feed the result to `radf()`. The null distribution of the purged
    statistic is proven identical to the standard homoskedastic GSADF null
    (Theorem 2 and Remark 3.2 of Harvey, Leybourne, Taylor & Zu 2024), so no
    new critical-value machinery is needed."""
    y = np.asarray(y, dtype=float)
    tn = len(y) - 1
    h = h if h is not None else 0.1 * tn ** (-0.25)
    sigma2, _ = kernel_spot_vol(y, kernel=kernel, h=h)
    return np.cumsum(np.diff(y) / np.sqrt(sigma2))


def radf_kp(
    data, minw: int | None = None, kernel: str = "gaussian", h: float | None = None
) -> RadfResult:
    """Kernel-purged heteroskedasticity-robust PSY test, Harvey, Leybourne,
    Taylor & Zu (2024): "purges" unconditional heteroskedasticity by
    cumulating the series' first differences after dividing each by a
    kernel spot-volatility estimate, then runs the ordinary
    (with-intercept) `radf()` on the purged series. `radf_mc_cv()` applies
    directly to the result (see module docstring / Details above).

    Settings of the authors: a minimum window of 10% of the sample, a Gaussian
    kernel with `h = 0.1 * T ** -0.25` and no lags, which is `radf_kp(y,
    minw=int(0.1 * n))`. The default minimum window here is `psy_minw(n)`. The
    authors compare the statistic with finite-sample critical values simulated
    for the purged series (Table I). For `gsadf` at the 5% level they are
    1.828 for 100 observations, 1.789 for 200 and 1.935 for 400. The values of
    `radf_mc_cv()` are the same in the limit and higher in samples of this
    size, so the test is conservative with them. The version without an
    intercept and the union of the two are not available.
    """
    from exuber.radf import radf

    x, columns = _to_2d_array(data)
    nc = x.shape[1]
    purged = np.column_stack([kernel_purge(x[:, j], kernel=kernel, h=h) for j in range(nc)])
    if columns is not None:
        result = radf(purged, minw=minw)
        result.series_names = columns
        return result
    return radf(purged, minw=minw)
