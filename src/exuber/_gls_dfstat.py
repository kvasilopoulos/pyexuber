"""Shared no-intercept recursive DF machinery (the GLS-demeaned STADF family).
radf_tt() and radf_sign()/radf_sign_dm() both use it. Each applies the same
gls_dfstat_grid() to a differently transformed series, so the shared grid and
critical-value drivers live here and not in either module.
"""

import numpy as np

from exuber.cv import _ALL_THREADS, PCNT, RadfCv, _sim_seed
from exuber.radf import RadfResult, psy_minw


def gls_dfstat_grid(y: np.ndarray, minw: int) -> dict:
    """GLS-demeaned (no-intercept) recursive sup-ADF family, eq. (9) of
    Kurozumi, Skrobotov & Tsarev (2024). `y` is a levels series; internally
    demeaned by its first observation (not OLS-demeaned the way radf()'s
    own unroot()/exubercore regression is). The statistic is exubercore's
    radf_gls(), shared with exuber's R gls_dfstat_grid(). A window whose
    t-statistic is not finite is skipped (NaN in badf, -inf in bsadf when
    no window is valid). It returns the same badf/bsadf/adf/sadf/gsadf
    shape radf() does, one row per candidate window end (length n - minw)."""
    from . import _core  # lazy: see radf.py's radf() for why

    y = np.asarray(y, dtype=float)
    if minw >= len(y) - 1:
        raise ValueError("minw must be smaller than the number of observations minus one")
    v = _core.radf_gls(y, minw)
    total = len(y) - minw
    return {
        "badf": v[:total], "bsadf": v[total + 3 :], "adf": float(v[total]),
        "sadf": float(v[total + 1]), "gsadf": float(v[total + 2]),
    }


def _panel(bsadf: np.ndarray) -> tuple[np.ndarray, float]:
    bsadf_panel = bsadf.mean(axis=1)
    return bsadf_panel, float(bsadf_panel.max())


def _grid_to_radf_result(
    x: np.ndarray, minw: int, columns: list[str] | None, transform
) -> RadfResult:
    """Shared driver for radf_tt/radf_sign/radf_sign_dm: apply `transform`
    to each series, run gls_dfstat_grid(), assemble a RadfResult."""
    nr, nc = x.shape
    n_minw = nr - minw
    adf = np.empty(nc)
    sadf = np.empty(nc)
    gsadf = np.empty(nc)
    badf = np.empty((n_minw, nc))
    bsadf = np.empty((n_minw, nc))

    for j in range(nc):
        res = gls_dfstat_grid(transform(x[:, j]), minw)
        badf[:, j] = res["badf"]
        bsadf[:, j] = res["bsadf"]
        adf[j] = res["adf"]
        sadf[j] = res["sadf"]
        gsadf[j] = res["gsadf"]

    bsadf_panel, gsadf_panel = _panel(bsadf)
    return RadfResult(
        adf=adf, badf=badf, sadf=sadf, bsadf=bsadf, gsadf=gsadf,
        bsadf_panel=bsadf_panel, gsadf_panel=gsadf_panel,
        minw=minw, lag=0, n=nr, series_names=columns, data=x.copy(),
    )


# Transform codes of exubercore's radf_gls_mc(): what the simulated random
# walk becomes before radf_gls() sees it.
TRANSFORM_NONE, TRANSFORM_SIGN, TRANSFORM_SIGN_DEMEAN = 0, 1, 2


def _mc_cv_grid(
    n: int, minw: int | None, nrep: int, seed: int | None, transform: int, method: str
) -> RadfCv:
    """Shared driver for radf_tt_cv/radf_sign_cv/radf_sign_dm_cv: simulate
    the pivotal null distribution of gls_dfstat_grid() applied to the
    `transform` of a random walk, in C++ (exubercore's radf_gls_mc()) on
    every hardware thread."""
    from . import _core  # lazy: see radf.py's radf() for why

    minw = minw if minw is not None else psy_minw(n)
    rng = np.random.default_rng(seed)
    sims = _core.sim_gls_mc(n, minw, nrep, transform, _sim_seed(rng), _ALL_THREADS)
    total = n - minw

    return RadfCv(
        adf_cv=np.quantile(sims[total], PCNT),
        sadf_cv=np.quantile(sims[total + 1], PCNT),
        gsadf_cv=np.quantile(sims[total + 2], PCNT),
        badf_cv=np.quantile(sims[:total], PCNT, axis=1).T,
        bsadf_cv=np.quantile(sims[total + 3 :], PCNT, axis=1).T,
        method=method, minw=minw, n=n, iter=nrep,
    )
