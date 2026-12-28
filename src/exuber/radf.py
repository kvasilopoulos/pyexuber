from dataclasses import dataclass

import numpy as np

from exuber import _print as p
from exuber._unroot import unroot


def psy_minw(n: int) -> int:
    """Default minimum window: (0.01 + 1.8/sqrt(n)) * n, floored.

    This is the rule that Phillips, Shi & Yu (2015) recommend. Their
    application uses it (90 of 1680 months) and checks the results with windows
    of 36, 48 and 60 months.
    """
    return int(np.floor((0.01 + 1.8 / np.sqrt(n)) * n))


def psy_ds(n: int, rule: int = 1, delta: float = 1.0) -> int | float:
    """Minimum duration for a datestamp() episode. rule=1: delta*log(n)
    observations, rounded, the value for min_duration; rule=2: the same
    minimum as a share of the sample, delta*log(n)/n, not rounded (a rounded
    share is 0 for every n)."""
    if rule not in (1, 2):
        raise ValueError("rule must be 1 or 2")
    if delta <= 0:
        raise ValueError("delta must be positive")
    if rule == 2:
        return float(delta * np.log(n) / n)
    return int(np.round(delta * np.log(n)))


def _to_2d_array(data) -> tuple[np.ndarray, list[str] | None]:
    """Accepts numpy ndarray, a 1-D sequence, or anything exposing
    to_numpy()/columns (pandas.DataFrame, polars.DataFrame) without
    requiring either package to be installed."""
    columns = None
    if hasattr(data, "to_numpy"):
        columns = list(getattr(data, "columns", [])) or None
        data = data.to_numpy()
    x = np.asarray(data, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    return x, columns


@dataclass
class RadfResult:
    adf: np.ndarray
    badf: np.ndarray
    sadf: np.ndarray
    bsadf: np.ndarray
    gsadf: np.ndarray
    bsadf_panel: np.ndarray
    gsadf_panel: float
    minw: int
    lag: int
    n: int
    series_names: list[str] | None = None
    # radf_tt() only: (n, nc) transformed position, 0-based, whose statistic each
    # original observation reports. See radf_tt._tt_rows().
    tt_key: np.ndarray | None = None
    # The function that made the result (radf, radf_tt, radf_sign or
    # radf_sign_dm), whose R print method the result follows.
    test: str = "radf"
    kernel: str | None = None  # radf_tt() only
    # (n, nc) the series themselves, which datestamp(option="svadf") needs
    data: np.ndarray | None = None

    def __repr__(self) -> str:
        nm = p.names(self.series_names, len(self.adf))
        if self.test != "radf":
            # R prints the transformed tests without the panel row
            kernel = f", kernel = {self.kernel}" if self.kernel else ""
            return p.show(
                p.rule(f"{self.test} (minw = {self.minw}{kernel})"),
                p.table({"series": nm, "adf": self.adf, "sadf": self.sadf, "gsadf": self.gsadf}),
            )
        return p.show(
            p.rule(f"radf (minw = {self.minw}, lag = {self.lag})"),
            p.table({"id": nm, "adf": self.adf, "sadf": self.sadf, "gsadf": self.gsadf}),
            p.table({"gsadf_panel": [self.gsadf_panel]}),
        )


def radf(data, minw: int | None = None, lag: int = 0) -> RadfResult:
    """Recursive univariate and panel Augmented Dickey-Fuller test.

    Mirrors exuber's R radf(data, minw, lag): same statistics (adf, badf,
    sadf, bsadf, gsadf, bsadf_panel, gsadf_panel), computed via the same
    exubercore::radf() routine exuber uses.

    Settings of the authors: the defaults are those of Phillips, Shi & Yu
    (2015), who use a minimum window of 0.01 + 1.8 / sqrt(n) of the sample and
    no lags in their application. They advise a small fixed lag. In their Table
    2 the GSADF test at the 5% level rejects a true unit root 6.1% of the time
    with no lags, 13.0% with one and 78.7% with six (n = 100). Phillips, Wu & Yu
    (2011) use the `sadf` statistic, a minimum window of 10% of the sample and
    up to 12 lags, dropping the last one until it is significant. There is no
    such search here. With a chosen lag k the call is
    `radf(y, minw=int(0.1 * n), lag=k)`.
    """
    from . import _core  # lazy: keeps the dataclasses/psy_minw importable
    # without the compiled extension (e.g. for pure-Python unit tests).

    x, columns = _to_2d_array(data)
    n, nc = x.shape
    minw = minw if minw is not None else psy_minw(n)
    pointer = n - minw - lag

    adf = np.zeros(nc)
    sadf = np.zeros(nc)
    gsadf = np.zeros(nc)
    badf = np.zeros((pointer, nc))
    bsadf = np.zeros((pointer, nc))

    for i in range(nc):
        yxmat = unroot(x[:, i], lag=lag)
        result = _core.radf_stat(yxmat, minw, lag)
        badf[:, i] = result[:pointer]
        adf[i] = result[pointer]
        sadf[i] = result[pointer + 1]
        gsadf[i] = result[pointer + 2]
        bsadf[:, i] = result[pointer + 3 :]

    bsadf_panel = bsadf.mean(axis=1)
    gsadf_panel = float(bsadf_panel.max())

    return RadfResult(
        adf=adf,
        badf=badf,
        sadf=sadf,
        bsadf=bsadf,
        gsadf=gsadf,
        bsadf_panel=bsadf_panel,
        gsadf_panel=gsadf_panel,
        minw=minw,
        lag=lag,
        n=n,
        series_names=columns,
        data=x.copy(),
    )
