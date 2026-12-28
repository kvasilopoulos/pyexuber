"""Root inference for the explosive AR(1) root. The module provides the normal-t
confidence interval of Guo, Sun & Wang (2019) and the Cauchy confidence
interval of Phillips & Magdalinos (2007), together with the implied doubling
time. Ported from exuber's R/rootstamp.R. The methodology and validation
record are in docs/dating-and-root-inference.md in the umbrella repo.

Deviation from R. R's rootstamp.radf_obj(object, ds) reads its input series
back out of `object`, a radf_obj that carries its own data through mat().
The RadfResult of Python does not keep the raw data (see the docstring of
datestamp.py for the same gap), so rootstamp_episodes() takes the original
`data` as an explicit argument.
"""

import dataclasses
import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from exuber import _print as p
from exuber.datestamp import Episode
from exuber.radf import _to_2d_array


@dataclass
class RootstampEst:
    rho: float
    se: float
    t_stat: float
    n: int
    rho_ci: tuple[float, float]
    doubling_time: float
    doubling_time_ci: tuple[float, float]
    sig_lvl: int
    type: str
    mu: float = 0.0
    intercept: bool = False

    def __repr__(self) -> str:
        icpt = ", intercept = TRUE" if self.intercept else ""
        head = p.rule(
            f"rootstamp (n = {self.n}, sig_lvl = {self.sig_lvl}%, type = {self.type}{icpt})"
        )
        return p.show(head, p.table({
            "rho": [self.rho], "se": [self.se], "t_stat": [self.t_stat],
            "rho_lower": [self.rho_ci[0]], "rho_upper": [self.rho_ci[1]],
            "doubling_time": [self.doubling_time],
            "dt_lower": [self.doubling_time_ci[0]], "dt_upper": [self.doubling_time_ci[1]],
        }))


def rootstamp(
    y, sig_lvl: int = 95, type: str = "normal", intercept: bool = False
) -> RootstampEst:
    """Confidence interval and doubling time for an explosive AR(1) root.

    Fits the AR(1) y_t = rho*y_{t-1} + e_t, or with intercept=True the
    regression y_t = mu + rho*y_{t-1} + e_t of Guo, Sun & Wang (2019), and
    reports rho with a CI and the implied doubling time log(2)/log(rho).
    type="normal" is a Wald interval for i.i.d. errors. Without an intercept
    it needs an episode with no drift. type="cauchy" is the fixed-root
    interval of Phillips & Magdalinos (2007, eq. 27) and needs
    intercept=False.

    Settings of the authors. Guo, Sun & Wang (2019) recommend the t-statistic
    from a regression with an intercept, which is normal with or without a
    drift. Set intercept=True for it. The default omits the intercept because
    the series then grows by a constant factor, which is what the doubling
    time measures. In their simulations (100 observations, 5% level) the test
    without an intercept rejects the true root in 5% of samples with no drift
    and in 28% to 97% of samples with one. The test with an intercept rejects
    it in 5% to 6% of them. With an intercept the doubling time is that of the
    distance of the series from its fixed point mu/(1-rho). For serially
    correlated errors the authors use a long-run variance, which is not
    available. They also end the sample at the highest point of the episode,
    so pass the observations from the start to the peak for their choice.
    """
    if type not in ("normal", "cauchy"):
        raise ValueError("type must be 'normal' or 'cauchy'")
    if not (50 <= sig_lvl < 100):
        raise ValueError("sig_lvl must be in [50, 100)")
    if intercept and type == "cauchy":
        raise ValueError(
            "type='cauchy' needs intercept=False: the Cauchy limit of "
            "Phillips & Magdalinos (2007) holds without a drift."
        )
    alpha = 1 - sig_lvl / 100

    y = np.asarray(y, dtype=float)
    y_lag = y[:-1]
    dy = np.diff(y)
    # With an intercept, demeaning both sides gives the slope of the
    # regression on (1, y_lag), and the intercept follows from the means.
    x = y_lag - y_lag.mean() if intercept else y_lag
    z = dy - dy.mean() if intercept else dy

    sxx = np.sum(x**2)
    sxy = np.sum(x * z)
    beta = sxy / sxx
    res = z - beta * x
    n = len(dy)
    sigma2 = np.sum(res**2) / (n - 1 - intercept)
    se = np.sqrt(sigma2 / sxx)
    mu = dy.mean() - beta * y_lag.mean() if intercept else 0.0
    rho = 1 + beta
    t_stat = beta / se

    if type == "normal":
        z = NormalDist().inv_cdf(1 - alpha / 2)
        half_width = z * se
    else:
        # standard Cauchy quantile function, tan(pi*(p - 1/2)). It is identical to
        # Student's t at df=1, which is how docs/dating-and-root-inference.md
        # verifies R's qcauchy() and qt(., df=1).
        q = math.tan(math.pi * (1 - alpha / 2 - 0.5))
        half_width = q * (rho**2 - 1) / rho**n
    rho_ci = (rho - half_width, rho + half_width)

    def dt(r: float) -> float:
        return np.log(2) / np.log(r)

    return RootstampEst(
        rho=rho, se=se, t_stat=t_stat, n=n, rho_ci=rho_ci,
        doubling_time=dt(rho), doubling_time_ci=(dt(rho_ci[1]), dt(rho_ci[0])),
        sig_lvl=sig_lvl, type=type, mu=mu, intercept=intercept,
    )


@dataclass
class RootstampEpisode:
    start: int
    end: int | None
    rho: float
    rho_lower: float
    rho_upper: float
    doubling_time: float
    doubling_time_lower: float
    doubling_time_upper: float


def _episode_table(eps: list[RootstampEpisode]) -> str:
    """One series' episodes, with R's column names (Start and End capitalised)."""
    label = {"start": "Start", "end": "End"}
    return p.table({
        label.get(f.name, f.name): [getattr(e, f.name) for e in eps]
        for f in dataclasses.fields(RootstampEpisode)
    })


class RootstampEpisodes(dict[str, list[RootstampEpisode]]):
    """The result of rootstamp_episodes(): a dict from series name to the
    rootstamp() estimate of each of its episodes. It is a plain dict for
    indexing, iteration and ==, and it keeps the settings that R's
    print.rootstamp_episodes() puts in its header. Empty, it prints nothing,
    as in R."""

    def __init__(
        self,
        episodes: dict[str, list[RootstampEpisode]],
        sig_lvl: int,
        type: str,
        intercept: bool = False,
    ) -> None:
        super().__init__(episodes)
        self.sig_lvl, self.type, self.intercept = sig_lvl, type, intercept

    def __repr__(self) -> str:
        if not self:
            return ""
        icpt = ", intercept = TRUE" if self.intercept else ""
        head = p.rule(
            f"rootstamp (sig_lvl = {p.pct(self.sig_lvl)}%, type = {self.type}{icpt})"
        )
        return p.show(head, *(f"{name} :\n{_episode_table(eps)}" for name, eps in self.items()))


def rootstamp_episodes(
    data,
    ds: dict[str, list[Episode]],
    sig_lvl: int = 95,
    type: str = "normal",
    intercept: bool = False,
) -> RootstampEpisodes:
    """Run rootstamp() on every episode of a datestamp() result `ds`,
    computed on `data` (the same array/DataFrame passed to radf()).

    Each fit uses the dates from the start of the episode to the last one
    above the critical value. The rootstamp() of R also includes the End
    date, the first one below it, so the two packages give different
    estimates for an episode that has ended.
    """
    x, columns = _to_2d_array(data)
    nc = x.shape[1]
    names = columns or [f"series{i + 1}" for i in range(nc)]
    name_to_col = {name: j for j, name in enumerate(names)}

    out: dict[str, list[RootstampEpisode]] = {}
    for series_name, episodes in ds.items():
        if series_name not in name_to_col:
            continue  # e.g. a sieve-bootstrap "panel" entry with no matching column
        y = x[:, name_to_col[series_name]]
        rows = []
        for ep in episodes:
            end = ep.end if ep.end is not None else len(y)
            fit = rootstamp(y[ep.start : end], sig_lvl=sig_lvl, type=type, intercept=intercept)
            rows.append(
                RootstampEpisode(
                    start=ep.start, end=ep.end,
                    rho=fit.rho, rho_lower=fit.rho_ci[0], rho_upper=fit.rho_ci[1],
                    doubling_time=fit.doubling_time,
                    doubling_time_lower=fit.doubling_time_ci[0],
                    doubling_time_upper=fit.doubling_time_ci[1],
                )
            )
        out[series_name] = rows
    return RootstampEpisodes(out, sig_lvl, type, intercept)
