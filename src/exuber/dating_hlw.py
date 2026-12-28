"""Multi-bubble SSR/BIC dating (Harvey, Leybourne & Whitehouse 2020). Ported
from exuber's R/dating_hlw.R. The methodology and validation record are in
docs/dating-and-root-inference.md in the umbrella repo.

The method is a two-step wrapper around dating_hls(). Step 1 runs the
existing PSY detection and dating (radf() and datestamp()) to get
preliminary start and end positions for each detected explosive episode. It
then splits the sample into disjoint "date windows", cutting at the midpoint
between the end of one episode and the start of the next. Step 2 applies
_hls_fit_series() from exuber._hls_common to each window independently. For
every window except the last it is restricted to models {2, 4}, because a
window boundary is by construction a unit-root point and not a genuine sample
end. A sequential adjustment rule makes window j+1 start at the first
observation of the post-explosive regime that was just fitted in window j.

This port deviates from R, and the deviation is an improvement and not a
workaround. R's dating_hlw() has to wrap its datestamp() call in
tryCatch(error=, warning=), because R's datestamp() raises a hard error when
no series has any detected episode. Python's datestamp() never raises in that
case and returns an empty dict for each series (see datestamp.py), so no
try/except is needed here.
"""

import math
from dataclasses import dataclass

import numpy as np

from exuber import _print as p
from exuber._hls_common import _hls_fit_series
from exuber.cv import radf_wb_cv
from exuber.datestamp import Episode, datestamp
from exuber.radf import _to_2d_array, psy_ds, psy_minw, radf


def _hlw_local_to_global(local_tau: int, s0: int) -> int:
    """Global, R-bit-for-bit 1-indexed output position for a window-local
    raw boundary count (from _hls_fit_series(), before dating_hls()'s own
    "+1" conversion), given the window's 0-indexed global start `s0`."""
    return s0 + local_tau + 1


def _join_runs(
    starts: list[int], ends: list[int], max_gap: int, min_len: float
) -> tuple[list[int], list[int]]:
    """HLW's run-joining rule for step-1 fragmentation: if up to `max_gap`
    non-rejections separate two explosive runs that each last at least
    `min_len` (their ln(T)), treat them as one episode. Ends are exclusive
    (first non-explosive position), as in datestamp(). Port of R's
    hlw_join_runs()."""
    if len(starts) < 2 or max_gap <= 0:
        return list(starts), list(ends)
    out_s: list[int] = []
    out_e: list[int] = []
    s, e = starts[0], ends[0]
    for sk, ek in zip(starts[1:], ends[1:], strict=True):
        if sk - e <= max_gap and e - s >= min_len and ek - sk >= min_len:
            e = ek
        else:
            out_s.append(s)
            out_e.append(e)
            s, e = sk, ek
    return [*out_s, s], [*out_e, e]


@dataclass
class HlwEpisode:
    model: int  # 2 or 4 for every non-final window, 1-4 for the final one
    origination: float
    collapse: float
    recovery: float  # NaN unless model == 4


def _dating_hlw_from_episodes(
    y: np.ndarray, episodes: list[Episode], n: int, trim: float, join: int = 3
) -> list[HlwEpisode]:
    """Step 2 (window construction + per-window HLS fitting + sequential
    start adjustment), given a single series' already step-1-detected
    episodes. It is a separate function so that it can be tested with
    hand-built Episodes, without radf(), datestamp() or the C++ extension.
    radf_recovery uses the same split in _recovery_dates_from_bsadf().
    """
    if not episodes:
        return []

    starts = [ep.start for ep in episodes]
    ends = [ep.end if ep.end is not None else n for ep in episodes]
    starts, ends = _join_runs(starts, ends, join, math.log(n))
    nhat = len(starts)

    e = [0] * nhat
    for jj in range(nhat):
        if jj < nhat - 1:
            e[jj] = ends[jj] + (starts[jj + 1] - ends[jj]) // 2
        else:
            e[jj] = n

    out: list[HlwEpisode] = []
    s0 = 0
    for jj in range(nhat):
        if s0 >= e[jj]:
            continue
        y_win = y[s0 : e[jj]]
        models_allowed = (2, 4) if jj < nhat - 1 else (1, 2, 3, 4)
        fit = _hls_fit_series(y_win, trim, models=models_allowed)

        tau1, tau2, tau3 = fit.breaks.get("tau1"), fit.breaks.get("tau2"), fit.breaks.get("tau3")
        origination = _hlw_local_to_global(tau1, s0) if tau1 is not None else math.nan
        collapse = _hlw_local_to_global(tau2, s0) if tau2 is not None else math.nan
        recovery = _hlw_local_to_global(tau3, s0) if tau3 is not None else math.nan
        out.append(
            HlwEpisode(
                model=fit.model, origination=origination, collapse=collapse, recovery=recovery
            )
        )

        if jj < nhat - 1:
            local_break = tau2 if fit.model == 2 else tau3
            assert local_break is not None
            s0 = s0 + local_break

    return out


@dataclass
class DatingHlwResult:
    episodes: dict[str, list[HlwEpisode]]  # one entry per series with >=1 window
    series_names: list[str] | None
    trim: float
    minw: int
    n: int

    def __repr__(self) -> str:
        # R prints each series' windows with print.data.frame()'s default gap of 1
        blocks = [
            f"{name}:\n" + p.table({
                f: np.array([getattr(e, f) for e in eps], dtype=int if f == "model" else float)
                for f in ("model", "origination", "collapse", "recovery")
            }, gap=1)
            for name, eps in self.episodes.items()
        ]
        return p.show(p.rule(f"dating_hlw (n = {self.n}, trim = {p.pct(self.trim)})"), *blocks)


def dating_hlw(
    data,
    cv=None,
    minw: int | None = None,
    trim: float = 0.1,
    min_duration: int | None = None,
    nboot: int = 199,
    seed: int | None = None,
    join: int = 3,
) -> DatingHlwResult:
    """Multi-bubble SSR/BIC dating (Harvey, Leybourne & Whitehouse 2020).
    Extends dating_hls() to series with more than one explosive episode:
    runs PSY's existing detection/dating (radf()/datestamp()) to locate
    preliminary episode windows, then re-dates each window with
    dating_hls()-style SSR/BIC fitting (restricted to models {2, 4} for
    every window but the last).

    When exactly one episode is detected, this reduces exactly to
    dating_hls() applied to the whole series. This property is stated in the
    paper, and a test verifies it (the single window then runs over [0, n)
    and fits all four models).

    The step-2 SSR/BIC dating needs no critical values, same as
    dating_hls(). Step 1's PSY detection does use a wild bootstrap
    critical value (cv/nboot/seed below, defaulting to radf_wb_cv())
    only to locate the preliminary episode windows.

    `join`: the run-joining rule of HLW for fragmented step-1 detections. Two
    runs separated by at most `join` non-rejections, each at least ln(T)
    long, count as one episode. The default is 3, the value in the paper, and
    0 turns the rule off.

    Settings of the authors. `trim`, `minw`, `min_duration` and `join` have
    the values of the paper by default. Three settings differ. The authors
    use one lag in step 1, and here it has no lags and no argument to change
    this. They test at the 5% level and do not state how they obtain the
    critical values, and the default here is a wild bootstrap with 199
    replications, which protects the detection against changing volatility
    (pass `cv` for another set). They let the collapse regime be half as long
    as the others and the final regime as short as one observation, whereas
    `trim` applies to every regime.
    """
    x, columns = _to_2d_array(data)
    n, nc = x.shape
    names = columns or [f"series{i + 1}" for i in range(nc)]
    minw = minw if minw is not None else psy_minw(n)
    min_duration = min_duration if min_duration is not None else int(psy_ds(n))

    full = radf(x, minw=minw)
    if cv is None:
        cv = radf_wb_cv(x, minw=minw, nboot=nboot, seed=seed)
    ds = datestamp(full, cv, min_duration=min_duration)

    results: dict[str, list[HlwEpisode]] = {}
    for j, name in enumerate(names):
        results[name] = _dating_hlw_from_episodes(x[:, j], ds.get(name, []), n, trim, join)

    return DatingHlwResult(episodes=results, series_names=names, trim=trim, minw=minw, n=n)
