"""Plots of radf() and datestamp() results, ports of exuber's autoplot() methods.

`autoplot()` is the counterpart of R's ``autoplot.radf_obj()``: the test
statistic against its critical value, the series itself, or both, with the
dated episodes shaded. `autoplot_datestamp()` is the counterpart of R's
``autoplot.ds_radf()``: one row per series with its episodes, drawn as ranges,
bars or a heatmap. Both follow the R defaults. The statistic is near-black and
the critical value a gray dashed line. An explosive rise is red and an
explosive fall is blue.

The test statistic is the same for a series and its mirror image, so only the
series tells a rise from a fall. `RadfResult` does not keep the series, so pass
it as ``data`` to color falls blue. Without ``data`` every episode is drawn as
a rise. ``data`` is also what ``display="series"`` and ``"both"`` draw, and a
pandas index of dates on it becomes the time axis.

matplotlib is imported when a function is called, so pyexuber itself does not
depend on it: ``pip install pyexuber[plot]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from exuber.datestamp import SIG_IDX, _stamp, datestamp
from exuber.diagnostics import diagnostics
from exuber.tidy import _series_names, augment_join

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from exuber.cv import RadfCv, RadfSbCv
    from exuber.radf import RadfResult

# The colors of exuber's theme_exuber() and of the website.
INK = "#16181b"
MUTED = "#555a62"
THRESHOLD = "#66717e"
RISE = "#c93a1b"
FALL = "#3b5b92"
GRID = "#e9e7e1"
QUIET = "#a3a8af"
GROUND = "#f3f2ee"

_STAT_NAME = {"bsadf": "BSADF", "badf": "BADF", "bsadf_panel": "Panel BSADF"}
_LABS = ("title", "subtitle", "caption", "x", "y", "legend")


def _pyplot():
    """Import matplotlib.pyplot, with an install hint if it is missing."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("plotting needs matplotlib: pip install pyexuber[plot]") from exc
    return plt


@dataclass
class _Ep:
    """One episode in series positions (0-based). `stop` is the last position
    drawn: the first one back below the critical value, or the last of the
    sample when the episode is still running."""

    start: int
    peak: int | None
    stop: int
    duration: int
    ongoing: bool
    signal: str


def _is_panel(cv) -> bool:
    """True when the critical values are for a panel (sieve-bootstrap) test."""
    from exuber.cv import RadfSbCv

    return isinstance(cv, RadfSbCv)


def _data(data, n: int) -> tuple[np.ndarray | None, np.ndarray, bool]:
    """The series as an (n, k) array (or None), the x value of each position,
    and whether those x values are dates. Without a pandas index the x values
    are the observation numbers 1..n, as in R."""
    xs: np.ndarray = np.arange(1, n + 1, dtype=float)
    is_date = False
    if data is None:
        return None, xs, is_date
    index = getattr(data, "index", None)
    values = data.to_numpy() if hasattr(data, "to_numpy") else data
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if len(x) != n:
        raise ValueError(f"data has {len(x)} rows, the radf() result {n}")
    if index is not None and type(index).__name__ != "RangeIndex":
        idx = np.asarray(index)
        if np.issubdtype(idx.dtype, np.datetime64):
            import matplotlib.dates as mdates

            xs, is_date = np.asarray(mdates.date2num(idx), dtype=float), True
        elif np.issubdtype(idx.dtype, np.number):
            xs = idx.astype(float)
    return x, xs, is_date


def _signal(x: np.ndarray | None, start: int, peak: int) -> str:
    """R's Signal: the series at the peak against the last observation before
    the episode starts. Without the series, every episode counts as a rise."""
    if x is None:
        return "positive"
    base = x[start - 1] if start > 0 else x[start]
    if np.isnan(base):
        base = x[start]
    return "positive" if x[peak] - base >= 0 else "negative"


def _episodes(result, cv, df, names, x, sig_lvl, option, min_duration) -> dict[str, list[_Ep]]:
    """Episodes per series. A panel has no datestamp() in pyexuber, so its
    episodes are the runs of the panel statistic above its critical value,
    gated by the panel GSADF test as in R. A panel has no peak or signal."""
    n = result.n
    out: dict[str, list[_Ep]] = {}
    if _is_panel(cv):
        if result.gsadf_panel <= cv.gsadf_panel_cv[SIG_IDX[sig_lvl]]:
            return out
        d = df[df["id"] == "panel"].sort_values("key")
        pos = d["key"].to_numpy() - 1
        above = np.where(d["tstat"].to_numpy() > d["crit"].to_numpy())[0]
        eps = []
        for s, e in _stamp(above):
            if e - s < (min_duration or 0):
                continue
            ongoing = e >= len(pos)
            stop = n - 1 if ongoing else int(pos[e])
            eps.append(_Ep(int(pos[s]), None, stop, e - s, ongoing, "positive"))
        if eps:
            out["panel"] = eps
        return out
    ds = datestamp(result, cv, min_duration=min_duration, sig_lvl=sig_lvl, option=option)
    for name, eps in ds.items():
        col = None if x is None else x[:, names.index(name)]
        out[name] = [
            _Ep(
                ep.start,
                ep.peak,
                n - 1 if ep.end is None else ep.end,
                ep.duration,
                ep.ongoing,
                _signal(col, ep.start, ep.peak),
            )
            for ep in eps
        ]
    return out


def _edges(ep: _Ep, p: np.ndarray, xx: np.ndarray, gap: np.ndarray) -> tuple[float, float]:
    """The x values between which an episode is shaded: the two crossings of
    the critical value, found by the same linear interpolation as the
    highlight, so the band ends where the colored statistic does. An edge
    stays on its observation when there is no crossing to find, at the start
    of the sample or at the end of an episode still running, as in R."""

    def cross(i: int) -> float:
        return float(xx[i - 1] - gap[i - 1] * (xx[i] - xx[i - 1]) / (gap[i] - gap[i - 1]))

    j, k = int(np.searchsorted(p, ep.start)), int(np.searchsorted(p, ep.stop))
    lo = hi = None
    if 0 < j < len(p) and p[j] == ep.start and gap[j - 1] <= 0 < gap[j]:
        lo = cross(j)
    if 0 < k < len(p) and p[k] == ep.stop and gap[k - 1] > 0 >= gap[k]:
        hi = cross(k)
    if lo is None:
        lo = float(xx[min(j, len(p) - 1)])
    if hi is None:
        hi = float(xx[min(k, len(p) - 1)])
    return lo, hi


def _style(ax: Axes, title: str | None = None) -> None:
    """theme_exuber(): no frame or ticks, horizontal hairlines, a bold title."""
    for side in ax.spines.values():
        side.set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=MUTED, labelsize=8.5)
    if title is not None:
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK)


def _highlight(ax, x, t, c, mask, color) -> None:
    """Draw the statistic in `color` where it is above the critical value
    inside `mask`. The color switches at the crossing, found by linear
    interpolation between the two observations around it, as in R."""
    from matplotlib.collections import LineCollection

    above = (t > c) & mask
    segs = []
    for i in range(len(x) - 1):
        if not (mask[i] and mask[i + 1]) or not (above[i] or above[i + 1]):
            continue
        p0, p1 = (x[i], t[i]), (x[i + 1], t[i + 1])
        if not (above[i] and above[i + 1]):
            d0, d1 = t[i] - c[i], t[i + 1] - c[i + 1]
            f = d0 / (d0 - d1)
            cross = (x[i] + f * (x[i + 1] - x[i]), t[i] + f * (t[i + 1] - t[i]))
            p0, p1 = (p0, cross) if above[i] else (cross, p1)
        if np.isfinite([*p0, *p1]).all():
            segs.append([p0, p1])
    if segs:
        ax.add_collection(LineCollection(segs, colors=color, linewidths=1.7, capstyle="round"))


def _finish(fig: Figure, labs: dict | None, legend: dict | None = None) -> None:
    """Lay the figure out and add the labels of `labs` around the panels: the
    title, subtitle and any legend on top, the caption and the x label below,
    the y label on the left. `labs=None` adds nothing."""
    labs = dict(labs or {})
    bad = [k for k in labs if k not in _LABS]
    if bad:
        raise ValueError(f"labs takes the keys {', '.join(_LABS)}; got {', '.join(bad)}")
    h, w = fig.get_figheight(), fig.get_figwidth()
    left_x = 0.12 / w
    top = 1 - 0.1 / h
    if labs.get("title"):
        fig.text(
            left_x,
            top,
            labs["title"],
            ha="left",
            va="top",
            fontsize=12.5,
            fontweight="bold",
            color=INK,
        )
        top -= 0.3 / h
    if labs.get("subtitle"):
        fig.text(left_x, top, labs["subtitle"], ha="left", va="top", fontsize=10, color=MUTED)
        top -= 0.28 / h
    if legend is not None:
        fig.legend(
            handles=legend["handles"],
            title=labs.get("legend", legend["title"]),
            loc="upper left",
            bbox_to_anchor=(left_x, top),
            ncols=len(legend["handles"]),
            frameon=False,
            fontsize=8.5,
            title_fontsize=8.5,
            alignment="left",
            handlelength=2.2,
        ).get_title().set_color(MUTED)
        top -= 0.5 / h
    bottom = 0.0
    if labs.get("caption"):
        fig.text(
            1 - 0.1 / w, 0.08 / h, labs["caption"], ha="right", va="bottom", fontsize=8, color=QUIET
        )
        bottom += 0.26 / h
    if labs.get("x"):
        fig.text(
            0.5, bottom + 0.06 / h, labs["x"], ha="center", va="bottom", fontsize=9, color=MUTED
        )
        bottom += 0.26 / h
    left = 0.0
    if labs.get("y"):
        fig.text(
            0.08 / w,
            0.5 * (bottom + top),
            labs["y"],
            ha="left",
            va="center",
            rotation=90,
            fontsize=9,
            color=MUTED,
        )
        left = 0.26 / w
    fig.tight_layout(rect=(left, bottom, 1, top))


def autoplot(
    result: RadfResult,
    cv: RadfCv | RadfSbCv,
    sig_lvl: int = 95,
    option: str = "gsadf",
    select_series: list[str | int] | None = None,
    nonrejected: bool = False,
    trunc: bool = True,
    *,
    data: Any = None,
    display: str = "statistic",
    min_duration: int = 0,
    shade: str | None = "bands",
    highlight: bool = True,
    fill: str = RISE,
    fill_negative: str = FALL,
    col: str | None = None,
    col_negative: str | None = None,
    labs: dict[str, str] | None = None,
) -> Figure:
    """Plot the statistic against its critical value, the series, or both.

    Parameters
    ----------
    result : RadfResult
        Output of ``radf()``.
    cv : RadfCv or RadfSbCv
        Critical values for the same sample size and lag, for example from
        ``radf_mc_cv()``. A ``RadfSbCv`` plots the panel statistic.
    sig_lvl : int
        Significance level, 90, 95 or 99. A series is drawn when its overall
        statistic rejects at this level.
    option : str
        ``"gsadf"`` (the default) plots the BSADF sequence. ``"sadf"`` plots
        the BADF sequence instead.
    select_series : list of str or int, optional
        Series to draw, by name or by 0-based position. Default: all series
        that reject.
    nonrejected : bool
        Draw every series, including those that do not reject. They are drawn
        without shading, because ``datestamp()`` gives them no episodes.
    trunc : bool
        Drop the first ``minw`` observations, as R's ``trunc = TRUE`` does.
    data : array or DataFrame, optional
        The series given to ``radf()``. It tells a rise from a fall, it is
        what ``display="series"`` and ``"both"`` draw, and its pandas index
        of dates, if any, becomes the time axis.
    display : str
        ``"statistic"`` (the default) draws the statistic against its critical
        value, ``"series"`` the series with its episodes shaded, and
        ``"both"`` each series above its statistic. The last two need
        ``data`` and a single-series ``cv``.
    min_duration : int
        Shade only episodes at least this long.
    shade : str or None
        ``"bands"`` (the default) shades each episode. ``"exceedance"`` fills
        the area between the critical value and the statistic within each
        episode, so it needs the statistic. ``None`` shades nothing.
    highlight : bool
        With ``shade="bands"``, also draw the statistic in the color of its
        episode where it is above the critical value, and the series over the
        whole episode.
    fill, fill_negative : str
        Colors of an explosive rise (red) and an explosive fall (blue).
        With ``shade="exceedance"`` the fill is the red of the colored
        statistic at an opacity of 0.8.
    col, col_negative : str, optional
        Colors of the statistic above the critical value, and of the series
        over the episode, for a rise and a fall. They follow ``fill`` and
        ``fill_negative`` unless you set them.
    labs : dict, optional
        Labels: ``title``, ``subtitle``, ``caption``, ``x`` and ``y``. The
        default adds none.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per series, two with ``display="both"``. Call
        ``fig.savefig()`` or ``plt.show()``.
    """
    if display not in ("statistic", "series", "both"):
        raise ValueError("display must be 'statistic', 'series' or 'both'")
    if shade not in ("bands", "exceedance", None):
        raise ValueError("shade must be 'bands', 'exceedance' or None")
    if display == "series" and shade == "exceedance":
        raise ValueError(
            "shade='exceedance' fills against the critical value, which display='series' "
            "does not draw; use display='statistic' or 'both', or shade='bands'."
        )
    panel = _is_panel(cv)
    if display != "statistic":
        if panel:
            raise ValueError(
                "A panel has no single series to draw; use display='statistic' "
                "with panel critical values."
            )
        if data is None:
            raise ValueError(f"display='{display}' draws the series, so it needs data=")

    plt = _pyplot()
    names = _series_names(result)
    x, xs, is_date = _data(data, result.n)
    stat = (
        "bsadf_panel" if option == "gsadf" and panel else ("bsadf" if option == "gsadf" else "badf")
    )

    if nonrejected:
        pos = ["panel"] if panel else names
    else:
        pos = diagnostics(result, cv, option=option, sig_lvl=sig_lvl).positive
    if select_series is not None and not panel:
        wanted = [names[s] if isinstance(s, int) else s for s in select_series]
        pos = [n for n in wanted if n in pos]
    if not pos:
        raise ValueError(
            "None of the selected series rejects the null hypothesis; "
            "set nonrejected=True to plot them."
        )

    df = augment_join(result, cv, trunc=trunc)
    # augment_join() returns `sig` as strings ("95"), so compare as a string.
    df = df[(df["sig"] == str(sig_lvl)) & (df["stat"] == stat)]
    episodes = (
        _episodes(result, cv, df, names, x, sig_lvl, option, min_duration)
        if shade is not None
        else {}
    )
    first = int(df["key"].min()) - 1 if trunc else 0

    k = len(pos)
    if display == "both":
        ncol = math.ceil(k / math.ceil(k / 3))
        rows = math.ceil(k / ncol)
        fig, axes = plt.subplots(
            2 * rows, ncol, figsize=(4.2 * ncol, 2.3 * 2 * rows), squeeze=False, sharex="col"
        )
        # each series sits above its statistic, filled column by column as in R
        slots = [
            (axes[2 * (i % rows), i // rows], axes[2 * (i % rows) + 1, i // rows]) for i in range(k)
        ]
        used = {id(a) for pair in slots for a in pair}
        for ax in axes.flat:
            if id(ax) not in used:
                ax.set_visible(False)
    else:
        ncol = math.ceil(math.sqrt(k))
        nrow = math.ceil(k / ncol)
        # one y scale for the statistic, so peaks compare across series
        fig, axes = plt.subplots(
            nrow,
            ncol,
            figsize=(4.2 * ncol, 3.0 * nrow),
            squeeze=False,
            sharey=display == "statistic",
        )
        for ax in axes.flat[k:]:
            ax.set_visible(False)
        slots = [(ax, None) if display == "series" else (None, ax) for ax in axes.flat[:k]]

    for name, (ax_series, ax_stat) in zip(pos, slots, strict=True):
        eps = episodes.get(name, [])
        cols = [fill_negative if ep.signal == "negative" else fill for ep in eps]
        line_cols = [
            (col_negative or fill_negative) if ep.signal == "negative" else (col or fill)
            for ep in eps
        ]
        d = df[df["id"] == name].sort_values("key")
        p = d["key"].to_numpy() - 1
        xx, t, c = xs[p], d["tstat"].to_numpy(float), d["crit"].to_numpy(float)
        edges = [_edges(ep, p, xx, t - c) for ep in eps]
        if ax_series is not None:
            assert x is not None  # checked above: these views need data
            col_x = x[:, names.index(name)]
            ax_series.plot(xs[first:], col_x[first:], color=INK, linewidth=1.2)
            for (lo, hi), band, line in zip(edges, cols, line_cols, strict=True):
                if shade == "bands":
                    ax_series.axvspan(lo, hi, color=band, alpha=0.1, lw=0)
                if highlight and shade == "bands":
                    # between the edges of the band, interpolated at each edge
                    seg = np.unique(np.concatenate(([lo], xs[(xs > lo) & (xs < hi)], [hi])))
                    ax_series.plot(seg, np.interp(seg, xs, col_x), color=line, linewidth=1.7)
            _style(ax_series, name)
        if ax_stat is not None:
            ax_stat.plot(xx, c, color=THRESHOLD, linewidth=1.0, dashes=(2, 2))
            ax_stat.plot(xx, t, color=INK, linewidth=1.2)
            for ep, (lo, hi), band, line in zip(eps, edges, cols, line_cols, strict=True):
                # from the last observation before the episode, so the crossing
                # that opens it is drawn, to the first one back below
                inside = (p >= ep.start - 1) & (p <= ep.stop)
                if shade == "bands":
                    ax_stat.axvspan(lo, hi, color=band, alpha=0.1, lw=0)
                    if highlight:
                        _highlight(ax_stat, xx, t, c, inside, line)
                elif shade == "exceedance":
                    ax_stat.fill_between(
                        xx,
                        c,
                        t,
                        where=inside & (t > c),
                        interpolate=True,
                        color=band,
                        alpha=0.8,
                        lw=0,
                    )
            _style(ax_stat, _STAT_NAME[stat] if display == "both" else name)
        for ax in (ax_series, ax_stat):
            if ax is not None and is_date:
                ax.xaxis_date()
    _finish(fig, labs)
    return fig


def autoplot_datestamp(
    result: RadfResult,
    cv: RadfCv | RadfSbCv | None = None,
    sig_lvl: int = 95,
    option: str = "gsadf",
    min_duration: int | None = None,
    nonrejected: bool = False,
    trunc: bool = True,
    *,
    data: Any = None,
    style: str = "range",
    col: str | None = None,
    col_negative: str | None = None,
    col_ongoing: str | None = None,
    col_peak: str | None = "auto",
    linewidth: float | None = None,
    labs: dict[str, str] | None = None,
) -> Figure:
    """Plot the dated episodes, one row per series.

    It dates the episodes with ``datestamp()`` and draws them. An episode
    still running at the end of the sample ends in an arrow. With
    ``nonrejected=True`` a series without an episode keeps an empty row that
    says so.

    Parameters
    ----------
    result, cv, sig_lvl, option, min_duration
        As for ``datestamp()``. ``option="svadf"`` needs no ``cv``. A
        ``RadfSbCv`` dates the panel statistic, on one row.
    nonrejected : bool
        Give every series a row, including those with no episode.
    trunc : bool
        Start the time axis after the minimum window, as R's ``trunc = TRUE``.
    data : array or DataFrame, optional
        The series given to ``radf()``. It tells a rise from a fall, and its
        pandas index of dates, if any, becomes the time axis.
    style : str
        ``"range"`` (the default) draws each episode as a range with end
        caps, a marker at its peak and its length in periods when it fits.
        ``"bar"`` draws plain bars with the peak. ``"heatmap"`` draws one
        cell per date inside an episode, darker the further the statistic is
        above its critical value. The heatmap needs a ``cv``, so it does not
        work with ``option="svadf"``. ``"original"`` is the plot of exuber
        1.x: plain grey bars in a framed panel, the same grey for rises and
        falls, with no peak, length or arrow.
    col, col_negative : str, optional
        Colors of an explosive rise and an explosive fall. By default red and
        blue, and grey for both with ``style="original"``.
    col_ongoing : str, optional
        Color of the episodes still running at the end of the sample. By
        default they keep the color of their direction.
    col_peak : str or None
        Color of the peak marker. ``None`` draws none, and ``"auto"`` (the
        default) is near-black, or none with ``style="original"``. A panel
        has no peak.
    linewidth : float, optional
        Thickness of the ranges and bars, in points.
    labs : dict, optional
        Labels: ``title``, ``subtitle``, ``caption``, ``x``, ``y`` and
        ``legend`` (the title of the heatmap legend). The default adds none.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if style not in ("range", "bar", "heatmap", "original"):
        raise ValueError("style must be 'range', 'bar', 'heatmap' or 'original'")
    original = style == "original"
    col = col or ("#bfbfbf" if original else RISE)  # grey75, as in exuber 1.x
    col_negative = col_negative or (col if original else FALL)
    if col_peak == "auto":
        col_peak = None if original else INK
    if style == "heatmap" and (cv is None or option == "svadf"):
        raise ValueError(
            "style='heatmap' needs the distance of the statistic from its critical value, "
            "which option='svadf' does not have. Use style='range' or 'bar'."
        )
    plt = _pyplot()
    from matplotlib.patches import Patch, Rectangle

    panel = _is_panel(cv)
    names = _series_names(result)
    x, xs, is_date = _data(data, result.n)
    n = result.n
    first = result.minw + result.lag if trunc else 0
    last = n - 1

    df = None
    if cv is not None:
        stat = "bsadf_panel" if panel else ("bsadf" if option == "gsadf" else "badf")
        df = augment_join(result, cv, trunc=trunc)
        df = df[(df["sig"] == str(sig_lvl)) & (df["stat"] == stat)]
    if option == "svadf":
        ds = datestamp(result, min_duration=min_duration, option="svadf")
        episodes = {
            name: [
                _Ep(
                    e.start,
                    e.peak,
                    n - 1 if e.end is None else e.end,
                    e.duration,
                    e.ongoing,
                    _signal(None if x is None else x[:, names.index(name)], e.start, e.peak),
                )
                for e in eps
            ]
            for name, eps in ds.items()
        }
    else:
        assert df is not None  # every option but svadf needs a cv
        episodes = _episodes(result, cv, df, names, x, sig_lvl, option, min_duration)
    lanes = (
        (["panel"] if panel else names)
        if nonrejected
        else [nm for nm in (["panel"] if panel else names) if nm in episodes]
    )
    if not lanes:
        raise ValueError(
            "No series has an episode at this level; set nonrejected=True to draw empty rows."
        )

    span = xs[last] - xs[first]
    width = float(np.median(np.diff(xs)))
    arrow_len = 0.025 * span
    lw = linewidth if linewidth is not None else (4.0 if style == "range" else 6.0)
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(lanes) + 0.9))
    ypos = {nm: len(lanes) - 1 - i for i, nm in enumerate(lanes)}

    gaps = []
    if style == "heatmap":
        assert df is not None  # checked above: a heatmap needs a cv
        for nm in lanes:
            d = df[df["id"] == nm]
            gap = dict(
                zip(d["key"].to_numpy() - 1, (d["tstat"] - d["crit"]).to_numpy(), strict=True)
            )
            for ep in episodes.get(nm, []):
                cells = range(ep.start, ep.stop + (1 if ep.ongoing else 0))
                gaps += [(nm, ep, p, max(gap.get(p, 0.0), 0.0)) for p in cells]
        lo = min((g for *_, g in gaps), default=0.0)
        hi = max((g for *_, g in gaps), default=1.0)

        def alpha(g: float) -> float:
            return 1.0 if hi == lo else 0.25 + 0.75 * (g - lo) / (hi - lo)

    for nm in lanes:
        y = ypos[nm]
        if not original:
            ax.axhline(y, color=GRID, linewidth=0.6, zorder=0)
        if style == "heatmap":
            ax.add_patch(
                Rectangle(
                    (xs[first] - width / 2, y - 0.3),
                    span + width,
                    0.6,
                    facecolor=GROUND,
                    linewidth=0,
                    zorder=1,
                )
            )
        eps = episodes.get(nm, [])
        if not eps:
            ax.text(
                xs[first],
                y,
                f"no episode at {sig_lvl}%",
                ha="left",
                va="center",
                fontsize=8.5,
                color=QUIET,
                style="italic",
                zorder=3,
            )
        for ep in eps:
            c = col_negative if ep.signal == "negative" else col
            if ep.ongoing and col_ongoing is not None:
                c = col_ongoing
            x0, x1 = xs[ep.start], xs[ep.stop]
            if style == "heatmap":
                for _, _ep, p, g in (row for row in gaps if row[1] is ep):
                    ax.add_patch(
                        Rectangle(
                            (xs[p] - width / 2, y - 0.3),
                            width,
                            0.6,
                            facecolor=c,
                            alpha=alpha(g),
                            linewidth=0,
                            zorder=2,
                        )
                    )
            else:
                ax.hlines(y, x0, x1, colors=c, linewidth=lw, zorder=2)
                if style == "range":
                    ax.vlines([x0, x1], y - 0.14, y + 0.14, colors=c, linewidth=1.4, zorder=2)
                    # ponytail: a length is printed only when its range is at least
                    # 4% of the sample wide, a fixed share that keeps numbers apart
                    if x1 - x0 >= 0.04 * span:
                        ax.text(
                            (x0 + x1) / 2,
                            y + 0.2,
                            str(ep.duration),
                            ha="center",
                            va="bottom",
                            fontsize=8,
                            color=MUTED,
                            zorder=3,
                        )
                if col_peak is not None and ep.peak is not None:
                    ax.scatter(
                        xs[ep.peak],
                        y,
                        s=24,
                        facecolor="white",
                        edgecolor=col_peak,
                        linewidth=0.9,
                        zorder=4,
                    )
            if ep.ongoing and not original:
                start = x1 + (width / 2 if style == "heatmap" else 0)
                ax.annotate(
                    "",
                    xy=(start + arrow_len, y),
                    xytext=(start, y),
                    zorder=3,
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": c,
                        "lw": lw / 2.5,
                        "mutation_scale": 9,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                )

    pad = 0.01 * span
    left = xs[first] - (width / 2 if style == "heatmap" else 0) - pad
    ax.set_xlim(left, xs[last] + (0 if original else arrow_len * 1.3) + pad)
    ax.set_ylim(-0.6, len(lanes) - 0.4)
    ax.set_yticks([ypos[nm] for nm in lanes], lanes)
    if original:
        # ggplot2's theme_bw(), as exuber 1.x used: a framed panel, light grid
        for side in ax.spines.values():
            side.set_color("#333333")
            side.set_linewidth(0.6)
        ax.grid(axis="x", color="#ebebeb", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors="#333333", labelsize=8.5)
        for label in ax.get_yticklabels():
            label.set_fontweight("bold")
            label.set_fontsize(8)
    else:
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.tick_params(axis="y", labelcolor=INK, labelsize=9.5)
    if is_date:
        ax.xaxis_date()

    legend = None
    if style == "heatmap" and gaps:
        import matplotlib.ticker as mticker

        ticks = [t for t in mticker.MaxNLocator(3).tick_values(lo, hi) if lo <= t <= hi]
        legend = {
            "title": "Statistic minus critical value",
            "handles": [Patch(facecolor=col, alpha=alpha(t), label=f"{t:g}") for t in ticks],
        }
    _finish(fig, labs, legend)
    return fig
