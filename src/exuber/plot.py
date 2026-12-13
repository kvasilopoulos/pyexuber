"""Plot a radf() result: the test statistic against its critical value.

This is the Python counterpart of R's ``autoplot.radf_obj()``. It draws one panel
per series that rejects the null at ``sig_lvl``, the statistic in blue and the
critical value as a red dashed line, with the dated explosive episodes shaded.
matplotlib is imported when the function is called, so pyexuber itself does not
depend on it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from exuber.datestamp import datestamp
from exuber.diagnostics import diagnostics
from exuber.tidy import augment_join, _series_names

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from exuber.cv import RadfCv, RadfSbCv
    from exuber.radf import RadfResult


def _pyplot():
    """Import matplotlib.pyplot, with an install hint if it is missing."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("autoplot() needs matplotlib: pip install matplotlib") from exc
    return plt


def autoplot(
    result: "RadfResult",
    cv: "RadfCv | RadfSbCv",
    sig_lvl: int = 95,
    option: str = "gsadf",
    select_series: "list[str | int] | None" = None,
    nonrejected: bool = False,
    trunc: bool = True,
) -> "Figure":
    """Plot the statistic and its critical value for each series that rejects.

    Parameters
    ----------
    result : RadfResult
        Output of ``radf()``.
    cv : RadfCv or RadfSbCv
        Critical values for the same sample size and lag, for example from
        ``radf_mc_cv()``.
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
        Draw every series, including those that do not reject. Their episodes
        are not shaded, because ``datestamp()`` returns none for them.
    trunc : bool
        Drop the first ``minw`` observations, as R's ``trunc = TRUE`` does.

    Returns
    -------
    matplotlib.figure.Figure
        One subplot per series. Call ``fig.savefig()`` or ``plt.show()``.
    """
    plt = _pyplot()
    names = _series_names(result)
    stat = (
        "bsadf_panel"
        if option == "gsadf" and _is_panel(cv)
        else ("bsadf" if option == "gsadf" else "badf")
    )

    if nonrejected:
        pos = names
    else:
        pos = diagnostics(result, cv, option=option, sig_lvl=sig_lvl).positive
    if select_series is not None:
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
    episodes = datestamp(result, cv, sig_lvl=sig_lvl, option=option)
    last_key = int(df["key"].max())

    # Same grid as ggplot2's facet_wrap(): ceiling(sqrt(n)) columns.
    ncol = math.ceil(math.sqrt(len(pos)))
    nrow = math.ceil(len(pos) / ncol)
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False, sharey=False
    )
    for ax in axes.flat[len(pos):]:
        ax.set_visible(False)
    for ax, name in zip(axes.flat, pos, strict=True):
        d = df[df["id"] == name].sort_values("key")
        ax.plot(d["key"], d["crit"], color="red", linestyle="--", linewidth=0.8)
        ax.plot(d["key"], d["tstat"], color="blue", linewidth=0.7)
        # ponytail: every episode is shaded the same grey. R splits positive
        # and negative signals and shades them apart. Add that when we need it.
        for ep in episodes.get(name, []):
            end = last_key if ep.end is None else ep.end
            ax.axvspan(ep.start, end, color="0.55", alpha=0.3, linewidth=0)  # R's grey55
        ax.set_title(name, loc="left")
        ax.grid(axis="y", linestyle="--", color="0.92")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def _is_panel(cv) -> bool:
    """True when the critical values are for a panel (sieve-bootstrap) test."""
    from exuber.cv import RadfSbCv

    return isinstance(cv, RadfSbCv)
