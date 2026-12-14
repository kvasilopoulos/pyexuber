"""autoplot() and autoplot_datestamp(), on hand-built results so that the
tests need neither the compiled radf() nor a simulation."""

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
pd = pytest.importorskip("pandas")

from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from exuber.cv import RadfCv, RadfSbCv  # noqa: E402
from exuber.plot import FALL, INK, RISE, THRESHOLD, autoplot, autoplot_datestamp  # noqa: E402
from exuber.radf import RadfResult  # noqa: E402

N, MINW = 40, 10
T = N - MINW


def _result(late: bool = False) -> RadfResult:
    """Two series whose statistic is above 1 at positions 20-24 (in the
    series). With `late`, the second episode runs to the end of the sample."""
    stat = np.full((T, 2), -1.0)
    stat[10:15, :] = 3.0
    if late:
        stat[25:, 1] = 2.0
    return RadfResult(
        adf=np.zeros(2),
        badf=stat.copy(),
        sadf=stat.max(0),
        bsadf=stat,
        gsadf=stat.max(0),
        bsadf_panel=stat.mean(1),
        gsadf_panel=float(stat.mean(1).max()),
        minw=MINW,
        lag=0,
        n=N,
        series_names=["up", "down"],
    )


def _cv() -> RadfCv:
    curve = np.tile([0.8, 1.0, 1.5], (T, 1))
    level = np.array([0.8, 1.0, 1.5])
    return RadfCv(
        adf_cv=level,
        sadf_cv=level,
        gsadf_cv=level,
        badf_cv=curve,
        bsadf_cv=curve,
        method="Monte Carlo",
        minw=MINW,
        n=N,
        iter=100,
    )


def _data() -> pd.DataFrame:
    """`up` rises over the episode and `down` falls."""
    t = np.arange(N, dtype=float)
    up = np.where((t >= 20) & (t < 25), 10 + (t - 19) * 5, 10.0)
    return pd.DataFrame(
        {"up": up, "down": 40 - up}, index=pd.date_range("2000-01-01", periods=N, freq="MS")
    )


def _highlight_colors(fig) -> list[str]:
    return [
        to_hex(c.get_colors()[0])
        for ax in fig.axes
        for c in ax.collections
        if isinstance(c, LineCollection)
    ]


def test_statistic_view_uses_exuber_colors_and_splits_rises_from_falls():
    fig = autoplot(_result(), _cv(), data=_data())
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert [ax.get_title(loc="left") for ax in axes] == ["up", "down"]
    assert [to_hex(ln.get_color()) for ln in axes[0].lines] == [THRESHOLD, INK]
    assert _highlight_colors(fig) == [RISE, FALL]
    # without the series every episode counts as a rise
    assert _highlight_colors(autoplot(_result(), _cv())) == [RISE, RISE]
    # col and col_negative recolor the statistic and leave the bands alone
    fig = autoplot(_result(), _cv(), data=_data(), col="#00aa00", col_negative="#ffa500")
    assert _highlight_colors(fig) == ["#00aa00", "#ffa500"]
    bands = [p for ax in fig.axes for p in ax.patches]
    assert {to_hex(b.get_facecolor()) for b in bands} == {RISE, FALL}


def test_display_series_and_both():
    both = autoplot(_result(), _cv(), data=_data(), display="both")
    titles = [ax.get_title(loc="left") for ax in both.axes if ax.get_visible()]
    # row by row: the two series on top, their statistics below
    assert titles == ["up", "down", "BSADF", "BSADF"]
    assert (
        len(
            [
                a
                for a in autoplot(_result(), _cv(), data=_data(), display="series").axes
                if a.get_visible()
            ]
        )
        == 2
    )
    with pytest.raises(ValueError, match="needs data"):
        autoplot(_result(), _cv(), display="series")
    with pytest.raises(ValueError, match="exceedance"):
        autoplot(_result(), _cv(), data=_data(), display="series", shade="exceedance")


def test_labs_adds_text_and_checks_keys():
    fig = autoplot(_result(), _cv(), labs={"title": "T", "caption": "C"})
    assert {"T", "C"} <= {t.get_text() for t in fig.texts}
    assert autoplot(_result(), _cv()).texts == []
    with pytest.raises(ValueError, match="labs takes"):
        autoplot(_result(), _cv(), labs={"titel": "T"})


def test_panel_cv_plots_the_panel_statistic():
    level = np.array([0.8, 1.0, 1.5])
    sb = RadfSbCv(
        gsadf_panel_cv=level,
        bsadf_panel_cv=np.tile(level, (T, 1)),
        method="Sieve Bootstrap",
        minw=MINW,
        n=N,
        iter=99,
        lag=0,
    )
    fig = autoplot(_result(), sb)
    assert [ax.get_title(loc="left") for ax in fig.axes if ax.get_visible()] == ["panel"]
    assert autoplot_datestamp(_result(), sb).axes[0].get_yticklabels()[0].get_text() == "panel"
    with pytest.raises(ValueError, match="panel"):
        autoplot(_result(), sb, display="both")


def test_datestamp_styles():
    rng = autoplot_datestamp(_result(late=True), _cv(), data=_data())
    ax = rng.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["up", "down"]
    assert len(ax.texts) >= 1  # the arrow of the ongoing episode is an annotation
    heat = autoplot_datestamp(_result(), _cv(), style="heatmap")
    cells = [p for p in heat.axes[0].patches if isinstance(p, Rectangle)]
    assert len(cells) == 2 + 2 * 5  # one ground per row, one cell per date
    with pytest.raises(ValueError, match="svadf"):
        autoplot_datestamp(_result(), option="svadf", style="heatmap")
    with pytest.raises(ValueError, match="style"):
        autoplot_datestamp(_result(), _cv(), style="dots")


def test_datestamp_keeps_empty_rows_with_nonrejected():
    res = _result()
    res.bsadf[:, 1] = -1.0
    res.gsadf[1] = -1.0
    fig = autoplot_datestamp(res, _cv(), nonrejected=True)
    assert "no episode at 95%" in [t.get_text() for t in fig.axes[0].texts]
    assert [t.get_text() for t in autoplot_datestamp(res, _cv()).axes[0].get_yticklabels()] == [
        "up"
    ]


def test_bands_run_between_the_crossings():
    from exuber.plot import _edges, _Ep

    p = np.arange(6)
    xx = p + 1.0
    gap = np.array([-1.0, 1.0, 3.0, 1.0, -1.0, -2.0])
    assert _edges(_Ep(1, 2, 4, 3, False, "positive"), p, xx, gap) == (1.5, 4.5)
    # no crossing to find: from the first observation, and to the end
    gap = np.array([2.0, 1.0, 3.0, 1.0, 1.0, 2.0])
    assert _edges(_Ep(0, 2, 5, 6, True, "positive"), p, xx, gap) == (1.0, 6.0)
    # the band in the plot uses them: positions 20-24 above, 25 back below
    ax = autoplot(_result(), _cv(), select_series=["up"]).axes[0]
    band = next(p for p in ax.patches)
    x0, x1 = band.get_x(), band.get_x() + band.get_width()
    assert 20 < x0 < 21 and 25 < x1 < 26


def test_datestamp_original_style_is_grey_bars():
    fig = autoplot_datestamp(_result(late=True), _cv(), data=_data(), style="original")
    ax = fig.axes[0]
    colors = {to_hex(c) for coll in ax.collections for c in coll.get_colors()}
    assert colors == {"#bfbfbf"}
    assert len(ax.texts) == 0  # no lengths and no arrow
    assert ax.spines["left"].get_visible()
