import numpy as np
import pytest

from exuber import _settings
from exuber.cv import RadfCv
from exuber.datestamp import _svadf_stat, datestamp, svadf_threshold
from exuber.radf import RadfResult, psy_ds


def _make_result_and_cv(minw=5, lag=0):
    bsadf = np.array([[0.0], [0.0], [3.0], [5.0], [2.0], [0.0], [0.0], [4.0]])
    result = RadfResult(
        adf=np.array([0.0]),
        badf=np.zeros((8, 1)),
        sadf=np.array([0.0]),
        bsadf=bsadf,
        gsadf=np.array([10.0]),
        bsadf_panel=bsadf.mean(axis=1),
        gsadf_panel=10.0,
        minw=minw,
        lag=lag,
        n=8 + minw + lag,
        series_names=["x"],
    )
    cv = RadfCv(
        adf_cv=np.array([-1.0, -0.5, 0.0]),
        sadf_cv=np.array([0.0, 0.5, 1.0]),
        gsadf_cv=np.array([1.0, 2.0, 3.0]),
        badf_cv=np.zeros((8, 3)),
        bsadf_cv=np.tile(np.array([1.0, 1.0, 1.0]), (8, 1)),
        method="test", minw=minw, n=8 + minw + lag, iter=100,
    )
    return result, cv


def test_datestamp_finds_two_episodes_one_ongoing():
    result, cv = _make_result_and_cv(minw=5, lag=0)
    episodes = datestamp(result, cv, sig_lvl=95, option="gsadf")

    assert list(episodes.keys()) == ["x"]
    eps = episodes["x"]
    assert len(eps) == 2

    zadj = 5
    first, second = eps
    assert (first.start, first.peak, first.end, first.duration, first.ongoing) == (
        2 + zadj, 3 + zadj, 5 + zadj, 3, False,
    )
    assert (second.start, second.peak, second.duration, second.ongoing) == (
        7 + zadj, 7 + zadj, 1, True,
    )
    assert second.end is None


def test_datestamp_min_duration_filters_short_episodes():
    result, cv = _make_result_and_cv()
    episodes = datestamp(result, cv, sig_lvl=95, option="gsadf", min_duration=2)

    eps = episodes["x"]
    assert len(eps) == 1
    assert eps[0].duration == 3


def test_datestamp_drops_series_that_dont_reject_overall():
    result, cv = _make_result_and_cv()
    result.gsadf[0] = 0.5  # below even the 90% cv (1.0)
    episodes = datestamp(result, cv, sig_lvl=95, option="gsadf")
    assert episodes == {}


def test_datestamp_rejects_bad_args():
    result, cv = _make_result_and_cv()

    with pytest.raises(ValueError):
        datestamp(result, cv, sig_lvl=80)
    with pytest.raises(ValueError):
        datestamp(result, cv, option="badf")
    with pytest.raises(ValueError):
        datestamp(result, cv, min_duration=-1)


def test_datestamp_requires_cv_unless_svadf():
    result, _cv = _make_result_and_cv()
    with pytest.raises(ValueError, match="cv is required"):
        datestamp(result, option="gsadf")


def test_svadf_threshold_formula():
    t = np.array([100.0])
    np.testing.assert_allclose(svadf_threshold(t, "origination"), np.log(100) / 10)
    np.testing.assert_allclose(svadf_threshold(t, "collapse"), np.log(100) / 2)
    with pytest.raises(ValueError):
        svadf_threshold(t, "bogus")


def _make_svadf_result(badf_col, minw=5, lag=0):
    badf = np.asarray(badf_col)[:, None]
    n = badf.shape[0] + minw + lag
    return RadfResult(
        adf=np.array([0.0]), badf=badf, sadf=np.array([0.0]),
        bsadf=badf, gsadf=np.array([0.0]),
        bsadf_panel=badf.mean(axis=1), gsadf_panel=0.0,
        minw=minw, lag=lag, n=n, series_names=["x"],
    )


def _svadf_from_data(y, minw=19, **kw):
    """A result with only the fields that option="svadf" reads."""
    result = _make_svadf_result(np.zeros(len(y) - minw), minw=minw)
    result.data = np.asarray(y, dtype=float)[:, None]
    return datestamp(result, option="svadf", **kw)


def _bubble(crash=True):
    y = 100 + np.cumsum(np.random.default_rng(1).normal(size=100))
    for t in range(50, 70):
        y[t] = 1.05 * y[t - 1]
    if crash:
        y[70:] += y[49] - y[70]
    else:
        for t in range(70, 100):
            y[t] = 1.05 * y[t - 1]
    return y


def test_svadf_stat_is_the_coefficient_of_the_regression():
    y = _bubble()
    stat = _svadf_stat(y)
    for tau in (5, 40, 99):
        slope = np.polyfit(y[:tau], y[1 : tau + 1], 1)[0]
        np.testing.assert_allclose(stat[tau - 1], tau * (slope - 1), rtol=1e-6)


def test_datestamp_svadf_needs_the_data():
    with pytest.raises(ValueError, match="needs the data"):
        datestamp(_make_svadf_result(np.zeros(20)), option="svadf")


def test_datestamp_svadf_detects_origination_and_collapse():
    with pytest.warns(UserWarning, match="has not been peer reviewed"):
        out = _svadf_from_data(_bubble(), min_duration=5)
    ep = out["x"][0]
    assert 48 <= ep.start <= 55
    assert ep.end == 70
    assert ep.duration == ep.end - ep.start
    assert not ep.ongoing


def test_datestamp_svadf_minimum_duration_is_log_n_by_default():
    assert _svadf_from_data(_bubble()).min_duration == psy_ds(len(_bubble()))
    assert _svadf_from_data(_bubble(), min_duration=0).min_duration == 0


def test_datestamp_svadf_ongoing_when_no_collapse():
    ep = _svadf_from_data(_bubble(crash=False), min_duration=5)["x"][0]
    assert ep.ongoing
    assert ep.end is None


def test_datestamp_svadf_no_episode_when_never_exceeds_threshold():
    assert _svadf_from_data(np.tile([0.0, 1.0], 50)) == {}


def test_datestamp_svadf_collapse_starts_log_n_after_origination():
    rng = np.random.default_rng(3)
    found = 0
    for _ in range(50):
        out = _svadf_from_data(np.cumsum(rng.normal(size=100)))
        if "x" in out and not out["x"][0].ongoing:
            found += 1
            assert out["x"][0].duration >= np.log(100)
    assert found > 0


def test_psy_ds_rule2_is_the_share_of_the_sample():
    assert psy_ds(100) == 5
    assert psy_ds(100, rule=2) == pytest.approx(np.log(100) / 100)


def test_datestamp_lines_a_monte_carlo_curve_up_with_a_lagged_regression():
    # an explosive stretch at the end of a random walk, tested with lag 1: the Monte Carlo
    # curve (simulated without a lag) is one row longer than the BSADF sequence
    from dataclasses import replace

    from exuber.cv import radf_mc_cv
    from exuber.radf import radf

    rng = np.random.default_rng(1)
    y = np.cumsum(rng.normal(size=80))
    y = np.concatenate([y, (abs(y[-1]) + 5) * 1.08 ** np.arange(1, 21) + rng.normal(size=20)])
    res = radf(y[:, None], lag=1)
    cv = radf_mc_cv(len(y), nrep=200, seed=1)
    assert len(cv.bsadf_cv) == len(res.bsadf) + 1

    out = datestamp(res, cv)
    trimmed = replace(cv, badf_cv=cv.badf_cv[1:], bsadf_cv=cv.bsadf_cv[1:])
    assert out == datestamp(res, trimmed)  # the same as trimming by hand
    assert out["series1"][-1].ongoing


def test_datestamp_prints_like_r():
    result, cv = _make_result_and_cv()
    ds = datestamp(result, cv)
    assert ds == {"x": list(ds["x"])}  # still a plain dict for ==
    assert repr(ds) == "\n".join([
        "",
        "── Datestamp (min_duration = 0) " + "─" * 40 + " test ──",
        "",
        "x :",
        "  Start  Peak  End  Duration  Ongoing",
        "      7     8   10         3    FALSE",
        "     12    12   NA         1     TRUE",
    ])
    assert repr(datestamp(result, cv, min_duration=99)) == ""  # R prints nothing


def test_datestamp_paper_settings_have_no_gate_and_a_minimum_duration():
    result, cv = _make_result_and_cv()
    result.gsadf[:] = 0.0  # the overall test does not reject
    assert datestamp(result, cv) == {}
    paper = datestamp(result, cv, settings="paper")
    assert paper.min_duration == psy_ds(result.n) == 3
    assert [e.duration for e in paper["x"]] == [3]
    assert len(datestamp(result, cv, settings="paper", min_duration=0)["x"]) == 2
    with pytest.raises(ValueError, match="settings"):
        datestamp(result, cv, settings="own")


def test_datestamp_notes_the_departure_once(capsys):
    _settings._shown.clear()
    result, cv = _make_result_and_cv()
    datestamp(result, cv, settings="paper")
    assert capsys.readouterr().err == ""
    datestamp(result, cv)
    datestamp(result, cv)
    assert capsys.readouterr().err.count("departs from Phillips, Shi & Yu") == 1
