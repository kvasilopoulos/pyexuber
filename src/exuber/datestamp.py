"""Date-stamping of explosive episodes. This is a port of datestamp.radf_obj()
in exuber's R/radf-methods.R, with one deliberate simplification. R chooses
which series to date-stamp through diagnostics_internal() and augment_join(),
a tibble pipeline built on dplyr internals that has no direct Python
analogue. Here a series is date-stamped if its overall statistic (gsadf or
sadf, matching `option`) exceeds the corresponding overall critical value at
`sig_lvl`. This is the same test as in R, expressed directly and without that
pipeline. The `nonrejected` field and the peak "Signal" (positive or
negative) field of the R version are not ported. We deferred them on
purpose, because RadfResult does not yet keep the raw price or level series.

`option="svadf"` (Sarkar & Wells 2026, Frontiers of Mathematical Finance 10,
whose asymptotic theory is in a companion paper that has not been peer
reviewed) is a structurally different dating rule. We fold it
in the way R's `datestamp.radf_obj()` does (see R/radf-methods.R and
R/svadf.R). It computes the coefficient statistic `tau * (rho_hat - 1)` of
the expanding windows from the data that the result carries, without lags, and
compares it with two closed-form thresholds that depend only on the sample
size, so no `cv` is needed: `log(tau)/10` for origination and `log(tau)/2` for
collapse (the calibration in Section 5.1 of the paper). Unlike the
options based on `cv`, which can find several episodes, it detects at most
one origination and collapse pair per series.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from exuber import _print as p
from exuber._settings import check_settings, departure_note
from exuber.cv import RadfCv
from exuber.radf import RadfResult, psy_ds
from exuber.radf_tt import TT_METHOD, _take_rows, _tt_rows

SIG_IDX = {90: 0, 95: 1, 99: 2}

SVADF_METHOD = "SV-ADF (Sarkar & Wells 2026)"

SVADF_CAVEAT = (
    "datestamp(option='svadf'): the theory behind Sarkar & Wells (2026) is in "
    "a companion paper that has not been peer reviewed, a lower bar than every "
    "other method in this package."
)


@dataclass
class Episode:
    start: int
    peak: int
    end: int | None  # None means the episode is still ongoing at the end of the sample
    duration: int
    ongoing: bool


def _episodes(eps: list[Episode]) -> str:
    """One series' episodes as R's print.ds_radf() lays them out (Signal is not ported)."""
    return p.table({
        "Start": [e.start for e in eps],
        "Peak": [e.peak for e in eps],
        "End": [e.end for e in eps],
        "Duration": [e.duration for e in eps],
        "Ongoing": [e.ongoing for e in eps],
    })


class DatestampResult(dict[str, list[Episode]]):
    """The result of datestamp(): a dict from series name to its list of
    Episodes, holding only the series that reject the null. It is a plain
    dict for indexing, iteration and ==, and it keeps the settings that R's
    print.ds_radf() puts in its header. Empty, it prints nothing, as in R."""

    def __init__(self, episodes: dict[str, list[Episode]], min_duration: int, method: str) -> None:
        super().__init__(episodes)
        self.min_duration = min_duration
        self.method = method

    def __repr__(self) -> str:
        if not self:
            return ""
        head = p.rule(f"Datestamp (min_duration = {self.min_duration})", self.method)
        return p.show(head, *(f"{name} :\n{_episodes(eps)}" for name, eps in self.items()))


def _stamp(indices: np.ndarray) -> list[tuple[int, int]]:
    """Group positions where the exuberance condition holds into contiguous
    (start, end) runs, end exclusive. Port of R's stamp(); verified against
    R's actual output for the 1-indexed -> 0-indexed translation."""
    if len(indices) == 0:
        return []
    is_start = np.concatenate(([True], np.diff(indices) != 1))
    is_end = np.concatenate((np.diff(indices) != 1, [True]))
    starts = indices[is_start]
    ends = indices[is_end] + 1
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _cv_curve(cv_arr: np.ndarray, j: int) -> np.ndarray:
    """cv_arr is (T, 3) if shared across series (Monte Carlo) or (T, 3, nc)
    if per-series (wild/sieve bootstrap)."""
    return cv_arr if cv_arr.ndim == 2 else cv_arr[:, :, j]


def _cv_overall(cv_arr: np.ndarray, j: int) -> np.ndarray:
    """cv_arr is (3,) if shared across series or (nc, 3) if per-series."""
    return cv_arr if cv_arr.ndim == 1 else cv_arr[j]


def svadf_threshold(t: np.ndarray, kind: str) -> np.ndarray:
    """Sarkar & Wells (2026)'s closed-form, sample-size-only thresholds
    (Section 5.1): `log(t)/10` for origination, `log(t)/2` for collapse."""
    if kind not in ("origination", "collapse"):
        raise ValueError("kind must be 'origination' or 'collapse'")
    return np.log(t) / 10 if kind == "origination" else np.log(t) / 2


def _svadf_stat(y: np.ndarray) -> np.ndarray:
    """tau * (rho_hat - 1) of the regression with an intercept and no lags on
    every window with tau = 1, 2, ... regression observations. The first two
    entries are not defined."""
    y = y - y[0]  # the regression has an intercept, so this only helps precision
    x, dy = y[:-1], np.diff(y)
    tau = np.arange(1, len(dy) + 1)
    sxx = np.cumsum(x**2) - np.cumsum(x) ** 2 / tau
    sxy = np.cumsum(x * dy) - np.cumsum(x) * np.cumsum(dy) / tau
    with np.errstate(divide="ignore", invalid="ignore"):
        return tau * sxy / sxx


def _datestamp_svadf(result: RadfResult, min_duration: int) -> dict[str, list[Episode]]:
    """SV-ADF asymmetric-threshold dating (Sarkar & Wells 2026): unlike the
    cv-based options, origination and collapse compare the statistic with two
    different thresholds, so it does not reduce to a shared `tstat > crit`
    boolean. It detects at most one origination and collapse pair per series,
    which is the procedure of the paper."""
    warnings.warn(SVADF_CAVEAT, stacklevel=3)
    if result.data is None:
        raise ValueError("option='svadf' needs the data: make `result` with radf()")
    pointer, nc = result.badf.shape
    names = result.series_names or [f"series{i + 1}" for i in range(nc)]
    zadj = result.minw + result.lag
    # Row k is the window [0, zadj + k], whose regression has zadj + k observations.
    tau = zadj + np.arange(pointer)
    orig_thresh = svadf_threshold(tau, "origination")
    coll_thresh = svadf_threshold(tau, "collapse")

    out: dict[str, list[Episode]] = {}
    for j in range(nc):
        series = _svadf_stat(result.data[:, j])[tau - 1]
        above = np.where(series > orig_thresh)[0]
        if len(above) == 0:
            continue
        orig_runs = [r for r in _stamp(above) if (r[1] - r[0]) >= min_duration]
        if not orig_runs:
            continue
        start = orig_runs[0][0]

        below = np.where(series < coll_thresh)[0]
        # the collapse search starts log(n) periods after the origination (eq. 13)
        below = below[below >= start + np.log(result.n)]
        end = pointer  # sentinel: one past the last row, meaning no collapse was found (ongoing)
        if len(below) > 0:
            coll_runs = [r for r in _stamp(below) if (r[1] - r[0]) >= min_duration]
            if coll_runs:
                end = coll_runs[0][0]

        duration = end - start
        peak = start + int(np.argmax(series[start:end]))
        ongoing = end >= pointer
        out[names[j]] = [
            Episode(
                start=start + zadj,
                peak=peak + zadj,
                end=None if ongoing else end + zadj,
                duration=duration,
                ongoing=ongoing,
            )
        ]
    return out


def datestamp(
    result: RadfResult,
    cv: RadfCv | None = None,
    min_duration: int | None = None,
    sig_lvl: int = 95,
    option: str = "gsadf",
    settings: str = "recommended",
) -> DatestampResult:
    """Date-stamp periods of explosive behaviour.

    For each series whose overall statistic rejects the null at `sig_lvl`,
    finds contiguous runs where the BSADF (option="gsadf") or BADF
    (option="sadf") sequence exceeds the matching critical value curve,
    filtered to episodes of at least `min_duration`. Start/peak/end are
    positions into the original series (0-indexed, offset by minw + lag to
    account for the recursive window's warm-up).

    `option="svadf"` uses a structurally different rule (see module
    docstring) and does not need `cv` at all.

    Phillips, Shi & Yu (2015) date every run of at least log(n) periods above
    the critical values, without asking that the overall test rejects.
    `settings="paper"` does that (`min_duration` defaults to `psy_ds(n)`). The
    default, `settings="recommended"`, asks for the rejection and has no
    minimum duration (`min_duration=0`), and a note says so once per session.
    With neither rule 39% of random walks of 100 observations get an episode
    at the 5% level. The default gives 5.0% and the paper's rule 4.8%, and the
    default finds more bubbles (90% against 87% in the same simulation).
    The other settings agree with the paper: the 5% level, critical values
    from 2000 Monte Carlo replications and, in radf(), no lags and a minimum
    window of 0.01 + 1.8 / sqrt(n) of the sample. The paper lets the minimum
    duration depend on the frequency of the data, as delta * log(n), which is
    `min_duration=psy_ds(n, delta=...)`.

    For `option="svadf"` the statistic, the thresholds and the gap of log(n)
    periods before the search for a collapse are those of Sarkar & Wells
    (2026). The rule does not control the share of series that get an episode
    by chance. With the default `min_duration=0`, 38% of random walks of 100
    observations and 46% of 300 observations get one. With
    `min_duration=psy_ds(n)` the shares are 12% and 22%, so we suggest that
    you set it. With daily data the authors
    also ask for two calendar months above the origination threshold and one
    month below the collapse threshold. The default imposes neither rule, and
    `min_duration` applies one length to both, so their version is not
    available.

    The DatestampResult prints in the layout of R's print.ds_radf(): a
    header line with min_duration and the method, then one table of episodes
    per series.
    """
    if option not in ("gsadf", "sadf", "svadf"):
        raise ValueError("option must be 'gsadf', 'sadf' or 'svadf'")
    gate = check_settings(settings) == "recommended"
    if min_duration is None:
        min_duration = 0 if gate or option == "svadf" else psy_ds(result.n)
    if min_duration < 0:
        raise ValueError("min_duration must be non-negative")

    if option == "svadf":
        return DatestampResult(_datestamp_svadf(result, min_duration), min_duration, SVADF_METHOD)

    if cv is None:
        raise ValueError("cv is required unless option='svadf'")
    if sig_lvl not in SIG_IDX:
        raise ValueError("sig_lvl must be one of 90, 95, 99")
    sidx = SIG_IDX[sig_lvl]
    if gate:
        departure_note(
            "datestamp",
            "Phillips, Shi & Yu (2015)",
            "It dates a series only if the overall test rejects, and sets no minimum duration.",
            "In our simulations this has the same false-dating rate as their rule and finds "
            "more bubbles.",
        )

    if option == "gsadf":
        tstat_seq, cv_seq = result.bsadf, cv.bsadf_cv
        tstat_overall, cv_overall = result.gsadf, cv.gsadf_cv
    else:
        tstat_seq, cv_seq = result.badf, cv.badf_cv
        tstat_overall, cv_overall = result.sadf, cv.sadf_cv

    nc = tstat_seq.shape[1]
    names = result.series_names or [f"series{i + 1}" for i in range(nc)]
    zadj = result.minw + result.lag

    out: dict[str, list[Episode]] = {}
    for j in range(nc):
        if gate and tstat_overall[j] <= _cv_overall(cv_overall, j)[sidx]:
            continue  # the null is not rejected overall, so the series is not date-stamped

        series_tstat = tstat_seq[:, j]
        series_cv = _cv_curve(cv_seq, j)[:, sidx]
        # Monte Carlo curves are simulated without a lag, so they run `lag` rows longer than
        # the BSADF/BADF sequence of a lag-`lag` regression: drop their first rows, which
        # lines both up by position in the series, as R's augment_join() does.
        if len(series_cv) < len(series_tstat):
            raise ValueError(
                f"critical value curve has {len(series_cv)} rows, the statistic {len(series_tstat)}"
            )
        series_cv = series_cv[len(series_cv) - len(series_tstat) :]
        if result.tt_key is not None and cv.method == TT_METHOD:
            # radf_tt() reports original time, radf_tt_cv() transformed time
            series_cv = _take_rows(series_cv, _tt_rows(result.tt_key[:, j], result.minw))
        exceed = np.where(series_tstat > series_cv)[0]

        episodes = []
        for start, end in _stamp(exceed):
            duration = end - start
            if duration < min_duration:
                continue
            peak = start + int(np.argmax(series_tstat[start:end]))
            ongoing = end >= len(series_tstat)
            episodes.append(
                Episode(
                    start=start + zadj,
                    peak=peak + zadj,
                    end=None if ongoing else end + zadj,
                    duration=duration,
                    ongoing=ongoing,
                )
            )
        if episodes:
            out[names[j]] = episodes

    return DatestampResult(out, min_duration, cv.method)
