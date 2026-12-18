"""The result classes print in the layout of exuber's R print methods. The
expected strings are R's own output on the same numbers (exuber, 2026-12-14)."""

import numpy as np

from exuber import _print as p
from exuber.lbi_test import LbiTestResult
from exuber.rootstamp import RootstampEst


def test_fmt_num_matches_r_format() -> None:
    assert p.fmt_num([6.11982, 0.06263]) == ["6.11982", "0.06263"]
    assert p.fmt_num([1.946, 7.8797]) == ["1.946", "7.880"]
    assert p.fmt_num([41.0, np.nan]) == ["41", "NA"]
    assert p.fmt_num([12345.6]) == ["12346"]


def test_lbi_test_prints_like_r() -> None:
    x = LbiTestResult(
        stat=np.array([0.27512, 0.21391]), crit=1.6448536269514715,
        detected=np.array([False, False]), n=100, sig_lvl=95, series_names=["psy1", "psy2"],
    )
    assert repr(x) == "\n".join([
        "",
        "── lbi_test (n = 100, sig_lvl = 95%) " + "─" * 43,
        "",
        "  series    stat   crit  detected",
        "    psy1  0.2751  1.645     FALSE",
        "    psy2  0.2139  1.645     FALSE",
    ])


def test_rule_falls_back_to_ascii_when_stdout_cannot_encode_it(monkeypatch) -> None:
    import io

    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    head = p.rule("radf (minw = 19, lag = 0)")
    assert head == "-- radf (minw = 19, lag = 0) " + "-" * 51
    print(head)  # cp1252 encodes it


def test_wide_table_wraps_at_80_columns() -> None:
    x = RootstampEst(
        rho=0.99472, se=0.013806, t_stat=-0.38371, n=99, rho_ci=(0.96766, 1.02178),
        doubling_time=-130.5, doubling_time_ci=(32.2, -21.08), sig_lvl=95, type="normal",
    )
    assert repr(x).split("\n")[3:] == [
        "     rho       se   t_stat  rho_lower  rho_upper  doubling_time  dt_lower",
        "  0.9947  0.01381  -0.3837     0.9677      1.022         -130.5      32.2",
        "  dt_upper",
        "    -21.08",
    ]
