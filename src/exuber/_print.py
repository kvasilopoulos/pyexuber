"""Console layout of exuber's R print methods, for the result classes' __repr__.

Each result class prints as its R counterpart does: a blank line, a cli-style
header rule, a blank line, then a table laid out as R's print.data.frame()
lays it out with row.names = FALSE and print.gap = 2. The result is still the
dataclass, so its fields work as before. Positions stay 0-based, as
everywhere in pyexuber, so an alarm or a date prints one lower than in R.
"""

import sys

import numpy as np

WIDTH = 80  # R's default getOption("width")
DIGITS = 4  # R's print methods use max(3, getOption("digits") - 3)


def _line_char() -> str:
    """The box-drawing line, or "-" when stdout cannot encode it (a Windows
    console redirected to a file or pipe), as cli falls back outside UTF-8."""
    try:
        "─".encode(getattr(sys.stdout, "encoding", None) or "utf-8")
    except (UnicodeEncodeError, LookupError):
        return "-"
    return "─"


def rule(left: str, right: str = "") -> str:
    """A cli::rule() header line of WIDTH characters, cut at WIDTH as cli does."""
    h = _line_char()
    if right:
        fill = h * max(WIDTH - 8 - len(left) - len(right), 1)
        return f"{h * 2} {left} {fill} {right} {h * 2}"
    return f"{h * 2} {left} {h * WIDTH}"[:WIDTH]


def _decimals(v: float, digits: int) -> int:
    """Decimals that show v to `digits` significant digits, trailing zeros dropped."""
    mantissa, exp = f"{v:.{digits - 1}e}".split("e")
    sig = mantissa.lstrip("-").replace(".", "").rstrip("0") or "0"
    return max(0, len(sig) - 1 - int(exp))


def fmt_num(values, digits: int = DIGITS) -> list[str]:
    """A numeric column as R formats it: the fewest decimals that show every
    value to `digits` significant digits, NaN as NA."""
    # ponytail: fixed notation only; R switches to scientific when that is
    # narrower (values like 1e-8 next to 1), add it when a result needs it
    v = np.asarray(values, dtype=float)
    finite = v[np.isfinite(v)]
    dec = max((_decimals(x, digits) for x in finite), default=0)
    out = []
    for x in v:
        if np.isnan(x):
            out.append("NA")
        elif np.isinf(x):
            out.append("Inf" if x > 0 else "-Inf")
        else:
            out.append(f"{x:.{dec}f}")
    return out


def _column(values) -> list[str]:
    a = np.asarray(values)
    if a.dtype.kind == "b":
        return ["TRUE" if x else "FALSE" for x in a]
    if a.dtype.kind in "iu":
        return [str(x) for x in a]
    if a.dtype.kind == "f":
        return fmt_num(a)
    return ["NA" if x is None else str(x) for x in values]


def table(cols: dict, gap: int = 2) -> str:
    """Columns laid out as R prints a data.frame with row.names = FALSE: each
    one right-aligned under its name, and wrapped into blocks at WIDTH."""
    cells = {name: _column(v) for name, v in cols.items()}
    widths = {name: max(len(name), *map(len, v)) + gap for name, v in cells.items()}
    blocks, block, used = [], [], 0
    for name in cells:
        if block and used + widths[name] > WIDTH:
            blocks.append(block)
            block, used = [], 0
        block.append(name)
        used += widths[name]
    blocks.append(block)
    nrow = len(next(iter(cells.values())))
    return "\n".join(
        "\n".join(
            "".join(c.rjust(widths[n]) for n, c in zip(block, row, strict=True))
            for row in [block, *zip(*(cells[n] for n in block), strict=True)]
        )
        for block in blocks
    ) if nrow else "<0 rows>"


def show(header: str, *body: str) -> str:
    """The whole printout: a blank line, the header rule, a blank line, the body."""
    return "\n".join(["", header, "", "\n\n".join(body)])


def names(series_names: list[str] | None, nc: int) -> list[str]:
    """The series names, or series1, series2, ... as R names unnamed columns.
    radf_common() keeps the panel's names for one PC1 row, so a count that does
    not match falls back to the generic names, as R prints it."""
    if series_names and len(series_names) == nc:
        return list(series_names)
    return [f"series{i + 1}" for i in range(nc)]


def frame(df) -> str:
    """A pandas data frame laid out by table(), as the other results print."""
    return table({str(c): df[c].to_numpy() for c in df.columns})


def pct(x: float) -> str:
    """A significance level or a constant as R's glue() pastes it: 95, 97.5, 1.95."""
    return f"{x:g}"
