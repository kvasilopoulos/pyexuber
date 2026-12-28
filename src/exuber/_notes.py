"""Notes for functions whose default departs from the paper.

Such a default is measured, justified in the docstring and announced once per
session on stderr. Port of departure_note() in exuber's R/utils-defensive.R.
"""

import sys

_shown: set[str] = set()


def departure_note(fun: str, paper: str, what: str, why: str, how: str) -> None:
    """Print once per session how the default of `fun` departs from `paper`.
    `how` is the call that gives the published version."""
    if fun in _shown:
        return
    _shown.add(fun)
    print(
        f"Note: {fun}() departs from {paper}. {what} {why} "
        f"Use {how} for the published version, and see help({fun}).",
        file=sys.stderr,
    )
