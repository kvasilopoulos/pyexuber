"""The `settings` argument of functions whose default departs from the paper.

Such a default is measured, justified in the docstring and announced once per
session on stderr. `settings="paper"` gives the published version, without a
note. Port of departure_note() in exuber's R/utils-defensive.R.
"""

import sys

_shown: set[str] = set()


def check_settings(settings: str) -> str:
    """Return `settings` if it is valid, and raise ValueError otherwise."""
    if settings not in ("recommended", "paper"):
        raise ValueError("settings must be 'recommended' or 'paper'")
    return settings


def departure_note(fun: str, paper: str, what: str, why: str) -> None:
    """Print once per session how the default of `fun` departs from `paper`."""
    if fun in _shown:
        return
    _shown.add(fun)
    print(
        f"Note: {fun}() departs from {paper}. {what} {why} "
        f'Use settings="paper" for the published version, and see help({fun}).',
        file=sys.stderr,
    )
