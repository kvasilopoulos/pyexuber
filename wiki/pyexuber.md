---
title: pyexuber
type: project
status: active
created: 2026-12-19
updated: 2026-12-27
sources: []
tags: [project, tool]
verified_commit: 7ab60fc38e92896330ffcd74b7a89e6f89e53d6d
files: [pyproject.toml, CMakeLists.txt, src, tests, .github/workflows]
---
# pyexuber

Python edition of the exuber R package: recursive tests for explosive dynamics (bubbles), with critical values, dating, monitoring and simulation. It is on PyPI as `pyexuber` and imported as `exuber`.

## Stack
Python and numpy, with the C++ library exubercore reached through pybind11. CMake fetches exubercore at the commit pinned in `CMakeLists.txt`. The environment is managed with `uv`.

## Run and test
`uv sync --dev`, `uv run pytest`, `uv run ruff check src/ tests/` and `uv run ty check src/`. CI is `.github/workflows/ci.yml`.

## Layout
- `src/exuber/` one module per method. The docstring of `__init__.py` lists what is ported and what is left out on purpose
- `src/bindings.cpp` the link to exubercore
- `src/exuber/crit.py` downloads precomputed critical values and caches them on disk
- `tests/fixtures/` stored results the tests compare against

## Release
The version comes from the git tag. Pushing a `vX.Y.Z` tag runs `.github/workflows/release.yml`, which builds the wheels and publishes to PyPI.

Related: [[projects/exuber/exuber]] is the R package it follows, [[projects/exubercore/exubercore]] the shared core and [[projects/exubercrit/exubercrit]] the source of the critical values. [[projects/exuber-project/exuber-project]] keeps the table of which method each package has. [[conventions]].
