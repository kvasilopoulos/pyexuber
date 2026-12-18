#!/bin/sh
# Homebrew stopped building bottles for Intel macOS in September 2026, so
# `brew install armadillo` there compiles gcc and openblas from source and
# runs for hours. Build Armadillo itself instead: on macOS it links Apple's
# Accelerate framework for BLAS/LAPACK, which needs nothing else installed.
# Version and checksum follow Homebrew's formula (formulae.brew.sh/formula/armadillo).
set -eu
v=15.8.1
sha=16f3248cb9c6479ee99e0e7e8e50a1b2f9597b1a0a7190861a7552b8516263a2
cd "${TMPDIR:-/tmp}"
curl -fsSL -o arma.tar.xz "https://downloads.sourceforge.net/project/arma/armadillo-$v.tar.xz"
echo "$sha  arma.tar.xz" | shasum -a 256 -c -
tar xf arma.tar.xz
cmake -S "armadillo-$v" -B arma-build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_OSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"
cmake --build arma-build -j3
sudo cmake --install arma-build
