cmake_minimum_required(VERSION 3.16)
project(pyexuber LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# exubercore builds as a static library by default (fine for its own
# standalone use/tests), but we link it into this Python extension module,
# which is a shared object -- static libs pulled into a .so need PIC on
# Linux or the final link fails with "recompile with -fPIC". Set before
# fetching exubercore so its target picks this up as its default.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

include(FetchContent)

# Pinned to the exubercore commit exuber vendors: a tag at a release, a full
# sha between releases. Bump both together.
set(EXUBERCORE_TAG "cbcbe879c6cfcaa9b3d05c83bd04a3784af7e1c2" CACHE STRING "exubercore tag or commit to build against")
FetchContent_Declare(
  exubercore
  GIT_REPOSITORY https://github.com/kvasilopoulos/exubercore.git
  GIT_TAG ${EXUBERCORE_TAG}
)
set(EXUBERCORE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(exubercore)

# CMake's FindArmadillo module (what exubercore's CMakeLists uses) finds the
# Armadillo library itself but doesn't propagate its own LAPACK/BLAS
# dependency to consumers -- link them explicitly here, otherwise a static
# libarmadillo.a leaves LAPACK symbols (ssytrf_ etc.) undefined at this
# module's final link step.
find_package(LAPACK REQUIRED)
find_package(BLAS REQUIRED)

pybind11_add_module(_core src/bindings.cpp)
target_link_libraries(_core PRIVATE exubercore::exubercore ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})

# Only the extension goes into the wheel. exubercore's own install rules (its
# headers, static library and CMake package files) have no component, so
# install.components = ["python"] in pyproject.toml leaves them out.
install(TARGETS _core DESTINATION exuber COMPONENT python)
