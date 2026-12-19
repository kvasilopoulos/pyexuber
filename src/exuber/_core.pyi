import numpy as np
import numpy.typing as npt

def radf_stat(
    yxmat: npt.NDArray[np.float64], min_win: int, lag: int = 0
) -> npt.NDArray[np.float64]: ...
def sim_mc(
    n: int, min_win: int, nrep: int, lag: int, seed: int, nthreads: int
) -> npt.NDArray[np.float64]: ...
def sim_wb(
    y: npt.NDArray[np.float64], min_win: int, nboot: int, dist: int, seed: int, nthreads: int
) -> npt.NDArray[np.float64]: ...
def sim_wb_ps(
    y: npt.NDArray[np.float64],
    phi: npt.NDArray[np.float64],
    eps: npt.NDArray[np.float64],
    tb: int,
    min_win: int,
    lag: int,
    nboot: int,
    seed: int,
    nthreads: int,
) -> npt.NDArray[np.float64]: ...
def radf_gls(y: npt.NDArray[np.float64], min_win: int) -> npt.NDArray[np.float64]: ...
def sim_gls_mc(
    n: int, min_win: int, nrep: int, transform: int, seed: int, nthreads: int
) -> npt.NDArray[np.float64]: ...
def sim_sb(
    y: npt.NDArray[np.float64],
    res: npt.NDArray[np.float64],
    coef: npt.NDArray[np.float64],
    init: npt.NDArray[np.float64],
    min_win: int,
    lag: int,
    nboot: int,
    seed: int,
    nthreads: int,
) -> npt.NDArray[np.float64]: ...
