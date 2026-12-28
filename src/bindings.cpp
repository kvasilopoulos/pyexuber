#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <armadillo>
#include <cstring>

#include "exubercore/radf.hpp"
#include "exubercore/sim.hpp"

namespace py = pybind11;

namespace {

// Thin translation layer, mirrors exuber's Rcpp wrapper (src/rls_gsadf.cpp):
// unpack the host-language array, call exubercore, repack the result.
//
// Hand-rolled instead of using CARMA: CARMA unconditionally fetches its own
// pinned Armadillo checkout for its carma::carma target, independent of
// whatever Armadillo exubercore's CMakeLists resolves via find_package --
// two different Armadillo header trees compiled into the same extension
// module is an ODR violation (arma::Mat has two different shapes) that
// segfaults on first call. Since we always copy at the boundary anyway (no
// zero-copy needed), a plain buffer-protocol copy avoids the whole problem:
// there's exactly one Armadillo in this build, the one exubercore uses.
arma::mat to_arma_mat(const py::array_t<double, py::array::c_style | py::array::forcecast>& arr) {
  py::buffer_info buf = arr.request();
  if (buf.ndim != 2) {
    throw std::invalid_argument("yxmat must be 2-D");
  }
  auto rows = static_cast<arma::uword>(buf.shape[0]);
  auto cols = static_cast<arma::uword>(buf.shape[1]);
  arma::mat m(rows, cols);
  const double* src = static_cast<const double*>(buf.ptr);
  for (arma::uword i = 0; i < rows; ++i) {
    for (arma::uword j = 0; j < cols; ++j) {
      m(i, j) = src[i * cols + j];
    }
  }
  return m;
}

py::array_t<double> to_numpy(const arma::vec& v) {
  py::array_t<double> out(v.n_elem);
  std::memcpy(out.request().ptr, v.memptr(), v.n_elem * sizeof(double));
  return out;
}

// Column-major arma::mat -> C-ordered (rows, cols) numpy array.
py::array_t<double> to_numpy(const arma::mat& m) {
  py::array_t<double> out({m.n_rows, m.n_cols});
  auto o = out.mutable_unchecked<2>();
  for (arma::uword i = 0; i < m.n_rows; ++i)
    for (arma::uword j = 0; j < m.n_cols; ++j) o(i, j) = m(i, j);
  return out;
}

using InArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

arma::vec to_arma_vec(const InArray& arr) {
  py::buffer_info buf = arr.request();
  if (buf.ndim != 1) {
    throw std::invalid_argument("expected a 1-D array");
  }
  arma::vec v(static_cast<arma::uword>(buf.shape[0]));
  std::memcpy(v.memptr(), buf.ptr, v.n_elem * sizeof(double));
  return v;
}

// The simulation loops of exubercore/sim.hpp. Each returns one column per
// replication; the GIL is released while the threads run.
py::array_t<double> sim_mc(int n, int min_win, int nrep, int lag, std::uint64_t seed,
                           int nthreads) {
  arma::mat out;
  {
    py::gil_scoped_release release;
    out = exubercore::radf_mc(n, min_win, nrep, lag, seed, nthreads);
  }
  return to_numpy(out);
}

py::array_t<double> sim_wb(InArray y, int min_win, int nboot, int dist, std::uint64_t seed,
                           int nthreads) {
  const arma::vec yv = to_arma_vec(y);
  arma::mat out;
  {
    py::gil_scoped_release release;
    out = exubercore::radf_wb(yv, min_win, nboot, dist, seed, nthreads);
  }
  return to_numpy(out);
}

py::array_t<double> sim_wb_ps(InArray y, InArray phi, InArray eps, int tb, int min_win, int lag,
                              int nboot, std::uint64_t seed, int nthreads) {
  const arma::vec yv = to_arma_vec(y), phiv = to_arma_vec(phi), epsv = to_arma_vec(eps);
  arma::mat out;
  {
    py::gil_scoped_release release;
    out = exubercore::radf_wb_ps(yv, phiv, epsv, tb, min_win, lag, nboot, seed, nthreads);
  }
  return to_numpy(out);
}

py::array_t<double> sim_sb(InArray y, InArray res, InArray coef, InArray init, int min_win,
                           int lag, int nboot, std::uint64_t seed, int nthreads, bool center) {
  const arma::mat ym = to_arma_mat(y), resm = to_arma_mat(res), coefm = to_arma_mat(coef),
                  initm = to_arma_mat(init);
  arma::mat out;
  {
    py::gil_scoped_release release;
    out = exubercore::radf_sb(ym, resm, coefm, initm, min_win, lag, nboot, seed, nthreads,
                              center);
  }
  return to_numpy(out);
}

py::array_t<double> sim_gls_mc(int n, int min_win, int nrep, int transform,
                               std::uint64_t seed, int nthreads) {
  arma::mat out;
  {
    py::gil_scoped_release release;
    out = exubercore::radf_gls_mc(n, min_win, nrep, transform, seed, nthreads);
  }
  return to_numpy(out);
}

py::array_t<double> radf_gls(InArray y, int min_win) {
  const arma::vec yv = to_arma_vec(y);
  arma::vec out;
  {
    py::gil_scoped_release release;
    out = exubercore::radf_gls(yv, min_win);
  }
  return to_numpy(out);
}

py::array_t<double> radf_wls(InArray y, InArray sigma2, int min_win) {
  const arma::vec yv = to_arma_vec(y), sv = to_arma_vec(sigma2);
  arma::vec out;
  {
    py::gil_scoped_release release;
    out = exubercore::radf_wls(yv, sv, min_win);
  }
  return to_numpy(out);
}

py::array_t<double> sim_wb_wls(InArray y, InArray sigma2, int min_win, int nboot,
                               bool with_sadf, std::uint64_t seed, int nthreads) {
  const arma::vec yv = to_arma_vec(y), sv = to_arma_vec(sigma2);
  arma::mat out;
  {
    py::gil_scoped_release release;
    out = exubercore::radf_wb_wls(yv, sv, min_win, nboot, with_sadf, seed, nthreads);
  }
  return to_numpy(out);
}

py::array_t<double> sim_common_mc(int n, int N, int min_win, int nrep, std::uint64_t seed,
                                  int nthreads) {
  arma::mat out;
  {
    py::gil_scoped_release release;
    out = exubercore::radf_common_mc(n, N, min_win, nrep, seed, nthreads);
  }
  return to_numpy(out);
}

py::array_t<double> sim_quantile_boundary(int n, int min_win, int nrep, InArray delta,
                                          bool qpsy, std::uint64_t seed, int nthreads) {
  const arma::vec dv = to_arma_vec(delta);
  arma::mat out;
  {
    py::gil_scoped_release release;
    out = exubercore::quantile_boundary_mc(n, min_win, nrep, dv, qpsy, seed, nthreads);
  }
  return to_numpy(out);
}

py::array_t<double> quantile_stat_path(InArray y, double tau, int min_win, bool qpsy,
                                       int nthreads) {
  const arma::vec yv = to_arma_vec(y);
  arma::vec out;
  {
    py::gil_scoped_release release;
    out = exubercore::quantile_stat_path(yv, tau, min_win, qpsy, nthreads);
  }
  return to_numpy(out);
}

py::array_t<double> sim_quantile_boot(InArray y, double tau, int min_win, int nboot, bool qpsy,
                                      std::uint64_t seed, int nthreads) {
  const arma::vec yv = to_arma_vec(y);
  arma::vec out;
  {
    py::gil_scoped_release release;
    out = exubercore::quantile_boundary_boot(yv, tau, min_win, nboot, qpsy, seed, nthreads);
  }
  return to_numpy(out);
}

py::array_t<double> radf_stat(py::array_t<double, py::array::c_style | py::array::forcecast> yxmat,
                               int min_win, int lag) {
  arma::mat m = to_arma_mat(yxmat);

  arma::vec result;
  {
    py::gil_scoped_release release;
    result = exubercore::radf(m, min_win, lag);
  }
  return to_numpy(result);
}

} // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "pyexuber native extension: thin pybind11 bindings over exubercore";
  m.def("radf_stat", &radf_stat, py::arg("yxmat"), py::arg("min_win"), py::arg("lag") = 0,
        "Recursive least-squares ADF/SADF/GSADF/BSADF statistic vector.\n\n"
        "yxmat: column 0 is the dependent variable (levels), remaining\n"
        "columns are regressors, as produced by pyexuber._unroot(). Throws\n"
        "ValueError (from exubercore's std::invalid_argument) on a bad\n"
        "min_win/lag/shape combination.");
  m.def("sim_mc", &sim_mc, py::arg("n"), py::arg("min_win"), py::arg("nrep"), py::arg("lag"),
        py::arg("seed"), py::arg("nthreads"),
        "radf() statistics of nrep driftless random walks, one column each.");
  m.def("sim_wb", &sim_wb, py::arg("y"), py::arg("min_win"), py::arg("nboot"), py::arg("dist"),
        py::arg("seed"), py::arg("nthreads"),
        "Wild bootstrap of Harvey et al. (2016); dist 0 normal, 1 Rademacher, 2 Hafner.");
  m.def("sim_wb_ps", &sim_wb_ps, py::arg("y"), py::arg("phi"), py::arg("eps"), py::arg("tb"),
        py::arg("min_win"), py::arg("lag"), py::arg("nboot"), py::arg("seed"),
        py::arg("nthreads"), "Wild bootstrap of Phillips & Shi (2020), eq. 19.");
  m.def("sim_sb", &sim_sb, py::arg("y"), py::arg("res"), py::arg("coef"), py::arg("init"),
        py::arg("min_win"), py::arg("lag"), py::arg("nboot"), py::arg("seed"),
        py::arg("nthreads"), py::arg("center") = true, "Panel sieve bootstrap of Pavlidis et al. (2016): panel BSADF.");
  m.def("radf_gls", &radf_gls, py::arg("y"), py::arg("min_win"),
        "No-intercept recursive DF statistics of a levels series, in radf()'s layout.");
  m.def("sim_gls_mc", &sim_gls_mc, py::arg("n"), py::arg("min_win"), py::arg("nrep"),
        py::arg("transform"), py::arg("seed"), py::arg("nthreads"),
        "radf_gls() of nrep random walks; transform 0 none, 1 signs, 2 demeaned signs.");
  m.def("radf_wls", &radf_wls, py::arg("y"), py::arg("sigma2"), py::arg("min_win"),
        "WLS (1/sigma2-weighted) no-intercept recursive DF statistics, in radf()'s layout.");
  m.def("sim_wb_wls", &sim_wb_wls, py::arg("y"), py::arg("sigma2"), py::arg("min_win"),
        py::arg("nboot"), py::arg("with_sadf"), py::arg("seed"), py::arg("nthreads"),
        "radf_wls() on the wild-bootstrap paths of sim_wb(dist = 0); with_sadf adds radf()'s SADF.");
  m.def("sim_common_mc", &sim_common_mc, py::arg("n"), py::arg("N"), py::arg("min_win"),
        py::arg("nrep"), py::arg("seed"), py::arg("nthreads"),
        "radf() on the first principal component of N independent random walks.");
  m.def("sim_quantile_boundary", &sim_quantile_boundary, py::arg("n"), py::arg("min_win"),
        py::arg("nrep"), py::arg("delta"), py::arg("qpsy"), py::arg("seed"), py::arg("nthreads"),
        "Null path suprema of delta*Q + sqrt(1 - delta^2)*Z, one row per delta.");
  m.def("quantile_stat_path", &quantile_stat_path, py::arg("y"), py::arg("tau"),
        py::arg("min_win"), py::arg("qpsy"), py::arg("nthreads"),
        "QPWY or QPSY statistic path of Wu, Shi & Wu (2025), n - min_win entries.");
  m.def("sim_quantile_boot", &sim_quantile_boot, py::arg("y"), py::arg("tau"),
        py::arg("min_win"), py::arg("nboot"), py::arg("qpsy"), py::arg("seed"),
        py::arg("nthreads"), "Largest QPWY or QPSY statistic of each bootstrap path.");
}
