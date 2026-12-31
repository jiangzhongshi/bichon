#include "inversion_check.hpp"

#include <spdlog/fmt/ostr.h>
#include <spdlog/spdlog.h>

#include <Eigen/Dense>
#include <algorithm>
#include <mutex>
#include <shared_mutex>
#include <tuple>

#include "bernstein_eval.hpp"
#include "curve_utils.hpp"
inline const RowMati sub_tetras =
    (RowMati(8, 4) << 3, 6, 9, 8, 0, 4, 5, 6, 1, 4, 8, 7, 2, 5, 7, 9, 4, 5, 6,
     8, 5, 6, 8, 9, 4, 5, 8, 7, 5, 7, 9, 8)
        .finished();

inline const RowMati sub_verts = (RowMati(10, 2) << 0, 0, 1, 1, 2, 2, 3, 3, 0,
                                  1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3)
                                     .finished();

bool prism::curve::tetrahedron_recursive_positive_check(
    const Eigen::VectorXd& input_cp, const RowMatd& bern_from_lag,
    const Eigen::MatrixX4i& short_codecs) {
  // Exact collapse of the original BFS subdivision. In the original code
  // the level sentinel returned false at max_level before checking for an
  // empty queue, so depth-2 nodes could never produce acceptance: the
  // predicate was exactly
  //   lag_root > 0 AND (bern_root > 0 OR all 8 children have
  //                      lag_child > 0 AND bern_child > 0).
  // This version computes that directly: no queue, no duplicate root
  // Bernstein matvec (bern_cp at the root was inp_bern), and the 8
  // subdivision basis matrices (geometry-independent) are cached.
  if (input_cp.minCoeff() <= 0) return false;
  Eigen::VectorXd inp_bern = bern_from_lag * input_cp;
  if (inp_bern.minCoeff() > 0) return true;

  const int order = short_codecs(0, 0);
  // Cache keyed by full codec content (thread_local: parallel_for callers).
  thread_local Eigen::MatrixX4i cached_codecs;
  thread_local std::array<RowMatd, 8> cached_basis;
  if (cached_codecs.rows() != short_codecs.rows() ||
      cached_codecs != short_codecs) {
    RowMatd std_vert_pos(4, 3);
    std_vert_pos << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
    RowMatd sub_verts_pos(10, 3);
    for (int i = 0; i < sub_verts.rows(); i++) {
      sub_verts_pos.row(i) = (std_vert_pos.row(sub_verts(i, 0)) +
                              std_vert_pos.row(sub_verts(i, 1))) /
                             2;
    }
    for (int ti = 0; ti < 8; ti++) {
      auto t = sub_tetras.row(ti);
      RowMatd sub_tet_verts(4, 3);
      for (int j = 0; j < 4; j++)
        sub_tet_verts.row(j) = sub_verts_pos.row(t[j]);
      RowMatd sub_params = short_codecs.cast<double>() * sub_tet_verts / order;
      cached_basis[ti] =
          prism::curve::evaluate_bernstein(sub_params.col(0), sub_params.col(1),
                                           sub_params.col(2), short_codecs)
              .matrix();
    }
    cached_codecs = short_codecs;
  }
  for (int ti = 0; ti < 8; ti++) {
    Eigen::VectorXd child_lag = cached_basis[ti] * inp_bern;
    if (child_lag.minCoeff() <= 0) return false;
    Eigen::VectorXd child_bern = bern_from_lag * child_lag;
    if (child_bern.minCoeff() <= 0) return false;
  }
  return true;
}

bool prism::curve::tetrahedron_inversion_check(const RowMatd& cp) {
  auto& helper = prism::curve::magic_matrices();
  return tetrahedron_inversion_check(cp, helper.volume_data.vol_codec,
                                     helper.volume_data.vol_jac_codec,
                                     helper.volume_data.vol_bern_from_lagr,
                                     helper.volume_data.vol_jac_bern_from_lagr);
}

bool prism::curve::tetrahedron_inversion_check(
    const RowMatd& cp, const Eigen::Matrix<int, -1, 4>& codecs_o4,
    const Eigen::MatrixX4i & codecs_o9,
    const RowMatd& bern_from_lagr_o4, const RowMatd& bern_from_lagr_o9) {
  // ANCHOR: this function is 50% of the profile bottleneck.
  int order = codecs_o4(0, 0);
  int high_order = codecs_o9(0, 0);
  assert(high_order == (order - 1) * 3);
  auto& helper = prism::curve::magic_matrices();
  auto& inversion_helper = helper.inversion_helper;
  auto compute_checker = [&]() {
    // 3v x 35b x 220s
    auto derivs = prism::curve::evaluate_bernstein_derivative(
        codecs_o9.col(1).cast<double>() / high_order,
        codecs_o9.col(2).cast<double>() / high_order,
        codecs_o9.col(3).cast<double>() / high_order, codecs_o4);
    std::array<RowMatd, 3> checker;
    for (auto k = 0; k < 3; k++)
      checker[k] = derivs[k].matrix().transpose();
    return checker;
  };
  // This check runs inside igl::parallel_for. Hold a shared lock while
  // reading the cached checker; fill it under a unique lock on a miss.
  std::array<RowMatd, 3> local_checker;
  const std::array<RowMatd, 3>* checker_ptr = nullptr;
  std::shared_lock<std::shared_mutex> read_lock(inversion_helper.mutex);
  if (inversion_helper.cache == high_order) {
    checker_ptr = &inversion_helper.bernstein_derivatives_checker;
  } else {
    read_lock.unlock();
    {
      std::unique_lock<std::shared_mutex> write_lock(inversion_helper.mutex);
      if (inversion_helper.cache != high_order) {
        inversion_helper.bernstein_derivatives_checker = compute_checker();
        inversion_helper.cache = high_order;
      }
    }
    read_lock.lock();
    if (inversion_helper.cache == high_order) {
      checker_ptr = &inversion_helper.bernstein_derivatives_checker;
    } else {
      // A concurrent call for a different order refilled the cache;
      // use a private copy rather than the wrong order's checker.
      local_checker = compute_checker();
      checker_ptr = &local_checker;
    }
  }
  auto& r1 = *checker_ptr;

  RowMatd b_cp = bern_from_lagr_o4 * cp;
  // 3v x 220s x 3d
  std::array<RowMatd, 3> var_dim_sample;
  for (int k = 0; k < 3; k++) var_dim_sample[k] = r1[k] * b_cp;
  Eigen::VectorXd lagr(codecs_o9.rows());
  for (int i = 0; i < codecs_o9.rows(); i++) {
    Eigen::Matrix3d temp;
    for (int j = 0; j < 3; j++) temp.row(j) = var_dim_sample[j].row(i);
    lagr[i] = temp(0, 0) * (temp(1, 1) * temp(2, 2) - temp(1, 2) * temp(2, 1)) -
              temp(0, 1) * (temp(1, 0) * temp(2, 2) - temp(1, 2) * temp(2, 0)) +
              temp(0, 2) * (temp(1, 0) * temp(2, 1) - temp(1, 1) * temp(2, 0));
    if (lagr[i] <= 0) return false;  // actual nonpositive Jacobian det
  }
  return prism::curve::tetrahedron_recursive_positive_check(
      lagr, bern_from_lagr_o9, codecs_o9);
}