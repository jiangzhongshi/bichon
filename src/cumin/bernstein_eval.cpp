#include "bernstein_eval.hpp"

#include <spdlog/fmt/ostr.h>
#include <spdlog/spdlog.h>

#include <limits>
#include <stdexcept>

#include "curve_common.hpp"

// Factorials are exact in 64-bit only up to 20!; reject anything beyond
// (and negative orders/codec entries) instead of overflowing silently.
constexpr int kMaxBernsteinOrder = 20;

// Validate codecs and return their common order (row sum). Every entry must
// lie in [0, order] so stored_powers[c] indexing is always in bounds.
int validate_codecs(const RowMati& short_codecs, int expected_cols) {
  if (short_codecs.rows() == 0 || short_codecs.cols() == 0 ||
      (expected_cols > 0 && short_codecs.cols() != expected_cols))
    throw std::invalid_argument("bernstein codecs shape");
  int order = short_codecs.row(0).sum();
  if (order < 0 || order > kMaxBernsteinOrder)
    throw std::invalid_argument("bernstein order out of range");
  for (int i = 0; i < short_codecs.rows(); i++) {
    if (short_codecs.row(i).sum() != order)
      throw std::invalid_argument("bernstein codec row sum mismatch");
    for (int j = 0; j < short_codecs.cols(); j++)
      if (short_codecs(i, j) < 0 || short_codecs(i, j) > order)
        throw std::invalid_argument("bernstein codec entry out of range");
  }
  return order;
}

auto factorial = [](int n) {
  if (n < 0 || n > kMaxBernsteinOrder)
    throw std::invalid_argument("bernstein factorial order out of range");
  auto res = 1UL;
  for (int i = 1; i <= n; i++) {
    res *= i;
  }
  return res;
};

std::vector<int> multinomial_gen(int order, const RowMati& short_codecs) {
  std::vector<int> multinomial;
  auto faco = factorial(order);
  for (int i = 0; i < short_codecs.rows(); i++) {
    auto r = faco;
    for (int j = 0; j < short_codecs.cols(); j++) {
      r /= factorial(short_codecs(i, j));
    }
    if (r > unsigned(std::numeric_limits<int>::max()))
      throw std::invalid_argument("bernstein multinomial overflow");
    multinomial.emplace_back(int(r));
  }
  return std::move(multinomial);
};

std::vector<Eigen::ArrayX4d> precompute_powers(int order, const Eigen::VectorXd& X, const Eigen::VectorXd& Y, const Eigen::VectorXd& Z) {
  if (order < 0 || order > kMaxBernsteinOrder)
    throw std::invalid_argument("bernstein order out of range");
  if (X.size() != Y.size() || X.size() != Z.size())
    throw std::invalid_argument("bernstein sample size mismatch");
  std::vector<Eigen::ArrayX4d> stored_powers(order + 1);
  stored_powers[0] = Eigen::ArrayX4d::Ones(X.size(), 4);
  if (order >= 1) {  // order == 0 has no stored_powers[1]
    stored_powers[1] = Eigen::ArrayX4d::Ones(X.size(), 4);
    stored_powers[1].col(0) -= (X + Y + Z).array();
    stored_powers[1].col(1) = X;
    stored_powers[1].col(2) = Y;
    stored_powers[1].col(3) = Z;
  }
  for (int i = 2; i < order + 1; i++) {
    stored_powers[i] = stored_powers[i - 1] * stored_powers[1];
  }
  return std::move(stored_powers);
}

Eigen::ArrayXXd prism::curve::evaluate_bernstein(const Eigen::VectorXd& X,
                                                 const Eigen::VectorXd& Y,
                                                 const Eigen::VectorXd& Z,
                                                 const RowMati& short_codecs) {
  if (short_codecs.cols() != 4 && short_codecs.cols() != 3)
    throw std::invalid_argument("use the fixed length version of codec");
  int order = validate_codecs(short_codecs, 0);
  auto multinomial = multinomial_gen(order, short_codecs);

  auto stored_powers = precompute_powers(order, X, Y, Z);

  Eigen::ArrayXXd res(X.size(), multinomial.size());
  for (auto ci = 0; ci < multinomial.size(); ci++) {
    auto cod = short_codecs.row(ci);
    res.col(ci) = Eigen::ArrayXd::Constant(X.size(), multinomial[ci]);
    for (auto i = 0; i < cod.size(); i++) {
      auto c = cod[i];
      res.col(ci) *= stored_powers[c].col(i);
    }
  }
  return res;
}

std::array<Eigen::ArrayXXd,3> prism::curve::evaluate_bernstein_derivative(
    const Eigen::VectorXd& X, const Eigen::VectorXd& Y,
    const Eigen::VectorXd& Z, const RowMati& short_codecs) {
  int order = validate_codecs(short_codecs, 4);
  auto multinomial = multinomial_gen(order, short_codecs);

  auto stored_powers = precompute_powers(order, X, Y, Z);

  std::array<Eigen::ArrayXXd, 3> dxdydz;
  double debug_sum = 0;
  for (auto d = 0; d < 3; d++) {
    dxdydz[d].resize(multinomial.size(), X.size());
    for (auto ci = 0; ci < multinomial.size(); ci++) {
      auto mn = multinomial[ci];
      auto cod = short_codecs.row(ci);
      Eigen::ArrayXd part1 = Eigen::ArrayXd::Ones(X.size()) * cod[d + 1];
      for (auto i = 0; i < short_codecs.cols(); i++) {
        auto e = cod[i];
        if (i != d + 1) {  // normal powers
          part1 *= stored_powers[e].col(i);
        } else if (e == 0) {
          part1 *= 0;
        } else {  // when d+1 == i and e != 0
          part1 *= stored_powers[e - 1].col(i);
        }
      }  // dx part
      if (cod[0] != 0) {
        auto e0 = cod[0];
        Eigen::ArrayXd part2 = e0 * stored_powers[e0 - 1].col(0);
        for (int i = 1; i < cod.size(); i++)
          part2 *= stored_powers[cod[i]].col(i);

        part1 -= part2;
      }  // dw part
      debug_sum += part1.square().sum();
      dxdydz[d].row(ci) = multinomial[ci] * part1;
    }  // over all basis
  }    // over all variables (dx,dy,dz)
  return std::move(dxdydz);
}