#include "map_distortion.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <limits>
double prism::energy::map_max_distortion(const Vec3d& ez,  // pillar
                                         const std::array<Vec3d, 3>& source_tri,
                                         const std::array<Vec3d, 3>& target_tri,
                                         DistortionType qt) {
  Vec3d r01 = source_tri[1] - source_tri[0];
  Vec3d source_N = r01.cross(source_tri[2] - source_tri[0]);
  if (!(r01.norm() > 0) || !(source_N.norm() > 0))
    return std::numeric_limits<double>::infinity();
  source_N = source_N.stableNormalized();
  Vec3d r02 = source_N.cross(r01);
  r01.normalize();
  if (!(r02.norm() > 0)) return std::numeric_limits<double>::infinity();
  r02.normalize();

  Vec3d tN =
      (target_tri[1] - target_tri[0]).cross(target_tri[2] - target_tri[0]);
  if (!(tN.norm() > 0)) return std::numeric_limits<double>::infinity();
  tN.normalize();

  // !(x > 0) rejects NaN as well as non-positive values; a plain <= test
  // would let NaN through as "within bound".
  const double ez_dot_tN = ez.dot(tN);
  if (!(ez_dot_tN > 0))
    return std::numeric_limits<double>::infinity();
  Vec3d d01 = r01 - r01.dot(tN) / ez_dot_tN * ez;
  Vec3d d02 = r02 - r02.dot(tN) / ez_dot_tN * ez;

  double det = tN.dot(d01.cross(d02));
  if (!(det > 0)) return std::numeric_limits<double>::infinity();
  double frobsq = d01.cwiseAbs2().sum() + d02.cwiseAbs2().sum();
  if (qt == DistortionType::SYMMETRIC_DIRICHLET)
    return frobsq * (1 + 1 / (det * det));
  else
    return -1;
}

double prism::energy::map_max_cos_angle(const Vec3d& ez,  // pillar
                                    const std::array<Vec3d, 3>& target_tri) {
  Vec3d tN =
      (target_tri[1] - target_tri[0]).cross(target_tri[2] - target_tri[0]);
  const double denom = ez.norm() * tN.norm();
  // Degenerate pillar/target: report worst-possible cosine so callers'
  // `distortion < bound` rejection fires instead of comparing against NaN.
  if (!(denom > 0)) return -std::numeric_limits<double>::infinity();
  return ez.dot(tN) / denom;
}