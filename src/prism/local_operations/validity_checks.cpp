#include "validity_checks.hpp"

#include <geogram/numerics/predicates.h>
#include <igl/Timer.h>
#include <igl/euler_characteristic.h>
#include <igl/parallel_for.h>
#include <igl/remove_unreferenced.h>
#include <igl/volume.h>
#include <spdlog/fmt/bundled/ranges.h>
#include <spdlog/fmt/ostr.h>
#include <spdlog/spdlog.h>

#include <highfive/H5Easy.hpp>
#include <limits>
#include <stdexcept>
#include <prism/predicates/inside_octahedron.hpp>
#include <prism/predicates/triangle_triangle_intersection.hpp>
#include <queue>
#include <vector>

#include "../energy/map_distortion.hpp"
#include "../energy/prism_quality.hpp"
#include "../geogram/AABB.hpp"
#include "../predicates/inside_prism_tetra.hpp"
#include "../predicates/positive_prism_volume_12.hpp"
#include "../spatial-hash/AABB_hash.hpp"
#include "local_mesh_edit.hpp"
#include "prism/PrismCage.hpp"
#include "prism/polyshell_utils.hpp"
#include "remesh_pass.hpp"

namespace prism::local_validity {

constexpr auto quality_on_tris = [](const auto &base, const auto &mid,
                                    const auto &top, const auto &moved_tris) {
  double quality = 0;

  for (auto [v0, v1, v2] : moved_tris) {
    auto q = prism::energy::triangle_quality({mid[v0], mid[v1], mid[v2]});
    quality += q;
  }
  return quality;
};

double max_quality_on_tris(const std::vector<Vec3d> &base,
                           const std::vector<Vec3d> &mid,
                           const std::vector<Vec3d> &top,
                           const std::vector<Vec3i> &moved_tris) {
  double quality = 0;

  for (auto [v0, v1, v2] : moved_tris) {
    // auto q = prism::energy::prism_full_quality(
    //              {base[v0], base[v1], base[v2], mid[v0], mid[v1], mid[v2]}) +
    //          prism::energy::prism_full_quality(
    //              {mid[v0], mid[v1], mid[v2], top[v0], top[v1], top[v2]});
    auto q = prism::energy::triangle_quality({mid[v0], mid[v1], mid[v2]});
    if (std::isnan(q))
      return std::numeric_limits<double>::infinity();
    quality = std::max(quality, q);
  }
  return quality;
}

bool dynamic_intersect_check(
    const std::vector<Vec3d> &base, const std::vector<Vec3i> &F,
    const std::vector<int>
        &vec_removed, // proposed removal face_id to be ignored in the test.
    const std::vector<Vec3i> &tris, // proposed addition triangles
    const prism::HashGrid &grid) {
  spdlog::trace("In DIC 2x{}", tris.size());
  std::vector<int> removed(vec_removed.begin(), vec_removed.end());
  std::sort(removed.begin(), removed.end());
  removed.erase(std::unique(removed.begin(), removed.end()), removed.end());
  // Two triangles sharing >= 2 vertices are adjacent (or identical) and
  // are skipped. Sharing exactly one vertex does NOT make them safe:
  // they can still overlap away from that vertex. For that case use the
  // reduced test (same as spatial-hash self_intersections and geogram
  // AABB::self_intersections): the edge opposite the shared vertex of
  // each triangle against the other triangle.
  constexpr auto intersection = [](const auto &V, const auto &Fc,
                                   const auto &f) {
    int shared = 0, s0 = -1, s1 = -1;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++)
        if (Fc[i] == f[j]) {
          shared++;
          s0 = i;
          s1 = j;
        }
    if (shared >= 2) return false;
    auto &[p0, p1, p2] = Fc;
    auto &[q0, q1, q2] = f;
    if (shared == 0)
      return prism::predicates::triangle_triangle_overlap(
          {V[p0], V[p1], V[p2]}, {V[q0], V[q1], V[q2]});
    std::array<Vec3d, 3> tri0{V[p0], V[p1], V[p2]};
    std::array<Vec3d, 3> tri1{V[q0], V[q1], V[q2]};
    std::swap(tri0[0], tri0[s0]);
    std::swap(tri1[0], tri1[s1]);
    return prism::predicates::segment_triangle_overlap({tri0[1], tri0[2]},
                                                       tri1) ||
           prism::predicates::segment_triangle_overlap({tri1[1], tri1[2]},
                                                       tri0);
  };
  igl::Timer timer;
  timer.start();
  for (int i = 0; i < tris.size(); i++) {
    for (int j = i + 1; j < tris.size(); j++) {
      if (intersection(base, tris[i], tris[j])) return false;
    }
  }
  for (auto f : tris) {
    RowMat3d local;
    for (auto k : {0, 1, 2})
      local.row(k) = base[f[k]];
    std::set<int> candidates;
    grid.query(local.colwise().minCoeff(), local.colwise().maxCoeff(),
               candidates);
    Vec3d fmin = local.colwise().minCoeff(), fmax = local.colwise().maxCoeff();
    bool any_candidate = false;
    for (auto c : candidates) { // candidate faces to test.
      if (std::binary_search(removed.begin(), removed.end(), c)) continue;
      any_candidate = true;
      // AABB prune (exact): disjoint boxes cannot intersect.
      Vec3d cmin = base[F[c][0]], cmax = base[F[c][0]];
      for (int k = 1; k < 3; k++) {
        cmin = cmin.cwiseMin(base[F[c][k]]);
        cmax = cmax.cwiseMax(base[F[c][k]]);
      }
      if ((cmax.array() < fmin.array()).any() ||
          (cmin.array() > fmax.array()).any())
        continue;
      if (intersection(base, F[c], f)) return false;
    }
    if (!any_candidate) {
      spdlog::trace("f {}", f);
      spdlog::trace("cand {}", candidates);
      spdlog::trace("removed {}", removed);
      // when the check is always one ring, this should be an unreachable
      // branch. but when the check is large, then this is possible if the shell
      // of interest is an interior triangle of the patch. And in this case,
      // check intersection (quadratic/2) inside the patch.
      spdlog::trace(
          "Empty candidate for spatial hash: this should not happen unless the "
          "triangle is isolated from its neighbor.");
    }
  }
  auto elapsed = timer.getElapsedTimeInMicroSec();
  spdlog::trace("DIC true {}", elapsed);
  return true; // safe operation, no intersection
}

bool prism_positivity_with_numerical(const std::array<Vec3d, 6> &verts,
                                     const std::array<bool, 3> &constrained) {
  auto matV = Eigen::Map<const RowMatd>(verts[0].data(), 6, 3);
  for (int p = 0; p < 3; p++) {
    if (constrained[p])
      continue;
    Eigen::VectorXd vol_index;
    igl::volume(matV,
                Eigen::Map<const RowMati>(TWELVE_TETRAS[4 * p].data(), 4, 4),
                vol_index);
    if (vol_index.minCoeff() <= 0) {
      spdlog::trace(vol_index.format(Eigen::IOFormat(Eigen::FullPrecision)));
      return false;
    }
  }
  return prism::predicates::positive_prism_volume(verts, constrained);
};

bool volume_check(const std::vector<Vec3d> &base, const std::vector<Vec3d> &mid,
                  const std::vector<Vec3d> &top, const std::vector<Vec3i> &tris,
                  int num_cons) {
  //
  spdlog::trace("In VC");
  igl::Timer timer;
  timer.start();
  auto checker = [](const std::array<Vec3d, 6> &a,
                    const std::array<bool, 3> &c) {
    return prism::predicates::positive_prism_volume(a, c);
  // return prism::predicates::positive_nonlinear_prism(a,c);
  };
  for (auto [v0, v1, v2] : tris) {
    // auto checker = [tc = (v1 > v2 ? TETRA_SPLIT_A : TETRA_SPLIT_B)](
    //                    const std::array<Vec3d, 6> &verts,
    //                    const std::array<bool, 3> &constrained) {
    //   for (auto &tet : tc) {
    //     if (GEO::PCK::orient_3d(verts[tet[0]].data(), verts[tet[1]].data(),
    //                             verts[tet[2]].data(),
    //                             verts[tet[3]].data()) <= 0) {
    //       // spdlog::trace("t {}", tet);
    //       return false;
    //     }
    //   }
    //   return true;
    // };
    std::array<bool, 3> cons_flag{v0 < num_cons, v1 < num_cons, v2 < num_cons};
    // spdlog::trace("VC: BM");
    if (!checker({base[v0], base[v1], base[v2], mid[v0], mid[v1], mid[v2]},
                 cons_flag))
      return false;
    // spdlog::trace("VC: MT");
    if (!checker({mid[v0], mid[v1], mid[v2], top[v0], top[v1], top[v2]},
                 cons_flag))
      return false;
  }
  auto elapsed = timer.getElapsedTimeInMicroSec();
  spdlog::trace("VC true {}", elapsed);
  return true;
}

bool volume_check(const std::vector<Vec3d> &base, const std::vector<Vec3d> &top,
                  const std::vector<Vec3i> &tris, int num_cons) {
  //
  spdlog::trace("In VC");
  igl::Timer timer;
  timer.start();
  for (auto [v0, v1, v2] : tris) {
    std::array<bool, 3> cons_flag{v0 < num_cons, v1 < num_cons, v2 < num_cons};
    if (!prism::predicates::positive_prism_volume(
            {base[v0], base[v1], base[v2], top[v0], top[v1], top[v2]},
            cons_flag))
      return false;
  }
  auto elapsed = timer.getElapsedTimeInMicroSec();
  spdlog::trace("VC true {}", elapsed);
  return true;
}

bool intersect_check(const std::vector<Vec3d> &base,
                     const std::vector<Vec3d> &top,
                     const std::vector<Vec3i> &tris,
                     const prism::geogram::AABB &tree) {
  spdlog::trace("In IC 2x{}", tris.size());
  igl::Timer timer;
  timer.start();
  for (auto [v0, v1, v2] : tris) {
    if (tree.intersects_triangle({base[v0], base[v1], base[v2]},
                                 v0 < tree.num_freeze)) {
      spdlog::trace("base {} {} {}", v0, v1, v2);
      return false;
    }
    if (tree.intersects_triangle({top[v0], top[v1], top[v2]},
                                 v0 < tree.num_freeze)) {
      spdlog::trace("top {} {} {}", v0, v1, v2);
      return false;
    }
  }
  auto elapsed = timer.getElapsedTimeInMicroSec();
  spdlog::trace("IC true {}", elapsed);
  return true;
}

// this is a distort check, without nonlinear business, just plain old three
// tetra.
std::optional<std::vector<std::set<int>>> distort_check_trip(
    const std::vector<Vec3d> &base,
    const std::vector<Vec3d> &mid, // placed new verts
    const std::vector<Vec3d> &top, const std::vector<Vec3i> &tris,
    const std::set<int> &combined_trackee, // indices to ref.F tracked
    const RowMatd &refV, const RowMati &refF, double distortion_bound,
    int num_freeze, bool bundled_intersection) {
  // NormalCheck
  spdlog::trace("In NC ct#{}, tris{}", combined_trackee.size(), tris.size());
  igl::Timer timer;
  timer.start();
  assert(base.size() == top.size());
  assert(base.size() == mid.size());
  std::vector<std::set<int>> distributed_refs(tris.size());
  for (int i = 0; i < tris.size(); i++) {
    auto [v0, v1, v2] = tris[i];
    std::array<Vec3d, 3> base_vert{base[v0], base[v1], base[v2]};
    std::array<Vec3d, 3> mid_vert{mid[v0], mid[v1], mid[v2]};
    std::array<Vec3d, 3> top_vert{top[v0], top[v1], top[v2]};
    Vec3d prism_min = base_vert[0], prism_max = base_vert[0];
    for (auto &vv : base_vert) { prism_min = prism_min.cwiseMin(vv); prism_max = prism_max.cwiseMax(vv); }
    for (auto &vv : mid_vert) { prism_min = prism_min.cwiseMin(vv); prism_max = prism_max.cwiseMax(vv); }
    for (auto &vv : top_vert) { prism_min = prism_min.cwiseMin(vv); prism_max = prism_max.cwiseMax(vv); }
    spdlog::trace("checking tris{}: {}-{}-{}", i, v0, v1, v2);
    auto oct_type_bot = (v1 > v2);
    auto oct_type_top = (v1 > v2);
    for (auto t : combined_trackee) { // for every tracked original triangle.
      std::array<Vec3d, 3> ref_tri = {
          refV.row(refF(t, 0)), refV.row(refF(t, 1)), refV.row(refF(t, 2))};
      // AABB prune (exact): disjoint boxes cannot intersect the prism,
      // skip the octahedron/tripletetra predicates for far trackees.
      {
        Vec3d rmin = ref_tri[0].cwiseMin(ref_tri[1]).cwiseMin(ref_tri[2]);
        Vec3d rmax = ref_tri[0].cwiseMax(ref_tri[1]).cwiseMax(ref_tri[2]);
        if ((rmax.array() < prism_min.array()).any() ||
            (rmin.array() > prism_max.array()).any())
          continue;
      }
      bool intersected_prism = false;
      auto ri = [&mid_vert, &ref_tri]() {
        for (int ri = 0; ri < 3; ri++)
          for (int si = 0; si < 3; si++)
            if (mid_vert[si] == ref_tri[ri])
              return ri;
        return -1;
      }();
      if (ri != -1) {
        spdlog::trace("ri {}", ri);
        std::swap(ref_tri[0], ref_tri[ri]);
        intersected_prism = prism::pointless_triangle_intersect_tripletetra(
                                base_vert, mid_vert, oct_type_bot, ref_tri) ||
                            prism::pointless_triangle_intersect_tripletetra(
                                mid_vert, top_vert, oct_type_top, ref_tri);
        std::swap(ref_tri[0], ref_tri[ri]);
      } else
        intersected_prism =
            prism::triangle_intersect_tripletetra(
                base_vert, mid_vert, oct_type_bot, ref_tri, num_freeze > v0) ||
            prism::triangle_intersect_tripletetra(
                mid_vert, top_vert, oct_type_top, ref_tri, num_freeze > v0);
      if (!intersected_prism) {
        continue;
      }

      for (int tc = (v0 < num_freeze) ? 1 : 0; tc < 3; tc++) {
        auto pillar = top_vert[tc] - base_vert[tc];
        auto distortion = prism::energy::map_max_cos_angle(pillar, ref_tri);
        if (distortion < distortion_bound) {
          spdlog::trace("ref {} tris [{},{},{}], tc{}, distortion: {}", t, v0,
                        v1, v2, tc, distortion);
          Eigen::IOFormat HeavyFmt(Eigen::FullPrecision, 0, ", ", ";\n", "[",
                                   "]", "", "");
          spdlog::trace("ref pos [{}, {}, {}]", ref_tri[0].format(HeavyFmt),
                        ref_tri[1].format(HeavyFmt),
                        ref_tri[2].format(HeavyFmt));
          return {};
        }
      }
      distributed_refs[i].insert(t);
      // Test intersect between tri(t) and top/base(i)
      auto bundled_check = [&, sing = (v0 < num_freeze)]() {
        if (!bundled_intersection)
          return true;
        // this is enabled when global (AABB tree)
        // intersection is off.
        if (sing && (base_vert[0] == ref_tri[0])) {
          if (prism::predicates::segment_triangle_overlap(
                  {base_vert[1], base_vert[2]}, ref_tri))
            return false;
          if (prism::predicates::segment_triangle_overlap(
                  {top_vert[1], top_vert[2]}, ref_tri))
            return false;
          if (prism::predicates::segment_triangle_overlap(
                  {ref_tri[1], ref_tri[2]}, base_vert))
            return false;
          if (prism::predicates::segment_triangle_overlap(
                  {ref_tri[1], ref_tri[2]}, top_vert))
            return false;
        } else {
          if ((prism::predicates::triangle_triangle_overlap(base_vert,
                                                            ref_tri) ||
               prism::predicates::triangle_triangle_overlap(top_vert, ref_tri)))
            return false;
        }
        return true;
      }();
      if (!bundled_check) {
        spdlog::trace("bundled overlap detected");
        Eigen::IOFormat HeavyFmt(Eigen::FullPrecision, 0, ", ", ";\n", "[", "]",
                                 "", "");
        spdlog::trace("ref {} pos [{}, {}, {}]", t, ref_tri[0].format(HeavyFmt),
                      ref_tri[1].format(HeavyFmt), ref_tri[2].format(HeavyFmt));
        spdlog::trace("base pos [{}, {}, {}]", base_vert[0].format(HeavyFmt),
                      base_vert[1].format(HeavyFmt),
                      base_vert[2].format(HeavyFmt));
        spdlog::trace("top pos [{}, {}, {}]", top_vert[0].format(HeavyFmt),
                      top_vert[1].format(HeavyFmt),
                      top_vert[2].format(HeavyFmt));
        return {};
      }
    }
  }
  auto elapsed = timer.getElapsedTimeInMicroSec();
  // for (auto &s : distributed_refs) {
  //   if (s.size() == 0) {
  //     spdlog::trace("empty?");
  //     continue;
  //     // return {};
  //   }
  //   auto sliceF = RowMati(s.size(), 3);
  //   int i = 0;
  //   for (auto &a : s) sliceF.row(i++) = refF.row(a);
  //   auto I = Eigen::VectorXi(), J = Eigen::VectorXi();
  //   igl::remove_unreferenced(refV.rows(), sliceF, I, J);
  //   std::for_each(sliceF.data(), sliceF.data() + sliceF.size(),
  //                 [&I](auto &a) { a = I(a); });

  //   auto ec = igl::euler_characteristic(sliceF);
  //   if (ec != 1) {
  //     spdlog::trace("euler?");
  //     return {};
  //   }
  // }
  spdlog::trace("NC true {}", elapsed);
  // spdlog::trace("dref {}", distributed_refs);
  return distributed_refs;
}

std::optional<std::vector<std::set<int>>>
distort_check(const std::vector<Vec3d> &base,
              const std::vector<Vec3d> &mid, // placed new verts
              const std::vector<Vec3d> &top, const std::vector<Vec3i> &tris,
              const std::set<int> &combined_trackee, // indices to ref.F tracked
              const RowMatd &refV, const RowMati &refF, double distortion_bound,
              int num_freeze, bool bundled_intersection) {
                // ANCHOR: 80% bottleneck for no-curve pipeline.
                // reduce the predicates would go a long way 
                // Possible improvements: 1. check walls, instead of cells and fill in topologically
                // 2. Parallel
  // NormalCheck
  spdlog::trace("In NC ct#{}, tris{}", combined_trackee.size(), tris.size());
  igl::Timer timer;
  timer.start();
  assert(base.size() == top.size());
  assert(base.size() == mid.size());
  std::vector<std::set<int>> distributed_refs(tris.size());
  for (int i = 0; i < tris.size(); i++) { // over all the prism cells.
    auto [v0, v1, v2] = tris[i];
    std::array<Vec3d, 3> base_vert{base[v0], base[v1], base[v2]};
    std::array<Vec3d, 3> mid_vert{mid[v0], mid[v1], mid[v2]};
    std::array<Vec3d, 3> top_vert{top[v0], top[v1], top[v2]};
    Vec3d prism_min = base_vert[0], prism_max = base_vert[0];
    for (auto &vv : base_vert) { prism_min = prism_min.cwiseMin(vv); prism_max = prism_max.cwiseMax(vv); }
    for (auto &vv : mid_vert) { prism_min = prism_min.cwiseMin(vv); prism_max = prism_max.cwiseMax(vv); }
    for (auto &vv : top_vert) { prism_min = prism_min.cwiseMin(vv); prism_max = prism_max.cwiseMax(vv); }
    std::array<bool, 3> oct_type_bot, oct_type_top;
    prism::determine_convex_octahedron(base_vert, mid_vert, oct_type_bot,
                                       num_freeze > v0);
    prism::determine_convex_octahedron(mid_vert, top_vert, oct_type_top,
                                       num_freeze > v0);

    spdlog::trace("checking tris{}: {}-{}-{}", i, v0, v1, v2);
    for (auto t : combined_trackee) { // for every tracked original triangle.
      std::array<Vec3d, 3> ref_tri = {
          refV.row(refF(t, 0)), refV.row(refF(t, 1)), refV.row(refF(t, 2))};
      // AABB prune (exact): disjoint boxes cannot intersect the prism,
      // skip the octahedron/tripletetra predicates for far trackees.
      {
        Vec3d rmin = ref_tri[0].cwiseMin(ref_tri[1]).cwiseMin(ref_tri[2]);
        Vec3d rmax = ref_tri[0].cwiseMax(ref_tri[1]).cwiseMax(ref_tri[2]);
        if ((rmax.array() < prism_min.array()).any() ||
            (rmin.array() > prism_max.array()).any())
          continue;
      }
      bool intersected_prism = false;
      auto ri = [&mid_vert, &ref_tri]() {
        for (int ri = 0; ri < 3; ri++)
          for (int si = 0; si < 3; si++)
            if (mid_vert[si] == ref_tri[ri])
              return ri;
        return -1;
      }();
      if (ri != -1) {
        spdlog::trace("ri {}", ri);
        std::swap(ref_tri[0], ref_tri[ri]);
        intersected_prism = prism::pointless_triangle_intersect_octahedron(
                                base_vert, mid_vert, oct_type_bot, ref_tri) ||
                            prism::pointless_triangle_intersect_octahedron(
                                mid_vert, top_vert, oct_type_top, ref_tri);
        std::swap(ref_tri[0], ref_tri[ri]);
      } else
        intersected_prism =
            prism::triangle_intersect_octahedron(base_vert, mid_vert,
                                                  oct_type_bot, ref_tri,
                                                  num_freeze > v0) ||
            prism::triangle_intersect_octahedron(
                mid_vert, top_vert, oct_type_top, ref_tri, num_freeze > v0);
      if (!intersected_prism) {
        continue;
      }

      for (int tc = (v0 < num_freeze) ? 1 : 0; tc < 3; tc++) {
        auto pillar = top_vert[tc] - base_vert[tc];
        auto distortion = prism::energy::map_max_cos_angle(pillar, ref_tri);
        if (distortion < distortion_bound) {
          spdlog::trace("ref {} tris [{},{},{}], tc{}, distortion: {}", t, v0,
                        v1, v2, tc, distortion);
          Eigen::IOFormat HeavyFmt(Eigen::FullPrecision, 0, ", ", ";\n", "[",
                                   "]", "", "");
          spdlog::trace("ref pos [{}, {}, {}]", ref_tri[0].format(HeavyFmt),
                        ref_tri[1].format(HeavyFmt),
                        ref_tri[2].format(HeavyFmt));
          return {};
        }
      }
      distributed_refs[i].insert(t);
      // Test intersect between tri(t) and top/base(i)
      auto bundled_check = [&, sing = (v0 < num_freeze)]() {
        if (!bundled_intersection)
          return true;
        // this is enabled when global (AABB tree)
        // intersection is off.
        if (sing && (base_vert[0] == ref_tri[0])) {
          if (prism::predicates::segment_triangle_overlap(
                  {base_vert[1], base_vert[2]}, ref_tri))
            return false;
          if (prism::predicates::segment_triangle_overlap(
                  {top_vert[1], top_vert[2]}, ref_tri))
            return false;
          if (prism::predicates::segment_triangle_overlap(
                  {ref_tri[1], ref_tri[2]}, base_vert))
            return false;
          if (prism::predicates::segment_triangle_overlap(
                  {ref_tri[1], ref_tri[2]}, top_vert))
            return false;
        } else {
          if ((prism::predicates::triangle_triangle_overlap(base_vert,
                                                            ref_tri) ||
               prism::predicates::triangle_triangle_overlap(top_vert, ref_tri)))
            return false;
        }
        return true;
      }();
      if (!bundled_check) {
        spdlog::trace("bundled overlap detected");
        Eigen::IOFormat HeavyFmt(Eigen::FullPrecision, 0, ", ", ";\n", "[", "]",
                                 "", "");
        spdlog::trace("ref pos [{}, {}, {}]", ref_tri[0].format(HeavyFmt),
                      ref_tri[1].format(HeavyFmt), ref_tri[2].format(HeavyFmt));
        spdlog::trace("base pos [{}, {}, {}]", base_vert[0].format(HeavyFmt),
                      base_vert[1].format(HeavyFmt),
                      base_vert[2].format(HeavyFmt));
        spdlog::trace("top pos [{}, {}, {}]", top_vert[0].format(HeavyFmt),
                      top_vert[1].format(HeavyFmt),
                      top_vert[2].format(HeavyFmt));
        return {};
      }
    }
  }
  auto elapsed = timer.getElapsedTimeInMicroSec();
  // for (auto &s : distributed_refs) {
  //   if (s.size() == 0) {
  //     spdlog::trace("empty?");
  //     // return {};
  //   }
  //   auto sliceF = RowMati(s.size(), 3);
  //   int i = 0;
  //   for (auto &a : s)
  //     sliceF.row(i++) = refF.row(a);
  //   auto I = Eigen::VectorXi(), J = Eigen::VectorXi();
  //   igl::remove_unreferenced(refV.rows(), sliceF, I, J);
  //   std::for_each(sliceF.data(), sliceF.data() + sliceF.size(),
  //                 [&I](auto &a) { a = I(a); });

  //   auto ec = igl::euler_characteristic(sliceF);
  //   if (ec != 1) {
  //     spdlog::trace("euler?");
  //     return {};
  //   }
  // }
  spdlog::trace("NC true {}", elapsed);
  return distributed_refs;
}

auto find_rejection_trackee =[](const RowMati& F,const std::vector<std::vector<int>>& VF,const auto&VFi, const std::vector<int>& seg,
    auto it0, auto it1) -> std::set<int>{
  if (seg.size() < 2) return {};
  it1--;
  if (seg.size() == 2) {
    auto v0 = *it0,v1 = *it1;
    spdlog::trace("v0 {} v1 {}",v0,v1);
    if (v0 < 0 || v0 >= VF.size() || v0 >= VFi.size()) return {};
    auto&nb = VF[v0];
    auto&nbi = VFi[v0];
    for (auto i=0; i<nb.size(); i++) {
       auto f0 = nb[i];
        auto e0 = nbi[i];
        if (F(f0,e0) != v0) throw std::runtime_error("v0 wrong");
        if (F(f0,(e0+2)%3) == v1) {
          return {f0};
        }
    }
    throw std::runtime_error("Not found the triangle opposite to feature.");
  }

  std::set<int> reject_faces;
  it0 ++ ;
  for (;it0 != it1; it0++){ 
    auto v0 = *it0;
    auto vp = *std::prev(it0);
    auto vn = *std::next(it0);
    if (v0 < 0 || v0 >= VF.size() || v0 >= VFi.size()) continue;
    auto&nb = VF[v0];
    auto&nbi = VFi[v0];
    auto start = -1, end = -1;
    for (auto i=0; i<nb.size(); i++) {
        auto f0 = nb[i];
        auto e0 = nbi[i];
        if (F(f0, (e0+1)%3) == vp) start = i;
        if (F(f0, (e0+2)%3) == vn) end = i;
    }
    if (start < 0 || end < 0 || nb.empty()) continue;
    if (end < start) end += nb.size();
    for (auto i=start; i<= end; i++) {
        reject_faces.insert(nb[i%nb.size()]);
    }
  }
  return reject_faces;
};
// this is the distortion function used by snapper.
bool feature_handled_distort_check(const PrismCage &pc,
                                   const prism::local::RemeshOptions &option,
                                   const std::vector<Vec3i> &moved_tris,
                                   const std::vector<int> &old_fid,
                                   std::vector<std::set<int>> &sub_trackee) {
  auto &base = pc.base, &top = pc.top, &mid = pc.mid;
  auto &F = pc.F;
  auto &refV = pc.ref.V;
  auto &refF = pc.ref.F;
  auto num_freeze = pc.ref.aabb->num_freeze;
  std::set<int> combined_tracks;
  for (auto f : old_fid)
    set_add_to(pc.track_ref[f], combined_tracks);
  sub_trackee.resize(moved_tris.size());

  for (auto i = 0; i < moved_tris.size(); i++) {
    auto &f = moved_tris[i];
    auto remain_track = combined_tracks;
    for (auto j = 0; j < 3; j++) {
      auto v0 = f[j], v1 = f[(j + 1) % 3];
      auto it0 = pc.meta_edges.find({v0, v1});
      auto it1 = pc.meta_edges.find({v1, v0});

      if (it0 == it1) continue;
      bool left = false;
      if (it0 != pc.meta_edges.end()) {  // left
        left = true;
      } else {  // right
        it0 = it1;
      }
      auto &seg = it0->second.second;
      auto reject = std::set<int>();
      if (left)
        reject = find_rejection_trackee(pc.ref.F, pc.ref.VF, pc.ref.VFi, seg,
                                        seg.begin(), seg.end());
      else
        reject = find_rejection_trackee(pc.ref.F, pc.ref.VF, pc.ref.VFi, seg,
                                        seg.rbegin(), seg.rend());

      auto minus_track = std::set<int>();
      set_minus(remain_track, reject, minus_track);
      remain_track = std::move(minus_track);
    }
    auto sub_ref = distort_check(base, mid, top, {f}, remain_track, refV, refF,
                                 option.distortion_bound, num_freeze,
                                 option.dynamic_hashgrid);
    if (sub_ref && sub_ref.value()[0].size() > 0) {
      sub_trackee[i] = sub_ref.value()[0];
    } else {
    return false;
    }
  }
  for (auto &s : sub_trackee)
    assert(s.size() > 0);
  auto total_dist = std::set<int>();
  for (auto &s : sub_trackee)
    set_add_to(s, total_dist);
  if (total_dist.size() != combined_tracks.size()) {
    return false;
    // TODO: this may or may not interfer with the initialization.
    // spdlog::dump_backtrace();
    // auto file = H5Easy::File("debug.h5", H5Easy::File::Overwrite);
    // pc.serialize("debug_pc.h5");
    // throw std::runtime_error("debug: distribution incomplete.");
  }
  return true;
};

} // namespace prism::local_validity

void prism::local_validity::post_operation(
    PrismCage &pc, const prism::local::RemeshOptions &option,
    const std::vector<int> &old_fids, const std::vector<int> &new_fids,
    const std::vector<std::set<int>> &new_tracks,
    std::vector<RowMatd> &local_cp) {
  if (option.curve_checker.second.has_value())
    (std::any_cast<
        std::function<void(const std::vector<int> &, const std::vector<int> &,
                           const std::vector<RowMatd> &)>>(
        option.curve_checker.second))(old_fids, new_fids, local_cp);
  if (pc.top_grid != nullptr) {
    spdlog::trace("HashGrid remove");
    for (auto f : old_fids) {
      pc.top_grid->remove_element(f);
      pc.base_grid->remove_element(f);
    }
    pc.top_grid->insert_triangles(pc.top, pc.F, new_fids);
    pc.base_grid->insert_triangles(pc.base, pc.F, new_fids);
  }

  pc.track_ref.resize(pc.F.size());
  for (int i = 0; i < new_tracks.size(); i++) {
    pc.track_ref[new_fids[i]] = new_tracks[i];
  }
}

int prism::local_validity::attempt_zig_remesh(
    const PrismCage &pc, const std::vector<std::set<int>> &map_track,
    const prism::local::RemeshOptions &option,
    // specified infos below
    double old_quality, const std::vector<int> &old_fid,
    const std::vector<Vec3i> &moved_tris,
    std::vector<std::set<int>> &sub_trackee, std::vector<RowMatd> &local_cp) {
  constexpr auto lets_comb_the_pillars = true;
  auto &base = pc.base, &top = pc.top, &mid = pc.mid;
  auto &F = pc.F;
  auto &refV = pc.ref.V;
  auto &refF = pc.ref.F;
  auto num_freeze = pc.ref.aabb->num_freeze;
  auto castmatd = [](auto &vec) {
    RowMatd mat;
    vec2eigen(vec, mat);
    return mat;
  };

  std::vector<Vec3i> old_tris;
  for (auto f : old_fid)
    old_tris.push_back(F[f]);

  spdlog::trace("old_tris {}", old_tris);
  auto quality_before = (old_quality >= 0)
                            ? old_quality
                            : max_quality_on_tris(base, mid, top, old_tris);
  auto quality_after = max_quality_on_tris(base, mid, top, moved_tris);
  spdlog::trace("Quality compare {} -> {}", quality_before, quality_after);
  if (std::isnan(quality_after) || !std::isfinite(quality_after))
    return 4;
  if ((quality_after > option.relax_quality_threshold) &&
      quality_after > quality_before) // if the quality is too large, not allow
                                      // it to increase.
    return 4;
  //  volume check
  if (!volume_check(base, mid, top, moved_tris, num_freeze)) {
    return 1;
  }
  auto ic =
      dynamic_intersect_check(pc.base, pc.F, old_fid, moved_tris,
                              *pc.base_grid) &&
      dynamic_intersect_check(pc.top, pc.F, old_fid, moved_tris, *pc.top_grid);
  if (!ic)
    return 2;

  std::set<int> combined_tracks;
  for (auto f : old_fid)
    set_add_to(pc.track_ref[f], combined_tracks);
  sub_trackee.clear();
  sub_trackee.resize(moved_tris.size());

  for (auto i = 0; i < moved_tris.size(); i++) {
    auto &f = moved_tris[i];

    auto [oppo_vid, rej_id, segs] =
        prism::local_validity::identify_zig(pc.meta_edges, f);
    if (rej_id == -10)
      return 9;
    if (rej_id >= 0) {
      // chain_reject_trackee is only populated for polyshell runs that set it
      // up (see pipeline); without it we cannot prove the move safe, so
      // reject instead of indexing out of bounds.
      if (rej_id >= option.chain_reject_trackee.size()) return 9;
      auto remain_track = std::set<int>();
      set_minus(combined_tracks, option.chain_reject_trackee[rej_id],
                remain_track);

      spdlog::trace("rej_id {}", rej_id); // 2*cid +0/1
      spdlog::trace("oppo {} segs {}", oppo_vid, segs.size());
      auto [v0, v1, v2] =
          std::tie(f[oppo_vid], f[(oppo_vid + 1) % 3], f[(oppo_vid + 2) % 3]);

      auto [local_base, local_mid, local_top, zig_tris, _] =
          zig_constructor(pc, v0, v1, v2, segs, lets_comb_the_pillars);
      auto local_freeze = 0;
      if (f[0] < num_freeze)
        local_freeze = 1;

      if (!volume_check(local_base, local_mid, local_top, zig_tris,
                        local_freeze)) {
        return 6;
      }

      // the distort check is not well bundled here.
      auto intersect_free_check = [&]() {
        for (auto rt : remain_track) {
          auto tri = std::array<Vec3d, 3>{pc.ref.V.row(pc.ref.F(rt, 0)),
                                          pc.ref.V.row(pc.ref.F(rt, 1)),
                                          pc.ref.V.row(pc.ref.F(rt, 2))};
          if (prism::predicates::triangle_triangle_overlap(
                  {pc.top[f[0]], pc.top[f[1]], pc.top[f[2]]}, tri))
            return false;
          if (prism::predicates::triangle_triangle_overlap(
                  {pc.base[f[0]], pc.base[f[1]], pc.base[f[2]]}, tri))
            return false;
        }
        return true;
      };
      if (!intersect_free_check())
        return 7;
      auto dc = distort_check(local_base, local_mid, local_top, zig_tris,
                              remain_track, pc.ref.V, pc.ref.F,
                              option.distortion_bound, local_freeze, false);
      if (!dc)
        return 8;
      for (auto &v : dc.value())
        set_add_to(v, sub_trackee[i]);
    } else {
      auto dc =
          distort_check(pc.base, pc.mid, pc.top, {f}, combined_tracks, pc.ref.V,
                        pc.ref.F, option.distortion_bound, num_freeze, true);
      if (!dc)
        return 3;
      sub_trackee[i] = dc.value()[0];
    }
  }
  if (option.curve_checker.first.has_value() &&
      !(std::any_cast<std::function<bool(
            const PrismCage &, const std::vector<int> &,
            const std::vector<Vec3i> &, std::vector<RowMatd> &)>>(
          option.curve_checker.first))(pc, old_fid, moved_tris, local_cp)) {
    return 5;
  }

  if (lets_comb_the_pillars) {
    // throw std::runtime_error("post assignment since the result of combing has
    // passed.");
  }
  return 0;
}