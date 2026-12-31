#include "AABB_hash.hpp"

#include <geogram/basic/geometry.h>
#include <igl/avg_edge_length.h>
#include <spdlog/spdlog.h>
#include <algorithm>
#include <cmath>
#include <numeric>

bool prism::HashItem::operator<(const prism::HashItem &other) const {
  return std::tie(key, id) < std::tie(other.key, other.id);
}

prism::HashGrid::HashGrid(const std::vector<Vec3d> &V,
                          const std::vector<Vec3i> &F, bool filled)
    : HashGrid(V.empty() ? RowMatd(0, 3)
                         : RowMatd(Eigen::Map<const RowMatd>(V[0].data(),
                                                             V.size(), 3)),
               F.empty() ? RowMati(0, 3)
                         : RowMati(Eigen::Map<const RowMati>(F[0].data(),
                                                             F.size(), 3)),
               filled) {}

prism::HashGrid::HashGrid(const RowMatd &matV, const RowMati &matF,
                          bool filled) {
  if (matV.rows() == 0 || matV.cols() != 3 || matF.cols() != 3) {
    m_domain_min = Vec3d::Zero();
    m_domain_max = Vec3d::Zero();
    m_cell_size = 1.0;
    m_grid_size = 1;
    return;
  }
  m_domain_min = matV.colwise().minCoeff();
  m_domain_max = matV.colwise().maxCoeff();
  const double extent = (m_domain_max - m_domain_min).maxCoeff();
  double avg_len = (matF.rows() > 0) ? igl::avg_edge_length(matV, matF) : 0;
  // Zero/NaN avg_len (degenerate faces) must not reach the division or the
  // integer cast below.
  m_cell_size = (avg_len > 0 && std::isfinite(avg_len)) ? 2 * avg_len : 0;
  if (!(m_cell_size > 0))
    m_cell_size = (extent > 0 && std::isfinite(extent)) ? extent : 1.0;
  double cells = (extent > 0 && std::isfinite(extent))
                     ? std::ceil(extent / m_cell_size)
                     : 1.0;
  if (!(cells >= 1) || !std::isfinite(cells)) cells = 1;
  // Cap cells per axis (hence cells per inserted face, <= ~129^3 worst case
  // and in practice <=128^3): enlarging the cell only adds query candidates.
  if (cells > 128) {
    m_cell_size = extent / 128;
    cells = 128;
  }
  m_grid_size = static_cast<size_t>(cells);
  if (filled) {
    std::vector<int> fid(matF.rows());
    std::iota(fid.begin(), fid.end(), 0);
    insert_triangles(matV, matF, fid);
  }
}

void prism::HashGrid::bound_convert(const Vec3d &aabb_min,
                                    Eigen::Array<long, 3, 1> &int_min) const {
  // Out of bound might happen, particularly when trying to extend the shell
  // large. Clamp in double space first so inf/NaN/huge ratios never reach the
  // integer cast, then assign the clamped result (the old code discarded it).
  const double hi = m_grid_size > 0 ? double(m_grid_size - 1) : 0.0;
  const double cell = (m_cell_size > 0 && std::isfinite(m_cell_size))
                          ? m_cell_size
                          : 1.0;
  for (int i = 0; i < 3; i++) {
    double r = (aabb_min[i] - m_domain_min[i]) / cell;
    if (!std::isfinite(r)) r = (r > 0) ? hi : 0.0;
    int_min[i] = long(std::min(std::max(r, 0.0), hi));
  }
}

void prism::HashGrid::add_element(const Vec3d &aabb_min, const Vec3d &aabb_max,
                                  const int index) {
  if (index < 0) return;
  if (index >= face_stores.size()) face_stores.resize(index + 1);
  assert(face_stores[index].size() == 0);
  Eigen::Array<long, 3, 1> int_min, int_max;
  bound_convert(aabb_min, int_min);
  bound_convert(aabb_max, int_max);
  for (int i = 0; i < 3; i++)
    if (int_min[i] > int_max[i]) std::swap(int_min[i], int_max[i]);

  auto &hg = m_face_items;
  for (auto x = int_min.x(); x <= int_max.x(); ++x)
    for (auto y = int_min.y(); y <= int_max.y(); ++y)
      for (auto z = int_min.z(); z <= int_max.z(); ++z) {
        auto key = hash_cell_key(x, y, z);
        auto it = hg.find(key);
        if (it != hg.end()) {
          it->second->push_back(index);
        } else {
          it = hg.emplace(key, std::make_shared<std::list<int>>(
                                    std::list<int>{index}))
                   .first;
        }
        auto ptr = std::prev(it->second->end());
        face_stores[index].emplace_back(it->second, ptr);
      }
}

void prism::HashGrid::remove_element(const int index) {
  if (index < 0 || index >= face_stores.size()) return;
  for (auto [ptr_list, iter_list] : face_stores[index]) {
    ptr_list->erase(iter_list);
  }
  face_stores[index].clear();
}

void prism::HashGrid::query(const Vec3d &aabb_min, const Vec3d &aabb_max,
                            std::set<int> &result) const {
  Eigen::Array<long, 3, 1> int_min, int_max;
  bound_convert(aabb_min, int_min);
  bound_convert(aabb_max, int_max);
  for (int i = 0; i < 3; i++)
    if (int_min[i] > int_max[i]) std::swap(int_min[i], int_max[i]);

  auto &hg = m_face_items;
  std::vector<int> vec_result;
  for (auto x = int_min.x(); x <= int_max.x(); ++x)
    for (auto y = int_min.y(); y <= int_max.y(); ++y)
      for (auto z = int_min.z(); z <= int_max.z(); ++z) {
        auto it = hg.find(hash_cell_key(x, y, z));
        if (it != hg.end()) {
          vec_result.insert(vec_result.end(), it->second->begin(),
                            it->second->end());
        }
      }
  std::sort(vec_result.begin(), vec_result.end());
  vec_result.erase(std::unique(vec_result.begin(), vec_result.end()),
                   vec_result.end());
  result.clear();
  result.insert(vec_result.begin(), vec_result.end());
}

void prism::HashGrid::insert_triangles(const std::vector<Vec3d> &V,
                                       const std::vector<Vec3i> &F,
                                       const std::vector<int> &fid) {
  face_stores.resize(F.size());
  for (auto i : fid) {
    if (i < 0 || i >= F.size()) continue;
    bool valid = true;
    for (auto k : {0, 1, 2})
      if (F[i][k] < 0 || F[i][k] >= V.size()) valid = false;
    if (!valid) continue;
    Eigen::Matrix3d local;
    for (auto k : {0, 1, 2}) local.row(k) = V[F[i][k]];
    auto aabb_min = local.colwise().minCoeff();
    auto aabb_max = local.colwise().maxCoeff();
    add_element(aabb_min, aabb_max, i);
  }

}

void prism::HashGrid::insert_triangles(const RowMatd &V, const RowMati &F,
                                       const std::vector<int> &fid) {
  face_stores.resize(F.rows());
  if (F.cols() != 3 || V.cols() != 3) return;
  for (auto i : fid) {
    if (i < 0 || i >= F.rows()) continue;
    bool valid = true;
    for (auto k : {0, 1, 2})
      if (F(i, k) < 0 || F(i, k) >= V.rows()) valid = false;
    if (!valid) continue;
    Eigen::Matrix3d local;
    for (auto k : {0, 1, 2}) local.row(k) = V.row(F(i, k));
    auto aabb_min = local.colwise().minCoeff();
    auto aabb_max = local.colwise().maxCoeff();
    add_element(aabb_min, aabb_max, i);
  }

}

std::vector<std::pair<int, int>> prism::HashGrid::self_candidates() const {
  std::vector<std::pair<int, int>> candidates;
  for (auto [_, l_ptr] : m_face_items) {
    auto n = l_ptr->size();
    for (auto it = l_ptr->begin(); it != l_ptr->end(); it++) {
      for (auto jt = std::next(it); jt != l_ptr->end(); jt++) {
        assert(*it < *jt && "just observation so there is no order flipping");
        candidates.emplace_back(*it, *jt);
      }
    }
  }
  std::sort(candidates.begin(), candidates.end());
  candidates.erase(std::unique(candidates.begin(), candidates.end()),
                   candidates.end());
  return candidates;
}

void prism::HashGrid::update_after_collapse() {
  std::vector<int> old2new(face_stores.size(), -1);
  std::vector<std::vector<HashPtr>> new_face_stores;
  new_face_stores.reserve(face_stores.size());
  for (int i = 0, cnt = 0; i < face_stores.size(); i++) {
    if (!face_stores[i].empty()) {
      new_face_stores.push_back(face_stores[i]);
      old2new[i] = cnt++;
    }
  }
  face_stores = std::move(new_face_stores);

  std::for_each(m_face_items.begin(), m_face_items.end(),
                [&old2new](auto &item) {
                  auto ptr_list = item.second;
                  for (auto it = ptr_list->begin(); it != ptr_list->end();) {
                    *it = (*it >= 0 && *it < old2new.size()) ? old2new[*it] : -1;
                    if (*it == -1) {
                      ptr_list->erase(it++); // this does not happen since it is already taken care of. However, leave here for future extension.
                      spdlog::warn("Should not happen");
                    }
                    else
                      it++;
                  }
                });
}