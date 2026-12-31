#ifndef PRISM_SPATIAL_HASH_AABB_HASH
#define PRISM_SPATIAL_HASH_AABB_HASH
#include <cmath>
#include <list>
#include <memory>
#include <set>
#include <unordered_map>
#include <cstdint>
/// @brief An entry into the hash grid as a (key, value) pair.

#include "../common.hpp"
namespace GEO {
class Box;
};
namespace prism {
struct HashItem {
  int key;  /// @brief The key of the item.
  int id;   /// @brief The value of the item.
  std::shared_ptr<GEO::Box>
      aabb;  /// @brief The axis-aligned bounding box of the element
  HashItem(int key, int id) : key(key), id(id) {}

  /// @brief Compare HashItems by their keys for sorting.
  bool operator<(const HashItem &other) const;
};

// Packed cell key: grid is capped at 128 cells/axis, so each clamped
// coordinate fits in 7 bits. unordered_map avoids the O(log #cells)
// tuple-key tree walk on every insert/query (hot in shell smoothing).
using HashMap =
    std::unordered_map<std::int64_t, std::shared_ptr<std::list<int>>>;
inline std::int64_t hash_cell_key(long x, long y, long z) {
  return (std::int64_t(x) << 14) | (std::int64_t(y) << 7) | std::int64_t(z);
}
using HashPtr =
    std::pair<std::shared_ptr<std::list<int>>, std::list<int>::iterator>;

    
// The following does not store AABB or any geometry at all, only indices.
struct HashGrid {
  HashGrid(const Vec3d &lower, const Vec3d &upper, double cell)
      : m_domain_min(lower), m_domain_max(upper), m_cell_size(cell) {
    // Guard a non-positive/non-finite cell and cap the grid resolution: a
    // larger cell only adds query candidates, it never drops any.
    const double extent = (upper - lower).maxCoeff();
    if (!(m_cell_size > 0) || !std::isfinite(m_cell_size))
      m_cell_size = (extent > 0 && std::isfinite(extent)) ? extent : 1.0;
    double cells = (extent > 0 && std::isfinite(extent))
                       ? std::ceil(extent / m_cell_size)
                       : 1.0;
    if (!(cells >= 1) || !std::isfinite(cells)) cells = 1;
    if (cells > 128) {
      m_cell_size = extent / 128;
      cells = 128;
    }
    m_grid_size = static_cast<size_t>(cells);
  };
  HashGrid(const std::vector<Vec3d> &V, const std::vector<Vec3i> &F,
           bool filled = true);
  HashGrid(const RowMatd &V, const RowMati &F, bool filled = true);
  void insert_triangles(const RowMatd &V, const RowMati &F,
                        const std::vector<int> &fid);
  void insert_triangles(const std::vector<Vec3d> &V,
                        const std::vector<Vec3i> &F,
                        const std::vector<int> &fid);
  std::vector<std::pair<int, int>> self_candidates() const;
  void query(const Vec3d &lower, const Vec3d &upper, std::set<int> &) const;
  void add_element(const Vec3d &lower, const Vec3d &upper, const int index);
  void remove_element(const int index);
  void bound_convert(const Vec3d &, Eigen::Array<long, 3, 1> &) const;
  bool clear() {m_face_items.clear(); face_stores.clear();return true;}

  // reorder and update after edge collapse
  void update_after_collapse();
  // spatial partition parameters
  Vec3d m_domain_min;
  Vec3d m_domain_max;
  double m_cell_size;
  size_t m_grid_size;

  // key is (integral) spatial coordinate
  // val points to list of faces (abstract, w/o geometry).
  HashMap m_face_items;
  std::vector<std::vector<HashPtr>> face_stores;  // facilitate element removal
};
}  // namespace prism
#endif