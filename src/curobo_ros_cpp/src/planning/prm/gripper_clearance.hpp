// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "curobo_ros_cpp/types.hpp"
#include "../../scene/voxel_hash.hpp"
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace curobo_ros_cpp::detail {

// 仅用于候选排序。按球半径、当前最小间距及半体素确定查询范围，
// 桶内仍用点到轴对齐体素的精确距离。负间距在原评分中统一截为零。
class GripperClearance {
  using Key = std::array<int64_t, 3>;
  const std::vector<Point> &points_;
  const double half_;
  std::unordered_map<Key, size_t, GridHash> heads_;
  std::vector<size_t> next_;

  static Key cell(const Eigen::Vector3d &p) {
    return {int64_t(std::floor(p.x() * 10)), int64_t(std::floor(p.y() * 10)),
            int64_t(std::floor(p.z() * 10))};
  }

 public:
  GripperClearance(const std::vector<Point> &points, double pitch)
      : points_(points), half_(pitch * .5), next_(points.size()) {
    for (size_t i = 0; i < points.size(); ++i) {
      auto &head = heads_[cell(points[i].cast<double>())];
      next_[i] = head;
      head = i + 1;
    }
  }

  double gap(const Eigen::Vector4d &sphere, double best) const {
    if (best <= 0.) return 0.;
    const auto center = sphere.head<3>();
    const double radius = best + sphere.w() + half_;
    const auto lo = cell(center.array() - radius), hi = cell(center.array() + radius);
    for (auto x = lo[0]; x <= hi[0]; ++x)
      for (auto y = lo[1]; y <= hi[1]; ++y)
        for (auto z = lo[2]; z <= hi[2]; ++z) {
          const auto it = heads_.find({x,y,z});
          if (it == heads_.end()) continue;
          for (size_t n = it->second; n; n = next_[n-1]) {
            const auto d = (center - points_[n-1].cast<double>()).cwiseAbs().eval();
            if (d.maxCoeff() >= best + sphere.w() + half_) continue;
            best = std::min(best, (d.array() - half_).max(0.).matrix().norm() - sphere.w());
            if (best <= 0.) return 0.;
          }
        }
    return best;
  }
};
}  // namespace curobo_ros_cpp::detail
