// SPDX-License-Identifier: Apache-2.0
// 关节距离、批量构型检查、稠密边验证和路径缩短。
#include "roadmap.hpp"
#include <algorithm>
#include <cmath>

namespace curobo_ros_cpp {

float NativePlanner::Roadmap::clamp_joint(int j, double v) const {
  return static_cast<float>(std::clamp(v, double(group.lower[j]), double(group.upper[j])));
}

std::vector<uint8_t> NativePlanner::Roadmap::check_batched(const Path &samples) {
  std::vector<uint8_t> out;
  out.reserve(samples.size());
  const size_t cap = group.capacity;
  scratch.reserve(std::min(cap, samples.size()) * group.dof);
  for (size_t begin = 0; begin < samples.size(); begin += cap) {
    const size_t end = std::min(begin + cap, samples.size());
    scratch.clear();
    for (size_t k = begin; k < end; ++k) {
      if (samples[k].size() != size_t(group.dof)) throw std::runtime_error("invalid PRM row size");
      scratch.insert(scratch.end(), samples[k].begin(), samples[k].end());
    }
    const auto v = group.violations(scratch);
    out.insert(out.end(), v.begin(), v.end());
  }
  return out;
}

// 肩肘关节加权，减少绕行中的大幅翻肘。
double NativePlanner::Roadmap::distance(const Row &a, const Row &b) const {
  double value = 0.;
  for (size_t i = 0; i < a.size(); ++i) {
    double w = 1.0;
    if (group.dof % 7 == 0) {
      static constexpr double kEdgeWeights[7] = {2.5, 2.5, 2.0, 2.0, 1.0, 1.0, 0.7};
      w = kEdgeWeights[i % 7];
    }
    const double d = a[i] - b[i];
    value += w * d * d;
  }
  return std::sqrt(value);
}

double NativePlanner::Roadmap::euclid_len(const Row &a, const Row &b) {
  double value = 0.;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    value += d * d;
  }
  return std::sqrt(value);
}

bool NativePlanner::Roadmap::edge_clear(const Row &a, const Row &b, bool endpoints_checked) {
  const double elen = euclid_len(a, b);
  const int count = std::max(2, static_cast<int>(std::ceil(elen / planner.settings.prm.edge_step)) + 1);
  scratch.clear();
  scratch.reserve(size_t(std::min(count, group.capacity)) * group.dof);
  // 仅在同一碰撞场景下已验过两端时省去重复样本，内部采样间隔保持不变。
  const int skip = endpoints_checked ? 1 : 0;
  const int end = count - skip;
  for (int i = skip; i < end; ++i) {
    const float t = static_cast<float>(i) / (count - 1);
    for (int j = 0; j < group.dof; ++j)
      scratch.push_back(a[j] + t * (b[j] - a[j]));
    if (scratch.size() == size_t(group.capacity) * group.dof || i == end - 1) {
      if (!group.valid(scratch)) return false;
      scratch.clear();
    }
  }
  return true;
}

NativePlanner::Roadmap::Path NativePlanner::Roadmap::shortcut_polyline(Path poly) {
  if (poly.size() <= 2) return poly;
  std::vector<std::vector<float>> out;
  out.push_back(poly.front());
  size_t cur = 0;
  while (cur + 1 < poly.size()) {
    size_t best = cur + 1;
    for (size_t nxt = poly.size() - 1; nxt > cur + 1; --nxt) {
      if (edge_clear(poly[cur], poly[nxt])) {
        best = nxt;
        break;
      }
    }
    out.push_back(poly[best]);
    cur = best;
  }
  return out;
}

}  // namespace curobo_ros_cpp
