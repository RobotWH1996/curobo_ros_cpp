// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace curobo_ros_cpp::detail {

// 粗筛仅淘汰候选，入选边仍须稠密验收。批次可在边中间截断，保留样本归属。
template <class Endpoints, class Length, class Check>
std::vector<size_t> screen_edges(size_t count, size_t dof, size_t capacity, double step,
                                 Endpoints endpoints, Length length, Check check, bool early_reject = false) {
  if (!count) return {};
  if (!dof || !capacity || !(step > 0.))
    throw std::invalid_argument("invalid PRM screening dimensions or step");

  std::vector<unsigned char> blocked(count);
  std::vector<float> positions;
  std::vector<size_t> owners;
  const auto batch = std::min(capacity, count * 47);
  positions.reserve(batch * dof);
  owners.reserve(batch);
  auto flush = [&] {
    const auto hits = check(positions);
    if (hits.size() != owners.size()) throw std::runtime_error("PRM result size mismatch");
    for (size_t k = 0; k < owners.size(); ++k)
      if (hits[k]) blocked[owners[k]] = 1;
    positions.clear();
    owners.clear();
  };
  // 对大量根节点连边先检查原采样序列中间的一个点。仅跳过已经判碰的边，
  // 未判碰的边继续检查所有剩余采样点，保留原浮点插值和返回顺序。
  std::vector<int> steps(early_reject ? count : 0);
  auto probe = [&](size_t i, const auto &a, const auto &b, int k, int n) {
    const float fraction = float(k) / n;
    for (size_t j = 0; j < dof; ++j)
      positions.push_back(a[j] + (b[j] - a[j]) * fraction);
    owners.push_back(i);
    if (owners.size() == capacity) flush();
  };
  for (size_t i = 0; i < count; ++i) {
    const auto [a, b] = endpoints(i);
    if (a.size() != dof || b.size() != dof) throw std::invalid_argument("PRM endpoint size mismatch");
    const int n = std::clamp(int(std::ceil(length(a, b) / step)), 4, 48);
    if (early_reject) {
      steps[i] = n;
      probe(i, a, b, n / 2, n);
    } else {
      for (int k = 1; k < n; ++k) probe(i, a, b, k, n);
    }
  }
  if (!owners.empty()) flush();
  for (size_t i = 0; i < steps.size(); ++i) {
    if (blocked[i]) continue;
    const auto [a, b] = endpoints(i);
    for (int k = 1; k < steps[i]; ++k)
      if (k != steps[i] / 2) probe(i, a, b, k, steps[i]);
  }
  if (!owners.empty()) flush();
  std::vector<size_t> passed;
  for (size_t i = 0; i < count; ++i)
    if (!blocked[i]) passed.push_back(i);
  return passed;
}

}  // namespace curobo_ros_cpp::detail
