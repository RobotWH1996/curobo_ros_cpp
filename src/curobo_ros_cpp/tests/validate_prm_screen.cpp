// SPDX-License-Identifier: Apache-2.0
#include "curobo_ros_cpp/detail/prm_screen.hpp"
#include <tuple>

int main() {
  using Row = std::vector<float>;
  const Row start{0, 1};
  const std::vector<Row> goals{{0, 1}, {7, 2}, {100, 4}, {1, 5}, {4, 6}};
  auto endpoints = [&](size_t i) { return std::tie(start, goals.at(i)); };
  auto distance = [](const Row &a, const Row &b) { return double(b[0] - a[0]); };
  // Minimum, intermediate and capped sample counts. Compare every position in order.
  Row reference;
  for (size_t i = 0; i < goals.size(); ++i) {
    const int steps = std::vector<int>{4, 7, 48, 4, 4}[i];
    for (int k = 1; k < steps; ++k)
      for (size_t j = 0; j < start.size(); ++j)
        reference.push_back(start[j] + (goals[i][j] - start[j]) * (float(k) / steps));
  }
  for (size_t capacity : {1, 3, 7, 31, 62, 4000}) {
    size_t offset = 0;
    auto check = [&](const Row &q) {
      if (q.empty() || q.size() % 2 || q.size() > capacity * 2)
        throw std::runtime_error("invalid batch");
      std::vector<unsigned char> hits;
      for (size_t k = 0; k < q.size(); k += 2, ++offset) {
        if (q[k] != reference.at(2 * offset) || q[k + 1] != reference.at(2 * offset + 1))
          throw std::runtime_error("sample changed");
        hits.push_back(offset == 3 || offset == 55 || offset == 61 ? 2 : 0);
      }
      return hits;
    };
    using curobo_ros_cpp::detail::screen_edges;
    if (!screen_edges(0, 2, capacity, 1., endpoints, distance, check).empty()) return 1;
    const auto passed = screen_edges(goals.size(), 2, capacity, 1., endpoints, distance, check);
    if (passed != std::vector<size_t>{0, 3} || 2 * offset != reference.size()) return 2;

    // 先查中间点和原顺序粗筛的通过集合必须一致。逐一把每个采样点设为
    // 唯一碰撞点，覆盖奇数步、端点重合、批次切分和第二轮才发现碰撞的情况。
    for (size_t hit = 0; hit <= reference.size(); hit += 2) {
      size_t samples = 0;
      auto collision = [&](const Row &q) {
        if (q.empty() || q.size() % 2 || q.size() > capacity * 2)
          throw std::runtime_error("invalid probe batch");
        samples += q.size() / 2;
        std::vector<unsigned char> result;
        for (size_t j = 0; j < q.size(); j += 2)
          result.push_back(hit < reference.size() && reference[hit] == q[j] &&
                           reference[hit + 1] == q[j + 1]);
        return result;
      };
      const auto expected = screen_edges(goals.size(), 2, capacity, 1., endpoints, distance, collision);
      samples = 0;
      const auto actual = screen_edges(goals.size(), 2, capacity, 1., endpoints, distance, collision, true);
      if (actual != expected || samples > reference.size() / 2) return 4;
      if (hit == 2 && samples != reference.size() / 2 - 2) return 5;
      if (hit == reference.size() && samples != reference.size() / 2) return 6;
    }
  }
  try {
    curobo_ros_cpp::detail::screen_edges(1, 2, 10, 1., endpoints, distance,
                                        [](const Row &) { return std::vector<int>{}; });
    return 3;
  } catch (const std::runtime_error &) {
    return 0;
  }
}
