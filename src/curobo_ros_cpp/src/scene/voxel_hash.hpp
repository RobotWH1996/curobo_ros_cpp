// SPDX-License-Identifier: Apache-2.0
// 点云分槽与体素网格构造共用的三维索引哈希。
#pragma once
#include <array>
#include <cstdint>
#include <functional>

namespace curobo_ros_cpp {

namespace detail {
struct GridHash {
  size_t operator()(const std::array<int64_t, 3> &key) const {
    size_t value = 0;
    for (const auto axis : key)
      value ^= std::hash<int64_t>{}(axis) + 0x9e3779b9 + (value << 6) + (value >> 2);
    return value;
  }
};
}  // namespace detail

}  // namespace curobo_ros_cpp
