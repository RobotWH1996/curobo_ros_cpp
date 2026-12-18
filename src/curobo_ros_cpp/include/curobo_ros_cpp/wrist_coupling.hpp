// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace curobo_ros_cpp {
inline constexpr double wrist_coupling_tolerance = 1e-7;  // rad, numerical tolerance only

// Firmware JOINT_COUPLING_VERTICE_X/Y from Orin's
// /opt/inex/config/robot/{left,right}_params.yaml. Coordinates are J6/J7
// in degrees; the convex polygons are listed clockwise.
inline double wrist_coupling_margin(std::string_view arm, double j6_rad, double j7_rad) {
  constexpr double rad_to_deg = 57.295779513082320877;
  constexpr std::array<int, 8> j7{90, 49, -49, -90, -90, -49, 49, 90};
  constexpr std::array<int, 8> left_j6{23, 60, 60, 23, -17, -60, -60, -23};
  constexpr std::array<int, 8> right_j6{23, 60, 60, 23, -23, -60, -60, -17};
  const double x = j6_rad * rad_to_deg, y = j7_rad * rad_to_deg;
  if ((arm != "left_arm" && arm != "right_arm") || !std::isfinite(x) || !std::isfinite(y))
    return -std::numeric_limits<double>::infinity();
  const auto &j6 = arm == "left_arm" ? left_j6 : right_j6;
  // Edge norms are constants of the calibration, shared by all samples.
  const auto norms = [](const auto &axis, const auto &other) {
    std::array<double, 8> values{};
    for (size_t i = 0; i < values.size(); ++i) {
      const size_t next = (i + 1) % values.size();
      values[i] = std::hypot(axis[next] - axis[i], other[next] - other[i]);
    }
    return values;
  };
  static const auto left_norm = norms(left_j6, j7), right_norm = norms(right_j6, j7);
  const auto &norm = arm == "left_arm" ? left_norm : right_norm;
  double margin = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < j6.size(); ++i) {
    const size_t next = (i + 1) % j6.size();
    const int dx = j6[next] - j6[i], dy = j7[next] - j7[i];
    margin = std::min(margin, (dy * (x - j6[i]) - dx * (y - j7[i])) / norm[i]);
  }
  return margin / rad_to_deg;
}

// Resolve Lycus arm layout once for both IK ranking and trajectory scoring.
// Joint order in the trajectory may differ from the physical chain.
struct ArmColumn {
  size_t axis;
  size_t column;
  bool wrist() const { return axis >= 4; }
};

inline std::vector<ArmColumn> arm_columns(const std::vector<std::string> &names,
                                           const std::vector<std::string> &chain) {
  std::vector<ArmColumn> columns;
  for (size_t axis = 0; axis < chain.size(); ++axis) {
    const auto it = std::find(names.begin(), names.end(), chain[axis]);
    if (it != names.end()) columns.push_back({axis, static_cast<size_t>(it - names.begin())});
  }
  return columns;
}

struct WristCouplingColumns {
  std::string_view arm;
  size_t j6;
  size_t j7;
};

// Group order can differ from the input trajectory order. Resolve names once
// and use the resulting columns for every candidate or sample.
inline std::vector<WristCouplingColumns> wrist_coupling_columns(
    const std::vector<std::string> &names,
    const std::map<std::string, std::vector<std::string>> &groups) {
  std::vector<WristCouplingColumns> result;
  for (const char *arm : {"left_arm", "right_arm"}) {
    const auto group = groups.find(arm);
    if (group == groups.end() || group->second.size() < 7) continue;
    const auto j6 = std::find(names.begin(), names.end(), group->second[5]);
    const auto j7 = std::find(names.begin(), names.end(), group->second[6]);
    if (j6 == names.end() && j7 == names.end()) continue;
    if (j6 == names.end() || j7 == names.end())
      throw std::invalid_argument(std::string("incomplete wrist joint pair for ") + arm);
    result.push_back({arm, static_cast<size_t>(j6 - names.begin()), static_cast<size_t>(j7 - names.begin())});
  }
  return result;
}
}  // namespace curobo_ros_cpp
