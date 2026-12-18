// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "curobo_ros_cpp/types.hpp"
#include <array>

namespace curobo_ros_cpp {

inline constexpr std::array<double, 4> contact_scales{1., .80, .65, .50};
// An open finger can be blocked below while the wrist is blocked above.
// Probe the middle of each interval before trying its shorter endpoint.
inline constexpr auto release_scales = [] {
  std::array<double, 2 * contact_scales.size() - 1> out{};
  out[0] = contact_scales[0];
  for (size_t i = 1; i < contact_scales.size(); ++i) {
    out[2*i-1] = .5 * (contact_scales[i-1] + contact_scales[i]);
    out[2*i] = contact_scales[i];
  }
  return out;
}();
using ToolPoses = std::map<std::string, Transform>;

// Both arms must keep the same fraction of their original contact stroke.
inline ToolPoses contact_axis_target(const ToolPoses &contact, const ToolPoses &requested,
                                     double scale) {
  if (scale == 1.) return requested;
  constexpr double minimum_stroke_m = .045;
  auto result = requested;
  for (auto &[tool, pose] : result) {
    const auto &at = contact.at(tool);
    const Eigen::Vector3d delta = pose.translation() - at.translation();
    if (scale * delta.norm() < minimum_stroke_m) return {};
    pose.translation() = at.translation() + scale * delta;
    pose.linear() = Eigen::Quaterniond(at.linear())
                        .slerp(scale, Eigen::Quaterniond(pose.linear())).toRotationMatrix();
  }
  return result;
}

}  // namespace curobo_ros_cpp
