// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "curobo_ros_cpp/native_planner.hpp"

namespace curobo_ros_cpp::detail {
// Only use this request's approach when returning along the same route. Rebuild
// both endpoints and validate against the opened gripper and the released box.
inline PlanResult reverse_approach(NativePlanner &planner, const std::string &group,
                                   const JointMap &state, const std::vector<std::string> &arm,
                                   const std::vector<double> &home, const Trajectory &approach) {
  PlanResult result;
  if (approach.points.size() < 2 || home.size() != arm.size()) return result;
  const auto begin = Clock::now();
  const double T = seconds(approach.points.back().time_from_start);
  if (T <= 0.) return result;
  std::vector<size_t> index;
  std::vector<double> a, b;
  for (size_t j = 0; j < arm.size(); ++j) {
    const auto it = std::find(approach.joint_names.begin(), approach.joint_names.end(), arm[j]);
    if (it == approach.joint_names.end()) return result;
    index.push_back(it - approach.joint_names.begin());
    a.push_back(state.at(arm[j]) - approach.points.back().positions[index.back()]);
    b.push_back(home[j] - approach.points.front().positions[index.back()]);
    if (!std::isfinite(home[j]) || std::abs(b.back()) > .0005 || std::abs(a.back()) > .15) return result;
  }
  Trajectory path;
  path.joint_names = arm;
  for (auto it = approach.points.rbegin(); it != approach.points.rend(); ++it) {
    if (it->velocities.size() != it->positions.size() ||
        it->accelerations.size() != it->positions.size())
      return result;
    const double t = T - seconds(it->time_from_start), u = t / T;
    const double h = u * u * u * (10. + u * (-15. + 6. * u));
    const double v = 30. * u * u * (1. - u) * (1. - u) / T;
    const double acc = 60. * u * (1. - u) * (1. - 2. * u) / (T * T);
    auto &p = path.points.emplace_back();
    p.time_from_start = duration(t);
    for (size_t j = 0; j < arm.size(); ++j) {
      const auto k = index[j];
      const double d = b[j] - a[j];
      p.positions.push_back(it->positions[k] + a[j] + d * h);
      p.velocities.push_back(-it->velocities.at(k) + d * v);
      p.accelerations.push_back(it->accelerations.at(k) + d * acc);
    }
  }
  retime_dynamics(path, arm, planner.dynamic_limits(group));
  try {
    planner.validate(group, state, path, true, std::nullopt, true);
  } catch (const TrajectoryCandidateRejected &) {
    return result;
  }
  result.trajectory = std::move(path);
  result.success = true;
  result.timing.check_ms = elapsed_ms(begin);
  return result;
}
} // namespace curobo_ros_cpp::detail
