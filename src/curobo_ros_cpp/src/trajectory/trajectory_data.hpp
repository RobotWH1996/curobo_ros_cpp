// SPDX-License-Identifier: Apache-2.0
// 关节列映射、向量转换和时间轴检查。
#pragma once
#include "curobo_ros_cpp/trajectory.hpp"
#include <algorithm>
#include <numeric>
#include <set>
#include <utility>

namespace curobo_ros_cpp {

namespace trajectory_data {
inline Eigen::VectorXd vector(const std::vector<double> &values) {
  return Eigen::Map<const Eigen::VectorXd>(values.data(), values.size());
}
inline std::vector<double> list(const Eigen::VectorXd &values) {
  return {values.data(), values.data() + values.size()};
}
inline std::vector<size_t> columns(const Trajectory &tr, const std::vector<std::string> &names) {
  std::vector<size_t> result;
  for (const auto &name : names) {
    auto found = std::find(tr.joint_names.begin(), tr.joint_names.end(), name);
    if (found == tr.joint_names.end()) throw std::runtime_error("missing trajectory joint " + name);
    result.push_back(found - tr.joint_names.begin());
  }
  return result;
}
inline trajectory_msgs::msg::JointTrajectoryPoint point(const TrajectorySample &sample, double time) {
  trajectory_msgs::msg::JointTrajectoryPoint result;
  result.positions = list(sample.position);
  result.velocities = list(sample.velocity);
  result.accelerations = list(sample.acceleration);
  result.time_from_start = duration(time);
  return result;
}
inline void check_time(const Trajectory &trajectory) {
  if (trajectory.points.size() < 2) throw std::runtime_error("trajectory requires two points");
  double previous = -1.;
  for (const auto &entry : trajectory.points) {
    const double time = seconds(entry.time_from_start);
    if (time <= previous || entry.positions.size() != trajectory.joint_names.size())
      throw std::runtime_error("invalid trajectory layout or clock at " + std::to_string(time) +
                               " after " + std::to_string(previous));
    previous = time;
  }
}
}  // namespace trajectory_data

}  // namespace curobo_ros_cpp
