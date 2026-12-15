// SPDX-License-Identifier: Apache-2.0
// 读取实时关节状态、校验轨迹起点并转换目标坐标系。
#include "curobo_ros_cpp/node.hpp"
#include <tf2_eigen/tf2_eigen.hpp>

namespace curobo_ros_cpp {

// 用最新关节反馈覆盖默认值。fresh 时逐项检查年龄和数值。
JointMap PlanningNode::state(bool fresh) {
  const auto max_age_ms = fresh
      ? parameter<double>("pick_place_joint_state_max_age", 1.) * 1000. : 0.;
  if (fresh && (!std::isfinite(max_age_ms) || max_age_ms <= 0.))
    throw std::invalid_argument("pick_place_joint_state_max_age must be positive and finite");
  std::lock_guard<std::mutex> guard(input_mutex_);
  if (joints_.empty()) throw std::runtime_error("no joint_states received");
  if (fresh)
    for (const auto &joint : planning_joints_) {
      if (!joints_.count(joint) || !std::isfinite(joints_.at(joint)))
        throw std::runtime_error("missing or invalid planning joint feedback " + joint);
      if (elapsed_ms(joint_received_.at(joint)) > max_age_ms)
        throw std::runtime_error("planning joint feedback expired: " + joint);
    }
  auto result = robot->defaults;
  for (const auto &joint : joints_) result[joint.first] = joint.second;
  return result;
}
void PlanningNode::validate_start(const JointMap &expected, const Trajectory &trajectory,
                                 double gripper_tolerance) {
  const auto latest = state(true);
  const auto tolerance = [&](const std::string &name) {
    // 与轨迹桥默认起点容差一致，手臂为弧度，夹爪为米。
    return robot->profile.gripper_controllers.count(name) ? gripper_tolerance : .01;
  };
  for (const auto &name : planning_joints_)
    if (std::abs(latest.at(name) - expected.at(name)) > tolerance(name))
      throw std::runtime_error("planning start state changed before dispatch: " + name);
  const auto &first = trajectory.points.front();
  for (size_t i = 0; i < trajectory.joint_names.size(); ++i) {
    const auto &name = trajectory.joint_names[i];
    if (planning_joints_.count(name) &&
        std::abs(latest.at(name) - first.positions.at(i)) > tolerance(name))
      throw std::runtime_error("trajectory start differs from fresh joint feedback: " + name);
  }
}
// 感知位姿留在原坐标系，这里再用 TF 变到基座系。
Transform PlanningNode::in_base(const geometry_msgs::msg::PoseStamped &pose) {
  const auto value = transform(pose.pose);
  if (pose.header.frame_id.empty() || pose.header.frame_id == base) return value;
  const auto stamp = tf2::TimePoint(std::chrono::nanoseconds(
      rclcpp::Time(pose.header.stamp).nanoseconds()));
  return tf2::transformToEigen(tf_.lookupTransform(base, pose.header.frame_id, stamp,
                                                   tf2::durationFromSec(1.))) *
         value;
}
int64_t PlanningNode::observe_input_clock() {
  const auto current = now().nanoseconds();
  if (joint_history_.observe_clock(current)) {
    joints_.clear();
    joint_velocity_.clear();
    joint_received_.clear();
    joint_capture_.clear();
    cloud_.reset();
    // A payload transition from the previous clock epoch predates new-epoch captures.
    if (payload_change_stamp_) payload_change_stamp_ = 0;
  }
  return current;
}

}  // namespace curobo_ros_cpp
