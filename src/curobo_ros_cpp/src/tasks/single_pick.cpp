// SPDX-License-Identifier: Apache-2.0
#include "single_arm_motion.hpp"

namespace curobo_ros_cpp::tasks {

void SingleArmMotion::pick(const interfaces::msg::PickTask &task, bool stop_at_pick) {
  // 仅接近时保持夹爪不动，完整抓取时在预抓取段叠加张开动作。
  if (!stop_at_pick) {
    opening = true;
    open_from = current.at(gripper);
    open_to = task.open_position;
    current[gripper] = open_to;
  }
  const auto reference = node.in_base(task.tool_pose);
  const auto grasp = compose(reference, task.pick_pose, task.in_base_frame);
  const auto prepick = compose(reference, task.prepick_in_target, task.in_base_frame);
  const auto lift = compose(reference, task.lift_in_target, task.in_base_frame);
  if ((grasp.translation() - prepick.translation()).norm() < 1e-6 ||
      (grasp.translation() - lift.translation()).norm() < 1e-6)
    throw std::invalid_argument("pick approach/lift separation required");
  for (size_t i = 0; i < task.waypoints.size(); ++i)
    waypoint(task.waypoints[i], "pick_via_" + std::to_string(i));
  approach("prepick", prepick, "pick", grasp);
  if (stop_at_pick) return;

  actuate_gripper(task.close_position, "close");
  object.source_pose = node.robot->tool(current, group) * object.in_tool;
  restore.set_payloads({object});
  move_linear("lift", lift);
  refresh_world();
  if (!task.end_pose.type.empty()) waypoint(task.end_pose, "end");
}

}  // namespace curobo_ros_cpp::tasks
