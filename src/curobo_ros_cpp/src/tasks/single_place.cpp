// SPDX-License-Identifier: Apache-2.0
#include "single_arm_motion.hpp"
#include <algorithm>

namespace curobo_ros_cpp::tasks {

void SingleArmMotion::place(const interfaces::msg::PlaceTask &task) {
  const auto reference = node.in_base(task.tool_pose);
  const auto goal = compose(reference, task.place_pose, task.in_base_frame);
  const auto preplace = compose(reference, task.preplace_in_target, task.in_base_frame);
  const auto retreat = compose(reference, task.retreat_in_target, task.in_base_frame);
  if ((goal.translation() - preplace.translation()).norm() < 1e-6 ||
      (goal.translation() - retreat.translation()).norm() < 1e-6)
    throw std::invalid_argument("place approach/retreat separation required");
  for (size_t i = 0; i < task.waypoints.size(); ++i)
    waypoint(task.waypoints[i], "place_via_" + std::to_string(i));
  approach("preplace", preplace, "place", goal);

  actuate_gripper(task.open_position, "release");
  // 工件从当前臂的附着物转成场景障碍物，保留其他臂的附着物。
  auto remaining = node.planner->payloads();
  remaining.erase(std::remove_if(remaining.begin(), remaining.end(),
                                 [&](const Payload &payload) { return payload.group == group; }),
                  remaining.end());
  restore.set_payloads(remaining);
  node.planner->add_placed_object(goal * object.in_tool, object.size);
  move_linear("retreat", retreat);
  refresh_world();
  if (!task.end_pose.type.empty()) waypoint(task.end_pose, "end");
}

}  // namespace curobo_ros_cpp::tasks
