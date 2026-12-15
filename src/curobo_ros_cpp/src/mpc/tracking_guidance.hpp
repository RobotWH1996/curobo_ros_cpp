// SPDX-License-Identifier: Apache-2.0
// MPC 目标引导、局部绕行和前进方向判定。
#pragma once
#include "curobo_ros_cpp/native_planner.hpp"

namespace curobo_ros_cpp {

namespace guidance {
double rotation_distance(const Transform &a, const Transform &b);
Eigen::Vector3d inward(const Eigen::Vector3d &start, const Eigen::Vector3d &goal);
PlanResult compact_detour(NativePlanner &planner, const RobotModel &robot,
                          const std::string &group, const JointMap &start_state,
                          const std::map<std::string, Transform> &targets, double pitch,
                          double execution_scale, Clock::time_point deadline,
                          bool allow_fixed_offset);
std::map<std::string, Transform> intermediate_targets(
    const std::map<std::string, Transform> &starts,
    const std::map<std::string, Transform> &targets, double scale);
bool moving_away(const RobotModel &robot, JointMap state, const Trajectory &trajectory,
                 double handoff_time, const std::map<std::string, Transform> &targets);
bool advances_toward_target(const RobotModel &robot, JointMap state, const Trajectory &trajectory,
                            const std::map<std::string, Transform> &targets);
}  // namespace guidance

}  // namespace curobo_ros_cpp
