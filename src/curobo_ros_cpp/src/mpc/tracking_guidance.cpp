// SPDX-License-Identifier: Apache-2.0
// 计算绕行路线、中间目标及相对目标的进展。
#include "tracking_guidance.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <Eigen/Cholesky>
#include "curobo_ros_cpp/mpc_detour.hpp"

namespace curobo_ros_cpp {

namespace guidance {
double rotation_distance(const Transform &a, const Transform &b) {
  return Eigen::Quaterniond(a.linear()).angularDistance(Eigen::Quaterniond(b.linear()));
}

Eigen::Vector3d inward(const Eigen::Vector3d &start, const Eigen::Vector3d &goal) {
  const Eigen::Vector3d lateral = Eigen::Vector3d::UnitZ().cross(goal - start);
  if (lateral.norm() < 1e-6) return Eigen::Vector3d::Zero();
  return (lateral.dot(start) > 0. ? -1. : 1.) * lateral.normalized();
}

PlanResult compact_detour(NativePlanner &planner, const RobotModel &robot,
                          const std::string &group, const JointMap &start_state,
                          const std::map<std::string, Transform> &targets, double pitch,
                          double execution_scale, Clock::time_point deadline,
                          bool allow_fixed_offset) {
  PlanResult result;
  if (targets.size() != 1) return result;
  const auto &[tool, goal] = *targets.begin();
  const auto poses = robot.forward(start_state);
  const auto &start = poses.at(tool);
  const Eigen::Vector3d delta = goal.translation() - start.translation();
  if (delta.head<2>().norm() < 4. * pitch || std::abs(delta.z()) > 2. * pitch) return result;
  const Eigen::Vector3d offset = 2. * pitch * inward(start.translation(), goal.translation()) +
                                 4. * pitch * Eigen::Vector3d::UnitZ();
  const std::array<Eigen::Vector3d, 2> fixed_points{start.translation() + offset,
                                                   goal.translation() + offset};
  const double dynamics_scale = std::min(planner.settings.velocity_scale, execution_scale);
  const auto plan_route = [&](const std::array<Eigen::Vector3d, 2> &points) {
    PlanResult route;
    auto first = start;
    auto second = goal;
    first.translation() = points[0];
    second.translation() = points[1];
    auto current = start_state;
    std::vector<Trajectory> parts;
    for (const auto &pose : {first, second, goal}) {
      if (Clock::now() >= deadline) {
        route.message = "MPC compact detour ran out of stationary planning time";
        return route;
      }
      auto part = planner.plan_pose(group, current, {{tool, pose}}, 1);
      if (!part.success) return part;
      for (size_t i = 0; i < part.trajectory.joint_names.size(); ++i)
        current[part.trajectory.joint_names[i]] = part.trajectory.points.back().positions[i];
      parts.push_back(std::move(part.trajectory));
    }
    try {
      route.trajectory = blend_trajectories(parts, parts.front().joint_names,
          planner.dynamic_limits(group, dynamics_scale), {false, false, false}).trajectory;
      planner.validate(group, start_state, route.trajectory, true, dynamics_scale);
      route.success = true;
    } catch (const std::runtime_error &error) {
      route.message = error.what();
    }
    return route;
  };
  if (planner.payloads().empty() && rotation_distance(start, goal) <= .10) {
    const auto points = suggest_mpc_detour(start.translation(), goal.translation(),
        robot.gripper_spheres(group, poses), planner.world_points(), pitch,
        planner.settings.mpc_collision_activation_distance);
    if (points) {
      const bool fixed = (*points)[0].isApprox(fixed_points[0]) &&
                         (*points)[1].isApprox(fixed_points[1]);
      const auto started = Clock::now();
      result = plan_route(*points);
      if (result.success) {
        result.message = fixed ? "fixed-offset compact detour" : "scene-guided compact detour";
        return result;
      }
      if (fixed || !allow_fixed_offset || Clock::now() + (Clock::now() - started) >= deadline)
        return result;
    }
  }
  if (!allow_fixed_offset) return result;
  auto fixed = plan_route(fixed_points);
  if (fixed.success) fixed.message = "fixed-offset compact detour";
  return fixed;
}

std::map<std::string, Transform> intermediate_targets(
    const std::map<std::string, Transform> &starts,
    const std::map<std::string, Transform> &targets, double scale) {
  auto waypoints = targets;
  for (auto &[tool, pose] : waypoints) {
    const auto &start = starts.at(tool);
    const double distance = (pose.translation() - start.translation()).norm();
    const double angle = rotation_distance(start, pose);
    const double fraction =
        scale / std::max({1., distance / .24, angle / .65});
    pose.translation() = start.translation() + fraction * (pose.translation() - start.translation());
    pose.linear() = Eigen::Quaterniond(start.linear())
                        .slerp(fraction, Eigen::Quaterniond(pose.linear())).toRotationMatrix();
  }
  return waypoints;
}

bool moving_away(const RobotModel &robot, JointMap state, const Trajectory &trajectory,
                 double handoff_time, const std::map<std::string, Transform> &targets) {
  const auto start = robot.forward(state);
  const double end = seconds(trajectory.points.back().time_from_start);
  const auto next = sample_trajectory(trajectory, std::min(end, handoff_time + .18));
  for (size_t j = 0; j < trajectory.joint_names.size(); ++j)
    state[trajectory.joint_names[j]] = next.position[j];
  const auto poses = robot.forward(state);
  for (const auto &[tool, goal] : targets) {
    const double position_change = (poses.at(tool).translation() - goal.translation()).norm() -
                                   (start.at(tool).translation() - goal.translation()).norm();
    const double rotation_change = rotation_distance(poses.at(tool), goal) -
                                   rotation_distance(start.at(tool), goal);
    if (position_change > .005 || (position_change >= -.003 && rotation_change > .045))
      return true;
  }
  return false;
}

bool advances_toward_target(const RobotModel &robot, JointMap state, const Trajectory &trajectory,
                            const std::map<std::string, Transform> &targets) {
  const auto start = robot.forward(state);
  constexpr double kAllowedBacktrack = .023;  // m
  constexpr double kRotationWeight = .08;      // m/rad
  const auto end = seconds(trajectory.points.back().time_from_start);
  const double lookahead = std::min(end, .85);
  bool advances = false;
  for (int step = 1; step <= 5; ++step) {
    const auto sample = sample_trajectory(trajectory, lookahead * step / 5.);
    for (size_t j = 0; j < trajectory.joint_names.size(); ++j)
      state[trajectory.joint_names[j]] = sample.position[j];
    const auto poses = robot.forward(state);
    for (const auto &[tool, goal] : targets) {
      const double initial_distance = (start.at(tool).translation() - goal.translation()).norm();
      const double distance = (poses.at(tool).translation() - goal.translation()).norm();
      if (distance > initial_distance + kAllowedBacktrack) return false;
      const double gain = initial_distance - distance +
          kRotationWeight * (rotation_distance(start.at(tool), goal) -
                             rotation_distance(poses.at(tool), goal));
      if (step == 5 && gain > .001) advances = true;
    }
  }
  return advances;
}
}  // namespace guidance

}  // namespace curobo_ros_cpp
