// SPDX-License-Identifier: Apache-2.0
// 关节、末端位姿及多路点规划入口，检查并转换请求。
#include "planner_diagnostics.hpp"
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iterator>
#include <limits>
#include <rclcpp/rclcpp.hpp>
#include <sstream>
#include <utility>

namespace curobo_ros_cpp {

// 关节目标直接优化，不经过逆解。
PlanResult NativePlanner::plan_joint(const std::string &name, const JointMap &state,
                                     const std::vector<double> &target, int attempts,
                                     bool mesh_along_path) {
  synchronize(name, state);
  auto &group = get(name);
  if (target.size() != group.names.size()) throw std::invalid_argument("joint goal size mismatch");
  JointMap final = state;
  std::vector<float> goal;
  for (size_t i = 0; i < target.size(); ++i) {
    if (!std::isfinite(target[i]))
      throw std::invalid_argument("nonfinite joint goal " + group.names[i]);
    if (target[i] < group.lower[i] - 1e-6 || target[i] > group.upper[i] + 1e-6) {
      PlanResult failure;
      failure.message = "目标关节 " + group.names[i] + " 超限，实际角度 " +
                        std::to_string(target[i]) + " 弧度，允许范围为 " +
                        std::to_string(group.lower[i]) + " 至 " +
                        std::to_string(group.upper[i]) + " 弧度。";
      return failure;
    }
    final[group.names[i]] = target[i];
    goal.push_back(target[i]);
  }
  PlanResult result;
  const auto check = robot_.check(final, name, true, false, payloads_);
  if (check) {
    result.message = "到达目标时，" + check->first + " 会与 " + check->second + " 发生碰撞。";
    return result;
  }
  std::map<std::string, Transform> target_poses;
  for (const auto &side : {"left_arm", "right_arm"})
    if (name == "both_arms" || name == side)
      target_poses[robot_.profile.tools.at(side)] = robot_.tool(final, side);
  const bool upright_preference_active =
      fill_targets(group, state, target_poses, /*prefer_tool_upright=*/true);
  auto validation = settings.vertical ? CandidateValidation::MeshEndpoints
                                      : CandidateValidation::DenseGpu;
  if (mesh_along_path) validation = CandidateValidation::MeshAlongPath;
  return solve(group, state, {goal}, attempts, false, true, false, validation, upright_preference_active);
}
// 位姿先逆解出关节目标，再做轨迹优化。
PlanResult NativePlanner::plan_pose(const std::string &name, const JointMap &state,
                                    const std::map<std::string, Transform> &targets, int attempts,
                                    bool rrt_on_first_attempt, bool validate_for_dispatch,
                                    bool prefer_tool_upright) {
  for (const auto &[tool, target] : targets) {
    const Eigen::Quaterniond q(target.linear());
    const auto &p = target.translation();
    RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"),
                 "【OPT 目标】%s的末端 %s 相对基座的目标坐标为 %.6f、%.6f、%.6f 米。"
                 "目标姿态的四元数按 x、y、z、w 顺序为 %.6f、%.6f、%.6f、%.6f。",
                 name.c_str(), tool.c_str(), p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w());
  }
  synchronize(name, state);
  auto &group = get(name);
  const bool upright_preference_active = fill_targets(group, state, targets, prefer_tool_upright);
  const auto validation = (validate_for_dispatch || (prefer_tool_upright && settings.vertical))
                              ? CandidateValidation::MeshEndpoints : CandidateValidation::DenseGpu;
  return solve(group, state, {}, attempts, true, true, rrt_on_first_attempt, validation,
               upright_preference_active);
}
// 多个位姿路点一次求解，供逐段拼接失败时回退。
PlanResult NativePlanner::plan_pose_waypoints(
    const std::string &name, const JointMap &state,
    const std::vector<std::map<std::string, Transform>> &targets) {
  const auto started = Clock::now();
  if (targets.size() < 2) throw std::invalid_argument("pose route needs multiple waypoints");
  synchronize(name, state);
  auto &group = get(name);
  const auto fixed = robot_.forward(state);
  std::vector<float> positions, quaternions;
  JointMap seed_state = state;
  std::vector<double> endpoint;
  for (size_t index = 0; index < targets.size(); ++index) {
    const auto &waypoint = targets[index];
    auto ik = inverse_kinematics(name, seed_state, waypoint, true);
    if (!ik.success) {
      ik.message = "Cartesian waypoint " + std::to_string(index + 1) + " | " + ik.message;
      return ik;
    }
    endpoint = ik.trajectory.points.back().positions;
    for (int j = 0; j < group.dof; ++j) seed_state[group.names[j]] = endpoint[j];
    for (const auto &tool : group.tool_names) {
      const auto found = waypoint.find(tool);
      const auto at = found == waypoint.end() ? fixed.at(tool) : found->second;
      Eigen::Quaterniond q(at.linear());
      for (int axis = 0; axis < 3; ++axis) positions.push_back(at.translation()[axis]);
      quaternions.insert(quaternions.end(), {static_cast<float>(q.w()), static_cast<float>(q.x()),
                                             static_cast<float>(q.y()), static_cast<float>(q.z())});
    }
  }
  DeviceArray<float> goal_positions(positions.size()), goal_quaternions(quaternions.size());
  goal_positions.upload(positions);
  goal_quaternions.upload(quaternions);
  // 各路点 IK 会更新共享目标、直立权重及起点。统一求解按原起点和末路点重建请求。
  synchronize(name, state);
  fill_targets(group, state, targets.back());
  std::vector<float> seeds;
  for (int seed = 0; seed < group.ik_seeds; ++seed)
    for (double value : endpoint) seeds.push_back(value);
  group.ik_seeds_buffer.upload(seeds);
  curobo::robot::WaypointMotionPlanningRequest request;
  request.positions = goal_positions.get();
  request.quaternions = goal_quaternions.get();
  request.num_waypoints = targets.size();
  request.path_position_tolerance = settings.position_tolerance;
  request.path_orientation_tolerance = settings.orientation_tolerance;
  request.final_position_tolerance = settings.position_tolerance;
  request.final_orientation_tolerance = settings.orientation_tolerance;
  auto &motion = request.motion;
  motion.goal_positions = group.ik_goals.get();
  motion.goal_quaternions = group.ik_quaternions.get();
  motion.current_position = group.start.get();
  motion.ik_seed_positions = group.ik_seeds_buffer.get();
  motion.optimized_knots = group.knots_buffer.get();
  motion.trajectory_position = group.trajectory_position.get();
  motion.trajectory_velocity = group.trajectory_velocity.get();
  motion.trajectory_acceleration = group.trajectory_acceleration.get();
  motion.trajectory_jerk = group.trajectory_jerk.get();
  motion.success = group.success.get();
  motion.cost = group.cost.get();
  motion.collision_cost = group.collision.get();
  motion.used_rrt = group.used_rrt.get();
  motion.rrt_iterations = group.rrt_iterations.get();
  motion.trajectory_dt = group.trajectory_dt.get();
  motion.max_attempts = 3;
  motion.finetune_attempts = settings.finetune;
  group.planner->plan_pose_waypoints(request);
  PlanResult result;
  result.timing.trajopt_ms = elapsed_ms(started);
  result.timing.attempts = 1;
  if (!group.success.host(1).front()) {
    const auto cap_note = timeopt_capacity_note(group.planner->last_timeopt_capacity_diagnostics());
    result.message = "TrajOpt rejected unified Cartesian route with " +
                     std::to_string(targets.size()) + " waypoints." + cap_note;
    if (!cap_note.empty())
      RCLCPP_WARN(rclcpp::get_logger("curobo_ros_cpp"),
                  "【OPT · 缓冲容量】group=%s ｜ 多路点规划失败%s", group.name.c_str(),
                  cap_note.c_str());
    return result;
  }
  result.trajectory = output(group, true);
  validate(name, state, result.trajectory);
  const double total = seconds(result.trajectory.points.back().time_from_start);
  const int count = std::max(2, static_cast<int>(std::ceil(total / .005)) + 1);
  int previous = 0;
  for (size_t index = 0; index < targets.size(); ++index) {
    const auto &waypoint = targets[index];
    bool reached = false;
    std::string first_collision;
    for (int i = previous; i < count; ++i) {
      const auto sample = sample_trajectory(result.trajectory, total * i / (count - 1));
      JointMap values = state;
      for (int j = 0; j < group.dof; ++j) values[group.names[j]] = sample.position[j];
      const auto actual = robot_.forward(values);
      bool close = true;
      for (const auto &tool : waypoint)
        close = close &&
                (actual.at(tool.first).translation() - tool.second.translation()).norm() <=
                    settings.position_tolerance &&
                Eigen::Quaterniond(actual.at(tool.first).linear())
                        .angularDistance(Eigen::Quaterniond(tool.second.linear())) <=
                    settings.orientation_tolerance;
      if (!close) continue;
      if (const auto hit = robot_.check(values, name, true, false, payloads_)) {
        if (first_collision.empty()) first_collision = hit->message();
        continue;
      }
      reached = true;
      previous = i;
      break;
    }
    if (!reached) {
      result.message = "Cartesian waypoint " + std::to_string(index + 1) +
                       (first_collision.empty() ? " outside pose tolerance"
                                                : " rejected by FCL: " + first_collision);
      return result;
    }
  }
  result.success = true;
  result.message = "unified Cartesian waypoint planning success";
  return result;
}

}  // namespace curobo_ros_cpp
