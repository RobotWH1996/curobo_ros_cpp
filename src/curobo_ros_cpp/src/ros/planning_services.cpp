// SPDX-License-Identifier: Apache-2.0
// 注册并处理关节规划、位姿规划、IK 和持物确认服务。
#include "curobo_ros_cpp/node.hpp"
#include <algorithm>
#include <std_srvs/srv/set_bool.hpp>
#include <tf2_eigen/tf2_eigen.hpp>

namespace curobo_ros_cpp {

namespace {
// 单路点的原轨迹能通过重定时预检就直接使用，否则仍走常规重定时。
Trajectory prepare_opt_trajectory(std::vector<Trajectory> &parts,
                                  const std::vector<std::string> &joints,
                                  const DynamicLimits &limits, const rclcpp::Logger &logger) {
  if (parts.size() == 1) {
    if (!trajectory_needs_retiming(parts.front(), joints, limits)) return std::move(parts.front());
    RCLCPP_DEBUG(logger, "【OPT · 拼接】单路点轨迹需要重定时");
  }
  return blend_trajectories(parts, joints, limits, std::vector<bool>(parts.size(), false)).trajectory;
}


void log_opt_result(const rclcpp::Logger &logger, size_t waypoint, size_t count,
                    const PlanResult &result, double total_ms) {
  const auto &timing = result.timing;
  RCLCPP_INFO(logger,
              "【OPT · 求解】路点 %zu/%zu ｜ %s ｜ 尝试 %d ｜ IK %.1f ms ｜ 图搜索和回退 %.1f ms ｜ "
              "TrajOpt %.1f ms ｜ 碰撞检查 %.1f ms ｜ 本段 %.1f ms ｜ %zu 点 ｜ %s",
              waypoint, count, result.success ? "通过" : "失败", timing.attempts,
              timing.ik_ms, timing.graph_ms, timing.trajopt_ms, timing.check_ms, total_ms,
              result.trajectory.points.size(), result.message.c_str());
}
}  // namespace

void PlanningNode::register_services() {
  services_.push_back(create_service<interfaces::srv::PlanJointGoal>(
      "plan_joint_goal",
      std::bind(&PlanningNode::plan_joint, this, std::placeholders::_1, std::placeholders::_2),
      rmw_qos_profile_services_default, callbacks_));
  services_.push_back(create_service<interfaces::srv::PlanPoseGoal>(
      "plan_pose_goal",
      std::bind(&PlanningNode::plan_pose, this, std::placeholders::_1, std::placeholders::_2),
      rmw_qos_profile_services_default, callbacks_));
  services_.push_back(create_service<interfaces::srv::ComputeIK>(
      "compute_ik",
      std::bind(&PlanningNode::compute_ik, this, std::placeholders::_1, std::placeholders::_2),
      rmw_qos_profile_services_default, callbacks_));
  using SetBool = std_srvs::srv::SetBool;
  auto confirm_service = [&](const std::string &name, const std::string &group) {
    services_.push_back(create_service<SetBool>(
      name,
      [this, group](const std::shared_ptr<SetBool::Request> request,
             std::shared_ptr<SetBool::Response> response) {
        auto lock = try_lock_service();
        if (!lock) {
          response->message = "planner busy";
          return;
        }
        if (group.empty() && held_payloads_.size() > 1) {
          response->message = "use the per-arm held-object services for dual pick";
          return;
        }
        auto matches = [&](const Payload &object) { return group.empty() || object.group == group; };
        const bool held = std::any_of(held_payloads_.begin(), held_payloads_.end(), matches);
        if (request->data) {
          if (!held) {
            response->message = "no held object registered for the requested arm";
            return;
          }
        } else if (held) {
          Payloads next = held_payloads_;
          next.erase(std::remove_if(next.begin(), next.end(), matches), next.end());
          try {
            planner->set_payloads(next);
            record_held_payloads(std::move(next));
          } catch (const std::exception &error) {
            planner->set_payloads(held_payloads_);
            response->message = error.what();
            return;
          }
        }
        response->success = true;
        response->message = held_payload_status();
      },
      rmw_qos_profile_services_default, callbacks_));
  };
  confirm_service("confirm_held_object", "");
  confirm_service("confirm_held_object_left", "left_arm");
  confirm_service("confirm_held_object_right", "right_arm");
}

// 逐个关节路点规划，再拼成一条轨迹。忙时直接拒绝。
void PlanningNode::plan_joint(
    const std::shared_ptr<interfaces::srv::PlanJointGoal::Request> request,
    std::shared_ptr<interfaces::srv::PlanJointGoal::Response> response) {
  const auto started = Clock::now();
  auto lock = try_lock_service();
  const double lock_ms = elapsed_ms(started);
  if (!lock) {
    response->message = "planner busy";
    RCLCPP_WARN(get_logger(), "【任务】规划器忙，本次关节规划未开始。加锁等待 %.1f 毫秒。", lock_ms);
    return;
  }
  const auto arm = arm_text(request->group_name);
  RCLCPP_INFO(get_logger(), "【任务】%s关节规划开始。加锁等待 %.1f 毫秒。", arm.c_str(), lock_ms);
  RCLCPP_DEBUG(get_logger(), "【OPT 规划】收到 %zu 个路点，图搜索配置为 %s，%s。",
               request->waypoints.size(), planner->settings.graph.c_str(),
               execution->enabled() ? "下发控制器" : "仅规划");
  try {
    if (execution->active()) throw std::runtime_error("execution busy");
    execution->clear();
    auto phase_started = Clock::now();
    const auto &cloud = update_world(request->group_name, CloudFreshness::WaitForJointPlan);
    auto initial = state(true), current = initial;
    RCLCPP_INFO(get_logger(), "【OPT · 场景】输入 %zu 点 ｜ 保留 %zu 点 ｜ %.1f ms",
                cloud.raw_count, cloud.points.size(), elapsed_ms(phase_started));
    const bool single_waypoint = request->waypoints.size() == 1;
    std::vector<Trajectory> parts;
    for (const auto &waypoint : request->waypoints) {
      const size_t index = parts.size() + 1;
      auto target = current;
      const auto &group_joints = robot->profile.groups.at(request->group_name);
      if (waypoint.positions.size() != group_joints.size())
        throw std::invalid_argument("joint waypoint count mismatch");
      for (size_t j = 0; j < group_joints.size(); ++j)
        target[group_joints[j]] = waypoint.positions[j];
      std::map<std::string, Transform> goals;
      for (const auto &tool : robot->profile.tools)
        if (request->group_name == "both_arms" || tool.first == request->group_name)
          goals[tool.second] = robot->tool(target, tool.first);
      publish_goals("joint", goals);
      std::ostringstream joint_goal;
      for (size_t j = 0; j < group_joints.size(); ++j)
        joint_goal << (j == 0 ? "" : ", ") << group_joints[j] << '=' << waypoint.positions[j];
      RCLCPP_INFO(get_logger(), "【OPT · 目标】路点 %zu/%zu ｜ 关节目标 rad [%s]",
                  index, request->waypoints.size(), joint_goal.str().c_str());
      phase_started = Clock::now();
      auto result = planner->plan_joint(request->group_name, current, waypoint.positions, 3,
                                        /*mesh_along_path=*/single_waypoint);
      log_opt_result(get_logger(), index, request->waypoints.size(), result, elapsed_ms(phase_started));
      if (!result.success) throw std::runtime_error(result.message);
      for (size_t j = 0; j < result.trajectory.joint_names.size(); ++j)
        current[result.trajectory.joint_names[j]] = result.trajectory.points.back().positions[j];
      parts.push_back(std::move(result.trajectory));
    }
    if (parts.empty()) throw std::runtime_error("empty waypoints");
    phase_started = Clock::now();
    const auto &joints = robot->profile.groups.at(request->group_name);
    const auto limits = planner->dynamic_limits(request->group_name);
    // 单路点候选已在同一场景下通过整轨验收，原样下发。
    auto trajectory = single_waypoint ? std::move(parts.front())
                                     : prepare_opt_trajectory(parts, joints, limits, get_logger());
    const double blend_ms = elapsed_ms(phase_started);
    phase_started = Clock::now();
    if (!single_waypoint)
      planner->validate(request->group_name, initial, trajectory, true, std::nullopt,
                        /*mesh_along_path=*/true);
    const double validation_ms = single_waypoint ? 0. : elapsed_ms(phase_started);
    validate_start(initial, trajectory);
    publish(request->group_name, initial, trajectory, !execution->enabled());
    phase_started = Clock::now();
    execution->submit(request->group_name, trajectory, [] { return false; });
    RCLCPP_DEBUG(get_logger(),
                 "【OPT 输出】轨迹有 %zu 个点，时长 %.3f 秒。组装用时 %.1f 毫秒，验收用时 %.1f 毫秒。"
                 "%s，用时 %.1f 毫秒。",
                 trajectory.points.size(), seconds(trajectory.points.back().time_from_start),
                 blend_ms, validation_ms, execution->enabled() ? "控制器已接收" : "仅规划",
                 elapsed_ms(phase_started));
    response->success = true;
    response->message = "planning success";
    RCLCPP_INFO(get_logger(), "【任务】%s关节规划成功，用时 %.1f 毫秒。", arm.c_str(),
                elapsed_ms(started));
  } catch (const std::exception &error) {
    response->message = error.what();
    RCLCPP_ERROR(get_logger(), "【任务】%s关节规划失败，用时 %.1f 毫秒。%s", arm.c_str(),
                 elapsed_ms(started), error.what());
  }
}
// 逐个笛卡尔路点规划。段与段无法连续通过时改成一次多路点求解。
void PlanningNode::plan_pose(const std::shared_ptr<interfaces::srv::PlanPoseGoal::Request> request,
                             std::shared_ptr<interfaces::srv::PlanPoseGoal::Response> response) {
  const auto started = Clock::now();
  auto lock = try_lock_service();
  const double lock_ms = elapsed_ms(started);
  if (!lock) {
    response->message = "planner busy";
    RCLCPP_WARN(get_logger(), "【任务】规划器忙，本次位姿规划未开始。加锁等待 %.1f 毫秒。", lock_ms);
    return;
  }
  const auto arm = arm_text(request->group_name);
  RCLCPP_INFO(get_logger(), "【任务】%s位姿规划开始。加锁等待 %.1f 毫秒。", arm.c_str(), lock_ms);
  RCLCPP_DEBUG(get_logger(), "【OPT 规划】收到 %zu 个路点，图搜索配置为 %s，%s。",
               request->waypoints.size(), planner->settings.graph.c_str(),
               execution->enabled() ? "下发控制器" : "仅规划");
  try {
    if (execution->active()) throw std::runtime_error("execution busy");
    execution->clear();
    auto phase_started = Clock::now();
    const auto &cloud = update_world(request->group_name);
    auto initial = state(true), current = initial;
    RCLCPP_INFO(get_logger(), "【OPT · 场景】输入 %zu 点 ｜ 保留 %zu 点 ｜ %.1f ms",
                cloud.raw_count, cloud.points.size(), elapsed_ms(phase_started));
    if (request->waypoints.empty() ||
        (!request->other_waypoints.empty() &&
         request->other_waypoints.size() != request->waypoints.size()))
      throw std::runtime_error("invalid pose waypoint counts");
    std::string tool = request->ee_link;
    if (tool.empty())
      tool = robot->profile.tools.at(request->group_name == "both_arms" ? "left_arm"
                                                                        : request->group_name);
    bool known_tool = false;
    for (const auto &entry : robot->profile.tools)
      if (entry.second == tool &&
          (request->group_name == "both_arms" || request->group_name == entry.first))
        known_tool = true;
    if (!known_tool)
      throw std::invalid_argument("tool frame does not belong to the requested group");
    if (!request->other_waypoints.empty() && request->group_name != "both_arms")
      throw std::invalid_argument("paired Cartesian waypoints require both_arms");
    const std::string opposite = tool == robot->profile.tools.at("left_arm")
                                     ? robot->profile.tools.at("right_arm")
                                     : robot->profile.tools.at("left_arm");
    const std::string other_tool =
        request->other_ee_link.empty() ? opposite : request->other_ee_link;
    if (!request->other_waypoints.empty() && other_tool != opposite)
      throw std::invalid_argument("secondary tool must be the opposite arm");
    const bool single_waypoint = request->waypoints.size() == 1;
    std::vector<Trajectory> parts;
    std::vector<std::map<std::string, Transform>> route;
    for (size_t i = 0; i < request->waypoints.size(); ++i) {
      std::map<std::string, Transform> targets{{tool, in_base(request->waypoints[i])}};
      if (!request->other_waypoints.empty())
        targets[other_tool] = in_base(request->other_waypoints[i]);
      route.push_back(targets);
      publish_goals("pose", targets);
      for (const auto &[link, pose] : targets) {
        const Eigen::Quaterniond rotation(pose.linear());
        RCLCPP_INFO(get_logger(),
                    "【OPT · 目标】路点 %zu/%zu ｜ %s @ %s ｜ xyz=(%.3f, %.3f, %.3f) m ｜ "
                    "xyzw=(%.3f, %.3f, %.3f, %.3f)",
                    i + 1, request->waypoints.size(), link.c_str(), base.c_str(),
                    pose.translation().x(), pose.translation().y(), pose.translation().z(),
                    rotation.x(), rotation.y(), rotation.z(), rotation.w());
      }
      phase_started = Clock::now();
      auto result = planner->plan_pose(request->group_name, current, targets, 3,
                                       /*rrt_on_first_attempt=*/false,
                                       /*validate_for_dispatch=*/single_waypoint);
      log_opt_result(get_logger(), i + 1, request->waypoints.size(), result, elapsed_ms(phase_started));
      if (!result.success) throw std::runtime_error(result.message);
      for (size_t j = 0; j < result.trajectory.joint_names.size(); ++j)
        current[result.trajectory.joint_names[j]] = result.trajectory.points.back().positions[j];
      parts.push_back(std::move(result.trajectory));
    }
    phase_started = Clock::now();
    Trajectory trajectory;
    if (single_waypoint) {
      trajectory = std::move(parts.front());
    } else {
      try {
        trajectory = prepare_opt_trajectory(parts, robot->profile.groups.at(request->group_name),
                                            planner->dynamic_limits(request->group_name), get_logger());
      } catch (const std::runtime_error &error) {
        if (std::string(error.what()) != "via waypoint cannot be passed continuously") throw;
        RCLCPP_WARN(get_logger(), "【OPT · 拼接】无法连续通过路点，改用联合多路点求解");
        const auto unified_started = Clock::now();
        auto unified = planner->plan_pose_waypoints(request->group_name, initial, route);
        log_opt_result(get_logger(), route.size(), route.size(), unified, elapsed_ms(unified_started));
        if (!unified.success) throw std::runtime_error(unified.message);
        trajectory = std::move(unified.trajectory);
      }
    }
    const double blend_ms = elapsed_ms(phase_started);
    phase_started = Clock::now();
    if (!single_waypoint) planner->validate(request->group_name, initial, trajectory);
    const double validation_ms = single_waypoint ? 0. : elapsed_ms(phase_started);
    validate_start(initial, trajectory);
    publish(request->group_name, initial, trajectory, !execution->enabled());
    phase_started = Clock::now();
    execution->submit(request->group_name, trajectory, [] { return false; });
    RCLCPP_DEBUG(get_logger(),
                 "【OPT 输出】轨迹有 %zu 个点，时长 %.3f 秒。组装用时 %.1f 毫秒，验收用时 %.1f 毫秒。"
                 "%s，用时 %.1f 毫秒。",
                 trajectory.points.size(), seconds(trajectory.points.back().time_from_start),
                 blend_ms, validation_ms, execution->enabled() ? "控制器已接收" : "仅规划",
                 elapsed_ms(phase_started));
    response->success = true;
    response->message = "planning success";
    RCLCPP_INFO(get_logger(), "【任务】%s位姿规划成功，用时 %.1f 毫秒。", arm.c_str(),
                elapsed_ms(started));
  } catch (const std::exception &error) {
    response->message = error.what();
    RCLCPP_ERROR(get_logger(), "【任务】%s位姿规划失败，用时 %.1f 毫秒。%s", arm.c_str(),
                 elapsed_ms(started), error.what());
  }
}
// 只返回逆解关节角，不生成轨迹，也不下发控制器。
void PlanningNode::compute_ik(const std::shared_ptr<interfaces::srv::ComputeIK::Request> request,
                              std::shared_ptr<interfaces::srv::ComputeIK::Response> response) {
  auto lock = try_lock_service();
  if (!lock) {
    response->message = "planner busy";
    return;
  }
  try {
    update_world(request->group_name);
    auto joints = state(true);
    auto result = planner->inverse_kinematics(
        request->group_name, joints,
        {{robot->profile.tools.at(request->group_name), in_base(request->pose)}});
    response->success = result.success;
    response->message = result.message;
    if (result.success) response->joint_angles = result.trajectory.points.back().positions;
  } catch (const std::exception &error) {
    response->message = error.what();
  }
}

}  // namespace curobo_ros_cpp
