// SPDX-License-Identifier: Apache-2.0
// 双臂同步抓取，按预抓取、下降、闭合、抬升顺序规划。
#include "pick_place_support.hpp"
#include <algorithm>
#include <iomanip>
#include <sstream>

namespace curobo_ros_cpp {

interfaces::action::DualPick::Result PlanningNode::dual_pick(
    const interfaces::action::DualPick::Goal &goal, const std::string &task_id,
    const std::function<bool()> &stopped,
    const std::function<void(const std::string &, const std::string &, const std::string &)> &feedback) {
  interfaces::action::DualPick::Result result;
  const auto started = Clock::now();
  const std::string group = "both_arms";
  const std::array<std::string, 2> sides{"left_arm", "right_arm"};
  const std::array<const interfaces::msg::PickTask *, 2> tasks{&goal.left, &goal.right};
  std::array<std::string, 2> grippers;
  std::array<double, 2> open{}, close{};
  std::map<std::string, Transform> prepicks, grasps, lifts;
  Payloads objects;
  const bool stream_blocks = goal.publish_trajectory && !task_id.empty();
  tasks::BlockStream send_block{*this, block_pub_, task_id, result.trajectory, stream_blocks};
  auto check = [&] {
    if (stopped()) throw std::runtime_error("dual pick cancelled or timed out");
  };
  auto stage = [&](const std::string &name, const std::string &side) {
    result.stage = name;
    result.failed_group = side;
    check();
    feedback(name, side, "planning");
  };

  try {
    stage("prepare", group);
    if (cloud_mode_ != "mesh") throw std::invalid_argument("dual pick requires pointcloud_collision=mesh");
    if (execution->active() || (goal.publish_trajectory && execution->enabled()))
      throw std::invalid_argument("dual pick publishing requires an idle SDK bridge mode");
    if (!held_payloads_.empty()) throw std::invalid_argument("release carried objects before dual pick");
    for (size_t i = 0; i < sides.size(); ++i) {
      const auto &side = sides[i];
      const auto &task = *tasks[i];
      result.failed_group = side;
      if (task.group_name != side || !task.waypoints.empty() || !task.end_pose.type.empty() ||
          !task.end_pose.joint_positions.empty() || !task.end_pose.pose.header.frame_id.empty())
        throw std::invalid_argument("dual pick requires the fixed arm and empty waypoints/end_pose");
      grippers[i] = robot->profile.grippers.at(side);
      open[i] = task.open_position;
      close[i] = task.close_position;
      const auto [lower, upper] = robot->limits.at(grippers[i]);
      if (!(open[i] >= lower && open[i] <= upper && close[i] >= lower && close[i] < open[i]))
        throw std::invalid_argument("dual pick gripper targets must close within URDF limits");
      const auto &tool = robot->profile.tools.at(side);
      const auto reference = in_base(task.tool_pose);
      const auto grasp = compose(reference, task.pick_pose, task.in_base_frame);
      const auto prepick = compose(reference, task.prepick_in_target, task.in_base_frame);
      const auto lift = compose(reference, task.lift_in_target, task.in_base_frame);
      const double descent = (prepick.translation() - grasp.translation()).norm();
      const double rise = (lift.translation() - grasp.translation()).norm();
      if (descent < .001 || descent > .5 || rise < .001 || rise > .5)
        throw std::invalid_argument("dual pick contact paths must be between 1mm and 0.5m");
      const Eigen::Vector3d size(task.object_size.x, task.object_size.y, task.object_size.z);
      if (!size.allFinite() || (size.array() <= 0.).any())
        throw std::invalid_argument("dual pick requires three positive object dimensions per arm");
      prepicks.emplace(tool, prepick);
      grasps.emplace(tool, grasp);
      lifts.emplace(tool, lift);
      objects.push_back({side, size, grasp.inverse() * reference, reference});
    }
    if ((objects[0].source_pose.translation() - objects[1].source_pose.translation()).norm() < .001)
      throw std::invalid_argument("dual pick requires two distinct objects");

    stage("scene", group);
    const auto scene_started = Clock::now();
    tasks::RestoreWorld restore{planner.get(), get_logger(), {}, std::nullopt};
    const auto cloud = select_cloud(CloudFreshness::WaitForPickPlace, true);
    check();
    prepare_world(group, cloud);
    restore.capture();
    check();
    const auto initial = state(true);
    auto current = initial;
    const auto &arm = robot->profile.groups.at(group);
    auto names = robot->full_joint_names;
    names.erase(std::remove_if(names.begin(), names.end(),
                               [](const std::string &name) { return name.rfind("Wheel", 0) == 0; }),
                names.end());
    const auto dynamics = planner->dynamic_limits(group);
    const double scene_ms = elapsed_ms(scene_started);

    auto accept = [&](Trajectory trajectory, const JointMap &validation_state,
                      const Payloads &targets, bool environment, bool already_validated = false) {
      const double scale = retime_dynamics(trajectory, arm, dynamics);
      if (!already_validated || scale > 1.)
        planner->validate(group, validation_state, trajectory, true, std::nullopt, true, targets,
                          environment);
      const auto &end = trajectory.points.back().positions;
      for (size_t i = 0; i < names.size(); ++i) current[names[i]] = end[i];
      result.trajectory_stages.push_back(result.stage);
      result.trajectories.push_back(std::move(trajectory));
    };
    auto arm_path = [&](PlanResult part) {
      if (!part.success) throw std::runtime_error(part.message);
      auto path = expand_trajectory(part.trajectory, names, current);
      for (auto *point : {&path.points.front(), &path.points.back()}) {
        point->velocities.assign(names.size(), 0.);
        point->accelerations.assign(names.size(), 0.);
      }
      return path;
    };
    auto gripper_time = [&](const std::array<double, 2> &targets) {
      double time = 0.;
      for (size_t i = 0; i < grippers.size(); ++i)
        if (std::abs(targets[i] - current.at(grippers[i])) > 1e-8) {
          const auto [lower, upper] = robot->limits.at(grippers[i]);
          time = std::max(time, robot->gripper_duration(grippers[i], upper, lower));
        }
      return time;
    };

    stage("prepick", group);
    publish_goals("dual_prepick", prepicks);
    auto prepick_state = current;
    for (size_t i = 0; i < grippers.size(); ++i) {
      const double from = current.at(grippers[i]);
      if (robot->gripper_duration(grippers[i], from, open[i]) == 0.) open[i] = from;
      prepick_state.at(grippers[i]) = open[i];
    }
    const auto approach_started = Clock::now();
    auto plan = planner->plan_contact_approach(group, prepick_state, prepicks, grasps, objects, check);
    const double contact_approach_ms = elapsed_ms(approach_started);
    const auto accept_approach_started = Clock::now();
    bool reuse = prepick_state == current && tasks::reusable_approach(plan.approach, arm);
    auto approach = arm_path(std::move(plan.approach));
    if (const double opening_time = gripper_time(open); opening_time > 0.) {
      reuse = false;
      append_hold(approach, opening_time - seconds(approach.points.back().time_from_start));
      // 两侧在同一个停稳点结束张开，桥接在该点确认到位。
      const double end = seconds(approach.points.back().time_from_start);
      for (size_t i = 0; i < grippers.size(); ++i)
        overlay_gripper(approach, grippers[i], current.at(grippers[i]), open[i], end);
    }
    // GPU 沿用张开几何，FCL 从轨迹采样两侧的实际开度。
    accept(std::move(approach), prepick_state, {}, /*environment=*/true, reuse);
    const double approach_accept_ms = elapsed_ms(accept_approach_started);

    stage("descend", group);
    // 接触段保留工件盒，只有对应夹爪的指定指尖允许接触；plan_contact_approach 已完成整轨 FCL 验收。
    publish_goals("dual_pick", grasps);
    accept(arm_path(std::move(plan.descent)), current, objects,
           /*environment=*/false, /*already_validated=*/true);
    if (stream_blocks) {
      result.trajectory = concatenate(result.trajectories);
      validate_dynamics(result.trajectory, arm, dynamics);
      if (result.trajectory.points.size() > 5000)
        throw std::runtime_error("dual pick trajectory exceeds the bridge point capacity");
      validate_start(initial, result.trajectory, .0005);
      check();
      send_block(false, false);
      RCLCPP_INFO(get_logger(),
                  "【双臂抓取 · 首块提交】block=1 ｜ points %zu ｜ 用时 %.1f 毫秒"
                  "（scene %.1f ｜ prepick %.1f ｜ descend %.1f ｜ approach验收 %.1f）",
                  result.trajectory.points.size(), elapsed_ms(started), scene_ms,
                  plan.approach_ms, plan.descent_ms, approach_accept_ms);
    }

    stage("close", group);
    const auto close_started = Clock::now();
    if (const double closing_time = gripper_time(close); closing_time > 0.) {
      auto path = gripper_trajectory(names, current, grippers[0], close[0], closing_time,
                                     planner->settings.dt);
      overlay_gripper(path, grippers[1], current.at(grippers[1]), close[1], closing_time);
      append_hold(path, parameter<double>("gripper_wait_time", 1.));
      accept(std::move(path), current, objects, /*environment=*/false);
    }
    const double close_ms = elapsed_ms(close_started);

    stage("lift", group);
    const auto lift_started = Clock::now();
    const auto grasp_state = robot->forward(current);
    for (auto &object : objects)
      object.in_tool = grasp_state.at(robot->profile.tools.at(object.group)).inverse() * object.source_pose;
    restore.set_payloads(objects);
    publish_goals("dual_lift", lifts);
    accept(arm_path(planner->interpolate_both(current, lifts)), current, {}, /*environment=*/false);
    const double lift_ms = elapsed_ms(lift_started);

    stage("validate", group);
    result.trajectory = concatenate(result.trajectories);
    validate_dynamics(result.trajectory, arm, dynamics);
    if (result.trajectory.points.size() > 5000)
      throw std::runtime_error("dual pick trajectory exceeds the bridge point capacity");
    result.trajectory.header.frame_id = base;
    result.trajectory.header.stamp =
        send_block.revision ? send_block.stamp : builtin_interfaces::msg::Time(now());
    publish(group, initial, result.trajectory, false);
    check();
    if (goal.publish_trajectory) {
      if (!send_block.revision) {
        validate_start(initial, result.trajectory, .0005);
        check();
      }
      record_held_payloads(std::move(objects), [&] {
        if (stream_blocks) {
          send_block(true, false);
        } else {
          interfaces::msg::TrajectoryBlock block;
          block.task_id = task_id;
          block.block_index = 1;
          block.final = true;
          block.trajectory = result.trajectory;
          block_pub_->publish(block);
        }
      });
      restore.keep_payloads();
      result.trajectory_published = true;
    }
    RCLCPP_INFO(get_logger(),
                "【双臂抓取 · 完成】总耗时 %.1f 毫秒 ｜ prepick+descend %.1f ｜ close %.1f ｜ lift %.1f ｜ points %zu ｜ 分块 %u",
                elapsed_ms(started), contact_approach_ms, close_ms, lift_ms, result.trajectory.points.size(),
                send_block.revision);
    result.stage = "ready";
    result.failed_group.clear();
    result.success = true;
    result.message = goal.publish_trajectory ? "dual pick submitted to bridge" : "dual pick plan ready";
  } catch (const std::exception &error) {
    result.message = error.what();
    if (send_block.revision && stream_blocks) {
      try {
        send_block(true, true);
      } catch (const std::exception &cancel_error) {
        RCLCPP_ERROR(get_logger(), "Failed to publish dual pick cancellation: %s",
                     cancel_error.what());
      }
    }
    RCLCPP_ERROR(get_logger(), "【双臂抓取】失败 ｜ %s ｜ %s ｜ %s", result.stage.c_str(),
                 result.failed_group.c_str(), result.message.c_str());
  }
  return result;
}

}  // namespace curobo_ros_cpp
