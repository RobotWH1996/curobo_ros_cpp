// SPDX-License-Identifier: Apache-2.0
// 双臂同步放置，按预放置、下降、释放、撤退顺序规划。
#include "pick_place_support.hpp"
#include <algorithm>
#include <iomanip>
#include <sstream>

namespace curobo_ros_cpp {

interfaces::action::DualPlace::Result PlanningNode::dual_place(
    const interfaces::action::DualPlace::Goal &goal, const std::string &task_id,
    const std::function<bool()> &stopped,
    const std::function<void(const std::string &, const std::string &, const std::string &)> &feedback) {
  interfaces::action::DualPlace::Result result;
  const auto started = Clock::now();
  const std::string group = "both_arms";
  const std::array<std::string, 2> sides{"left_arm", "right_arm"};
  const std::array<const interfaces::msg::PlaceTask *, 2> tasks{&goal.left, &goal.right};
  std::array<std::string, 2> grippers;
  std::array<double, 2> open{};
  std::map<std::string, Transform> preplaces, places, retreats;
  const bool stream_blocks = goal.publish_trajectory && !task_id.empty();
  tasks::BlockStream send_block{*this, block_pub_, task_id, result.trajectory, stream_blocks};
  auto check = [&] {
    if (stopped()) throw std::runtime_error("dual place cancelled or timed out");
  };
  auto stage = [&](const std::string &name, const std::string &side) {
    result.stage = name;
    result.failed_group = side;
    check();
    feedback(name, side, "planning");
  };

  try {
    stage("prepare", group);
    if (cloud_mode_ != "mesh") throw std::invalid_argument("dual place requires pointcloud_collision=mesh");
    if (execution->active() || (goal.publish_trajectory && execution->enabled()))
      throw std::invalid_argument("dual place publishing requires an idle SDK bridge mode");
    Payloads placed;
    for (size_t i = 0; i < sides.size(); ++i) {
      const auto &side = sides[i];
      const auto &task = *tasks[i];
      result.failed_group = side;
      const auto held = std::find_if(held_payloads_.begin(), held_payloads_.end(),
                                    [&](const Payload &object) { return object.group == side; });
      if (held == held_payloads_.end())
        throw std::invalid_argument("dual place requires a registered held object on " + side);
      if (task.group_name != side || !task.waypoints.empty() || !task.end_pose.type.empty() ||
          !task.end_pose.joint_positions.empty() || !task.end_pose.pose.header.frame_id.empty())
        throw std::invalid_argument("dual place requires the fixed arm and empty waypoints/end_pose");
      grippers[i] = robot->profile.grippers.at(side);
      open[i] = task.open_position;
      const auto [lower, upper] = robot->limits.at(grippers[i]);
      if (!(open[i] >= lower && open[i] <= upper))
        throw std::invalid_argument("dual place gripper target outside URDF limits");
      const auto &tool = robot->profile.tools.at(side);
      const auto reference = in_base(task.tool_pose);
      const auto place = compose(reference, task.place_pose, task.in_base_frame);
      const auto preplace = compose(reference, task.preplace_in_target, task.in_base_frame);
      const auto retreat = compose(reference, task.retreat_in_target, task.in_base_frame);
      const double descent = (preplace.translation() - place.translation()).norm();
      const double rise = (retreat.translation() - place.translation()).norm();
      if (descent < .001 || descent > .5 || rise < .001 || rise > .5)
        throw std::invalid_argument("dual place contact paths must be between 1mm and 0.5m");
      preplaces.emplace(tool, preplace);
      places.emplace(tool, place);
      retreats.emplace(tool, retreat);
      placed.push_back(*held);
    }
    if ((places.begin()->second.translation() - places.rbegin()->second.translation()).norm() < .001)
      throw std::invalid_argument("dual place requires two distinct destinations");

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
    double release_time = 0.;
    for (size_t i = 0; i < grippers.size(); ++i) {
      const double delta = open[i] - current.at(grippers[i]);
      if (delta < -1e-8) {
        result.failed_group = sides[i];
        throw std::invalid_argument("dual place release target would close the gripper");
      }
      if (delta > 1e-8) {
        const auto [lower, upper] = robot->limits.at(grippers[i]);
        release_time = std::max(release_time, robot->gripper_duration(grippers[i], upper, lower));
      } else {
        open[i] = current.at(grippers[i]);
      }
    }
    const double scene_ms = elapsed_ms(scene_started);

    auto accept = [&](Trajectory trajectory, const Payloads &targets, bool environment,
                      bool already_validated = false) {
      const double scale = retime_dynamics(trajectory, arm, dynamics);
      if (!already_validated || scale > 1.)
        planner->validate(group, current, trajectory, true, std::nullopt, true, targets, environment);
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

    stage("preplace", group);
    publish_goals("dual_preplace", preplaces);
    const auto approach_started = Clock::now();
    auto plan = planner->plan_contact_approach(group, current, preplaces, places, {}, check);
    const double contact_approach_ms = elapsed_ms(approach_started);
    const auto accept_approach_started = Clock::now();
    const bool reuse = tasks::reusable_approach(plan.approach, arm);
    accept(arm_path(std::move(plan.approach)), {}, /*environment=*/true, reuse);
    const double approach_accept_ms = elapsed_ms(accept_approach_started);
    stage("descend", group);
    publish_goals("dual_place", places);
    accept(arm_path(std::move(plan.descent)), {}, /*environment=*/false,
           /*already_validated=*/true);

    if (stream_blocks) {
      result.trajectory = concatenate(result.trajectories);
      validate_dynamics(result.trajectory, arm, dynamics);
      if (result.trajectory.points.size() > 5000)
        throw std::runtime_error("dual place trajectory exceeds the bridge point capacity");
      validate_start(initial, result.trajectory, .0005);
      check();
      send_block(false, false);
      RCLCPP_INFO(get_logger(),
                  "【双臂放置 · 首块提交】block=1 ｜ points %zu ｜ 用时 %.1f 毫秒"
                  "（scene %.1f ｜ preplace %.1f ｜ descend %.1f ｜ approach验收 %.1f）",
                  result.trajectory.points.size(), elapsed_ms(started), scene_ms,
                  plan.approach_ms, plan.descent_ms, approach_accept_ms);
    }

    stage("release", group);
    const auto release_started = Clock::now();
    if (release_time > 0.) {
      auto path = gripper_trajectory(names, current, grippers[0], open[0], release_time,
                                     planner->settings.dt);
      overlay_gripper(path, grippers[1], current.at(grippers[1]), open[1], release_time);
      append_hold(path, parameter<double>("gripper_wait_time", 1.));
      accept(std::move(path), {}, /*environment=*/false);
    }
    const double release_ms = elapsed_ms(release_started);

    stage("retreat", group);
    const auto retreat_started = Clock::now();
    const auto release_state = robot->forward(current);
    for (auto &object : placed)
      object.source_pose = release_state.at(robot->profile.tools.at(object.group)) * object.in_tool;
    restore.set_payloads({});
    publish_goals("dual_retreat", retreats);
    // 脱离接触时仍检查两个已放物体，只有各自的接触指尖可贴近。
    accept(arm_path(planner->interpolate_both(current, retreats)), placed, /*environment=*/false);
    const double retreat_ms = elapsed_ms(retreat_started);

    stage("validate", group);
    result.trajectory = concatenate(result.trajectories);
    validate_dynamics(result.trajectory, arm, dynamics);
    if (result.trajectory.points.size() > 5000)
      throw std::runtime_error("dual place trajectory exceeds the bridge point capacity");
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
      record_held_payloads({}, [&] {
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
                "【双臂放置 · 完成】总耗时 %.1f 毫秒 ｜ preplace+descend %.1f ｜ release %.1f ｜ retreat %.1f ｜ points %zu ｜ 分块 %u",
                elapsed_ms(started), contact_approach_ms, release_ms, retreat_ms, result.trajectory.points.size(),
                send_block.revision);
    result.stage = "ready";
    result.failed_group.clear();
    result.success = true;
    result.message = goal.publish_trajectory ? "dual place submitted to bridge" : "dual place plan ready";
  } catch (const std::exception &error) {
    result.message = error.what();
    if (send_block.revision && stream_blocks) {
      try {
        send_block(true, true);
      } catch (const std::exception &cancel_error) {
        RCLCPP_ERROR(get_logger(), "Failed to publish dual place cancellation: %s",
                     cancel_error.what());
      }
    }
    RCLCPP_ERROR(get_logger(), "【双臂放置】失败 ｜ %s ｜ %s ｜ %s", result.stage.c_str(),
                 result.failed_group.c_str(), error.what());
  }
  return result;
}

}  // namespace curobo_ros_cpp
