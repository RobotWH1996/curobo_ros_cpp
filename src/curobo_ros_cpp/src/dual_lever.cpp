// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <future>
#include <mutex>
#include "curobo_ros_cpp/node.hpp"

namespace curobo_ros_cpp {
namespace {
const Trajectory *find_stage(const TaskResult &motion, const std::string &stage) {
  const auto match = std::find(motion.trajectory_stages.begin(), motion.trajectory_stages.end(), stage);
  if (match == motion.trajectory_stages.end()) return nullptr;
  return &motion.trajectories.at(match - motion.trajectory_stages.begin());
}
}  // namespace

interfaces::action::DualLever::Result PlanningNode::dual_lever(
    const interfaces::action::DualLever::Goal &goal, const std::string &task_id,
    const std::function<bool()> &stopped,
    const std::function<void(const std::string &, const std::string &, const std::string &)> &feedback,
    const PreparedHandoff *prepared) {
  interfaces::action::DualLever::Result result;
  const std::string group = "both_arms";
  const std::array<std::string, 2> sides{"left_arm", "right_arm"};
  const std::array<const interfaces::msg::LeverTask *, 2> tasks{&goal.left, &goal.right};
  const auto started = Clock::now();
  uint32_t block_revision = 0;
  builtin_interfaces::msg::Time stream_stamp;
  const auto send_block = [&](bool final, bool cancel) {
    if (!block_revision) stream_stamp = now();
    result.trajectory.header.frame_id = base;
    result.trajectory.header.stamp = stream_stamp;
    interfaces::msg::TrajectoryBlock block;
    block.task_id = task_id;
    block.block_index = ++block_revision;
    block.final = final;
    block.cancel = cancel;
    block.trajectory = result.trajectory;
    block_pub_->publish(block);
  };
  auto check = [&] {
    if (stopped()) throw std::runtime_error("dual lever cancelled or timed out");
  };
  auto stage = [&](const std::string &name, const std::string &side, const std::string &message = "planning") {
    result.stage = name;
    result.failed_group = side;
    check();
    feedback(name, side, message);
  };

  try {
    stage("prepare", group);
    const bool opening = goal.left.sweep_rad < 0. && goal.right.sweep_rad < 0.;
    const bool closing = goal.left.sweep_rad > 0. && goal.right.sweep_rad > 0.;
    if (!opening && !closing) throw std::invalid_argument("dual lever sweeps must have the same direction");
    if (execution->active() || (goal.publish_trajectory && execution->enabled()))
      throw std::invalid_argument("dual lever publishing requires an idle SDK bridge mode");
    if (!held_payloads_.empty())
      throw std::invalid_argument("release carried objects before moving both levers");
    if (goal.publish_trajectory && (task_id.empty() || block_pub_->get_subscription_count() == 0))
      throw std::runtime_error("dual lever execution bridge is unavailable");

    stage("scene", group);
    RestoreWorld restore{planner.get(), get_logger(), {}, std::nullopt};
    if (prepared) {
      if (!closing || goal.publish_trajectory || !task_id.empty() || released_objects_.size() != 2)
        throw std::invalid_argument("dual close preparation requires a dual placement");
      restore.capture();
      planner->restore_world(*prepared->scene);
      planner->add_placed_objects(released_objects_);
    } else {
      update_world(group, CloudFreshness::WaitForPickPlace, true);
    }
    check();
    const auto initial = prepared ? prepared->start : state(true);
    const auto scene = planner->world_state();
    auto current = initial;
    std::array<TaskResult, 2> paths;
    std::array<std::vector<std::string>, 2> arms;
    std::array<std::string, 2> grippers;
    std::mutex feedback_mutex;
    const auto plan_side = [&](size_t i) {
      const auto &side = sides[i];
      const auto &task = *tasks[i];
      const auto report = [&](const std::string &name, const std::string &message) {
        std::lock_guard<std::mutex> lock(feedback_mutex);
        stage(name, side, message);
      };
      report("plan_lever", "planning");
      arms[i] = robot->profile.groups.at(side);
      grippers[i] = robot->profile.grippers.at(side);
      interfaces::action::CloseLever::Goal request;
      request.contact_start = task.contact_start;
      request.pivot = task.pivot;
      request.sweep_rad = task.sweep_rad;
      request.contact_in_ee = task.contact_in_ee;
      request.gripper_position = task.gripper_position;
      request.publish_trajectory = false;
      paths[i] = move_lever_for_group(side, request, task_id, stopped, report,
          nullptr, nullptr, &scene, {}, &initial,
          closing ? std::optional<double>(tasks[1 - i]->gripper_position) : std::nullopt);
    };
    if (opening) {
      // Materialize both per-group solvers before sharing the frozen scene.
      for (const auto &side : sides) planner->initialize(side);
      auto right = std::async(std::launch::async, plan_side, 1);
      plan_side(0);
      right.get();
    } else {
      plan_side(0);
      if (paths[0].success) plan_side(1);
    }
    for (size_t i = 0; i < paths.size(); ++i) {
      if (!paths[i].success) {
        result.failed_group = sides[i];
        result.stage = paths[i].stage;
        throw std::runtime_error(paths[i].message);
      }
    }

    const auto &arm_joints = robot->profile.groups.at(group);
    const auto limits = planner->dynamic_limits(group);
    auto names = robot->full_joint_names;
    names.erase(std::remove_if(names.begin(), names.end(),
                               [](const auto &name) { return name.rfind("Wheel", 0) == 0; }), names.end());
    auto accept = [&](Trajectory phase, bool environment) {
      retime_dynamics(phase, arm_joints, limits);
      planner->validate(group, current, phase, true, std::nullopt, true, {}, environment);
      const auto &end = phase.points.back().positions;
      for (size_t i = 0; i < names.size(); ++i) current.at(names[i]) = end[i];
      result.trajectory_stages.push_back(result.stage);
      result.trajectories.push_back(std::move(phase));
    };
    const auto inputs_for = [&](const std::string &name) {
      return std::array<const Trajectory *, 2>{find_stage(paths[0], name), find_stage(paths[1], name)};
    };
    const auto synchronize_contact = [&](const std::string &name) {
      stage(name, group);
      const auto inputs = inputs_for(name);
      if (!inputs[0] || !inputs[1])
        throw std::runtime_error("dual lever contact phase missing");
      accept(expand_trajectory(synchronized_phase(inputs, arms, current), names, current),
             /*environment=*/false);
    };
    const auto assemble = [&] {
      result.trajectory = concatenate(result.trajectories);
      if (result.trajectory.points.size() > 5000 ||
          seconds(result.trajectory.points.back().time_from_start) > 600.)
        throw std::runtime_error("dual lever trajectory exceeds the bridge capacity");
      planner->validate(group, initial, result.trajectory, /*collision=*/false);
    };

    stage("approach_above_lever", group);
    const auto approach_inputs = inputs_for(result.stage);
    double gripper_time = 0.;
    for (size_t i = 0; i < grippers.size(); ++i) {
      if (current.at(grippers[i]) != tasks[i]->gripper_position) {
        const auto [closed, open] = robot->limits.at(grippers[i]);
        gripper_time = std::max(gripper_time, robot->gripper_duration(grippers[i], closed, open));
      }
    }
    if (approach_inputs[0] || approach_inputs[1] || gripper_time > 0.) {
      auto approach = approach_inputs[0] || approach_inputs[1]
          ? expand_trajectory(synchronized_phase(approach_inputs, arms, current), names, current)
          : gripper_trajectory(names, current, grippers[0], tasks[0]->gripper_position,
                               gripper_time, planner->settings.dt);
      if (gripper_time > 0.) {
        const double duration_s = seconds(approach.points.back().time_from_start);
        if (duration_s < gripper_time) stretch_trajectory(approach, gripper_time / duration_s);
        // 两爪在接近段中闭合，在双臂停稳的上方点同时结束，桥接确认后再下探。
        const double end = seconds(approach.points.back().time_from_start);
        for (size_t i = 0; i < grippers.size(); ++i)
          overlay_gripper(approach, grippers[i], current.at(grippers[i]),
                          tasks[i]->gripper_position, end);
      }
      accept(std::move(approach), /*environment=*/true);
    }

    synchronize_contact("descend_to_lever");
    if (goal.publish_trajectory) {
      assemble();
      validate_start(initial, result.trajectory, .0005);
      check();
      send_block(false, false);
      RCLCPP_INFO(get_logger(), "【双臂拨杆 · 首块提交】block=1 ｜ points %zu ｜ 用时 %.1f 毫秒",
                  result.trajectory.points.size(), elapsed_ms(started));
    }

    synchronize_contact(opening ? "sweep_open_lever" : "sweep_close_lever");
    synchronize_contact("lift_after_lever");
    if (prepared) {
      stage("return_home", group);
      auto back = planner->plan_joint(group, current, prepared->home, 3, true);
      if (!back.success) throw std::runtime_error(back.message);
      accept(expand_trajectory(back.trajectory, names, current), true);
    }
    stage("validate", group);
    assemble();
    if (goal.publish_trajectory) {
      check();
      send_block(true, false);
      result.trajectory_published = true;
      if (opening)
        handoff_parent_ = HandoffParent{task_id, prepare_dual_pick, result.trajectory.joint_names,
            result.trajectory.points.back().positions, std::make_shared<const WorldState>(scene)};
    }
    result.stage = "ready";
    result.failed_group.clear();
    result.success = true;
    result.message = goal.publish_trajectory ? "dual lever submitted to bridge" : "dual lever plan ready";
    RCLCPP_INFO(get_logger(), "【双臂拨杆】规划 %.1f 毫秒 ｜ 同步 %zu 点 ｜ 总时长 %.3f 秒",
                elapsed_ms(started), result.trajectory.points.size(),
                seconds(result.trajectory.points.back().time_from_start));
  } catch (const std::exception &error) {
    result.message = error.what();
    if (block_revision) {
      try {
        send_block(true, true);
      } catch (const std::exception &cancel_error) {
        RCLCPP_ERROR(get_logger(), "Failed to publish dual lever cancellation: %s", cancel_error.what());
      }
    }
    RCLCPP_ERROR(get_logger(), "【双臂拨杆】失败 ｜ %s ｜ %s ｜ %s", result.stage.c_str(),
                 result.failed_group.c_str(), result.message.c_str());
  }
  return result;
}
}  // namespace curobo_ros_cpp
