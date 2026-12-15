// SPDX-License-Identifier: Apache-2.0
// 单臂任务共享的输入校验、场景准备、轨迹提交和持物登记。
#include "single_arm_motion.hpp"
#include <algorithm>

namespace curobo_ros_cpp {

TaskResult PlanningNode::manipulate(
    const interfaces::msg::PickTask *pick, const interfaces::msg::PlaceTask *place, double timeout,
    const std::function<bool()> &cancelled,
    const std::function<void(const std::string &, const std::string &)> &feedback,
    Clock::time_point started, const std::string &task_id, bool stop_at_pick) {
  TaskResult result;
  if ((pick == nullptr) == (place == nullptr)) {
    result.message = "provide exactly one pick or place task";
    return result;
  }
  result.execution_requested = execution->enabled();
  const double task_timeout = timeout > 0. ? timeout : parameter<double>("pick_place_timeout", 180.);
  const auto timed_out = [&] { return elapsed_ms(started) >= task_timeout * 1000.; };
  const auto stopped = [&] { return cancelled() || timed_out(); };
  const char *task_name = pick ? "抓取" : "放置";
  std::string arm = "未知";
  bool opened = false;
  auto open_task = [&] {
    if (opened) return;
    RCLCPP_INFO(get_logger(), "──────── 任务开始 · %s · %s ────────", task_name, arm.c_str());
    opened = true;
  };
  auto close_task = [&](const char *status) {
    open_task();
    RCLCPP_INFO(get_logger(), "──────── 任务结束 · %s · %s ────────", task_name, status);
  };
  tasks::RestoreWorld restore{planner.get(), get_logger(), {}, std::nullopt};
  bool submitted = false;
  const bool external_stream = !execution->enabled() && !task_id.empty();
  tasks::BlockStream send_block{*this, block_pub_, task_id, result.trajectory, external_stream};
  auto check = [&] {
    if (cancelled()) throw std::runtime_error("cancelled");
    if (timed_out()) throw std::runtime_error("Action timeout");
  };
  try {
    check();
    if (cloud_mode_ != "mesh")
      throw std::invalid_argument("pick/place requires pointcloud_collision=mesh");
    if (execution->active()) throw std::runtime_error("execution busy");
    execution->clear();
    const std::string group = pick ? pick->group_name : place->group_name;
    const auto held = std::find_if(held_payloads_.begin(), held_payloads_.end(),
                                   [&](const Payload &object) { return object.group == group; });
    if (!held_payloads_.empty() && (pick || held == held_payloads_.end()))
      throw std::invalid_argument("release the confirmed held object before changing the pick arm");
    arm = arm_text(group);
    open_task();
    if (group != "left_arm" && group != "right_arm")
      throw std::invalid_argument("pick/place requires left_arm or right_arm");
    const auto gripper = robot->profile.grippers.at(group);
    const auto limits = robot->limits.at(gripper);
    auto validate_gripper = [&](double value) {
      if (!std::isfinite(value) || value < limits.first - 1e-8 || value > limits.second + 1e-8)
        throw std::invalid_argument("gripper target outside joint limits");
    };
    if (pick) {
      validate_gripper(pick->open_position);
      validate_gripper(pick->close_position);
      if (std::abs(pick->close_position - pick->open_position) < 1e-6)
        throw std::invalid_argument("pick open and close targets coincide");
    }
    if (place) validate_gripper(place->open_position);
    Payload object;
    object.group = group;
    auto size = [&](const geometry_msgs::msg::Vector3 &input) {
      Eigen::Vector3d output(input.x, input.y, input.z);
      if (output.isZero()) {
        auto values =
            parameter<std::vector<double>>("pick_place_default_object_size", {0., 0., 0.});
        if (values.size() != 3)
          throw std::invalid_argument("default object size needs three values");
        output = Eigen::Vector3d(values[0], values[1], values[2]);
      }
      if (!output.allFinite() || (output.array() <= 0).any())
        throw std::invalid_argument("object size requires finite positive values");
      return output;
    };

    auto validate_waypoint = [&](const interfaces::msg::MotionWaypoint &waypoint, bool optional) {
      if (waypoint.type.empty() && optional) {
        if (!waypoint.joint_positions.empty() || !waypoint.pose.header.frame_id.empty())
          throw std::invalid_argument("end_pose target requires an explicit type");
        return;
      }
      if (waypoint.type == "joint") {
        const auto &joints = robot->profile.groups.at(group);
        if (waypoint.joint_positions.size() != joints.size())
          throw std::invalid_argument("joint waypoint size mismatch");
        for (size_t j = 0; j < joints.size(); ++j) {
          const auto bounds = robot->limits.at(joints[j]);
          const double value = waypoint.joint_positions[j];
          if (!std::isfinite(value) || value < bounds.first || value > bounds.second)
            throw std::invalid_argument("joint waypoint outside limits");
        }
        if (!waypoint.pose.header.frame_id.empty())
          throw std::invalid_argument("joint waypoint also contains a pose");
      } else if (waypoint.type == "pose") {
        if (!waypoint.joint_positions.empty())
          throw std::invalid_argument("pose waypoint also contains joint positions");
        in_base(waypoint.pose);
      } else
        throw std::invalid_argument("waypoint.type must be joint or pose");
    };
    auto separation = [](const Transform &a, const Transform &b) {
      const double length = (a.translation() - b.translation()).norm();
      if (length < .001 || length > .5)
        throw std::invalid_argument("contact separation must be between 1mm and 0.5m");
    };
    if (pick) {
      const auto reference = in_base(pick->tool_pose),
                 contact = compose(reference, pick->pick_pose, pick->in_base_frame);
      separation(contact, compose(reference, pick->prepick_in_target, pick->in_base_frame));
      separation(contact, compose(reference, pick->lift_in_target, pick->in_base_frame));
      for (const auto &waypoint : pick->waypoints) validate_waypoint(waypoint, false);
      validate_waypoint(pick->end_pose, true);
    }
    if (place) {
      const auto reference = in_base(place->tool_pose),
                 contact = compose(reference, place->place_pose, place->in_base_frame);
      separation(contact, compose(reference, place->preplace_in_target, place->in_base_frame));
      separation(contact, compose(reference, place->retreat_in_target, place->in_base_frame));
      for (const auto &waypoint : place->waypoints) validate_waypoint(waypoint, false);
      validate_waypoint(place->end_pose, true);
    }
    const auto cloud = select_cloud(CloudFreshness::WaitForPickPlace, true);
    check();
    const auto &frozen_cloud = prepare_world(group, cloud);
    restore.capture();
    check();
    const auto initial = state(true);
    auto current = initial;
    if (place && std::abs(place->open_position - initial.at(gripper)) < 1e-6)
      throw std::invalid_argument("place release equals initial gripping position");
    planner->synchronize(group, current);
    const auto dynamic = planner->dynamic_limits(group);
    std::optional<Transform> cloud_source_pose;
    if (pick) {
      const auto reference = in_base(pick->tool_pose);
      const auto grasp = compose(reference, pick->pick_pose, pick->in_base_frame);
      object.size = size(pick->object_size);
      object.in_tool = grasp.inverse() * reference;
      object.source_pose = reference;
      if (cloud) cloud_source_pose = reference;
    } else if (held != held_payloads_.end()) {
      object = *held;
    } else {
      const auto reference = in_base(place->tool_pose);
      const auto goal = compose(reference, place->place_pose, place->in_base_frame);
      object.size = size(place->object_size);
      object.in_tool = goal.inverse() * reference;
      object.source_pose = robot->tool(current, group) * object.in_tool;
      if (cloud) cloud_source_pose = object.source_pose;
      restore.set_payloads({object});
    }
    // 冻结点云里的工件位置不随手臂移动，已确认携物在取帧时已扣除。
    auto refresh_world = [&]() {
      const auto points = cloud_source_pose
          ? exclude_box(frozen_cloud.points, *cloud_source_pose, object.size)
          : frozen_cloud.points;
      planner->set_world(points, cloud_settings_.pitch, cloud_mode_, voxel_center_,
                         voxel_dimensions_);
    };
    if (!pick && cloud_source_pose) refresh_world();
    std::vector<Trajectory> completed;
    // 把本块接到已提交轨迹末尾。控制器收到的是从任务起点开始的整段。
    auto commit = [&](Trajectory chunk) {
      if (chunk.points.empty()) return;
      check();
      completed.push_back(tasks::without_wheel_joints(chunk));
      result.trajectory = concatenate(completed);
      if (completed.size() == 1) validate_start(initial, result.trajectory);
      publish(group, initial, result.trajectory, !execution->enabled() && !external_stream);
      if (external_stream) send_block(false, false);
      execution->submit(group, result.trajectory, stopped);
      submitted = execution->enabled();
      RCLCPP_INFO(get_logger(), "【提交】第 %zu 块 ｜ 已等待 %.1f 毫秒", completed.size(),
                  elapsed_ms(started));
    };
    tasks::SingleArmMotion motion{*this, result, current, object, restore, dynamic,
                                  feedback, check, refresh_world, commit};
    if (pick)
      motion.pick(*pick, stop_at_pick);
    else
      motion.place(*place);
    commit(motion.arm_block());
    check();
    const double planning_ms = elapsed_ms(started);
    if (submitted) {
      execution->wait(stopped);
      check();
      result.execution_completed = true;
    }
    const bool register_pick = pick && !stop_at_pick;
    const bool clear_place = place && held != held_payloads_.end();
    if ((register_pick || clear_place) && (external_stream || submitted)) {
      record_held_payloads(register_pick ? Payloads{object} : planner->payloads(),
                           [&] { send_block(true, false); });
      restore.keep_payloads();
    } else {
      send_block(true, false);
    }
    const double restore_ms = restore.finish();
    result.success = true;
    result.message = "planning success";
    RCLCPP_INFO(get_logger(),
                "【任务】成功 ｜ 规划 %.1f 毫秒 ｜ 总耗时 %.1f 毫秒 ｜ 场景恢复 %.1f 毫秒 ｜ points %zu ｜ 时长 %.3f 秒 ｜ 分块 %zu",
                planning_ms, elapsed_ms(started), restore_ms, result.trajectory.points.size(),
                seconds(result.trajectory.points.back().time_from_start), completed.size());
    close_task("成功");
  } catch (const std::exception &error) {
    result.message = cancelled() ? "Action cancelled" : timed_out() ? "Action timeout" : error.what();
    if (send_block.revision && external_stream) {
      try {
        send_block(true, true);
      } catch (const std::exception &cancel_error) {
        RCLCPP_ERROR(get_logger(), "Failed to publish trajectory cancellation: %s", cancel_error.what());
      }
    }
    if (submitted) execution->cancel();
    restore.finish();
    const auto label = stage_text(result.stage);
    RCLCPP_ERROR(get_logger(), "【任务】失败 ｜ 阶段 %s ｜ 总耗时 %.1f 毫秒 ｜ 已提交 %s ｜ 错误：%s",
                 label.c_str(), elapsed_ms(started), submitted ? "是" : "否", result.message.c_str());
    close_task("失败");
  }
  return result;
}

}  // namespace curobo_ros_cpp
