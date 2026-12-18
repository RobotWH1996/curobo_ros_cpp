// SPDX-License-Identifier: Apache-2.0
// 编排抓放阶段，合并并提交轨迹块，汇总规划和执行结果。
#include <limits>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include "curobo_ros_cpp/node.hpp"
#include "curobo_ros_cpp/detail/contact_axis.hpp"
#include "curobo_ros_cpp/detail/release_check.hpp"
#include "curobo_ros_cpp/detail/reverse_approach.hpp"
namespace curobo_ros_cpp {
namespace {
// 切出 [start, end] 上的轨迹，时间改成从 0 开始。
Trajectory interval(const Trajectory &trajectory, double start, double end) {
  Trajectory result;
  result.joint_names = trajectory.joint_names;
  TrajectorySampler sampler(trajectory);
  auto add = [&](double time) {
    const auto &value = sampler.sample(time);
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.time_from_start = duration(time - start);
    point.positions = {value.position.data(), value.position.data() + value.position.size()};
    point.velocities = {value.velocity.data(), value.velocity.data() + value.velocity.size()};
    point.accelerations = {value.acceleration.data(),
                           value.acceleration.data() + value.acceleration.size()};
    result.points.push_back(std::move(point));
  };
  add(start);
  for (const auto &point : trajectory.points) {
    double time = seconds(point.time_from_start);
    if (time > start + 1e-8 && time < end - 1e-8) add(time);
  }
  add(end);
  return result;
}
Trajectory without_wheel_joints(const Trajectory &trajectory) {
  std::vector<std::string> names;
  for (const auto &name : trajectory.joint_names)
    if (name.rfind("Wheel", 0) != 0) names.push_back(name);
  return names.size() == trajectory.joint_names.size() ? trajectory :
                                                         select_joints(trajectory, names);
}
struct ContactPath {
  Transform start, end;
};

}  // namespace
// 抓取和放置都先规划非接触段，接触段用直线插补，再按夹爪停顿点分块提交。
TaskResult PlanningNode::manipulate(
    const interfaces::msg::PickTask *pick, const interfaces::msg::PlaceTask *place, double timeout,
    const std::function<bool()> &cancelled,
    const std::function<void(const std::string &, const std::string &)> &feedback,
    Clock::time_point started, const std::string &task_id, bool stop_at_pick,
    PickHandoff *handoff, bool replay) {
  TaskResult result;
  result.execution_requested = execution->enabled();
  const bool preparing = handoff && !replay;
  std::map<std::string, PlanResult> prepared_segments;
  const double task_timeout = timeout > 0. ? timeout : parameter<double>("pick_place_timeout", 180.);
  const auto timed_out = [&] { return elapsed_ms(started) >= task_timeout * 1000.; };
  const auto stopped = [&] { return cancelled() || timed_out(); };
  const char *task_name = pick && place ? "抓放" : pick ? "抓取" : "放置";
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
  RestoreWorld restore{planner.get(), get_logger(), {}, std::nullopt};
  bool submitted = false;
  const bool external_stream = !preparing && !execution->enabled() && !task_id.empty();
  uint32_t block_revision = 0;
  builtin_interfaces::msg::Time stream_stamp;
  auto send_block = [&](bool final, bool cancel) {
    if (!external_stream) return;
    if (block_revision == 0) stream_stamp = now();
    interfaces::msg::TrajectoryBlock message;
    message.task_id = task_id;
    message.block_index = block_revision + 1;
    message.final = final;
    message.cancel = cancel;
    result.trajectory.header.frame_id = base;
    result.trajectory.header.stamp = stream_stamp;
    message.trajectory = result.trajectory;
    if (replay && !cancel) {
      validate_start(handoff->start, result.trajectory);
      handoff->before_dispatch();
      if (stopped()) throw std::runtime_error("pick handoff cancelled before dispatch");
      result.trajectory_published = true;
    }
    ++block_revision;
    block_pub_->publish(message);
    if (block_revision == 1 && !cancel)
      RCLCPP_INFO(get_logger(), "【单臂抓放 · 首块提交】block=1 ｜ points %zu ｜ 用时 %.1f 毫秒",
                  message.trajectory.points.size(), elapsed_ms(started));
  };
  auto check = [&] {
    if (cancelled()) throw std::runtime_error("cancelled");
    if (timed_out()) throw std::runtime_error("Action timeout");
  };
  try {
    check();
    if ((handoff || replay) &&
        (!pick || place || stop_at_pick || execution->enabled() ||
         (handoff && !handoff->scene) || (preparing && !task_id.empty()) ||
         (replay && (!handoff || task_id.empty() || !handoff->before_dispatch))))
      throw std::invalid_argument("pick handoff requires a full single-arm pick with external execution");
    if (cloud_mode_ != "mesh")
      throw std::invalid_argument("pick/place requires pointcloud_collision=mesh");
    if (execution->active()) throw std::runtime_error("execution busy");
    if (!handoff) execution->clear();
    const std::string group = pick ? pick->group_name : place->group_name;
    const auto held = std::find_if(held_payloads_.begin(), held_payloads_.end(),
                                   [&](const Payload &object) { return object.group == group; });
    if (!held_payloads_.empty() && (pick || held == held_payloads_.end()))
      throw std::invalid_argument("release the confirmed held object before changing the pick arm");
    arm = arm_text(group);
    open_task();
    if (group != "left_arm" && group != "right_arm")
      throw std::invalid_argument("pick/place requires left_arm or right_arm");
    if (pick && place && place->group_name != group)
      throw std::invalid_argument("pick/place groups differ");
    const auto gripper = robot->profile.grippers.at(group), tool = robot->profile.tools.at(group);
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
    double placed_object_z_offset_m = 0.;
    if (place) {
      validate_gripper(place->open_position);
      placed_object_z_offset_m = parameter<double>("placed_object_z_offset_m", 0.);
      if (!std::isfinite(placed_object_z_offset_m))
        throw std::invalid_argument("placed_object_z_offset_m must be finite");
    }
    const auto names = robot->full_joint_names;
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
    const auto cloud = handoff ? nullptr : select_cloud(CloudFreshness::WaitForPickPlace, true);
    check();
    const std::vector<Point> *frozen_points;
    if (handoff) {
      restore.capture();
      planner->restore_world(*handoff->scene);
      frozen_points = &handoff->scene->points;
    } else {
      frozen_points = &prepare_world(group, cloud, CloudFreshness::WaitForPickPlace).points;
      restore.capture();
    }
    check();
    auto initial = handoff ? handoff->start : state(true);
    if (handoff) {
      for (const auto &name : planning_joints_)
        if (!std::isfinite(initial.at(name)))
          throw std::invalid_argument("invalid pick handoff joint " + name);
    }
    if (replay) {
      const auto measured = state(true);
      const auto &arm_joints = robot->profile.groups.at(group);
      // Recheck cached arm commands against the measured body and gripper geometry.
      for (const auto &name : planning_joints_)
        if (std::find(arm_joints.begin(), arm_joints.end(), name) == arm_joints.end())
          initial[name] = measured.at(name);
    }
    auto current = initial;
    if (place && std::abs(place->open_position - (pick ? pick->close_position : initial.at(gripper))) < 1e-6)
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
      if (cloud || handoff) cloud_source_pose = reference;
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
    if (pick && !stop_at_pick) current[gripper] = pick->open_position;
    // 冻结点云里的工件位置不随手臂移动，已确认携物在取帧时已扣除。
    auto refresh_world = [&]() {
      const auto points = cloud_source_pose
          ? exclude_box(*frozen_points, *cloud_source_pose, object.size)
          : *frozen_points;
      planner->set_world(points, cloud_settings_.pitch, cloud_mode_, voxel_center_,
                         voxel_dimensions_);
    };
    if (!pick && cloud_source_pose) refresh_world();
    std::vector<Trajectory> pending, completed;
    std::vector<bool> contacts;
    std::vector<ContactPath> contact_paths;
    std::vector<JointMap> stage_states;
    std::vector<std::string> stages;
    std::string shortened_approach_stage;
    double open_from = initial.at(gripper), open_to = pick ? pick->open_position : open_from;
    bool opening = pick && !stop_at_pick;
    auto set_stage = [&](const std::string &stage) {
      check();
      result.stage = stage;
      feedback(stage, "planning");
    };
    auto cached_segment = [&](const std::string &stage) {
      const auto found = handoff->segments.find(stage);
      if (found == handoff->segments.end())
        throw std::runtime_error("pick handoff segment missing: " + stage);
      return found->second;
    };
    auto verify_replay_endpoint = [&](const Transform &target) {
      const auto achieved = robot->tool(current, group);
      if ((achieved.translation() - target.translation()).norm() >
              planner->settings.position_tolerance ||
          Eigen::Quaterniond(achieved.linear()).angularDistance(Eigen::Quaterniond(target.linear())) >
              planner->settings.orientation_tolerance)
        throw std::runtime_error("pick handoff endpoint differs from target: " + result.stage);
    };
    auto add_segment = [&](PlanResult part, const std::string &stage, bool contact,
                           const Transform &start_pose, const Transform &end_pose, double wall_ms) {
      const auto before_state = current;
      if (!part.success) {
        RCLCPP_ERROR(get_logger(),
                     "【阶段失败】group=%s stage=%s ｜ 耗时 %.1f 毫秒 ｜ ik %.1f ｜ graph %.1f ｜ "
                     "trajopt %.1f ｜ fcl %.1f ｜ attempts %d ｜ %s",
                     group.c_str(), stage.c_str(), wall_ms, part.timing.ik_ms,
                     part.timing.graph_ms, part.timing.trajopt_ms, part.timing.check_ms,
                     part.timing.attempts, part.message.c_str());
        throw std::runtime_error(part.message);
      }
      check();
      if (preparing) prepared_segments.emplace(stage, part);
      auto full = expand_trajectory(part.trajectory, names, current);
      for (size_t i = 0; i < names.size(); ++i) current[names[i]] = full.points.back().positions[i];
      pending.push_back(std::move(full));
      contacts.push_back(contact);
      contact_paths.push_back({start_pose, end_pose});
      stage_states.push_back(before_state);
      stages.push_back(stage);
      const auto label = stage_text(stage);
      RCLCPP_INFO(get_logger(),
                  "【阶段 · %s】耗时 %.1f 毫秒 ｜ ik %.1f 毫秒 ｜ graph %.1f 毫秒 ｜ trajopt %.1f 毫秒 ｜ "
                  "fcl %.1f 毫秒 ｜ attempts %d ｜ points %zu",
                  label.c_str(), wall_ms, part.timing.ik_ms, part.timing.graph_ms,
                  part.timing.trajopt_ms, part.timing.check_ms, part.timing.attempts,
                  part.trajectory.points.size());
    };
    // 规划一段非接触 OPT 或接触直线，到夹爪动作再合并。
    Trajectory inbound;
    auto move = [&](const interfaces::msg::MotionWaypoint &waypoint, const std::string &stage,
                    bool contact, const std::optional<Transform> &target) {
      set_stage(stage);
      const auto before = Clock::now();
      PlanResult part;
      const Transform start_pose = contact ? robot->tool(current, group) : Transform::Identity();
      if (target && !handoff) publish_goals(stage, {{tool, *target}});
      if (replay)
        part = cached_segment(stage);
      else if (target)
        part = contact ? planner->interpolate(group, current, start_pose, *target)
                       : planner->plan_pose(group, current, {{tool, *target}}, 3, false, true);
      else if (waypoint.type == "joint") {
        if (stage == "end" && !inbound.points.empty())
          part = detail::reverse_approach(*planner, group, current, robot->profile.groups.at(group),
                                          waypoint.joint_positions, inbound);
        if (!part.success) part = planner->plan_joint(group, current, waypoint.joint_positions, 3, true);
      }
      else if (waypoint.type == "pose")
        part = planner->plan_pose(group, current, {{tool, in_base(waypoint.pose)}}, 3, false, true);
      else
        throw std::invalid_argument("waypoint.type must be joint or pose");
      add_segment(std::move(part), stage, contact, start_pose,
                  contact ? *target : Transform::Identity(), elapsed_ms(before));
      if (replay) {
        if (target) verify_replay_endpoint(*target);
        else if (waypoint.type == "pose") verify_replay_endpoint(in_base(waypoint.pose));
      }
    };
    // 合并已经规划的手臂段，并检查接触段仍沿直线。
    auto arm_block = [&]() {
      if (pending.empty()) return Trajectory{};
      const auto before = Clock::now();
      const auto requested_stage = result.stage;
      const auto &arm_joints = robot->profile.groups.at(group);
      const size_t deadline_index =
          std::find(contacts.begin(), contacts.end(), true) - contacts.begin();
      auto apply_opening = [&](BlendedTrajectory &candidate) {
        if (!opening) return;
        const auto time = robot->gripper_duration(gripper, open_from, open_to);
        if (time > 0) {
          if (time > candidate.boundaries[deadline_index]) {
            const auto extra = time - candidate.boundaries[deadline_index];
            insert_hold(candidate.trajectory, 0., extra);
            for (size_t i = 1; i < candidate.boundaries.size(); ++i) candidate.boundaries[i] += extra;
          }
          overlay_gripper(candidate.trajectory, gripper, open_from, open_to, time);
        }
      };
      auto verify_block = [&](const BlendedTrajectory &candidate, double &validation_ms,
                              double &contact_fk_ms) {
        validation_ms = 0.;
        contact_fk_ms = 0.;
        for (size_t i = 0; i < pending.size(); ++i) {
          const auto before_validation = Clock::now();
          auto slice =
              interval(candidate.trajectory, candidate.boundaries[i], candidate.boundaries[i + 1]);
          try {
            const bool descent = stages[i] == "pick" || stages[i] == "place";
            const bool mesh_along_path = !contacts[i] || descent || replay || stages[i] == shortened_approach_stage;
            const bool retreat = stages[i] == "retreat";
            const bool lift = retreat && release_lift(contact_paths[i].start, contact_paths[i].end,
                                                      planner->settings);
            planner->validate(group, stage_states[i], slice, !contacts[i] || descent || retreat,
                              std::nullopt, mesh_along_path || retreat, {}, !contacts[i] || (retreat && !lift));
            if (lift) validate_release_exit(*planner, group, stage_states[i], slice);
          } catch (const TrajectoryCandidateRejected &error) {
            result.stage = stages[i];
            throw TrajectoryCandidateRejected("拼接轨迹验收失败 | segment=" + stages[i] +
                                     " | block_interval=[" +
                                     std::to_string(candidate.boundaries[i]) + ", " +
                                     std::to_string(candidate.boundaries[i + 1]) + "] s | " +
                                     error.what());
          }
          validation_ms += elapsed_ms(before_validation);
          if (contacts[i]) {
            const auto before_fk = Clock::now();
            const auto &path = contact_paths[i];
            const Eigen::Vector3d delta = path.end.translation() - path.start.translation();
            const double length = delta.norm();
            if (length < 1e-6) throw std::runtime_error("contact segment too short");
            const auto direction = delta / length;
            const Eigen::Quaterniond a(path.start.linear()), b(path.end.linear());
            double previous = -1.;
            auto verify_pose = [&](const auto &positions) {
              JointMap joints = stage_states[i];
              for (size_t j = 0; j < names.size(); ++j) joints[names[j]] = positions[j];
              const auto at = robot->tool(joints, group);
              const Eigen::Vector3d offset = at.translation() - path.start.translation();
              const double along = offset.dot(direction);
              const double lateral = planner->settings.path_tolerance > 0.
                                         ? planner->settings.path_tolerance
                                         : planner->settings.position_tolerance;
              if ((offset - along * direction).norm() > lateral ||
                  along < -.005 || along > length + .005 || along < previous - .005 ||
                  Eigen::Quaterniond(at.linear())
                          .angularDistance(a.slerp(std::clamp(along / length, 0., 1.), b)) >
                      planner->settings.orientation_tolerance + .005)
                throw TrajectoryCandidateRejected("merged contact path deviates from line");
              previous = along;
            };
            if (replay) {
              const auto duration_s = seconds(slice.points.back().time_from_start);
              const int count = std::max(1, static_cast<int>(std::ceil(duration_s / .02)));
              TrajectorySampler sampler(slice);
              for (int sample = 0; sample <= count; ++sample)
                verify_pose(sampler.sample(duration_s * sample / count).position);
            } else {
              for (const auto &point : slice.points) verify_pose(point.positions);
            }
            contact_fk_ms += elapsed_ms(before_fk);
          }
        }
      };
      BlendedTrajectory merged;
      double blend_ms = 0., validation_ms = 0., contact_fk_ms = 0.;
      for (double scale : {1., .5, .25}) {
        check();
        result.stage = requested_stage;
        try {
          auto trial = blend_trajectories(pending, arm_joints, dynamic, contacts, scale);
          blend_ms = elapsed_ms(before);
          apply_opening(trial);
          verify_block(trial, validation_ms, contact_fk_ms);
          if (scale < 1.) {
            const auto seam = sample_trajectory(trial.trajectory, trial.boundaries.at(1));
            RCLCPP_INFO(get_logger(), "【合并 · 缩窗】窗口 %.0f%% 通过 ｜ %s → %s ｜ 接缝速度范数 %.6f rad/s",
                        100.*scale, stages.front().c_str(), stages.back().c_str(), seam.velocity.norm());
          }
          merged = std::move(trial);
          break;
        } catch (const TrajectoryCandidateRejected &error) {
          if (pending.size() <= 1) throw;
          RCLCPP_INFO(get_logger(), "【合并 · 窗口】%.0f%% 拒绝 ｜ %s", 100.*scale, error.what());
        }
      }
      if (merged.trajectory.points.empty()) {
        check();
        blend_ms = elapsed_ms(before);
        RCLCPP_WARN(get_logger(),
                    "【合并 · 回退】平滑窗口均未通过，改用逐段零速衔接重试");
        const auto fallback_before = Clock::now();
        std::vector<Trajectory> retimed;
        retimed.reserve(pending.size());
        BlendedTrajectory unblended;
        unblended.boundaries.push_back(0.);
        for (size_t i = 0; i < pending.size(); ++i) {
          auto single = pending[i];
          if (trajectory_needs_retiming(single, arm_joints, dynamic))
            single = blend_trajectories({std::move(single)}, arm_joints, dynamic, {contacts[i]})
                         .trajectory;
          const double span = seconds(single.points.back().time_from_start) -
                              seconds(single.points.front().time_from_start);
          unblended.boundaries.push_back(seconds(duration(unblended.boundaries.back() + span)));
          retimed.push_back(std::move(single));
        }
        unblended.trajectory = concatenate(retimed);
        blend_ms += elapsed_ms(fallback_before);
        apply_opening(unblended);
        verify_block(unblended, validation_ms, contact_fk_ms);
        merged = std::move(unblended);
        result.stage = requested_stage;
      }
      opening = false;
      result.trajectories.push_back(without_wheel_joints(merged.trajectory));
      std::string labels, shown;
      for (const auto &stage : stages) {
        if (!labels.empty()) labels += "+";
        labels += stage;
        if (!shown.empty()) shown += " + ";
        shown += stage_text(stage);
      }
      result.trajectory_stages.push_back(labels);
      RCLCPP_INFO(get_logger(), "【合并】%s ｜ points %zu ｜ 耗时 %.1f 毫秒 ｜ 拼接重定时 %.1f "
                  "毫秒 ｜ 分段验收 %.1f 毫秒 ｜ 接触直线验收 %.1f 毫秒",
                  shown.c_str(), merged.trajectory.points.size(), elapsed_ms(before),
                  blend_ms, validation_ms, contact_fk_ms);
      pending.clear();
      contacts.clear();
      contact_paths.clear();
      stage_states.clear();
      stages.clear();
      shortened_approach_stage.clear();
      return merged.trajectory;
    };
    // 把本块接到已提交轨迹末尾。控制器收到的是从任务起点开始的整段。
    auto commit = [&](Trajectory chunk) {
      if (chunk.points.empty()) return;
      check();
      completed.push_back(without_wheel_joints(chunk));
      if (handoff) return;
      result.trajectory = concatenate(completed);
      if (completed.size() == 1) validate_start(initial, result.trajectory);
      publish(group, initial, result.trajectory, !execution->enabled() && !external_stream);
      if (external_stream) send_block(false, false);
      execution->submit(group, result.trajectory, stopped);
      submitted = execution->enabled();
      RCLCPP_INFO(get_logger(), "【提交】第 %zu 块 ｜ 已等待 %.1f 毫秒", completed.size(),
                  elapsed_ms(started));
    };
    // 先提交手臂，再接上夹爪闭合或释放以及停留。
    auto close = [&](double target, const std::string &stage) {
      set_stage(stage);
      auto block = arm_block();
      const bool stream_arm = external_stream && !handoff && !block.points.empty();
      if (stream_arm) commit(std::move(block));
      const double time = robot->gripper_duration(gripper, current.at(gripper), target);
      Trajectory gripper_path;
      if (time > 0)
        gripper_path =
            gripper_trajectory(names, current, gripper, target, time, planner->settings.dt);
      else {
        gripper_path = gripper_trajectory(names, current, gripper, target, planner->settings.dt,
                                          planner->settings.dt);
      }
      append_hold(gripper_path, parameter<double>("gripper_wait_time", 1.));
      current[gripper] = target;
      result.trajectories.push_back(without_wheel_joints(gripper_path));
      result.trajectory_stages.push_back(stage);
      commit(stream_arm || block.points.empty() ? gripper_path : concatenate({block, gripper_path}));
    };
    interfaces::msg::MotionWaypoint empty;
    if (pick) {
      const auto reference = in_base(pick->tool_pose);
      const auto grasp = compose(reference, pick->pick_pose, pick->in_base_frame);
      const auto prepick = compose(reference, pick->prepick_in_target, pick->in_base_frame);
      const auto lift = compose(reference, pick->lift_in_target, pick->in_base_frame);
      if ((grasp.translation() - prepick.translation()).norm() < 1e-6 ||
          (grasp.translation() - lift.translation()).norm() < 1e-6)
        throw std::invalid_argument("pick approach/lift separation required");
      // 感知可能已从点云中扣掉目标。到预抓之前，夹爪也不能穿过工件。
      planner->add_placed_object(object.source_pose, object.size);
      for (size_t i = 0; i < pick->waypoints.size(); ++i)
        move(pick->waypoints[i], "pick_via_" + std::to_string(i), false, {});
      set_stage("prepick");
      if (!handoff) publish_goals("prepick", {{tool, prepick}});
      NativePlanner::ContactApproach plan;
      if (replay) {
        if (!handoff->prepick) throw std::runtime_error("pick handoff precontact target missing");
        plan.approach = cached_segment("prepick");
        plan.descent = cached_segment("pick");
        plan.precontact.emplace(tool, *handoff->prepick);
      } else {
        plan = planner->plan_contact_approach(group, current, {{tool, prepick}},
                                             {{tool, grasp}}, {}, check,
                                             /*rrt_on_first_attempt=*/true);
      }
      if (plan.shortened) {
        if (!handoff) publish_goals("prepick", plan.precontact);
        shortened_approach_stage = "prepick";
      }
      add_segment(std::move(plan.approach), "prepick", false, Transform::Identity(), Transform::Identity(),
                  plan.approach_ms);
      if (preparing) handoff->prepick = plan.precontact.at(tool);
      if (replay) verify_replay_endpoint(plan.precontact.at(tool));
      set_stage("pick");
      if (!handoff) publish_goals("pick", {{tool, grasp}});
      add_segment(std::move(plan.descent), "pick", true, robot->tool(current, group), grasp,
                  plan.descent_ms);
      if (replay) verify_replay_endpoint(grasp);
      if (!stop_at_pick) {
        close(pick->close_position, "close");
        if (handoff) {
          // Drop the temporary grasp box and exclude the picked object from
          // this handoff's frozen cloud in one update. Keep all other boxes.
          auto lifted = *handoff->scene;
          lifted.points = exclude_box(*frozen_points, *cloud_source_pose, object.size);
          lifted.pitch = cloud_settings_.pitch;
          lifted.mode = cloud_mode_;
          lifted.center = voxel_center_;
          lifted.dimensions = voxel_dimensions_;
          planner->restore_world(lifted);
        } else {
          planner->restore_world(*restore.world);
        }
        object.source_pose = robot->tool(current, group) * object.in_tool;
        restore.set_payloads({object});
        move(empty, "lift", true, lift);
        if (!handoff) refresh_world();
        if (!pick->end_pose.type.empty()) move(pick->end_pose, "end", false, {});
      }
    }
    if (place) {
      const auto reference = in_base(place->tool_pose);
      const auto goal = compose(reference, place->place_pose, place->in_base_frame);
      const auto preplace = compose(reference, place->preplace_in_target, place->in_base_frame);
      const auto retreat = compose(reference, place->retreat_in_target, place->in_base_frame);
      if ((goal.translation() - preplace.translation()).norm() < 1e-6 ||
          (goal.translation() - retreat.translation()).norm() < 1e-6)
        throw std::invalid_argument("place approach/retreat separation required");
      for (size_t i = 0; i < place->waypoints.size(); ++i)
        move(place->waypoints[i], "place_via_" + std::to_string(i), false, {});
      set_stage("preplace");
      publish_goals("preplace", {{tool, preplace}});
      auto plan = planner->plan_contact_approach(group, current, {{tool, preplace}}, {{tool, goal}},
                                                {}, check);
      if (plan.shortened) {
        publish_goals("preplace", plan.precontact);
        shortened_approach_stage = "preplace";
      }
      if (place->waypoints.empty() && place->end_pose.type == "joint") inbound = plan.approach.trajectory;
      add_segment(std::move(plan.approach), "preplace", false, Transform::Identity(), Transform::Identity(),
                  plan.approach_ms);
      set_stage("place");
      publish_goals("place", {{tool, goal}});
      add_segment(std::move(plan.descent), "place", true, robot->tool(current, group), goal,
                  plan.descent_ms);
      close(place->open_position, "release");
      auto remaining = planner->payloads();
      remaining.erase(std::remove_if(remaining.begin(), remaining.end(),
                                     [&](const Payload &payload) { return payload.group == group; }),
                      remaining.end());
      restore.set_payloads(remaining);
      object.source_pose = robot->tool(current, group) * object.in_tool;
      object.source_pose.translation().z() += placed_object_z_offset_m;
      planner->add_placed_object(object.source_pose, object.size);
      if (!place->end_pose.type.empty() && release_lift(goal, retreat, planner->settings)) {
        set_stage("retreat");
        const auto start = robot->tool(current, group);
        const auto before = Clock::now();
        bool accepted = false;
        for (double scale : release_scales) {
          check();
          const auto scaled = contact_axis_target({{tool, goal}}, {{tool, retreat}}, scale);
          if (scaled.empty()) break;
          const auto &target = scaled.at(tool);
          auto part = planner->interpolate(group, current, start, target);
          if (!part.success) throw std::runtime_error(part.message);
          try {
            validate_release_exit(*planner, group, current, part.trajectory);
          } catch (const TrajectoryCandidateRejected &error) {
            RCLCPP_WARN(get_logger(), "【撤退终点】原轴 %.1f%% 未通过：%s", scale * 100., error.what());
            continue;
          }
          publish_goals("retreat", scaled);
          add_segment(std::move(part), "retreat", true, start, target, elapsed_ms(before));
          RCLCPP_INFO(get_logger(), "【撤退终点】原轴 %.1f%% 通过", scale * 100.);
          accepted = true;
          break;
        }
        if (!accepted) throw std::runtime_error("no collision-free release exit on contact axis");
      } else {
        move(empty, "retreat", true, retreat);
      }
      refresh_world();
      if (!place->end_pose.type.empty()) move(place->end_pose, "end", false, {});
    }
    auto remainder = arm_block();
    if (!remainder.points.empty()) commit(std::move(remainder));
    check();
    if (handoff) {
      result.trajectory = concatenate(completed);
      if (result.trajectory.points.size() < 2)
        throw std::runtime_error("pick handoff produced no complete trajectory");
      planner->validate(group, initial, result.trajectory, /*collision=*/false);
      if (replay) {
        set_stage("pick_handoff_ready");
        validate_start(handoff->start, result.trajectory);
        publish(group, initial, result.trajectory, false);
      } else {
        handoff->segments = std::move(prepared_segments);
      }
    }
    const double planning_ms = elapsed_ms(started);
    if (submitted) {
      execution->wait(stopped);
      check();
      result.execution_completed = true;
    }
    const bool register_pick = pick && !place && !stop_at_pick;
    const bool clear_place = place && !pick && held != held_payloads_.end();
    if ((register_pick || clear_place) && (external_stream || submitted)) {
      record_held_payloads(register_pick ? Payloads{object} : planner->payloads(),
                           [&] { send_block(true, false); });
      restore.keep_payloads();
    } else {
      send_block(true, false);
    }
    if (place && (external_stream || submitted)) {
      release_endpoint_ = current;
      released_objects_ = {object};
    }
    if (place && external_stream && cloud)
      result.handoff_scene = std::make_shared<const WorldState>(planner->world_state());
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
    if (block_revision && external_stream) {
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
