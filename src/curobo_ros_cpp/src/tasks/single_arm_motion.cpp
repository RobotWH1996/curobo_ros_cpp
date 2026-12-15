// SPDX-License-Identifier: Apache-2.0
// 单臂运动段、夹爪时序、轨迹拼接和验收。
#include "single_arm_motion.hpp"
#include <algorithm>

namespace curobo_ros_cpp::tasks {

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
}  // namespace

Trajectory without_wheel_joints(const Trajectory &trajectory) {
  std::vector<std::string> names;
  for (const auto &name : trajectory.joint_names)
    if (name.rfind("Wheel", 0) != 0) names.push_back(name);
  return names.size() == trajectory.joint_names.size() ? trajectory :
                                                         select_joints(trajectory, names);
}

void SingleArmMotion::set_stage(const std::string &stage) {
  check();
  result.stage = stage;
  feedback(stage, "planning");
}

void SingleArmMotion::add_segment(PlanResult part, const std::string &stage, bool contact,
                                  const Transform &start_pose, const Transform &end_pose,
                                  double wall_ms) {
  const auto before_state = current;
  if (!part.success) {
    RCLCPP_ERROR(node.get_logger(),
                 "【阶段失败】group=%s stage=%s ｜ 耗时 %.1f 毫秒 ｜ ik %.1f ｜ graph %.1f ｜ "
                 "trajopt %.1f ｜ fcl %.1f ｜ attempts %d ｜ %s",
                 group.c_str(), stage.c_str(), wall_ms, part.timing.ik_ms,
                 part.timing.graph_ms, part.timing.trajopt_ms, part.timing.check_ms,
                 part.timing.attempts, part.message.c_str());
    throw std::runtime_error(part.message);
  }
  check();
  auto full = expand_trajectory(part.trajectory, names, current);
  for (size_t i = 0; i < names.size(); ++i) current[names[i]] = full.points.back().positions[i];
  pending.push_back(std::move(full));
  contacts.push_back(contact);
  contact_paths.push_back({start_pose, end_pose});
  stage_states.push_back(before_state);
  stages.push_back(stage);
  const auto label = stage_text(stage);
  RCLCPP_INFO(node.get_logger(),
              "【阶段 · %s】耗时 %.1f 毫秒 ｜ ik %.1f 毫秒 ｜ graph %.1f 毫秒 ｜ trajopt %.1f 毫秒 ｜ "
              "fcl %.1f 毫秒 ｜ attempts %d ｜ points %zu",
              label.c_str(), wall_ms, part.timing.ik_ms, part.timing.graph_ms,
              part.timing.trajopt_ms, part.timing.check_ms, part.timing.attempts,
              part.trajectory.points.size());
}

void SingleArmMotion::waypoint(const interfaces::msg::MotionWaypoint &target,
                               const std::string &stage) {
  set_stage(stage);
  const auto before = Clock::now();
  PlanResult part;
  if (target.type == "joint")
    part = node.planner->plan_joint(group, current, target.joint_positions);
  else if (target.type == "pose")
    part = node.planner->plan_pose(group, current, {{tool, node.in_base(target.pose)}});
  else
    throw std::invalid_argument("waypoint.type must be joint or pose");
  add_segment(std::move(part), stage, false, Transform::Identity(), Transform::Identity(),
              elapsed_ms(before));
}

void SingleArmMotion::move_linear(const std::string &stage, const Transform &target) {
  set_stage(stage);
  const auto before = Clock::now();
  const auto start = node.robot->tool(current, group);
  node.publish_goals(stage, {{tool, target}});
  auto part = node.planner->interpolate(group, current, start, target);
  add_segment(std::move(part), stage, true, start, target, elapsed_ms(before));
}

void SingleArmMotion::approach(const std::string &pre_stage, const Transform &pre,
                               const std::string &stage, const Transform &target) {
  set_stage(pre_stage);
  node.publish_goals(pre_stage, {{tool, pre}});
  auto plan = node.planner->plan_contact_approach(group, current, {{tool, pre}}, {{tool, target}},
                                                  {}, check);
  add_segment(std::move(plan.approach), pre_stage, false, Transform::Identity(),
              Transform::Identity(), plan.approach_ms);
  set_stage(stage);
  node.publish_goals(stage, {{tool, target}});
  add_segment(std::move(plan.descent), stage, true, node.robot->tool(current, group), target,
              plan.descent_ms);
}

// 合并已经规划的手臂段，并检查接触段仍沿直线。
Trajectory SingleArmMotion::arm_block() {
  if (pending.empty()) return Trajectory{};
  const auto before = Clock::now();
  const auto requested_stage = result.stage;
  const auto &arm_joints = node.robot->profile.groups.at(group);
  const size_t deadline_index =
      std::find(contacts.begin(), contacts.end(), true) - contacts.begin();
  auto apply_opening = [&](BlendedTrajectory &candidate) {
    if (!opening) return;
    const auto time = node.robot->gripper_duration(gripper, open_from, open_to);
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
        node.planner->validate(group, stage_states[i], slice, !contacts[i] || descent, std::nullopt,
                          /*mesh_along_path=*/descent, {}, /*environment=*/!contacts[i]);
      } catch (const std::exception &error) {
        result.stage = stages[i];
        throw std::runtime_error("拼接轨迹验收失败 | segment=" + stages[i] +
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
        for (const auto &point : slice.points) {
          JointMap joints = stage_states[i];
          for (size_t j = 0; j < names.size(); ++j) joints[names[j]] = point.positions[j];
          const auto at = node.robot->tool(joints, group);
          const Eigen::Vector3d offset = at.translation() - path.start.translation();
          const double along = offset.dot(direction);
          const double lateral = node.planner->settings.path_tolerance > 0.
                                     ? node.planner->settings.path_tolerance
                                     : node.planner->settings.position_tolerance;
          if ((offset - along * direction).norm() > lateral ||
              along < -.005 || along > length + .005 || along < previous - .005 ||
              Eigen::Quaterniond(at.linear())
                      .angularDistance(a.slerp(std::clamp(along / length, 0., 1.), b)) >
                  node.planner->settings.orientation_tolerance + .005)
            throw std::runtime_error("merged contact path deviates from line");
          previous = along;
        }
        contact_fk_ms += elapsed_ms(before_fk);
      }
    }
  };
  BlendedTrajectory merged;
  double blend_ms = 0., validation_ms = 0., contact_fk_ms = 0.;
  try {
    merged = blend_trajectories(pending, arm_joints, dynamic, contacts, node.robot->limits);
    blend_ms = elapsed_ms(before);
    apply_opening(merged);
    verify_block(merged, validation_ms, contact_fk_ms);
  } catch (const std::exception &blend_error) {
    if (pending.size() <= 1) throw;
    if (blend_ms == 0.) blend_ms = elapsed_ms(before);
    RCLCPP_WARN(node.get_logger(),
                "【合并 · 回退】平滑拐角拼接或验收未通过，改用逐段零速衔接重试：%s",
                blend_error.what());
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
  RCLCPP_INFO(node.get_logger(), "【合并】%s ｜ points %zu ｜ 耗时 %.1f 毫秒 ｜ 拼接重定时 %.1f "
              "毫秒 ｜ 分段验收 %.1f 毫秒 ｜ 接触直线验收 %.1f 毫秒",
              shown.c_str(), merged.trajectory.points.size(), elapsed_ms(before),
              blend_ms, validation_ms, contact_fk_ms);
  pending.clear();
  contacts.clear();
  contact_paths.clear();
  stage_states.clear();
  stages.clear();
  return merged.trajectory;
}

// 先提交手臂，再接上夹爪闭合或释放以及停留。
void SingleArmMotion::actuate_gripper(double target, const std::string &stage) {
  set_stage(stage);
  auto block = arm_block();
  const double time = node.robot->gripper_duration(gripper, current.at(gripper), target);
  Trajectory gripper_path;
  if (time > 0)
    gripper_path =
        gripper_trajectory(names, current, gripper, target, time, node.planner->settings.dt);
  else {
    gripper_path = gripper_trajectory(names, current, gripper, target, node.planner->settings.dt,
                                      node.planner->settings.dt);
  }
  append_hold(gripper_path, node.parameter<double>("gripper_wait_time", 1.));
  current[gripper] = target;
  result.trajectories.push_back(without_wheel_joints(gripper_path));
  result.trajectory_stages.push_back(stage);
  commit(block.points.empty() ? gripper_path : concatenate({block, gripper_path}));
}

}  // namespace curobo_ros_cpp::tasks
