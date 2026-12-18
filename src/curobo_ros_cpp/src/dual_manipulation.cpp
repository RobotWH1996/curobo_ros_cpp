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
using JointWaypoints = std::vector<std::vector<double>>;
struct DualRoute {
  JointWaypoints approach, home;
  builtin_interfaces::msg::Time capture;
};

template <class Task>
DualRoute paired_joint_route(const std::array<const Task *, 2> &tasks,
                             const std::array<std::string, 2> &sides,
                             const RobotModel &robot, const std::string &group,
                             bool prepared_pick = false) {
  const auto &left = *tasks[0], &right = *tasks[1];
  const auto has_route = [](const auto &task) {
    return !task.waypoints.empty() || !task.end_pose.type.empty() ||
           !task.end_pose.joint_positions.empty() || !task.end_pose.pose.header.frame_id.empty();
  };
  if (!has_route(left) && !has_route(right)) return DualRoute();
  if (left.waypoints.size() != right.waypoints.size())
    throw std::invalid_argument("dual joint routes require an equal number of waypoints per arm");
  const auto capture = left.tool_pose.header.stamp;
  if (capture.sec < 0 || capture.nanosec >= 1000000000U ||
      (capture.sec == 0 && capture.nanosec == 0 && !(prepared_pick && left.waypoints.empty())) ||
      capture != right.tool_pose.header.stamp)
    throw std::invalid_argument("dual joint routes require matching stamped recognition goals");

  const auto pair = [&](const auto &first, const auto &second) {
    JointMap values;
    const std::array waypoints{&first, &second};
    for (size_t side = 0; side < sides.size(); ++side) {
      const auto &names = robot.profile.groups.at(sides[side]);
      const auto &waypoint = *waypoints[side];
      const auto &q = waypoint.joint_positions;
      if (waypoint.type != "joint" || !waypoint.pose.header.frame_id.empty() ||
          q.size() != names.size() ||
          !std::all_of(q.begin(), q.end(), [](double angle) { return std::isfinite(angle); }))
        throw std::invalid_argument("dual joint routes require finite per-arm joint waypoints and end_pose");
      for (size_t i = 0; i < names.size(); ++i) {
        const auto [lower, upper] = robot.limits.at(names[i]);
        if (q[i] < lower || q[i] > upper) throw std::invalid_argument("dual waypoint outside limits: " + names[i]);
        values.emplace(names[i], q[i]);
      }
    }
    std::vector<double> q;
    for (const auto &joint : robot.profile.groups.at(group)) q.push_back(values.at(joint));
    return q;
  };
  DualRoute route;
  route.capture = capture;
  for (size_t i = 0; i < left.waypoints.size(); ++i)
    route.approach.push_back(pair(left.waypoints[i], right.waypoints[i]));
  route.home.assign(route.approach.rbegin(), route.approach.rend());
  route.home.push_back(pair(left.end_pose, right.end_pose));
  return route;
}

void set_dual_path_end(JointMap &state, const Trajectory &trajectory) {
  const auto &end = trajectory.points.back().positions;
  for (size_t i = 0; i < trajectory.joint_names.size(); ++i)
    state.at(trajectory.joint_names[i]) = end[i];
}

Trajectory stopped_dual_arm_path(PlanResult part, const std::vector<std::string> &names,
                                 const JointMap &state) {
  if (!part.success) throw std::runtime_error(part.message);
  auto path = expand_trajectory(part.trajectory, names, state);
  for (auto *point : {&path.points.front(), &path.points.back()}) {
    point->velocities.assign(names.size(), 0.);
    point->accelerations.assign(names.size(), 0.);
  }
  return path;
}

std::vector<Trajectory> plan_dual_joint_legs(
    NativePlanner &planner, const std::string &group, const JointWaypoints &targets,
    JointMap &planning_state, const std::vector<std::string> &names, const JointMap &render_state,
    const std::function<void()> &check) {
  std::vector<Trajectory> legs;
  for (const auto &target : targets) {
    check();
    const auto joint_started = Clock::now();
    auto part = planner.plan_joint(group, planning_state, target, 3, /*mesh_along_path=*/true);
    RCLCPP_INFO(rclcpp::get_logger("curobo_motion_planning_node"),
                "【双臂关节段】%zu/%zu ｜ 总计 %.1f ms ｜ OPT %.1f ｜ 检查 %.1f ｜ 尝试 %d",
                legs.size() + 1, targets.size(), elapsed_ms(joint_started), part.timing.trajopt_ms,
                part.timing.check_ms, part.timing.attempts);
    if (!part.success) throw std::runtime_error(part.message);
    set_dual_path_end(planning_state, part.trajectory);
    legs.push_back(stopped_dual_arm_path(std::move(part), names, render_state));
  }
  return legs;
}

Trajectory blend_dual_legs(std::vector<Trajectory> legs, const std::vector<std::string> &arm,
                           const DynamicLimits &dynamics) {
  if (legs.size() == 1) return std::move(legs.front());
  return blend_trajectories(legs, arm, dynamics, std::vector<bool>(legs.size(), false)).trajectory;
}

}  // namespace
interfaces::action::DualPick::Result PlanningNode::dual_pick(
    const interfaces::action::DualPick::Goal &goal, const std::string &task_id,
    Clock::time_point started, const std::function<bool()> &stopped,
    const std::function<void(const std::string &, const std::string &, const std::string &)> &feedback,
    PreparedHandoff *prepared) {
  interfaces::action::DualPick::Result result;
  const std::string group = "both_arms";
  const std::array<std::string, 2> sides{"left_arm", "right_arm"};
  const std::array<const interfaces::msg::PickTask *, 2> tasks{&goal.left, &goal.right};
  std::array<std::string, 2> grippers;
  std::array<double, 2> open{}, close{};
  std::map<std::string, Transform> prepicks, grasps, lifts;
  Payloads objects;
  const bool stream_blocks = goal.publish_trajectory && !task_id.empty();
  uint32_t block_revision = 0;
  builtin_interfaces::msg::Time stream_stamp;
  auto send_block = [&](bool final, bool cancel) {
    if (!stream_blocks) return;
    if (block_revision == 0) stream_stamp = now();
    interfaces::msg::TrajectoryBlock block;
    block.task_id = task_id;
    block.block_index = ++block_revision;
    block.final = final;
    block.cancel = cancel;
    result.trajectory.header.frame_id = base;
    result.trajectory.header.stamp = stream_stamp;
    block.trajectory = result.trajectory;
    block_pub_->publish(block);
  };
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
    const auto route = paired_joint_route(tasks, sides, *robot, group, prepared != nullptr);
    for (size_t i = 0; i < sides.size(); ++i) {
      const auto &side = sides[i];
      const auto &task = *tasks[i];
      result.failed_group = side;
      if (task.group_name != side) throw std::invalid_argument("dual pick requires the fixed arm");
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
    RestoreWorld previous{planner.get(), get_logger(), {}, std::nullopt};
    RestoreWorld restore{planner.get(), get_logger(), {}, std::nullopt};
    if (prepared) {
      if (goal.publish_trajectory || !task_id.empty()) throw std::logic_error("preparation cannot dispatch");
      previous.capture();
      planner->restore_world(*prepared->scene);
    } else {
      const auto cloud = route.home.empty() ? select_cloud(CloudFreshness::WaitForPickPlace, true)
                                            : select_scene_cloud(route.capture);
      check();
      prepare_world(group, cloud, CloudFreshness::WaitForPickPlace);
    }
    restore.capture();
    check();
    const auto initial = prepared ? prepared->start : state(true);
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
      return stopped_dual_arm_path(std::move(part), names, current);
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

    planner->add_placed_objects(objects);
    auto prepick_state = current;
    for (size_t i = 0; i < grippers.size(); ++i) {
      const double from = current.at(grippers[i]);
      if (robot->gripper_duration(grippers[i], from, open[i]) == 0.) open[i] = from;
      prepick_state.at(grippers[i]) = open[i];
    }
    const auto approach_started = Clock::now();
    if (!route.approach.empty()) stage("approach_waypoints", group);
    auto approach_start = prepick_state;
    auto legs = plan_dual_joint_legs(*planner, group, route.approach, approach_start,
                                    names, current, check);
    const double via_ms = elapsed_ms(approach_started);
    stage("prepick", group);
    publish_goals("dual_prepick", prepicks);
    auto plan = planner->plan_contact_approach(group, approach_start, prepicks, grasps, objects, check);
    if (plan.shortened) publish_goals("dual_prepick", plan.precontact);
    const double contact_approach_ms = elapsed_ms(approach_started);
    const auto accept_approach_started = Clock::now();
    legs.push_back(arm_path(std::move(plan.approach)));
    auto approach = blend_dual_legs(std::move(legs), arm, dynamics);
    if (const double opening_time = gripper_time(open); opening_time > 0.) {
      append_hold(approach, opening_time - seconds(approach.points.back().time_from_start));
      // 两侧在同一个停稳点结束张开，桥接在该点确认到位。
      const double end = seconds(approach.points.back().time_from_start);
      for (size_t i = 0; i < grippers.size(); ++i)
        overlay_gripper(approach, grippers[i], current.at(grippers[i]), open[i], end);
    }
    // GPU 沿用张开几何，FCL 从轨迹采样两侧的实际开度。
    accept(std::move(approach), prepick_state, {}, /*environment=*/true);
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
                  "（scene %.1f ｜ prepick %.1f ｜ descend %.1f ｜ approach验收 %.1f ｜ 路点 %.1f）",
                  result.trajectory.points.size(), elapsed_ms(started), scene_ms,
                  plan.approach_ms, plan.descent_ms, approach_accept_ms, via_ms);
    }

    stage("close", group);
    // The validated approach and descent use the target boxes. Remove them
    // only for the next block, before the objects become attached payloads.
    planner->restore_world(*restore.world);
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

    if (!route.home.empty()) {
      stage("return_waypoints", group);
      // 被抓起的物体由携物几何接管，冻结点云在其它位置保持原样。
      const auto &snapshot = *restore.world;
      auto points = snapshot.points;
      for (const auto &object : objects) points = exclude_box(points, object.source_pose, object.size);
      planner->set_world(points, snapshot.pitch, snapshot.mode, snapshot.center, snapshot.dimensions);
      auto return_start = current;
      auto return_legs = plan_dual_joint_legs(*planner, group, route.home, return_start,
                                             names, current, check);
      accept(blend_dual_legs(std::move(return_legs), arm, dynamics), current, {}, /*environment=*/true);
    }

    stage("validate", group);
    result.trajectory = concatenate(result.trajectories);
    validate_dynamics(result.trajectory, arm, dynamics);
    if (result.trajectory.points.size() > 5000)
      throw std::runtime_error("dual pick trajectory exceeds the bridge point capacity");
    result.trajectory.header.frame_id = base;
    result.trajectory.header.stamp =
        block_revision ? stream_stamp : builtin_interfaces::msg::Time(now());
    if (!prepared) publish(group, initial, result.trajectory, false);
    check();
    if (goal.publish_trajectory) {
      if (!block_revision) {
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
                block_revision);
    result.stage = "ready";
    result.failed_group.clear();
    result.success = true;
    if (prepared) prepared->dual_payloads = std::move(objects);
    result.message = goal.publish_trajectory ? "dual pick submitted to bridge" : "dual pick plan ready";
  } catch (const std::exception &error) {
    result.message = error.what();
    if (block_revision && stream_blocks) {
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

interfaces::action::DualPlace::Result PlanningNode::dual_place(
    const interfaces::action::DualPlace::Goal &goal, const std::string &task_id,
    Clock::time_point started, const std::function<bool()> &stopped,
    const std::function<void(const std::string &, const std::string &, const std::string &)> &feedback) {
  interfaces::action::DualPlace::Result result;
  const std::string group = "both_arms";
  const std::array<std::string, 2> sides{"left_arm", "right_arm"};
  const std::array<const interfaces::msg::PlaceTask *, 2> tasks{&goal.left, &goal.right};
  std::array<std::string, 2> grippers;
  std::array<double, 2> open{};
  std::map<std::string, Transform> preplaces, places, retreats;
  const bool stream_blocks = goal.publish_trajectory && !task_id.empty();
  uint32_t block_revision = 0;
  builtin_interfaces::msg::Time stream_stamp;
  auto send_block = [&](bool final, bool cancel) {
    if (!stream_blocks) return;
    if (block_revision == 0) stream_stamp = now();
    interfaces::msg::TrajectoryBlock block;
    block.task_id = task_id;
    block.block_index = ++block_revision;
    block.final = final;
    block.cancel = cancel;
    result.trajectory.header.frame_id = base;
    result.trajectory.header.stamp = stream_stamp;
    block.trajectory = result.trajectory;
    block_pub_->publish(block);
  };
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
    const double placed_object_z_offset_m = parameter<double>("placed_object_z_offset_m", 0.);
    if (!std::isfinite(placed_object_z_offset_m))
      throw std::invalid_argument("placed_object_z_offset_m must be finite");
    Payloads placed;
    const auto route = paired_joint_route(tasks, sides, *robot, group);
    for (size_t i = 0; i < sides.size(); ++i) {
      const auto &side = sides[i];
      const auto &task = *tasks[i];
      result.failed_group = side;
      const auto held = std::find_if(held_payloads_.begin(), held_payloads_.end(),
                                    [&](const Payload &object) { return object.group == side; });
      if (held == held_payloads_.end())
        throw std::invalid_argument("dual place requires a registered held object on " + side);
      if (task.group_name != side) throw std::invalid_argument("dual place requires the fixed arm");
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
    RestoreWorld restore{planner.get(), get_logger(), {}, std::nullopt};
    const auto cloud = route.home.empty() ? select_cloud(CloudFreshness::WaitForPickPlace, true)
                                              : select_scene_cloud(route.capture);
    check();
    prepare_world(group, cloud, CloudFreshness::WaitForPickPlace);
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
      return stopped_dual_arm_path(std::move(part), names, current);
    };

    const auto approach_started = Clock::now();
    if (!route.approach.empty()) stage("approach_waypoints", group);
    auto approach_start = current;
    auto legs = plan_dual_joint_legs(*planner, group, route.approach, approach_start,
                                    names, current, check);
    const double via_ms = elapsed_ms(approach_started);
    stage("preplace", group);
    publish_goals("dual_preplace", preplaces);
    auto plan = planner->plan_contact_approach(group, approach_start, preplaces, places, {}, check);
    if (plan.shortened) publish_goals("dual_preplace", plan.precontact);
    const double contact_approach_ms = elapsed_ms(approach_started);
    const auto accept_approach_started = Clock::now();
    legs.push_back(arm_path(std::move(plan.approach)));
    accept(blend_dual_legs(std::move(legs), arm, dynamics), {}, /*environment=*/true);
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
                  "（scene %.1f ｜ preplace %.1f ｜ descend %.1f ｜ approach验收 %.1f ｜ 路点 %.1f）",
                  result.trajectory.points.size(), elapsed_ms(started), scene_ms,
                  plan.approach_ms, plan.descent_ms, approach_accept_ms, via_ms);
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
    for (auto &object : placed) {
      object.source_pose = release_state.at(robot->profile.tools.at(object.group)) * object.in_tool;
      object.source_pose.translation().z() += placed_object_z_offset_m;
    }
    restore.set_payloads({});
    const bool lift = std::all_of(retreats.begin(), retreats.end(), [&](const auto &item) {
      return release_lift(places.at(item.first), item.second, planner->settings);
    });
    planner->add_placed_objects(placed);
    // Start at the requested stroke. A shorter approach does not imply the
    // same upper bound once the grippers are open and no payload is attached.
    bool accepted = false;
    for (const double scale : release_scales) {
      if ((!lift || route.home.empty()) && scale != 1.) break;
      check();
      auto candidate = contact_axis_target(places, retreats, scale);
      if (candidate.empty()) break;
      try {
        auto retreat = arm_path(planner->interpolate_both(current, candidate));
        if (lift) validate_release_exit(*planner, group, current, retreat);
        accept(std::move(retreat), placed, /*environment=*/!lift);
        accepted = true;
        publish_goals("dual_retreat", candidate);
        RCLCPP_INFO(get_logger(), "【双臂放置 · 撤退】原轴 %.1f%% ｜ 环境检查=%s", scale * 100.,
                    lift ? "上升终点" : "整段");
        break;
      } catch (const TrajectoryCandidateRejected &error) {
        if (!lift || route.home.empty()) throw;
        RCLCPP_WARN(get_logger(), "【双臂放置 · 撤退】原轴 %.1f%% 未通过：%s", scale * 100., error.what());
      }
    }
    if (!accepted)
      throw std::runtime_error("no collision-free dual retreat within precontact clearance");
    const double retreat_ms = elapsed_ms(retreat_started);

    if (!route.home.empty()) {
      stage("return_waypoints", group);
      PlanResult back;
      if (route.home.size() == 1)
        back = detail::reverse_approach(*planner, group, current, arm, route.home.front(),
                                        result.trajectories.front());
      if (back.success) {
        RCLCPP_INFO(get_logger(), "【双臂回程】反向复核 %.1f ms", back.timing.check_ms);
        accept(arm_path(std::move(back)), {}, true);
      } else {
        auto return_start = current;
        auto return_legs = plan_dual_joint_legs(*planner, group, route.home, return_start,
                                               names, current, check);
        accept(blend_dual_legs(std::move(return_legs), arm, dynamics), {}, true);
      }
    }

    stage("validate", group);
    result.trajectory = concatenate(result.trajectories);
    validate_dynamics(result.trajectory, arm, dynamics);
    if (result.trajectory.points.size() > 5000)
      throw std::runtime_error("dual place trajectory exceeds the bridge point capacity");
    result.trajectory.header.frame_id = base;
    result.trajectory.header.stamp =
        block_revision ? stream_stamp : builtin_interfaces::msg::Time(now());
    publish(group, initial, result.trajectory, false);
    check();
    if (goal.publish_trajectory) {
      if (!block_revision) {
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
      release_endpoint_ = current;
      released_objects_ = placed;
      if (route.home.empty() && !task_id.empty())
        handoff_parent_ = HandoffParent{task_id, prepare_dual_close, result.trajectory.joint_names,
            result.trajectory.points.back().positions, std::make_shared<const WorldState>(*restore.world)};
      result.trajectory_published = true;
    }
    RCLCPP_INFO(get_logger(),
                "【双臂放置 · 完成】总耗时 %.1f 毫秒 ｜ preplace+descend %.1f ｜ release %.1f ｜ retreat %.1f ｜ points %zu ｜ 分块 %u",
                elapsed_ms(started), contact_approach_ms, release_ms, retreat_ms, result.trajectory.points.size(),
                block_revision);
    result.stage = "ready";
    result.failed_group.clear();
    result.success = true;
    result.message = goal.publish_trajectory ? "dual place submitted to bridge" : "dual place plan ready";
  } catch (const std::exception &error) {
    result.message = error.what();
    if (block_revision && stream_blocks) {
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
