// SPDX-License-Identifier: Apache-2.0
// 直解受阻时构造几何中间点，并对组合轨迹重新验收。
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <rclcpp/rclcpp.hpp>
#include <sstream>
#include <utility>

namespace curobo_ros_cpp {
namespace {
Eigen::Vector2d outward_normal(const Eigen::Vector3d &origin, const Eigen::Vector3d &chord) {
  Eigen::Vector2d normal(-chord.y(), chord.x());
  if (normal.dot(origin.head<2>()) < 0.) normal *= -1.;
  return normal.normalized();
}
}  // namespace

// 只有一次完整 OPT 未通过时才尝试中间位姿。既定起点、终点和环境保持不变。
void NativePlanner::try_clearance_opt(Group &group, const JointMap &state,
                                      const std::map<std::string, Transform> &target_poses,
                                      const std::vector<float> &goal,
                                      bool prefer_tool_upright, PlanResult &result) {
  if (target_poses.empty()) return;
  const auto &name = group.name;
  const bool paired = name == "both_arms";
  if (paired && target_poses.size() != 2) return;
  const bool pose_goal = goal.empty();
  const auto current_tools = robot_.forward(state);
  const auto active = [&](const Payload &p) {
    return target_poses.count(robot_.profile.tools.at(p.group)) != 0;
  };
  const bool carrying = std::any_of(payloads_.begin(), payloads_.end(), active);
  const auto mode = prefer_tool_upright ? UprightMode::Preferred : UprightMode::Automatic;
  const auto mesh = CandidateValidation::MeshAlongPath;
  const auto limits = dynamic_limits(name);
  // Probe a tube around each TCP chord. The nearest occupied region sets the
  // detour location and preferred side, never the collision acceptance criteria.
  const double resolution = std::max(world_points_.empty() ? 0. : world_pitch_, settings.position_tolerance);
  double distance = std::numeric_limits<double>::infinity();
  for (const auto &[tool, pose] : target_poses)
    distance = std::min(distance, (pose.translation() - current_tools.at(tool).translation()).head<2>().norm());
  if (!carrying && distance <= 2. * resolution) return;
  double reach = 0.;
  for (const auto &[arm, tool] : robot_.profile.tools) {
    if (!target_poses.count(tool)) continue;
    for (const auto &sphere : robot_.gripper_spheres(arm, current_tools))
      reach = std::max(reach, (sphere.head<3>() - current_tools.at(tool).translation()).norm() + sphere.w());
  }
  const double radius = std::max(2. * resolution, distance / 5.);
  double nearest = radius, fraction = .5, side = 1., rise = radius;
  for (const auto &[tool, pose] : target_poses) {
    if (carrying) break;
    const auto &from = current_tools.at(tool).translation();
    const Eigen::Vector3d chord = pose.translation() - from;
    if (chord.squaredNorm() < resolution * resolution) continue;
    const auto normal = outward_normal(from, chord);
    const auto probe = [&](const Eigen::Vector3d &point) {
      const Eigen::Vector3d delta = point - from;
      const double u = delta.dot(chord) / chord.squaredNorm();
      if (u <= 0. || u >= 1.) return;
      const Eigen::Vector3d offset = delta - u * chord;
      const double gap = offset.norm();
      if (gap >= nearest) return;
      nearest = gap;
      fraction = std::clamp(u, .25, .75);
      side = offset.head<2>().dot(normal) > 0. ? -1. : 1.;
      rise = std::max(resolution, radius + offset.z());
    };
    for (const auto &point : world_points_) probe(point.cast<double>());
    const auto probe_box = [&](const curobo::robot::Cuboid &box) {
      const auto &p = box.pose.position;
      const auto &q = box.pose.quaternion;
      const auto &d = box.dimensions;
      const Eigen::Vector3d center(p[0], p[1], p[2]), half(d[0] / 2., d[1] / 2., d[2] / 2.);
      const auto rotation = Eigen::Quaterniond(q[0], q[1], q[2], q[3]).normalized().toRotationMatrix();
      const int steps = std::max(2, static_cast<int>(std::ceil(chord.norm() / radius)));
      for (int i = 1; i < steps; ++i) {
        const Eigen::Vector3d local = rotation.transpose() * (from + chord * (double(i) / steps) - center);
        probe(center + rotation * local.cwiseMax(-half).cwiseMin(half));
      }
    };
    for (const auto &box : static_boxes_) probe_box(box);
    for (const auto &box : placed_boxes_) probe_box(box);
  }
  struct Via {
    bool optimize;
    double height, lateral;
    double withdrawal = 0.;
    bool axial = false;
  };
  std::vector<Via> options;
  std::map<std::string, Eigen::Vector3d> axial_exit;
  if (carrying) {
    double height = resolution;
    for (const auto &payload : payloads_) {
      if (!active(payload)) continue;
      const auto &tool = current_tools.at(robot_.profile.tools.at(payload.group));
      const Eigen::Matrix3d rotation = tool.linear() * payload.in_tool.linear();
      height = std::max(height, rotation.row(2).cwiseAbs().dot(payload.size));
    }
    for (double ratio : {1./3., 2./3., 1.}) options.push_back({false, height * ratio, 0.});
    if (!paired && !probe_voxels_.empty() && target_poses.size() == 1 &&
        robot_.profile.tools.count(name) && target_poses.count(robot_.profile.tools.at(name))) {
      const auto &tool = target_poses.begin()->first;
      const auto exit = cloud_exit(group, state, current_tools.at(tool), target_poses.begin()->second);
      if (!exit.isZero()) {
        axial_exit[tool] = exit;
        options.push_back({false, 0., 0., exit.norm(), true});
      }
    }
  } else {
    if (!pose_goal) {
      options.push_back({false, 0., 0., reach > 0. ? .75 * reach : .4 * distance});
      // A diagonal return can sweep a finger sideways before the wrist is
      // clear. Also try translating back along the rigid tool assembly.
      for (const auto &link : group.probes) {
        if (!link.fixed_to_tool || !target_poses.count(link.tool)) continue;
        const auto &tcp = current_tools.at(link.tool).translation();
        const Eigen::Vector3d axis = current_tools.at(link.name).translation() - tcp;
        if (axis.norm() <= resolution || axis.dot(target_poses.at(link.tool).translation() - tcp) <= 0.)
          continue;
        const auto prev = axial_exit.find(link.tool);
        if (prev == axial_exit.end() || axis.squaredNorm() > prev->second.squaredNorm())
          axial_exit[link.tool] = axis;
      }
      if (axial_exit.size() == target_poses.size())
        options.push_back({false, 0., 0., options.front().withdrawal, true});
      // If the tool is about to descend while retracting, clear the near
      // edge with the wrist still in its departure orientation.
      const bool descending = std::any_of(target_poses.begin(), target_poses.end(), [&](const auto &item) {
        return current_tools.at(item.first).translation().z() - item.second.translation().z() > radius;
      });
      if (descending) options.push_back({false, radius / 2., 0., options.front().withdrawal});
      // A short withdrawal can leave the wrist under an overhang. Also
      // consider clearing the complete gripper before rotating the arm.
      const double full = reach > 0. ? reach + radius : distance - radius;
      if (std::min(full, .75 * distance) > options.front().withdrawal + resolution)
        options.push_back({false, 0., 0., full});
    }
    // A centered lift leaves room to rotate into a fixed joint endpoint.
    options.push_back({true, pose_goal ? rise : radius, 0.});
    const double lateral = side * (2. * radius - nearest);
    options.push_back({true, rise / 2., lateral});
    options.push_back({true, rise / 2., -lateral});
  }
  for (const auto &[optimize, height, lateral, withdrawal, axial] : options) {
    auto via = target_poses;
    for (auto &[tool, pose] : via) {
      const auto &from = current_tools.at(tool);
      const Eigen::Vector3d chord = pose.translation() - from.translation();
      if (optimize) {
        const double u = !pose_goal && lateral == 0. ? .5 : fraction;
        pose.translation().head<2>() = from.translation().head<2>() + u * chord.head<2>() +
                                       lateral * outward_normal(from.translation(), chord);
        pose.translation().z() = std::max(from.translation().z(), pose.translation().z()) + height;
        pose.linear() = Eigen::Quaterniond(from.linear())
                            .slerp(u, Eigen::Quaterniond(pose.linear())).toRotationMatrix();
      } else {
        pose = from;
        pose.translation().z() += height;
        if (axial) {
          const auto &axis = axial_exit.at(tool);
          pose.translation() += std::min(withdrawal, axis.norm()) * axis.normalized();
        } else if (!carrying) {
          const double travel = chord.head<2>().norm();
          const double step = std::min(.75 * travel, withdrawal);
          pose.translation().head<2>() += step * chord.head<2>().normalized();
        }
      }
    }
    try {
      PlanResult first;
      if (optimize) {
        fill_targets(group, state, via);
        first = solve(group, state, {}, 1, true, false, false, mesh, false);
      } else {
        first = paired ? interpolate_both(state, via)
                       : interpolate(name, state, current_tools.at(via.begin()->first), via.begin()->second);
      }
      result.timing += first.timing;
      if (!first.success) continue;
      if (!optimize) {
        retime_dynamics(first.trajectory, group.names, limits);
        validate(name, state, first.trajectory, true, std::nullopt, true);
      }
      auto at = state;
      const auto &end = first.trajectory.points.back();
      for (size_t j = 0; j < group.names.size(); ++j) at[group.names[j]] = end.positions[j];
      const bool upright = fill_targets(group, at, target_poses, optimize ? mode : UprightMode::Off);
      std::vector<std::vector<float>> goals;
      if (!pose_goal) goals.push_back(goal);
      auto tail = solve(group, at, goals, (pose_goal || upright) ? 2 : 1, pose_goal, false,
                        false, mesh, upright);
      result.timing += tail.timing;
      if (!tail.success) continue;
      const auto check_start = Clock::now();
      auto combined = carrying ? concatenate({first.trajectory, tail.trajectory})
                               : blend_trajectories({first.trajectory, tail.trajectory}, group.names,
                                                    limits, {false, false}).trajectory;
      validate(name, state, combined, true, std::nullopt, true);
      result.timing.check_ms += elapsed_ms(check_start);
      result.trajectory = std::move(combined);
      result.success = true;
      result.message = "planning success";
      RCLCPP_INFO(rclcpp::get_logger("curobo_motion_planning_node"),
                  "【OPT · 长路径】%s ｜ %s ｜ 高差 %.0f mm ｜ 侧移 %.0f mm",
                  name.c_str(), optimize ? "两段优化" : (axial ? "沿工具轴退出 + 优化" : "直线 + 优化"),
                  height * 1000., lateral * 1000.);
      break;
    } catch (const ContactPathFailure &error) {
      RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"),
                   "【OPT · 长路径】候选不满足约束：%s", error.what());
    } catch (const TrajectoryCandidateRejected &error) {
      RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"),
                   "【OPT · 长路径】轨迹未通过验收：%s", error.what());
    }
  }
  fill_targets(group, state, target_poses, mode);
}

std::string NativePlanner::missing_paired_group() const {
  const auto knots = std::to_string(settings.knots);
  for (const auto *side : {"left_arm", "right_arm"}) {
    if (groups_.count(side)) continue;
    const auto folder = std::filesystem::path(artifacts_) / side;
    if (!robot_.profile.groups.count(side) ||
        (!std::filesystem::exists(folder / "opt" / knots / "deployment.json") &&
         !std::filesystem::exists(folder / knots / "deployment.json")))
      return side;
  }
  return {};
}

// 两次分臂求解只提供候选，最终要在同一时间轴上验收双臂和所有携物。
void NativePlanner::try_paired_opt(const JointMap &state, const std::vector<double> &joint_goal,
                                   const std::map<std::string, Transform> &pose_goals,
                                   bool prefer_tool_upright, PlanResult &result, bool single_pass) {
  const std::array<std::string, 2> sides{"left_arm", "right_arm"};
  if (auto missing = missing_paired_group(); !missing.empty()) {
    result.message += " | paired OPT unavailable: missing " + missing + " deployment";
    return;
  }
  std::array<std::vector<std::string>, 2> arms;
  std::array<Trajectory, 2> paths;
  size_t offset = 0;
  for (size_t i = 0; i < sides.size(); ++i) {
    const auto &side = sides[i];
    arms[i] = robot_.profile.groups.at(side);
    PlanResult branch;
    if (!joint_goal.empty()) {
      const auto begin = joint_goal.begin() + offset;
      const std::vector<double> target(begin, begin + arms[i].size());
      if (single_pass) {
        synchronize(side, state);
        auto &arm = get(side);
        auto end = state;
        for (size_t j = 0; j < target.size(); ++j) end[arms[i][j]] = target[j];
        const auto &tool = robot_.profile.tools.at(side);
        const bool upright = fill_targets(arm, state, {{tool, robot_.tool(end, side)}}, UprightMode::Preferred);
        // Once one arm is feasible, allow the other an OPT retry without
        // the upright preference before discarding the complete pair.
        const int attempts = i > 0 && upright ? 2 : 1;
        branch = solve(arm, state, {std::vector<float>(target.begin(), target.end())}, attempts, false,
                       false, false, CandidateValidation::ReturnSegment, upright);
      } else {
        branch = plan_joint(side, state, target, 3, true);
      }
      offset += arms[i].size();
    } else {
      const auto &tool = robot_.profile.tools.at(side);
      if (!pose_goals.count(tool)) continue;
      const auto start = Clock::now();
      branch = plan_pose(side, state, {{tool, pose_goals.at(tool)}}, 3, false, true,
                         prefer_tool_upright);
      RCLCPP_INFO(rclcpp::get_logger("curobo_motion_planning_node"),
                  "OPT paired %s total=%.2f ik=%.2f opt=%.2f checks=%.2f attempts=%d",
                  side.c_str(), elapsed_ms(start), branch.timing.ik_ms, branch.timing.trajopt_ms,
                  branch.timing.check_ms, int(branch.timing.attempts));
    }
    result.timing += branch.timing;
    if (!branch.success) {
      result.message += " | paired OPT " + side + ": " + branch.message;
      return;
    }
    paths[i] = std::move(branch.trajectory);
  }

  // A detour in just one arm stretches the entire synchronized motion.
  // Retry that arm once with relaxed upright preference. Preserve the
  // original pair until the shorter pair passes combined validation.
  std::array<Trajectory, 2> alternative;
  if (single_pass && !joint_goal.empty() && payloads_.empty() && settings.vertical) {
    const auto travel = [](const Trajectory &path) {
      double length = 0.;
      for (size_t i = 1; i < path.points.size(); ++i)
        for (size_t j = 0; j < path.joint_names.size(); ++j)
          length += std::abs(path.points[i].positions[j] - path.points[i-1].positions[j]);
      return length;
    };
    const size_t slow = seconds(paths[1].points.back().time_from_start) >
                        seconds(paths[0].points.back().time_from_start);
    const auto &path = paths[slow];
    const auto &goal = path.points.back().positions;
    double chord = 0.;
    for (size_t j = 0; j < goal.size(); ++j)
      chord += std::abs(goal[j] - path.points.front().positions[j]);
    const double length = travel(path);
    if (chord > 0. && length > 1.6 * chord) {
      auto &arm = get(sides[slow]);
      synchronize(sides[slow], state);
      auto end = state;
      for (size_t j = 0; j < goal.size(); ++j) end[arms[slow][j]] = goal[j];
      const std::map<std::string, Transform> target{
          {robot_.profile.tools.at(sides[slow]), robot_.tool(end, sides[slow])}};
      fill_targets(arm, state, target, UprightMode::Off);
      auto shorter = solve(arm, state, {std::vector<float>(goal.begin(), goal.end())},
                           1, false, false, false, CandidateValidation::ReturnSegment, false);
      fill_targets(arm, state, target, UprightMode::Preferred);
      result.timing += shorter.timing;
      if (shorter.success && travel(shorter.trajectory) < length &&
          seconds(shorter.trajectory.points.back().time_from_start) <
          seconds(path.points.back().time_from_start)) {
        alternative = paths;
        alternative[slow] = std::move(shorter.trajectory);
      }
    }
  }
  const auto checked = Clock::now();
  // 错峰只能解决途中的冲突。先排除两臂各自可达、组合后末端互撞的情况。
  if (joint_goal.empty()) {
    auto endpoint = state;
    for (const auto &path : paths)
      if (!path.points.empty())
        for (size_t j = 0; j < path.joint_names.size(); ++j)
          endpoint[path.joint_names[j]] = path.points.back().positions[j];
    auto &both = get("both_arms");
    const auto q = positions(both, endpoint);
    if (configuration_violations(both, {q}).front()) {
      result.message += " 双臂合并终点未通过验收：" + configuration_failure_detail(both, state, q);
      result.timing.check_ms += elapsed_ms(checked);
      return;
    }
  }
  const auto limits = dynamic_limits("both_arms");
  const bool paired = !paths[0].points.empty() && !paths[1].points.empty();
  // 同步时两臂可能互相挡住，再尝试两种先后顺序，只拉长时序。
  for (int lead : {-2, -1, 0, 1}) {
    if (lead == -2 && alternative[0].points.empty()) continue;
    if (lead >= 0 && !paired) break;
    auto aligned = lead == -2 ? alternative : paths;
    if (lead >= 0) {
      // 原生 OPT 的端点加速度未必为零。插入停留前固定接缝导数，随后整体重定时并复验。
      for (auto *point : {&aligned[lead].points.back(), &aligned[1 - lead].points.front()}) {
        point->velocities.assign(point->positions.size(), 0.);
        point->accelerations.assign(point->positions.size(), 0.);
      }
      const double delay = .25 * std::min(seconds(paths[0].points.back().time_from_start),
                                          seconds(paths[1].points.back().time_from_start));
      append_hold(aligned[lead], delay);
      insert_hold(aligned[1 - lead], 0., delay);
    }
    auto path = synchronized_phase({aligned[0].points.empty() ? nullptr : &aligned[0],
                                    aligned[1].points.empty() ? nullptr : &aligned[1]}, arms, state);
    retime_dynamics(path, robot_.profile.groups.at("both_arms"), limits);
    if (lead == -2 && seconds(path.points.back().time_from_start) >=
        std::max(seconds(paths[0].points.back().time_from_start),
                 seconds(paths[1].points.back().time_from_start))) continue;
    try {
      validate("both_arms", state, path, true, std::nullopt, true);
    } catch (const TrajectoryCandidateRejected &error) {
      if (lead < 0) result.message += std::string(" | paired OPT: ") + error.what();
      continue;
    }
    result.success = true;
    result.message = "planning success";
    result.trajectory = std::move(path);
    RCLCPP_INFO(rclcpp::get_logger("curobo_motion_planning_node"),
                "【OPT · 双臂协同】%s，双臂整轨验收通过",
                lead < 0 ? "同步" : (lead == 0 ? "左臂先行" : "右臂先行"));
    break;
  }
  result.timing.check_ms += elapsed_ms(checked);
}

}  // namespace curobo_ros_cpp
