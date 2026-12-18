// SPDX-License-Identifier: Apache-2.0
// 计算工具位姿与雅可比，构造工具目标并求逆解。
#include "curobo_ros_cpp/detail/ik_branch.hpp"
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

namespace curobo_ros_cpp {
// 用该组运动学求工具位姿，不经过 FCL。
std::vector<Transform> NativePlanner::forward(const std::string &name, const JointMap &state) {
  synchronize(name, state);
  auto &group = get(name);
  group.start.upload(positions(group, state));
  group.kinematics->forward(group.start.get(), group.fk_position.get(), group.fk_quaternion.get(),
                            group.fk_jacobian.get(), 1, 1);
  const auto p = group.fk_position.host(group.tools * 3),
             q = group.fk_quaternion.host(group.tools * 4);
  std::vector<Transform> result;
  for (int i = 0; i < group.tools; ++i) {
    Transform value = Transform::Identity();
    value.translation() = Eigen::Vector3d(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
    value.linear() = Eigen::Quaterniond(q[i * 4], q[i * 4 + 1], q[i * 4 + 2], q[i * 4 + 3])
                         .normalized()
                         .toRotationMatrix();
    result.push_back(value);
  }
  return result;
}
// 读取工具位置雅可比，供外部分析，规划主路径不依赖它。
Eigen::MatrixXd NativePlanner::jacobian(const std::string &name, const JointMap &state,
                                        const std::vector<std::string> &tools) {
  forward(name, state);
  auto &group = get(name);
  const auto data = group.fk_jacobian.host(group.tools * 6 * group.dof);
  Eigen::MatrixXd result(tools.size() * 6, group.dof);
  for (size_t frame = 0; frame < tools.size(); ++frame) {
    auto found = std::find(group.tool_names.begin(), group.tool_names.end(), tools[frame]);
    if (found == group.tool_names.end()) throw std::runtime_error("unknown tool frame");
    const auto offset = (found - group.tool_names.begin()) * 6 * group.dof;
    for (int row = 0; row < 6; ++row)
      for (int column = 0; column < group.dof; ++column)
        result(frame * 6 + row, column) = data[offset + row * group.dof + column];
  }
  return result;
}
// 把工具目标位置和四元数写进逆解缓冲。没给目标的工具用本求解器的正运动学，避免和 URDF 差一截。
bool NativePlanner::fill_targets(Group &group, const JointMap &state,
                                 const std::map<std::string, Transform> &targets, UprightMode mode) {
  for (const auto &target : targets)
    if (std::find(group.tool_names.begin(), group.tool_names.end(), target.first) ==
        group.tool_names.end())
      throw std::invalid_argument("unknown target tool frame " + target.first);
  group.start.upload(positions(group, state));
  group.kinematics->forward(group.start.get(), group.fk_position.get(), group.fk_quaternion.get(),
                            group.fk_jacobian.get(), 1, 1);
  const auto current_position = group.fk_position.host(group.tools * 3);
  const auto current_quaternion = group.fk_quaternion.host(group.tools * 4);
  std::vector<Transform> current(group.tools, Transform::Identity());
  for (int i = 0; i < group.tools; ++i) {
    current[i].translation() =
        Eigen::Vector3d(current_position[i * 3], current_position[i * 3 + 1], current_position[i * 3 + 2]);
    current[i].linear() = Eigen::Quaterniond(current_quaternion[i * 4], current_quaternion[i * 4 + 1],
                                             current_quaternion[i * 4 + 2], current_quaternion[i * 4 + 3])
                              .normalized()
                              .toRotationMatrix();
  }
  std::vector<float> p, q, weights(group.tools, 0.F), signs(group.tools, 1.F);
  for (int i = 0; i < group.tools; ++i) {
    const auto &name = group.tool_names[i];
    const auto found = targets.find(name);
    const auto &value = found == targets.end() ? current[i] : found->second;
    const Eigen::Quaterniond rotation(value.linear());
    p.insert(p.end(), {static_cast<float>(value.translation().x()),
                       static_cast<float>(value.translation().y()),
                       static_cast<float>(value.translation().z())});
    q.insert(q.end(), {static_cast<float>(rotation.w()), static_cast<float>(rotation.x()),
                       static_cast<float>(rotation.y()), static_cast<float>(rotation.z())});
    const bool moving_tool = found != targets.end() &&
                             ((found->second.translation() - current[i].translation()).norm() >
                                  settings.position_tolerance ||
                              Eigen::Quaterniond(found->second.linear())
                                      .angularDistance(Eigen::Quaterniond(current[i].linear())) >
                                  settings.orientation_tolerance);
    const bool held_tool = moving_tool &&
        std::any_of(payloads_.begin(), payloads_.end(), [&](const Payload &payload) {
          return robot_.profile.tools.at(payload.group) == name;
        });
    const bool prefer_tool = mode == UprightMode::Preferred && found != targets.end();
    if (settings.vertical && mode != UprightMode::Off && (prefer_tool || held_tool)) {
      weights[i] = prefer_tool ? 30000.F : (mode == UprightMode::Relaxed ? 12000.F : 10000.F);
      signs[i] = value.linear()(2, 2) >= 0 ? 1.F : -1.F;
    }
  }
  group.ik_goals.upload(p);
  group.ik_quaternions.upload(q);
  group.planner->set_tool_upright(weights, signs);
  return std::any_of(weights.begin(), weights.end(), [](float weight) { return weight > 0.F; });
}

std::string NativePlanner::ik_failure_detail(const Group &group, size_t candidates,
                                             bool collision_checked) const {
  const auto append_minimum = [](std::ostream &out, const std::vector<float> &values,
                                 const char *label, double scale) {
    double minimum = std::numeric_limits<double>::infinity();
    for (float value : values)
      if (std::isfinite(value) && value >= 0.) minimum = std::min(minimum, double(value));
    out << ", " << label << '=';
    if (std::isfinite(minimum))
      out << minimum * scale;
    else
      out << "unavailable";
  };

  std::ostringstream out;
  out << std::fixed << std::setprecision(3)
      << "IK: 0/" << candidates << " candidates passed";
  append_minimum(out, group.ik_position_error.host(candidates), "min_position_error_mm", 1000.);
  append_minimum(out, group.ik_orientation_error.host(candidates), "min_orientation_error_deg",
                 180. / std::acos(-1.));
  if (collision_checked)
    append_minimum(out, group.ik_collision.host(candidates), "min_collision_cost", 1.);
  return out.str();
}

void NativePlanner::collect_ik(const Group &group, const JointMap &state,
                               const std::vector<uint8_t> &flags, const std::vector<float> &solutions,
                               bool collision, bool first_only,
                               std::vector<std::vector<float>> &candidates, IkScreen &stats,
                               const std::vector<std::vector<float>> *tried) const {
  JointMap full = state;
  const auto wrists = wrist_coupling_columns(group.names, robot_.profile.groups);
  std::vector<double> pending;
  for (size_t seed = 0; seed < flags.size(); ++seed) {
    if (!flags[seed]) continue;
    ++stats.passed;
    const auto row = solutions.begin() + seed * group.dof;
    std::vector<float> q(row, row + group.dof);
    bool within_limits = true;
    for (int j = 0; j < group.dof; ++j)
      if (!std::isfinite(q[j]) || q[j] < group.lower[j] - 1e-6 || q[j] > group.upper[j] + 1e-6)
        within_limits = false;
    if (!within_limits) continue;
    if (auto failure = wrist_coupling_failure(wrists, q); !failure.empty()) {
      if (stats.wrist_rejections++ == 0) stats.first_wrist_failure = std::move(failure);
      continue;
    }
    const auto near = [&](const auto &rows, double radius) {
      return std::any_of(rows.begin(), rows.end(), [&](const auto &prev) {
        return joint_distance(q, prev) < radius;
      });
    };
    // Identical solutions within one batch vs. already exhausted branches across retries.
    if (near(candidates, .001) || (tried && near(*tried, .04))) continue;
    if (collision && !first_only && payloads_.empty()) {
      pending.insert(pending.end(), q.begin(), q.end());
      continue;
    }
    if (collision) {
      for (int j = 0; j < group.dof; ++j) full[group.names[j]] = q[j];
      ++stats.checked;
      if (const auto hit = robot_.check(full, group.name, true, false, payloads_)) {
        if (stats.fcl_rejections++ == 0) stats.first_collision = hit->message();
        continue;
      }
    }
    candidates.push_back(std::move(q));
    if (first_only) break;
  }
  if (pending.empty()) return;
  std::vector<std::optional<Collision>> hits;
  robot_.check_batch(state, group.names, pending, group.name, true, false, {}, {}, false, &hits);
  // Preserve seed order. Only accepted rows may suppress nearby solutions.
  for (size_t i = 0; i < hits.size(); ++i) {
    const auto row = pending.begin() + i * group.dof;
    std::vector<float> q(row, row + group.dof);
    if (std::any_of(candidates.begin(), candidates.end(),
                    [&](const auto &prev) { return joint_distance(q, prev) < .001; })) continue;
    ++stats.checked;
    if (hits[i]) {
      if (stats.fcl_rejections++ == 0) stats.first_collision = hits[i]->message();
      continue;
    }
    candidates.push_back(std::move(q));
  }
}

// 求一帧逆解。碰撞开关只影响这一次调用。
PlanResult NativePlanner::inverse_kinematics(const std::string &name, const JointMap &state,
                                             const std::map<std::string, Transform> &targets,
                                             bool collision, bool prefer_nearby,
                                             std::vector<std::vector<double>> *all_candidates) {
  synchronize(name, state);
  auto &group = get(name);
  fill_targets(group, state, targets);
  const auto start = positions(group, state);
  group.ik_current.upload(start);
  if (!collision) {
    std::vector<float> seeds;
    seeds.reserve(group.ik_seeds * group.dof);
    for (int i = 0; i < group.ik_seeds; ++i) seeds.insert(seeds.end(), start.begin(), start.end());
    group.ik_seeds_buffer.upload(seeds);
  }
  curobo::robot::IkSolveRequest request;
  request.goal_positions = group.ik_goals.get();
  request.goal_quaternions = group.ik_quaternions.get();
  request.seed_positions = collision ? nullptr : group.ik_seeds_buffer.get();
  request.current_positions = group.ik_current.get();
  request.solution = group.ik_solution.get();
  request.success = group.ik_success.get();
  request.position_error = group.ik_position_error.get();
  request.orientation_error = group.ik_orientation_error.get();
  request.collision_cost = group.ik_collision.get();
  request.num_solutions = collision ? group.ik_seeds : 1;
  const auto before = Clock::now();
  if (collision)
    group.ik->solve(request);
  else
    group.contact_ik->solve(request);
  auto success = group.ik_success.host(request.num_solutions);
  auto solutions = group.ik_solution.host(request.num_solutions * group.dof);
  PlanResult result;
  result.trajectory.joint_names = group.names;
  const bool rank_branches = collision && prefer_nearby;
  std::vector<std::vector<float>> candidates;
  IkScreen stats;
  const auto collect = [&] {
    collect_ik(group, state, success, solutions, collision, !rank_branches && !all_candidates,
               candidates, stats);
  };
  result.timing.ik_ms = elapsed_ms(before);
  collect();
  if (!collision && candidates.empty()) {
    const auto refine_start = Clock::now();
    request.num_solutions = 4;
    group.refine_ik->solve(request);
    success = group.ik_success.host(4);
    solutions = group.ik_solution.host(4 * group.dof);
    std::vector<int> order{0, 1, 2, 3};
    auto distance = [&](int row) {
      double value = 0.;
      for (int j = 0; j < group.dof; ++j)
        value += std::pow(solutions[row * group.dof + j] - start[j], 2);
      return value;
    };
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return distance(a) < distance(b); });
    auto flags = success;
    auto rows = solutions;
    for (int i = 0; i < 4; ++i) {
      success[i] = flags[order[i]];
      std::copy_n(rows.begin() + order[i] * group.dof, group.dof,
                  solutions.begin() + i * group.dof);
    }
    result.timing.ik_ms += elapsed_ms(refine_start);
    collect();
  }

  bool searched_local = false;
  if (rank_branches) {
    const IkBranchMetric metric(group.names, robot_.profile.groups);
    const auto rank = [&] {
      std::stable_sort(candidates.begin(), candidates.end(), [&](const auto &a, const auto &b) {
        return metric.score(start, a) < metric.score(start, b);
      });
    };
    rank();
    if (candidates.empty() || metric.proximal_span(start, candidates.front()) > ik_proximal_jump_rad) {
      const auto retry_started = Clock::now();
      group.ik_seeds_buffer.upload(make_local_ik_seeds(start, group.lower, group.upper, group.ik_seeds));
      request.seed_positions = group.ik_seeds_buffer.get();
      group.ik->solve(request);
      success = group.ik_success.host(request.num_solutions);
      solutions = group.ik_solution.host(request.num_solutions * group.dof);
      result.timing.ik_ms += elapsed_ms(retry_started);
      collect();
      rank();
      searched_local = true;
    }
  }
  if (!candidates.empty()) {
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions.assign(candidates.front().begin(), candidates.front().end());
    result.trajectory.points.push_back(std::move(point));
    result.success = true;
    result.message = "IK success";
    if (all_candidates)
      for (const auto &candidate : candidates)
        all_candidates->emplace_back(candidate.begin(), candidate.end());
  } else {
    if (stats.wrist_rejections > 0) {
      result.message = "J6/J7 coupled soft limit rejected " + std::to_string(stats.wrist_rejections) +
                       " IK candidates. First rejection: " + stats.first_wrist_failure;
      if (stats.fcl_rejections > 0)
        result.message += "; FCL rejected " + std::to_string(stats.fcl_rejections) +
                          " other candidates. First collision: " + stats.first_collision;
    } else if (stats.fcl_rejections > 0) {
      result.message = "FCL rejected all " + std::to_string(stats.fcl_rejections) +
                       " successful IK candidates. First collision: " + stats.first_collision;
    } else {
      result.message = ik_failure_detail(group, request.num_solutions, collision);
    }
    if (searched_local) result.message += " | 已尝试当前构型附近的 IK 种子";
  }
  return result;
}

// Distinguish environment obstruction from IK, self or payload rejection.
bool NativePlanner::endpoint_blocked_by_environment(
    Group &group, const JointMap &state, const std::map<std::string, Transform> &targets,
    const Payloads &grasp_targets) {
  const auto &name = group.name;
  const auto &joints = robot_.profile.groups.at(name);
  const auto probe = inverse_kinematics(name, state, targets, /*collision=*/false);
  if (!probe.success) return false;
  const auto &positions = probe.trajectory.points.front().positions;
  auto blocked = state;
  for (size_t i = 0; i < joints.size(); ++i) blocked[joints[i]] = positions[i];
  const std::vector<float> q(positions.begin(), positions.end());
  if (!gpu_valid(group, {q}, nullptr, /*environment=*/false) ||
      robot_.check(blocked, name, false, false, payloads_, grasp_targets)) return false;
  return robot_.check(blocked, name, true, false, payloads_, grasp_targets).has_value() ||
         !gpu_valid(group, {q}, nullptr, /*environment=*/true);
}
}  // namespace curobo_ros_cpp
