// SPDX-License-Identifier: Apache-2.0
// 计算工具位姿与雅可比，构造工具目标并求逆解。
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include <algorithm>
#include <iomanip>
#include <limits>
#include <random>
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
                                 const std::map<std::string, Transform> &targets, bool prefer_tool_upright) {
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
    const bool prefer_tool = prefer_tool_upright && found != targets.end();
    if (settings.vertical && (prefer_tool || held_tool)) {
      weights[i] = prefer_tool ? 30000.F : 10000.F;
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
    seeds.reserve(size_t(group.ik_seeds) * start.size());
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
  if (!collision &&
      std::none_of(success.begin(), success.end(), [](auto value) { return value != 0; })) {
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
  }

  PlanResult result;
  result.timing.ik_ms = elapsed_ms(before);
  result.trajectory.joint_names = group.names;
  std::vector<int> candidates;
  for (int seed = 0; seed < request.num_solutions; ++seed)
    if (success[seed]) candidates.push_back(seed);
  if (collision && prefer_nearby) {
    // Prioritize proximal shoulder/elbow joints (J1..J4) over wrist joints (J5..J7) to keep the
    // same kinematic branch (avoiding 180-230 deg elbow flips).
    const auto joint_weight = [&](int j) -> double {
      if (group.dof % 7 != 0) return 1.0;
      static constexpr double kArmWeights[7] = {4.0, 4.0, 3.0, 3.0, 1.0, 1.0, 0.5};
      return kArmWeights[j % 7];
    };
    const auto weighted_dist = [&](const std::vector<float> &row) -> double {
      double squared = 0.;
      for (int j = 0; j < group.dof; ++j) {
        const double delta = double(row[j]) - double(start[j]);
        squared += joint_weight(j) * delta * delta;
      }
      return squared;
    };
    const auto proximal_span = [&](const std::vector<float> &row) -> double {
      double span = 0.;
      for (int j = 0; j < group.dof; ++j)
        if (group.dof % 7 != 0 || (j % 7) < 4)
          span = std::max(span, std::abs(double(row[j]) - double(start[j])));
      return span;
    };

    std::vector<std::vector<float>> pool;
    pool.reserve(candidates.size() + group.ik_seeds);
    for (const int seed : candidates) {
      std::vector<float> row(group.dof);
      for (int j = 0; j < group.dof; ++j) row[j] = solutions[seed * group.dof + j];
      pool.push_back(std::move(row));
    }
    std::stable_sort(pool.begin(), pool.end(),
                     [&](const auto &a, const auto &b) { return weighted_dist(a) < weighted_dist(b); });

    // Branch-consistency local IK pass: if global seeds found 0 solutions OR only elbow-flipped
    // branches (J1..J4 jump > 1.4 rad), run a current-anchored perturbation pass.
    if (pool.empty() || proximal_span(pool.front()) > 1.4) {
      std::mt19937 local_rng(7919);
      std::vector<float> local_seeds;
      local_seeds.reserve(static_cast<size_t>(group.ik_seeds) * group.dof);
      static constexpr double kSigmas[3] = {0.05, 0.14, 0.28};
      for (int s = 0; s < group.ik_seeds; ++s) {
        const bool blend_default = (s >= (group.ik_seeds * 2) / 3) &&
                                   (group.default_position.size() == static_cast<size_t>(group.dof));
        const double sigma = (s == 0) ? 0.0 : (blend_default ? 0.22 : kSigmas[(s - 1) % 3]);
        std::normal_distribution<double> nd(0.0, sigma);
        for (int j = 0; j < group.dof; ++j) {
          const double anchor = blend_default
                                    ? (0.75 * double(start[j]) + 0.25 * double(group.default_position[j]))
                                    : double(start[j]);
          const double val = (s == 0) ? anchor : (anchor + nd(local_rng));
          local_seeds.push_back(static_cast<float>(
              std::clamp(val, double(group.lower[j]), double(group.upper[j]))));
        }
      }
      group.ik_seeds_buffer.upload(local_seeds);
      auto local_req = request;
      local_req.seed_positions = group.ik_seeds_buffer.get();
      group.ik->solve(local_req);
      const auto lflags = group.ik_success.host(group.ik_seeds);
      const auto lsols = group.ik_solution.host(group.ik_seeds * group.dof);
      for (int seed = 0; seed < group.ik_seeds; ++seed) {
        if (!lflags[seed]) continue;
        std::vector<float> row(group.dof);
        for (int j = 0; j < group.dof; ++j) row[j] = lsols[seed * group.dof + j];
        pool.push_back(std::move(row));
      }
      result.timing.ik_ms = elapsed_ms(before);
      std::stable_sort(pool.begin(), pool.end(),
                       [&](const auto &a, const auto &b) { return weighted_dist(a) < weighted_dist(b); });
    }

    int fcl_rejections = 0;
    std::string first_collision;
    for (const auto &row : pool) {
      JointMap full = state;
      for (int j = 0; j < group.dof; ++j) full[group.names[j]] = row[j];
      if (const auto hit = robot_.check(full, name, true, false, payloads_)) {
        if (fcl_rejections++ == 0) first_collision = hit->message();
        continue;
      }
      trajectory_msgs::msg::JointTrajectoryPoint point;
      point.positions.assign(row.begin(), row.end());
      if (all_candidates) all_candidates->push_back(point.positions);
      if (!result.success) {
        result.trajectory.points.push_back(std::move(point));
        result.success = true;
        result.message = "IK success";
      }
      if (!all_candidates) break;
    }
    if (!result.success)
      result.message = fcl_rejections > 0
                           ? "FCL rejected all " + std::to_string(fcl_rejections) +
                                 " successful IK candidates. First collision: " + first_collision
                           : ik_failure_detail(group, request.num_solutions, collision);
    return result;
  }
  int fcl_rejections = 0;
  std::string first_collision;
  for (const int seed : candidates) {
    JointMap full = state;
    for (int j = 0; j < group.dof; ++j) full[group.names[j]] = solutions[seed * group.dof + j];
    if (collision) {
      if (const auto hit = robot_.check(full, name, true, false, payloads_)) {
        if (fcl_rejections++ == 0) first_collision = hit->message();
        continue;
      }
    }
    trajectory_msgs::msg::JointTrajectoryPoint point;
    for (int j = 0; j < group.dof; ++j)
      point.positions.push_back(solutions[seed * group.dof + j]);
    if (all_candidates) all_candidates->push_back(point.positions);
    if (!result.success) {
      result.trajectory.points.push_back(std::move(point));
      result.success = true;
      result.message = "IK success";
    }
    if (!all_candidates) break;
  }
  if (!result.success)
    result.message = fcl_rejections > 0
                         ? "FCL rejected all " + std::to_string(fcl_rejections) +
                               " successful IK candidates. First collision: " + first_collision
                         : ik_failure_detail(group, request.num_solutions, collision);
  return result;
}
}  // namespace curobo_ros_cpp
