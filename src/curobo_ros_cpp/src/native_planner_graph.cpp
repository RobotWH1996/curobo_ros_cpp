// SPDX-License-Identifier: Apache-2.0
// 显式启用图搜索时的路径构建与严格验收。
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include "curobo_ros_cpp/detail/ik_branch.hpp"
#include "curobo_ros_cpp/wrist_coupling.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <queue>
#include <random>
#include <rclcpp/rclcpp.hpp>
#include <sstream>
#include <utility>

namespace curobo_ros_cpp {
namespace {
using JointPath = std::vector<std::vector<float>>;
// Zero derivatives at each turn make the quintic interpolation stay on the checked line.
Trajectory stopped_polyline(const std::vector<std::string> &names, const JointPath &path,
                            const DynamicLimits &limits) {
  Trajectory trajectory;
  trajectory.joint_names = names;
  double time = 0.;
  for (size_t i = 0; i < path.size(); ++i) {
    if (i > 0) {
      double segment_time = .04;
      for (size_t j = 0; j < names.size(); ++j) {
        const double delta = std::abs(static_cast<double>(path[i][j]) - path[i - 1][j]);
        segment_time = std::max({segment_time, 1.875 * delta / limits.velocity[j],
                                std::sqrt((10. / std::sqrt(3.)) * delta / limits.acceleration[j]),
                                std::cbrt(60. * delta / limits.jerk[j])});
      }
      time += 1.01 * segment_time;
    }
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions.assign(path[i].begin(), path[i].end());
    point.velocities.resize(names.size(), 0.);
    point.accelerations.resize(names.size(), 0.);
    point.time_from_start = duration(time);
    trajectory.points.push_back(std::move(point));
  }
  return trajectory;
}

}  // namespace

// 复用 RRT 折线，否则按严格 GPU 判定搜索一条新的 PRM 路线。
PlanResult NativePlanner::plan_prm(Group &group, const JointMap &state,
                                   const std::vector<float> &goal,
                                   const std::vector<JointPath> &rrt_paths) {
  const auto roadmap_started = Clock::now();
  const auto start = positions(group, state);
  const auto wrists = wrist_coupling_columns(group.names, robot_.profile.groups);
  const auto logger = rclcpp::get_logger("curobo_motion_planning_node");
  const auto limits = dynamic_limits(group.name);
  PlanResult result;

  const auto strict = [&](const JointPath &rows) {
    std::vector<uint8_t> invalid;
    invalid.reserve(rows.size());
    const size_t capacity = group.capacity;
    for (size_t begin = 0; begin < rows.size(); begin += capacity) {
      const size_t end = std::min(begin + capacity, rows.size());
      const JointPath batch(rows.begin() + begin, rows.begin() + end);
      const auto flags = gpu_violations(group, batch);
      for (size_t i = 0; i < flags.size(); ++i)
        invalid.push_back(flags[i] || !wrist_coupling_failure(wrists, batch[i]).empty());
    }
    return invalid;
  };
  const auto edge_samples = [&](const auto &a, const auto &b, double step) {
    const int count = std::max(2, static_cast<int>(std::ceil(joint_distance(a, b) / step)) + 1);
    JointPath rows(count, std::vector<float>(group.dof));
    for (int i = 0; i < count; ++i) {
      const float u = static_cast<float>(i) / (count - 1);
      for (int j = 0; j < group.dof; ++j) rows[i][j] = a[j] + u * (b[j] - a[j]);
    }
    return rows;
  };
  const auto clear_edge = [&](const auto &a, const auto &b) {
    const auto invalid = strict(edge_samples(a, b, .004));
    return std::none_of(invalid.begin(), invalid.end(), [](uint8_t flag) { return flag != 0; });
  };
  const auto shorten = [&](const JointPath &path) {
    JointPath short_path{path.front()};
    for (size_t from = 0; from + 1 < path.size();) {
      size_t next = path.size() - 1;
      while (next > from + 1 && !clear_edge(path[from], path[next])) --next;
      if (!clear_edge(path[from], path[next])) return JointPath{};
      short_path.push_back(path[next]);
      from = next;
    }
    return short_path;
  };
  const auto clear_path = [&](const JointPath &path) {
    for (size_t i = 1; i < path.size(); ++i)
      if (!clear_edge(path[i - 1], path[i])) return false;
    return true;
  };
  const auto accept = [&](JointPath path, const char *label) {
    if (path.size() < 2) return false;
    const auto started = Clock::now();
    auto trajectory = stopped_polyline(group.names, path, limits);
    try {
      validate(group.name, state, trajectory, true, std::nullopt, /*mesh_along_path=*/true);
    } catch (const std::runtime_error &error) {
      result.message = std::string(label) + "整轨验收失败：" + error.what();
      result.timing.check_ms += elapsed_ms(started);
      return false;
    }
    result.timing.check_ms += elapsed_ms(started);
    result.trajectory = std::move(trajectory);
    result.message = std::string(label) + "轨迹通过整轨验收";
    result.success = true;
    return true;
  };
  for (const auto &path : rrt_paths) {
    auto route = shorten(path);
    const bool shortened = !route.empty() && route != path;
    if (accept(std::move(route), "RRT 路径回收") ||
        (shortened && clear_path(path) && accept(path, "RRT 原始路径"))) {
      result.timing.graph_ms = elapsed_ms(roadmap_started) - result.timing.check_ms;
      RCLCPP_INFO(logger, "【OPT 回退】group=%s ｜ RRT 折线通过独立整轨验收", group.name.c_str());
      return result;
    }
  }

  std::mt19937 random(137);
  const auto clamp_joint = [&](int j, double q) {
    return static_cast<float>(std::clamp(q, double(group.lower[j]), double(group.upper[j])));
  };
  const auto endpoints = strict({start, goal});
  if (endpoints[0] || endpoints[1]) {
    const bool at_goal = endpoints[1];
    const auto detail = configuration_failure_detail(group, state, at_goal ? goal : start);
    result.message = std::string("PRM ") + (at_goal ? "目标" : "起点") +
                     "未通过严格验收" + (detail.empty() ? "" : "：" + detail);
    result.timing.graph_ms = elapsed_ms(roadmap_started) - result.timing.check_ms;
    return result;
  }

  JointPath nodes{start, goal};
  const auto add_free_nodes = [&](JointPath rows) {
    rows.erase(std::remove_if(rows.begin(), rows.end(), [](const auto &row) {
      return std::any_of(row.begin(), row.end(), [](float q) { return !std::isfinite(q); });
    }), rows.end());
    const auto invalid = strict(rows);
    for (size_t i = 0; i < rows.size(); ++i)
      if (!invalid[i]) nodes.push_back(std::move(rows[i]));
  };
  const auto interpolate_q = [&](double u) {
    std::vector<float> row(group.dof);
    for (int j = 0; j < group.dof; ++j)
      row[j] = clamp_joint(j, (1. - u) * start[j] + u * goal[j]);
    return row;
  };

  // Workspace proposals seed the roadmap; final nodes and edges use the same
  // joint/scene constraints as trajectory acceptance.
  const std::array<Eigen::Vector3d, 5> arcs{
      Eigen::Vector3d::Zero(), {0., .03, 0.}, {0., -.03, 0.}, {0., 0., .03}, {0., 0., -.03}};
  constexpr std::array<double, 4> fractions{.2, .4, .6, .8};
  const int batches = static_cast<int>(arcs.size() * fractions.size());
  if (group.batch_ik && group.tools > 0 && batches <= Group::kIkBatchCapacity) {
    JointMap from = state, to = state;
    for (int j = 0; j < group.dof; ++j) {
      from[group.names[j]] = start[j];
      to[group.names[j]] = goal[j];
    }
    const auto fk_from = robot_.forward(from);
    const auto fk_to = robot_.forward(to);
    std::vector<float> p, rotation, seeds;
    for (const auto &arc : arcs) {
      for (double u : fractions) {
        const double bell = 4. * u * (1. - u);
        for (const auto &tool : group.tool_names) {
          const auto &a = fk_from.at(tool);
          const auto &b = fk_to.at(tool);
          const Eigen::Vector3d point = (1. - u) * a.translation() + u * b.translation() + bell * arc;
          const auto q = Eigen::Quaterniond(a.linear()).slerp(u, Eigen::Quaterniond(b.linear()));
          p.insert(p.end(), {float(point.x()), float(point.y()), float(point.z())});
          rotation.insert(rotation.end(), {float(q.w()), float(q.x()), float(q.y()), float(q.z())});
        }
        const auto q = interpolate_q(u);
        seeds.insert(seeds.end(), q.begin(), q.end());
      }
    }
    group.ik_goals.upload(p);
    group.ik_quaternions.upload(rotation);
    group.ik_seeds_buffer.upload(seeds);
    curobo::robot::IkSolveRequest req;
    req.goal_positions = group.ik_goals.get();
    req.goal_quaternions = group.ik_quaternions.get();
    req.seed_positions = group.ik_seeds_buffer.get();
    req.solution = group.ik_solution.get();
    req.success = group.ik_success.get();
    req.position_error = group.ik_position_error.get();
    req.orientation_error = group.ik_orientation_error.get();
    req.collision_cost = group.ik_collision.get();
    req.batch_size = batches;
    group.batch_ik->solve(req);
    const auto flags = group.ik_success.host(batches);
    const auto rows = group.ik_solution.host(batches * group.dof);
    JointPath workspace;
    for (int i = 0; i < batches; ++i)
      if (flags[i])
        workspace.emplace_back(rows.begin() + i * group.dof, rows.begin() + (i + 1) * group.dof);
    add_free_nodes(std::move(workspace));
  }

  constexpr int uniform_count = 180, corridor_count = 96, bridge_pairs = 64;
  JointPath candidates;
  std::uniform_real_distribution<double> fraction(0., 1.);
  std::normal_distribution<double> corridor_noise(0., .18), bridge_noise(0., .12);
  for (int i = 0; i < uniform_count; ++i) {
    std::vector<float> q(group.dof);
    for (int j = 0; j < group.dof; ++j) {
      const auto bounds = robot_.limits.at(group.names[j]);
      q[j] = std::uniform_real_distribution<float>(bounds.first, bounds.second)(random);
    }
    candidates.push_back(std::move(q));
  }
  for (int i = 0; i < corridor_count; ++i) {
    auto q = interpolate_q(fraction(random));
    for (int j = 0; j < group.dof; ++j)
      q[j] = clamp_joint(j, q[j] + corridor_noise(random));
    candidates.push_back(std::move(q));
  }
  add_free_nodes(candidates);
  JointPath bridge;
  for (int i = 0; i < bridge_pairs; ++i) {
    auto a = interpolate_q(fraction(random));
    auto b = a;
    for (int j = 0; j < group.dof; ++j) {
      const auto middle = a[j] + corridor_noise(random);
      const auto half_step = bridge_noise(random);
      a[j] = clamp_joint(j, middle - half_step);
      b[j] = clamp_joint(j, middle + half_step);
    }
    bridge.push_back(std::move(a));
    bridge.push_back(std::move(b));
  }
  const auto bridge_bad = strict(bridge);
  JointPath middles;
  for (size_t i = 0; i < bridge.size(); i += 2) {
    if (!bridge_bad[i] || !bridge_bad[i + 1] ||
        !wrist_coupling_failure(wrists, bridge[i]).empty() ||
        !wrist_coupling_failure(wrists, bridge[i + 1]).empty()) continue;
    std::vector<float> midpoint(group.dof);
    for (int j = 0; j < group.dof; ++j)
      midpoint[j] = .5F * (bridge[i][j] + bridge[i + 1][j]);
    middles.push_back(std::move(midpoint));
  }
  add_free_nodes(std::move(middles));

  std::vector<double> costs(nodes.size(), std::numeric_limits<double>::infinity());
  std::vector<int> parents(nodes.size(), -1);
  std::priority_queue<std::pair<double, int>, std::vector<std::pair<double, int>>, std::greater<>>
      queue;
  costs[0] = 0.;
  queue.emplace(0., 0);
  size_t checked_edges = 0;
  size_t blocked_edges = 0;
  struct Edge {
    int destination;
    double cost;
    size_t sample_begin;
    size_t sample_end;
  };
  size_t expanded = 0;
  while (!queue.empty() && expanded < 180) {
    auto [cost, node] = queue.top();
    queue.pop();
    if (cost != costs[node]) continue;
    if (node == 1) break;
    ++expanded;
    std::vector<std::pair<double, int>> nearest;
    for (size_t i = 0; i < nodes.size(); ++i)
      if (i != static_cast<size_t>(node)) nearest.emplace_back(joint_distance(nodes[node], nodes[i]), i);
    std::sort(nearest.begin(), nearest.end());
    std::vector<Edge> edges;
    std::vector<std::vector<float>> samples;
    for (size_t k = 0; k < std::min<size_t>(16, nearest.size()); ++k) {
      const auto [length, next] = nearest[k];
      const double new_cost = cost + length;
      if (new_cost >= costs[next]) continue;
      const size_t begin = samples.size();
      auto edge = edge_samples(nodes[node], nodes[next], .008);
      samples.insert(samples.end(), std::make_move_iterator(edge.begin()),
                     std::make_move_iterator(edge.end()));
      edges.push_back({next, new_cost, begin, samples.size()});
    }
    const auto violations = strict(samples);
    // 同一展开节点的候选边终点各不相同，批量检查后仍按原顺序更新路网。
    for (const auto &edge : edges) {
      ++checked_edges;
      if (std::any_of(violations.begin() + edge.sample_begin, violations.begin() + edge.sample_end,
                      [](uint8_t v) { return v != 0; })) {
        ++blocked_edges;
        continue;
      }
      costs[edge.destination] = edge.cost;
      parents[edge.destination] = node;
      queue.emplace(edge.cost, edge.destination);
    }
  }
  result.timing.graph_ms = elapsed_ms(roadmap_started);
  if (parents[1] < 0) {
    const auto logger = rclcpp::get_logger("curobo_motion_planning_node");
    RCLCPP_DEBUG(logger, "【OPT 回退】PRM 采样了 %zu 个关节姿态，其中 %zu 个节点通过检查。"
                         "尝试连接了 %zu 次，其中 %zu 次未通过检查。",
                 candidates.size(), nodes.size() - 2, checked_edges, blocked_edges);
    result.message = "PRM 没能找到从起点到目标的可行路径。";
    return result;
  }
  std::vector<std::vector<float>> path;
  for (int node = 1; node >= 0; node = parents[node]) path.insert(path.begin(), nodes[node]);
  auto route = shorten(path);
  const bool shortened = !route.empty() && route != path;
  result.message = "PRM 连通路径未通过加密边检查";
  result.timing.graph_ms = elapsed_ms(roadmap_started) - result.timing.check_ms;
  if (accept(std::move(route), "PRM 回退")) return result;
  if (shortened && clear_path(path)) {
    if (accept(path, "PRM 原始路径")) return result;
  }
  std::vector<Trajectory> segments;
  JointMap current = state;
  for (size_t i = 1; i < path.size(); ++i) {
    const auto started = Clock::now();
    auto part = solve(group, current, {path[i]}, 1, false, false);
    result.timing.trajopt_ms += std::max(0., elapsed_ms(started) - part.timing.check_ms);
    result.timing.check_ms += part.timing.check_ms;
    if (!part.success) {
      result.message = "PRM 找到了由 " + std::to_string(path.size() - 1) +
                       " 段组成的路径，但第 " + std::to_string(i) +
                       " 段优化失败。" + part.message;
      return result;
    }
    for (int j = 0; j < group.dof; ++j)
      current[group.names[j]] = part.trajectory.points.back().positions[j];
    segments.push_back(std::move(part.trajectory));
  }
  const auto blend_started = Clock::now();
  try {
    if (segments.size() == 1)
      result.trajectory = std::move(segments.front());
    else
      result.trajectory = blend_trajectories(segments, group.names, limits,
                                             std::vector<bool>(segments.size(), false)).trajectory;
  } catch (const std::runtime_error &error) {
    result.timing.trajopt_ms += elapsed_ms(blend_started);
    result.message = std::string("PRM 找到了路径，但没能把各段轨迹拼接起来。") + error.what();
    return result;
  }
  result.timing.trajopt_ms += elapsed_ms(blend_started);
  const auto validation_started = Clock::now();
  try {
    validate(group.name, state, result.trajectory, true, std::nullopt, /*mesh_along_path=*/true);
  } catch (const std::runtime_error &error) {
    result.timing.check_ms += elapsed_ms(validation_started);
    result.message = std::string("PRM 拼接后的整条轨迹未通过检查。") + error.what();
    result.trajectory = Trajectory{};
    return result;
  }
  result.timing.check_ms += elapsed_ms(validation_started);
  result.success = true;
  result.message = "PRM 回退成功，轨迹已通过验收";
  return result;
}
}  // namespace curobo_ros_cpp
