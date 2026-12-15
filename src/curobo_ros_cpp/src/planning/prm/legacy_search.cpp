// SPDX-License-Identifier: Apache-2.0
// 兼容旧图搜索配置：脱困后优化、回收 RRT 路径、桥测试和单向 PRM。
#include "roadmap.hpp"
#include <algorithm>
#include <cmath>
#include <queue>
#include <random>
#include <limits>

namespace curobo_ros_cpp {

bool NativePlanner::Roadmap::try_escape_optimization(std::vector<Path> &effective_rrt_paths) {
  const auto esc_opt_started = Clock::now();
  group.start.upload(plan_start);
  std::vector<float> packed;
  for (int s = 0; s < group.seeds; ++s) packed.insert(packed.end(), goal.begin(), goal.end());
  group.seed_goals.upload(packed);
  group.goal.upload(goal);
  group.seed_valid.upload(std::vector<uint8_t>(group.seeds, 1));
  auto req = group.motion_request();
  req.finetune_attempts = planner.settings.finetune;
  req.outer_iterations = -1;
  req.allow_rrt = (planner.settings.graph == "rrt");
  req.attempt_direct_trajectory_optimization = true;
  group.planner->plan_optimized(req, /*reset_rrt_samples=*/true);
  const bool esc_ok = group.success.host(1).front() != 0;
  if (esc_ok) {
    auto tail = planner.output(group, true);
    // Build short rest-to-rest quintic prefix start -> plan_start and concatenate with tail.
    Trajectory prefix;
    prefix.joint_names = group.names;
    double p_dur = 0.20;
    for (int j = 0; j < group.dof; ++j) {
      const double dq = std::abs(double(plan_start[j]) - double(start[j]));
      if (dq <= 1e-9) continue;
      p_dur = std::max({p_dur,
                        1.875 * dq / limits.velocity[j],
                        std::sqrt(5.7735026919 * dq / limits.acceleration[j]),
                        std::cbrt(60.0 * dq / limits.jerk[j])});
    }
    const int np = std::max(7, static_cast<int>(std::ceil(p_dur / planner.settings.dt)) + 1);
    for (int k = 0; k < np; ++k) {
      const double u = static_cast<double>(k) / (np - 1);
      const double sv = 10.0 * u * u * u - 15.0 * u * u * u * u + 6.0 * u * u * u * u * u;
      const double ds = (30.0 * u * u - 60.0 * u * u * u + 30.0 * u * u * u * u) / p_dur;
      const double dds = (60.0 * u - 180.0 * u * u + 120.0 * u * u * u) / (p_dur * p_dur);
      trajectory_msgs::msg::JointTrajectoryPoint pt;
      pt.time_from_start = duration(u * p_dur);
      pt.positions.resize(group.dof);
      pt.velocities.resize(group.dof);
      pt.accelerations.resize(group.dof);
      for (int j = 0; j < group.dof; ++j) {
        const double dq = double(plan_start[j]) - double(start[j]);
        pt.positions[j] = double(start[j]) + sv * dq;
        pt.velocities[j] = ds * dq;
        pt.accelerations[j] = dds * dq;
      }
      prefix.points.push_back(std::move(pt));
    }
    Trajectory combined = concatenate({std::move(prefix), std::move(tail)});
    retime_dynamics(combined, group.names, limits);
    try {
      planner.validate(group.name, state, combined, true, std::nullopt, mesh_along_path);
      result.timing.graph_ms = elapsed_ms(roadmap_started) - elapsed_ms(esc_opt_started);
      result.timing.trajopt_ms = elapsed_ms(esc_opt_started);
      result.trajectory = std::move(combined);
      result.success = true;
      result.message = "起点裕度脱困后 TrajOpt/RRT 规划成功，轨迹已通过全环境验收";
      RCLCPP_INFO(logger,
                  "【OPT · 脱困后求解】通过 ｜ %.1f ms ｜ 总时长 %.2f s",
                  elapsed_ms(esc_opt_started),
                  seconds(result.trajectory.points.back().time_from_start));
      return true;
    } catch (const std::runtime_error &err) {
      RCLCPP_DEBUG(logger, "【OPT · 脱困后求解】验收未通过：%s", err.what());
    }
  } else if (group.planner->last_rrt_calls() > 0 &&
             group.planner->last_rrt_diagnostics().paths_found > 0) {
    auto rrt_paths = group.planner->last_rrt_paths();
    for (auto &rp : rrt_paths)
      if (rp.size() >= 2) effective_rrt_paths.push_back(std::move(rp));
  }
  group.start.upload(start);
  return false;
}

void NativePlanner::Roadmap::legacy_search(const Poses &fk_start, const Poses &fk_goal,
                                           const std::vector<Path> &effective_rrt_paths) {
  // Fast Path 2: Salvage collision-free RRT paths discarded when TrajOpt smoothing grazed a wall.
  std::vector<std::vector<float>> salvaged_nodes;
  if (!effective_rrt_paths.empty()) {
    std::vector<std::pair<double, size_t>> order;
    for (size_t k = 0; k < effective_rrt_paths.size(); ++k) {
      double len = 0.0;
      const auto &rp = effective_rrt_paths[k];
      for (size_t i = 1; i < rp.size(); ++i) len += distance(rp[i - 1], rp[i]);
      order.emplace_back(len, k);
    }
    std::sort(order.begin(), order.end());
    for (const auto &[len, idx] : order) {
      (void)len;
      std::vector<std::vector<float>> rp;
      rp.push_back(plan_start);
      for (const auto &pt : effective_rrt_paths[idx]) {
        if (pt.size() == static_cast<size_t>(group.dof) && euclid_len(pt, rp.back()) > 1e-4)
          rp.push_back(pt);
      }
      // NOTE: Do NOT overwrite or append `goal` (valid_goals[0]) here! RRT already solved to
      // one of the FCL-verified IK goals in valid_goals[0..3]; just verify its endpoint via FCL.
      if (rp.size() < 2) continue;
      JointMap rrt_end = state;
      for (int j = 0; j < group.dof; ++j) rrt_end[group.names[j]] = rp.back()[j];
      if (planner.robot_.check(rrt_end, group.name, true, false, planner.payloads_)) continue;
      const auto inv = check_batched(rp);
      std::mt19937 rrt_nudge_rng(2026);
      for (size_t i = 1; i + 1 < rp.size(); ++i) {
        if (!inv[i]) {
          salvaged_nodes.push_back(rp[i]);
        } else {
          // Locally nudge grazed RRT waypoints out of validate_configurations()'s extra margin.
          std::vector<std::vector<float>> nudges;
          nudges.reserve(16);
          for (int s = 0; s < 16; ++s) {
            std::normal_distribution<double> nd(0.0, s < 8 ? 0.04 : 0.09);
            std::vector<float> q(group.dof);
            for (int j = 0; j < group.dof; ++j) q[j] = clamp_joint(j, double(rp[i][j]) + nd(rrt_nudge_rng));
            nudges.push_back(std::move(q));
          }
          const auto ninv = check_batched(nudges);
          for (size_t s = 0; s < nudges.size(); ++s)
            if (!ninv[s]) salvaged_nodes.push_back(std::move(nudges[s]));
        }
      }
      if (std::any_of(inv.begin(), inv.end(), [](uint8_t v) { return v != 0; })) {
        RCLCPP_DEBUG(logger, "【OPT · RRT 回收】路径 %zu 含 %ld/%zu 校验裕度点，已注入局部脱困节点至 PRM",
                     idx, std::count_if(inv.begin(), inv.end(), [](uint8_t v) { return v != 0; }),
                     rp.size());
        continue;
      }
      bool edges_ok = true;
      size_t bad_edge = 0;
      for (size_t i = 0; i + 1 < rp.size(); ++i) {
        if (!edge_clear(rp[i], rp[i + 1])) {
          edges_ok = false;
          bad_edge = i;
          break;
        }
      }
      if (!edges_ok) {
        RCLCPP_DEBUG(logger, "【OPT · RRT 回收】路径 %zu 第 %zu/%zu 边未通过 0.004 rad 稠密检查",
                     idx, bad_edge + 1, rp.size() - 1);
        continue;
      }
      auto sc = shortcut_polyline(std::move(rp));
      if (used_start_escape) sc.insert(sc.begin(), start);
      const auto build_started = Clock::now();
      std::string err;
      Trajectory cand;
      if (build_smooth_polyline_trajectory(sc, cand, err)) {
        result.timing.graph_ms = elapsed_ms(roadmap_started) - elapsed_ms(build_started);
        result.timing.trajopt_ms = elapsed_ms(build_started);
        result.trajectory = std::move(cand);
        result.success = true;
        result.message = "RRT 路径回收平滑成功，轨迹已通过全环境验收";
        RCLCPP_INFO(logger,
                    "【OPT · RRT 路径回收】通过 ｜ 原始 %zu 点 -> 捷径 %zu 点 ｜ %.2f s",
                    effective_rrt_paths[idx].size(), sc.size(),
                    seconds(result.trajectory.points.back().time_from_start));
        return;
      }
      RCLCPP_DEBUG(logger, "【OPT · RRT 回收】路径 %zu 构建验收失败：%s", idx, err.c_str());
    }
  }

  std::vector<std::vector<float>> nodes{plan_start, goal};
  for (auto &eb : escape_bridge_nodes) nodes.push_back(std::move(eb));
  for (auto &sn : salvaged_nodes) nodes.push_back(std::move(sn));
  std::vector<std::vector<float>> candidates;
  candidates.reserve(900);
  std::mt19937 random(137);

  // 1. Workspace-guided 3D corridor nodes via fast GPU batch_ik:
  //    Automatically synthesizes linear + vertical-lift + lateral-clearance intermediate waypoints
  //    between FK(start) and FK(goal) without hardcoded policy waypoints!
  int ws_valid_nodes = 0;
  if (group.batch_ik && group.tools > 0) {
    struct CorridorArc {
      double dx, dy, dz;
    };
    static constexpr std::array<CorridorArc, 7> kArcs{{
        {0.0, 0.0, 0.0},      // direct workspace line
        {0.0, 0.0, 0.08},     // gentle vertical lift
        {0.0, 0.0, 0.16},     // medium vertical lift
        {0.0, 0.0, 0.24},     // high shelf-clearance lift
        {-0.10, 0.0, 0.08},   // -X pullback + lift
        {0.10, 0.0, 0.08},    // +X pullback + lift
        {0.0, 0.08, 0.10},    // lateral outward arc (mirrored L/R)
    }};
    static constexpr std::array<double, 4> kFracs{0.2, 0.4, 0.6, 0.8};
    const int batch_count = static_cast<int>(kArcs.size() * kFracs.size());
    if (batch_count <= Group::kIkBatchCapacity) {
      std::vector<float> p, q, seeds;
      p.reserve(static_cast<size_t>(batch_count) * group.tools * 3);
      q.reserve(static_cast<size_t>(batch_count) * group.tools * 4);
      seeds.reserve(static_cast<size_t>(batch_count) * group.dof);
      for (const auto &arc : kArcs) {
        for (double u : kFracs) {
          const double bell = std::sin(std::acos(-1.0) * u);
          for (int t = 0; t < group.tools; ++t) {
            const auto &tname = group.tool_names[t];
            const auto &Ta = fk_start.at(tname);
            const auto &Tb = fk_goal.at(tname);
            const double y_sign = (t == 0) ? 1.0 : -1.0;
            Eigen::Vector3d pos = (1.0 - u) * Ta.translation() + u * Tb.translation();
            pos.x() += bell * arc.dx;
            pos.y() += bell * arc.dy * y_sign;
            pos.z() += bell * arc.dz;
            Eigen::Quaterniond qa(Ta.linear()), qb(Tb.linear());
            Eigen::Quaterniond qm = qa.slerp(u, qb).normalized();
            p.insert(p.end(), {static_cast<float>(pos.x()), static_cast<float>(pos.y()),
                               static_cast<float>(pos.z())});
            q.insert(q.end(), {static_cast<float>(qm.w()), static_cast<float>(qm.x()),
                               static_cast<float>(qm.y()), static_cast<float>(qm.z())});
          }
          for (int j = 0; j < group.dof; ++j)
            seeds.push_back(clamp_joint(j, (1.0 - u) * start[j] + u * goal[j]));
        }
      }
      group.ik_goals.upload(p);
      group.ik_quaternions.upload(q);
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
      req.batch_size = batch_count;
      group.batch_ik->solve(req);
      const auto bflags = group.ik_success.host(batch_count);
      const auto brows = group.ik_solution.host(static_cast<size_t>(batch_count) * group.dof);
      std::vector<std::vector<float>> ws_cands;
      for (int i = 0; i < batch_count; ++i) {
        if (!bflags[i]) continue;
        std::vector<float> row(group.dof);
        for (int j = 0; j < group.dof; ++j) row[j] = brows[i * group.dof + j];
        ws_cands.push_back(std::move(row));
      }
      if (!ws_cands.empty()) {
        const auto ws_inv = check_batched(ws_cands);
        for (size_t i = 0; i < ws_cands.size(); ++i) {
          if (!ws_inv[i]) {
            nodes.push_back(std::move(ws_cands[i]));
            ++ws_valid_nodes;
          }
        }
      }
    }
  }

  // 2. Multi-scale informed corridor Gaussian samples around straight start -> goal line.
  static constexpr int kCorridorSamples = 360;
  static constexpr std::array<double, 3> kCorridorSigmas{0.12, 0.30, 0.65};
  std::uniform_real_distribution<double> u01(0.05, 0.95);
  for (int i = 0; i < kCorridorSamples; ++i) {
    const double u = u01(random);
    const double sigma = kCorridorSigmas[i % kCorridorSigmas.size()];
    std::normal_distribution<double> nd(0.0, sigma);
    std::vector<float> q(group.dof);
    for (int j = 0; j < group.dof; ++j)
      q[j] = clamp_joint(j, (1.0 - u) * start[j] + u * goal[j] + nd(random));
    candidates.push_back(std::move(q));
  }

  // 3. Global uniform exploration samples for wide-obstacle escape.
  constexpr int kUniformSamples = 180;
  for (int i = 0; i < kUniformSamples; ++i) {
    std::vector<float> q(group.dof);
    for (int j = 0; j < group.dof; ++j)
      q[j] = std::uniform_real_distribution<float>(group.lower[j], group.upper[j])(random);
    candidates.push_back(std::move(q));
  }
  const auto invalid = check_batched(candidates);
  for (size_t i = 0; i < candidates.size(); ++i)
    if (!invalid[i]) nodes.push_back(std::move(candidates[i]));

  // 4. Bridge-Test narrow-passage sampler: sample pairs (q_a, q_b) near the corridor; whenever
  //    both endpoints collide, test their midpoint to densely populate tight clearances.
  constexpr int kBridgePairs = 240;
  std::vector<std::vector<float>> bridge_endpoints;
  bridge_endpoints.reserve(kBridgePairs * 2);
  std::normal_distribution<double> bridge_base_nd(0.0, 0.45);
  std::normal_distribution<double> bridge_delta_nd(0.0, 0.22);
  for (int i = 0; i < kBridgePairs; ++i) {
    const double u = u01(random);
    std::vector<float> qa(group.dof), qb(group.dof);
    for (int j = 0; j < group.dof; ++j) {
      const double c = (1.0 - u) * start[j] + u * goal[j] + bridge_base_nd(random);
      qa[j] = clamp_joint(j, c);
      qb[j] = clamp_joint(j, c + bridge_delta_nd(random));
    }
    bridge_endpoints.push_back(std::move(qa));
    bridge_endpoints.push_back(std::move(qb));
  }
  const auto bridge_inv = check_batched(bridge_endpoints);
  std::vector<std::vector<float>> bridge_mids;
  for (int i = 0; i < kBridgePairs; ++i) {
    if (bridge_inv[2 * i] && bridge_inv[2 * i + 1]) {
      std::vector<float> mid(group.dof);
      for (int j = 0; j < group.dof; ++j)
        mid[j] = 0.5F * (bridge_endpoints[2 * i][j] + bridge_endpoints[2 * i + 1][j]);
      bridge_mids.push_back(std::move(mid));
    }
  }
  int bridge_valid_nodes = 0;
  if (!bridge_mids.empty()) {
    const auto mid_inv = check_batched(bridge_mids);
    for (size_t i = 0; i < bridge_mids.size(); ++i) {
      if (!mid_inv[i]) {
        nodes.push_back(std::move(bridge_mids[i]));
        ++bridge_valid_nodes;
      }
    }
  }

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
  while (!queue.empty()) {
    auto [cost, node] = queue.top();
    queue.pop();
    if (cost != costs[node]) continue;
    if (node == 1) break;
    std::vector<std::pair<double, int>> nearest;
    nearest.reserve(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i)
      if (i != static_cast<size_t>(node)) nearest.emplace_back(distance(nodes[node], nodes[i]), i);
    std::sort(nearest.begin(), nearest.end());
    std::vector<Edge> edges;
    std::vector<std::vector<float>> samples;
    for (size_t k = 0; k < std::min<size_t>(planner.settings.prm.neighbors, nearest.size()); ++k) {
      const auto [wlen, next] = nearest[k];
      const double new_cost = cost + wlen;
      if (new_cost >= costs[next]) continue;
      const double elen = euclid_len(nodes[node], nodes[next]);
      const int count = std::max(2, static_cast<int>(std::ceil(elen / .008)) + 1);
      const size_t begin = samples.size();
      for (int i = 0; i < count; ++i) {
        std::vector<float> q(group.dof);
        for (int j = 0; j < group.dof; ++j)
          q[j] = nodes[node][j] +
                 static_cast<float>(i) / (count - 1) * (nodes[next][j] - nodes[node][j]);
        samples.push_back(std::move(q));
      }
      edges.push_back({next, new_cost, begin, samples.size()});
    }
    const auto violations = check_batched(samples);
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
    RCLCPP_DEBUG(logger,
                 "【OPT 回退】增强 PRM 节点 %zu（走廊工作空间=%d，桥测试=%d），尝试连接 %zu 次（%zu 次受阻）",
                 nodes.size() - 2, ws_valid_nodes, bridge_valid_nodes, checked_edges, blocked_edges);
    result.message = "PRM 没能找到从起点到目标的可行路径。";
    return;
  }
  std::vector<std::vector<float>> path;
  for (int node = 1; node >= 0; node = parents[node]) path.insert(path.begin(), nodes[node]);
  path = shortcut_polyline(std::move(path));
  if (used_start_escape) path.insert(path.begin(), start);
  RCLCPP_INFO(logger,
              "【OPT · 增强 PRM】连通（总有效节点 %zu：工作空间走廊 %d / 桥测试 %d），捷径后 %zu 段",
              nodes.size() - 2, ws_valid_nodes, bridge_valid_nodes, path.size() - 1);

  // First try zero-pause C2 smooth polyline trajectory directly (faster & avoids spline wall graze).
  {
    const auto build_started = Clock::now();
    std::string err;
    Trajectory smooth;
    if (build_smooth_polyline_trajectory(path, smooth, err)) {
      result.timing.trajopt_ms = elapsed_ms(build_started);
      result.trajectory = std::move(smooth);
      result.success = true;
      result.message = "增强 PRM 回退成功，轨迹已通过验收";
      return;
    }
  }

  std::vector<Trajectory> segments;
  JointMap current = state;
  for (size_t i = 1; i < path.size(); ++i) {
    const auto started = Clock::now();
    auto part = planner.solve(group, current, {path[i]}, 1, false, false);
    result.timing.trajopt_ms += std::max(0., elapsed_ms(started) - part.timing.check_ms);
    result.timing.check_ms += part.timing.check_ms;
    if (!part.success) {
      // Narrow-passage edge rescue: the PRM segment is already GPU-verified collision-free;
      // build a quintic-timed direct joint interpolation if TrajOpt spline overshoot grazed the wall.
      Trajectory direct;
      direct.joint_names = group.names;
      const auto q0 = planner.positions(group, current);
      const auto &q1 = path[i];
      double dur = 0.08;
      for (int j = 0; j < group.dof; ++j) {
        const double dq = std::abs(double(q1[j]) - double(q0[j]));
        if (dq <= 1e-9) continue;
        dur = std::max({dur,
                        1.875 * dq / limits.velocity[j],
                        std::sqrt(5.7735026919 * dq / limits.acceleration[j]),
                        std::cbrt(60.0 * dq / limits.jerk[j])});
      }
      const int npts = std::max(5, static_cast<int>(std::ceil(dur / planner.settings.dt)) + 1);
      for (int k = 0; k < npts; ++k) {
        const double u = static_cast<double>(k) / (npts - 1);
        const double s = 10.0 * u * u * u - 15.0 * u * u * u * u + 6.0 * u * u * u * u * u;
        const double ds = (30.0 * u * u - 60.0 * u * u * u + 30.0 * u * u * u * u) / dur;
        const double dds = (60.0 * u - 180.0 * u * u + 120.0 * u * u * u) / (dur * dur);
        trajectory_msgs::msg::JointTrajectoryPoint pt;
        pt.time_from_start = duration(u * dur);
        pt.positions.resize(group.dof);
        pt.velocities.resize(group.dof);
        pt.accelerations.resize(group.dof);
        for (int j = 0; j < group.dof; ++j) {
          const double dq = double(q1[j]) - double(q0[j]);
          pt.positions[j] = double(q0[j]) + s * dq;
          pt.velocities[j] = ds * dq;
          pt.accelerations[j] = dds * dq;
        }
        direct.points.push_back(std::move(pt));
      }
      try {
        planner.validate(group.name, current, direct, true, std::nullopt, mesh_along_path);
        part.trajectory = std::move(direct);
        part.success = true;
        RCLCPP_INFO(logger, "【OPT · 增强 PRM】第 %zu 段采用已验证窄缝五次直插（%.2f s）", i, dur);
      } catch (const std::runtime_error &err) {
        result.message = "PRM 找到了由 " + std::to_string(path.size() - 1) +
                         " 段组成的路径，但第 " + std::to_string(i) +
                         " 段优化及直插均失败。" + err.what();
        return;
      }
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
    return;
  }
  result.timing.trajopt_ms += elapsed_ms(blend_started);
  const auto validation_started = Clock::now();
  try {
    planner.validate(group.name, state, result.trajectory, true, std::nullopt, mesh_along_path);
  } catch (const std::runtime_error &error) {
    result.timing.check_ms += elapsed_ms(validation_started);
    result.message = std::string("PRM 拼接后的整条轨迹未通过检查。") + error.what();
    result.trajectory = Trajectory{};
    return;
  }
  result.timing.check_ms += elapsed_ms(validation_started);
  result.success = true;
  result.message = "增强 PRM 回退成功，轨迹已通过验收";
}

}  // namespace curobo_ros_cpp
