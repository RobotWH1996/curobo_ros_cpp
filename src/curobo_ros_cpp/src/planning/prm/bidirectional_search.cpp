// SPDX-License-Identifier: Apache-2.0
// 双向 PRM 采样、连边、候选排序、C2 平滑及种子轨迹精修。
#include "roadmap.hpp"
#include "gripper_clearance.hpp"
#include <algorithm>
#include <cmath>
#include "curobo_ros_cpp/detail/prm_screen.hpp"
#include "../planner_diagnostics.hpp"
#include <random>
#include <tuple>
#include <limits>

namespace curobo_ros_cpp {

// 只有候选通过全轨验收才返回成功。
bool NativePlanner::Roadmap::try_bidirectional(const Poses &fk_goal) {
  const auto biprm_started = Clock::now();
  // 原始起点对所有候选相同。只检查一次，后面的 mesh_screen 从每条边的 k=1 开始。
  if (planner.robot_.check(state, group.name, true, false, planner.payloads_)) return false;
  const auto &opt = planner.settings.prm;
  auto accept = [&](Trajectory trajectory, const char *method, Clock::time_point connected,
                    size_t samples, size_t candidates) {
    result.timing.graph_ms = std::chrono::duration<double, std::milli>(connected - roadmap_started).count();
    result.timing.trajopt_ms = elapsed_ms(connected);
    result.trajectory = std::move(trajectory);
    result.success = true;
    result.mesh_validated = true;
    result.message = method;
    RCLCPP_INFO(logger, "BiPRM PASS samples=%zu candidates=%zu graph=%.1f ms method=%s duration=%.3f",
                samples, candidates, result.timing.graph_ms, method,
                seconds(result.trajectory.points.back().time_from_start));
  };
  // 先试两侧根节点间的关节空间边，避免微小扰动切换中间采样点。
  // 脱困前缀和要求种子精修优先的配置仍走常规搜索。
  if (!used_start_escape && opt.refine && !opt.trajopt_first &&
      planner.settings.graph == "biprm" && edge_clear(plan_start, goal, true)) {
    const auto connected = Clock::now();
    auto direct = detail::blend_prm_path({plan_start, goal}, group.names, limits,
                                         planner.settings.dt, segment_time(plan_start, goal));
    if (!direct.points.empty()) {
      try {
        planner.validate(group.name, state, direct, true, std::nullopt, true);
        accept(std::move(direct), "PRM-edge-C2", connected, 0, 1);
        return true;
      } catch (const TrajectoryCandidateRejected &error) {
        RCLCPP_DEBUG(logger, "BiPRM direct edge rejected: %s", error.what());
      }
    }
  }
  const size_t max_edges = opt.max_edges, per_goal = opt.per_goal, batch = opt.batch;
  const int capacity = opt.stages.back();
  std::mt19937 rng(137), independent(391);
  std::normal_distribution<double> jitter, noise;
  Path mid;
  std::vector<int> from, to, left(capacity, -1), right(capacity, -1);
  mid.reserve(capacity);
  // Bias alternate axes in opposite directions. Mix in independent arm motions
  // and asynchronous joint-pair progress for offset shelves or unequal goals.
  auto sample = [&](int i, bool asymmetric) {
    Row q(group.dof);
    const double u = 0.35 + 0.1 * (i % 7);
    const double sigma = 0.3 + 0.15 * ((i / 7) % 6);

    for (int j = 0; j < 7; ++j) {
      const double perturb = sigma * (asymmetric ? noise(independent) : jitter(rng));
      for (int k : {j, j + 7}) {
        if (k >= group.dof) continue;
        const double delta = goal[k] - plan_start[k];
        double x = u * delta + (k == j || j % 2 == 1 ? perturb : -perturb);
        if (i < 512)
          x = ((i >> j) & 1 ? 1.1 : 0.15) * delta + (j == 3 ? 0.35 * (i / 128) : 0);
        if (asymmetric) x += (k < 7 ? 0.12 : 0.25) * sigma * noise(independent);
        q[k] = clamp_joint(k, plan_start[k] + x);
      }
    }
    return q;
  };
  // Coarse probes reject only. Dense verification still checks every selected edge.
  auto screen = [&](size_t n, auto endpoints, bool early_reject = false) {
    return detail::screen_edges(n, group.dof, group.capacity, opt.probe_step, endpoints,
                                euclid_len, [&](const auto &q) { return group.violations(q); }, early_reject);
  };
  struct Candidate { double cost; Path path; };
  // Score the dense-check survivors only. Clearance is a ranking proxy for
  // grippers near voxels, never a substitute for full mesh validation.
  std::optional<detail::GripperClearance> clearance;
  auto score = [&](const Path &path) {
    double time = 0., length = 0., bend = 0., tilt = 0., gap = 0.06;
    for (size_t i = 1; i < path.size(); ++i) {
      const auto &a = path[i - 1], &b = path[i];
      time += segment_time(a, b);
      length += distance(a, b);
      if (i + 1 == path.size()) continue;
      const auto &c = path[i + 1];
      double dot = 0.;
      auto joints = state;
      for (int j = 0; j < group.dof; ++j) {
        dot += (b[j] - a[j]) * (c[j] - b[j]);
        joints[group.names[j]] = b[j];
      }
      bend += 0.5 * (1. - std::clamp(dot / std::max(1e-9, euclid_len(a, b) * euclid_len(b, c)), -1., 1.));
      const auto poses = planner.robot_.forward(joints);
      for (const auto &tool : group.tool_names)
        tilt += 0.25 * (1. - poses.at(tool).linear().col(2).dot(fk_goal.at(tool).linear().col(2)));
      if (planner.world_points_.empty() || gap <= 0. || opt.weights[1] == 0.) continue;
      if (!clearance) clearance.emplace(planner.world_points_, planner.world_pitch_);
      for (const auto &arm : {"left_arm", "right_arm"}) {
        if (group.name != "both_arms" && group.name != arm) continue;
        for (const auto &sphere : planner.robot_.gripper_spheres(arm, poses))
          gap = clearance->gap(sphere, gap);
      }
    }
    const auto &w = opt.weights;
    return w[0] * time / 10. + w[1] * (1. - std::max(0., gap) / 0.06) +
           w[2] * length / 12. + (w[3] * bend + w[4] * tilt) / (path.size() - 2);
  };
  std::vector<Candidate> candidates;
  struct Join { double cost; int a, b; };
  // 等代价时按采样序号选边，避免分批筛选改变并列边的先后次序。
  const auto cheaper = [](const Join &x, const Join &y) {
    return std::tie(x.cost, x.a, x.b) < std::tie(y.cost, y.a, y.b);
  };
  int trials = 0, symmetric_id = 0;
  // Wrist meshes can intersect even if all GPU spheres are clear.
  auto mesh_screen = [&](const Path &path) {
    std::vector<double> flat;
    for (size_t i = 1; i < path.size(); ++i) {
      const auto &a = path[i-1], &b = path[i];
      const int n = std::max(2, int(std::ceil(euclid_len(a, b) / 0.35)));
      for (int k = 1; k <= n; ++k)
        for (int j = 0; j < group.dof; ++j)
          flat.push_back(a[j] + (b[j] - a[j]) * (double(k) / n));
    }
    return !planner.robot_.check_batch(state, group.names, flat, group.name, true, false, planner.payloads_);
  };
  for (int limit : opt.stages) {
    const int prev = mid.size();
    Path fresh;
    fresh.reserve(limit - prev);
    for (int i = prev; i < limit; ++i) {
      const bool asym = std::generate_canonical<double, 32>(independent) < opt.asymmetric_ratio;
      fresh.push_back(asym ? sample(i + 512, true) : sample(symmetric_id++, false));
    }
    const auto invalid = check_batched(fresh);
    std::vector<int> valid;
    for (int i = prev; i < limit; ++i) {
      if (!invalid[i - prev]) valid.push_back(i);
      mid.push_back(std::move(fresh[i - prev]));
    }
    for (const Row *side : {static_cast<const Row *>(&plan_start), &goal}) {
      auto &out = side == &plan_start ? from : to;
      // 小批量不额外同步 GPU。
      const auto passed = screen(valid.size(), [&](size_t k) {
        return std::tie(*side, mid[valid[k]]);
      }, /*early_reject=*/valid.size() >= 32);
      for (size_t i : passed) out.push_back(valid[i]);
    }
    std::vector<Join> joins;
    std::vector<double> start_cost(mid.size());
    for (int a : from) start_cost[a] = distance(plan_start, mid[a]);
    for (int b : to) {
      const double tail = distance(mid[b], goal);
      if (std::binary_search(from.begin(), from.end(), b) && b >= prev)
        joins.push_back({start_cost[b] + tail, b, b});
      const auto offset = joins.size();
      for (int a : from) {
        if (a == b || (a < prev && b < prev) || !left[a] || !right[b]) continue;
        joins.push_back({start_cost[a] + distance(mid[a], mid[b]) + tail, a, b});
      }
      const auto keep = std::min(joins.size(), offset + per_goal);
      // 这里只保留总成本最小的若干边，统一排序留到真正需要检查的批次。
      if (keep < joins.size()) {
        std::nth_element(joins.begin() + offset, joins.begin() + keep, joins.end(), cheaper);
        joins.resize(keep);
      }
      if (joins.size() > 2 * max_edges) {
        std::nth_element(joins.begin(), joins.begin() + max_edges, joins.end(), cheaper);
        joins.resize(max_edges);
      }
    }
    const auto count = std::min(joins.size(), max_edges);
    // 仅筛查当前需要的低代价连接。没找到足够的候选时按倍数扩批，
    // 批次上限仍由 prm_batch 控制，边顺序、尝试预算与稠密验收不变。
    const auto enough = [&] { return int(candidates.size()) >= opt.candidates || trials >= opt.trials; };
    const size_t first_batch = std::min({count, batch, size_t(opt.candidates) * 4});
    std::partial_sort(joins.begin(), joins.begin() + first_batch, joins.end(), cheaper);
    size_t base = 0, width = first_batch;
    while (base < count && !enough()) {
      if (base == first_batch)
        std::partial_sort(joins.begin() + base, joins.begin() + count, joins.end(), cheaper);
      const size_t end = std::min(count, base + width);
      const auto passed = screen(end - base, [&](size_t k) {
        const auto &e = joins[base + k];
        return std::tie(mid[e.a], mid[e.b]);
      });
      for (size_t k : passed) {
        if (enough()) break;
        const auto &e = joins[base + k];
        const int a = e.a, b = e.b;
        if (!left[a] || !right[b]) continue;
        ++trials;
        if (left[a] < 0) left[a] = edge_clear(plan_start, mid[a], /*endpoints_checked=*/true);
        if (right[b] < 0) right[b] = edge_clear(mid[b], goal, /*endpoints_checked=*/true);
        if (!left[a] || !right[b] || (a != b && !edge_clear(mid[a], mid[b], /*endpoints_checked=*/true))) continue;
        Path path{plan_start, mid[a]};
        if (a != b) path.push_back(mid[b]);
        path.push_back(goal);
        if (used_start_escape) {
          // 保留无法缩短的两跳路径，前插真实起点后最多五个控制点。
          if (path.size() == 4) path = shortcut_polyline(std::move(path));
          path.insert(path.begin(), start);
        }
        if (!mesh_screen(path)) continue;
        const double cost = score(path);
        candidates.push_back({cost, std::move(path)});
      }
      base = end;
      width = std::min(batch, width * 2);
    }
    RCLCPP_DEBUG(logger, "BiPRM search_ms=%.3f", elapsed_ms(biprm_started));
    RCLCPP_DEBUG(logger, "BiPRM samples=%d from=%zu to=%zu candidates=%zu screened=%zu/%zu",
                 limit, from.size(), to.size(), candidates.size(), base, count);
    if (!candidates.empty() || enough()) break;
  }
  if (!candidates.empty()) {
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const Candidate &x, const Candidate &y) { return x.cost < y.cost; });
    const auto ts = Clock::now();
    auto complete = [&](Trajectory trajectory, const char *method) {
      accept(std::move(trajectory), method, ts, mid.size(), candidates.size());
    };
    double reference = 0.;
    const auto &best = candidates.front().path;
    for (size_t i = 1; i < best.size(); ++i) reference += segment_time(best[i-1], best[i]);
    auto try_trajopt = [&]() {
      if (group.horizon < 2 || used_start_escape) return false;
      // Resample in weighted arc length. The GPU seed fitter converts these
      // dense paths to spline controls, with the original endpoint constraints.
      std::vector<float> dense, packed;
      dense.reserve(size_t(group.seeds) * group.horizon * group.dof);
      for (int seed = 0; seed < group.seeds; ++seed) {
        const auto &path = candidates[seed % candidates.size()].path;
        packed.insert(packed.end(), goal.begin(), goal.end());
        std::vector<double> arc{0.};
        for (size_t i = 1; i < path.size(); ++i)
          arc.push_back(arc.back() + distance(path[i-1], path[i]));
        size_t index = 1;
        for (int k = 0; k < group.horizon; ++k) {
          const double x = arc.back() * k / (group.horizon - 1);
          while (index + 1 < arc.size() && arc[index] < x) ++index;
          const double u = (x - arc[index-1]) / std::max(1e-12, arc[index] - arc[index-1]);
          for (int j = 0; j < group.dof; ++j)
            dense.push_back((1. - u) * path[index-1][j] + u * path[index][j]);
        }
      }
      group.seeded_paths.upload(dense);
      group.start.upload(plan_start);
      group.seed_goals.upload(packed);
      group.goal.upload(goal);
      group.seed_valid.upload(std::vector<uint8_t>(group.seeds, 1));
      auto req = group.motion_request();
      req.finetune_attempts = planner.settings.finetune;
      req.outer_iterations = planner.settings.refinement_rounds();
      try {
        group.planner->plan_seeded(req, group.seeded_paths.get(), dense.size());
        if (group.success.host(1).front()) {
          auto refined = planner.output(group, true);
          retime_dynamics(refined, group.names, limits);
          const double time = seconds(refined.points.back().time_from_start);
          // reference 仅是逐段停车估时，尚无可执行解。超出预算时仍可走精确折线。
          bool matched = time > 0. && time <= 1.25 * reference;
          for (int j = 0; j < group.dof; ++j)
            matched = matched && std::abs(refined.points.front().positions[j] - plan_start[j]) <= 0.0005 &&
                                std::abs(refined.points.back().positions[j] - goal[j]) <= 0.0005;
          if (matched) {
            planner.validate(group.name, state, refined, true, std::nullopt, true);
            complete(std::move(refined), "PRM+TrajOpt");
            return true;
          }
          RCLCPP_DEBUG(logger, "BiPRM refine rejected time=%.3f reference=%.3f or endpoint mismatch",
                       time, reference);
        } else {
          RCLCPP_DEBUG(logger, "BiPRM refine no feasible seed %s %s",
                       timeopt_candidate_note(group.planner->last_timeopt_candidate_diagnostics()).c_str(),
                       timeopt_capacity_note(group.planner->last_timeopt_capacity_diagnostics()).c_str());
        }
      } catch (const std::runtime_error &err) {
        RCLCPP_DEBUG(logger, "BiPRM refine rejected: %s", err.what());
      }
      return false;
    };
    // Try the fastest local C2 blend before the exact stop-to-stop fallback.
    auto try_blend = [&]() {
      std::vector<Trajectory> blends;
      auto time_of = [](const Trajectory &t) { return seconds(t.points.back().time_from_start); };
      for (const auto &c : candidates) {
        auto smooth = detail::blend_prm_path(c.path, group.names, limits, planner.settings.dt, reference);
        if (!smooth.points.empty() && time_of(smooth) < reference) blends.push_back(std::move(smooth));
      }
      std::sort(blends.begin(), blends.end(), [&](const auto &a, const auto &b) {
        return time_of(a) < time_of(b);
      });
      for (int i = 0; i < std::min(opt.validations, int(blends.size())); ++i) {
        try {
          planner.validate(group.name, state, blends[i], true, std::nullopt, true);
          complete(std::move(blends[i]), "PRM-C2");
          return true;
        } catch (const std::runtime_error &err) {
          RCLCPP_DEBUG(logger, "BiPRM blend rejected: %s", err.what());
        }
      }
      return false;
    };
    if (opt.refine) {
      const bool ok = opt.trajopt_first ? (try_trajopt() || try_blend())
                                        : (try_blend() || try_trajopt());
      if (ok) return true;
    }
    // 圆滑可能切过障碍物，逐段停稳的原折线仍需独立通过稠密 GPU + FCL 验收。
    int checked = 0;
    for (const auto &c : candidates) {
      if (++checked > opt.validations) break;
      Trajectory exact;
      std::string error;
      if (build_stop_trajectory(c.path, exact, error, true)) {
        complete(std::move(exact), "PRM-quintic");
        return true;
      }
      RCLCPP_DEBUG(logger, "BiPRM fallback rejected: %s", error.c_str());
    }
  }
  return false;
}

}  // namespace curobo_ros_cpp
