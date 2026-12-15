// SPDX-License-Identifier: Apache-2.0
// 检查起终点。起点擦碰裕度时，仅接受通过 FCL 和自碰撞检查的脱困段。
#include "roadmap.hpp"
#include <algorithm>
#include <cmath>
#include <random>

namespace curobo_ros_cpp {

bool NativePlanner::Roadmap::prepare_endpoints() {
  const auto endpoints = check_batched({start, goal});
  if (endpoints[1]) {
    const auto detail = planner.configuration_failure_detail(group, state, goal);
    result.message = std::string("PRM 目标检查失败：") +
                     (detail.empty() ? "GPU 首次分类拒绝，诊断复查通过" : detail);
    result.timing.graph_ms = elapsed_ms(roadmap_started);
    return false;
  }

  if (endpoints[0]) {
    const bool start_self_ok = group.valid(start, /*environment=*/false);
    const bool start_fcl_ok = !planner.robot_.check(state, group.name, true, false, planner.payloads_);
    if (start_self_ok && start_fcl_ok) {
      std::vector<std::vector<float>> esc_cands;
      esc_cands.reserve(160);
      // 1) Workspace micro-escape probes via batch_ik (gentle X/Z shifts & pullbacks toward goal).
      if (group.batch_ik && group.tools > 0) {
        JointMap g_st = state;
        for (int j = 0; j < group.dof; ++j) g_st[group.names[j]] = goal[j];
        const auto fk_s = planner.robot_.forward(state);
        const auto fk_g = planner.robot_.forward(g_st);
        struct Shift { double u, dx, dz; };
        static constexpr std::array<Shift, 18> kShifts{{
            {0.0, 0.0, -0.02}, {0.0, 0.0, -0.04}, {0.0, 0.0, -0.06},
            {0.0, 0.03, 0.0},  {0.0, 0.06, 0.0},  {0.0, -0.03, 0.0},
            {0.0, 0.03, -0.02},{0.0, 0.05, -0.03},{0.0, -0.03, -0.02},
            {0.08, 0.0, 0.0},  {0.15, 0.0, 0.0},  {0.25, 0.0, 0.0},
            {0.08, 0.0, -0.02},{0.15, 0.0, -0.02},{0.25, 0.0, -0.02},
            {0.10, 0.0, -0.04},{0.20, 0.0, -0.04},{0.0, 0.0, 0.02},
        }};
        const int bc = static_cast<int>(kShifts.size());
        std::vector<float> p, q, seeds;
        p.reserve(static_cast<size_t>(bc) * group.tools * 3);
        q.reserve(static_cast<size_t>(bc) * group.tools * 4);
        seeds.reserve(static_cast<size_t>(bc) * group.dof);
        for (const auto &sh : kShifts) {
          for (int t = 0; t < group.tools; ++t) {
            const auto &tname = group.tool_names[t];
            const auto &Ta = fk_s.at(tname);
            const auto &Tb = fk_g.at(tname);
            Eigen::Vector3d pos = (1.0 - sh.u) * Ta.translation() + sh.u * Tb.translation();
            pos.x() += sh.dx;
            pos.z() += sh.dz;
            Eigen::Quaterniond qa(Ta.linear()), qb(Tb.linear());
            Eigen::Quaterniond qm = qa.slerp(sh.u, qb).normalized();
            p.insert(p.end(), {static_cast<float>(pos.x()), static_cast<float>(pos.y()),
                               static_cast<float>(pos.z())});
            q.insert(q.end(), {static_cast<float>(qm.w()), static_cast<float>(qm.x()),
                               static_cast<float>(qm.y()), static_cast<float>(qm.z())});
          }
          for (int j = 0; j < group.dof; ++j)
            seeds.push_back(clamp_joint(j, (1.0 - sh.u) * start[j] + sh.u * goal[j]));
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
        req.batch_size = bc;
        group.batch_ik->solve(req);
        const auto bflags = group.ik_success.host(bc);
        const auto brows = group.ik_solution.host(static_cast<size_t>(bc) * group.dof);
        for (int i = 0; i < bc; ++i) {
          if (!bflags[i]) continue;
          std::vector<float> row(group.dof);
          for (int j = 0; j < group.dof; ++j) row[j] = brows[i * group.dof + j];
          esc_cands.push_back(std::move(row));
        }
      }
      // 2) Local joint micro-perturbations around start.
      std::mt19937 esc_rng(31337);
      static constexpr std::array<double, 3> kEscSigmas{0.03, 0.06, 0.11};
      for (int i = 0; i < 96; ++i) {
        std::normal_distribution<double> nd(0.0, kEscSigmas[i % 3]);
        std::vector<float> row(group.dof);
        for (int j = 0; j < group.dof; ++j) row[j] = clamp_joint(j, double(start[j]) + nd(esc_rng));
        esc_cands.push_back(std::move(row));
      }
      if (!esc_cands.empty()) {
        const auto esc_inv = check_batched(esc_cands);
        std::vector<std::pair<double, size_t>> valid_esc;
        for (size_t i = 0; i < esc_cands.size(); ++i)
          if (!esc_inv[i]) valid_esc.emplace_back(distance(start, esc_cands[i]), i);
        std::sort(valid_esc.begin(), valid_esc.end());
        for (size_t k = 0; k < std::min<size_t>(32, valid_esc.size()); ++k)
          escape_bridge_nodes.push_back(esc_cands[valid_esc[k].second]);
        for (const auto &[dist, idx] : valid_esc) {
          if (dist > 0.85) break;
          const auto &cand = esc_cands[idx];
          constexpr int kSegSteps = 8;
          std::vector<float> seg_pts;
          seg_pts.reserve((kSegSteps + 1) * group.dof);
          bool seg_fcl_ok = true;
          JointMap st_check = state;
          for (int s = 0; s <= kSegSteps; ++s) {
            const float a = static_cast<float>(s) / kSegSteps;
            for (int j = 0; j < group.dof; ++j) {
              seg_pts.push_back(start[j] + a * (cand[j] - start[j]));
              st_check[group.names[j]] = seg_pts.back();
            }
            if (planner.robot_.check(st_check, group.name, true, false, planner.payloads_)) {
              seg_fcl_ok = false;
              break;
            }
          }
          if (seg_fcl_ok && group.valid(seg_pts, /*environment=*/false)) {
            plan_start = cand;
            for (int j = 0; j < group.dof; ++j) plan_start_state[group.names[j]] = plan_start[j];
            used_start_escape = true;
            RCLCPP_INFO(logger,
                        "【OPT · 起点裕度脱困】group=%s ｜ 起点 FCL 无碰但存在 GPU 球壳擦碰，已找到最近 GPU 无碰脱困点（加权距离 %.3f rad）",
                        group.name.c_str(), dist);
            break;
          }
        }
      }
    }
    if (!used_start_escape) {
      const auto detail = planner.configuration_failure_detail(group, state, start);
      result.message = std::string("PRM 起点检查失败：") +
                       (detail.empty() ? "GPU 首次分类拒绝，诊断复查通过" : detail);
      result.timing.graph_ms = elapsed_ms(roadmap_started);
      return false;
    }
  }
  return true;
}

}  // namespace curobo_ros_cpp
