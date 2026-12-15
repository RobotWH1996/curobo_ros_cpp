// SPDX-License-Identifier: Apache-2.0
// 在起终工具位姿间构造直线走廊，用批量 IK 和稠密验收确认可行性。
#include "roadmap.hpp"
#include <algorithm>
#include <cmath>

namespace curobo_ros_cpp {

bool NativePlanner::Roadmap::try_cartesian_corridor(const Poses &fk_start, const Poses &fk_goal) {
  if (!group.batch_ik || group.tools <= 0) return false;
  double max_disp = 0.0;
  for (int t = 0; t < group.tools; ++t) {
    const auto &tname = group.tool_names[t];
    max_disp = std::max(max_disp,
                        (fk_goal.at(tname).translation() - fk_start.at(tname).translation()).norm());
  }
  const int n_steps = std::clamp(static_cast<int>(std::ceil(max_disp / 0.015)) + 1, 9, 41);
  const int interior = n_steps - 2;
  if (interior >= 1 && interior <= Group::kIkBatchCapacity) {
    static constexpr std::array<double, 3> kDenseArcDz{0.0, -0.02, 0.02};
    for (double arc_dz : kDenseArcDz) {
      std::vector<float> p, q, seeds;
      p.reserve(static_cast<size_t>(interior) * group.tools * 3);
      q.reserve(static_cast<size_t>(interior) * group.tools * 4);
      seeds.reserve(static_cast<size_t>(interior) * group.dof);
      for (int i = 1; i <= interior; ++i) {
        const double u = static_cast<double>(i) / (n_steps - 1);
        const double bell = std::sin(std::acos(-1.0) * u);
        for (int t = 0; t < group.tools; ++t) {
          const auto &tname = group.tool_names[t];
          const auto &Ta = fk_start.at(tname);
          const auto &Tb = fk_goal.at(tname);
          Eigen::Vector3d pos = (1.0 - u) * Ta.translation() + u * Tb.translation();
          pos.z() += bell * arc_dz;
          Eigen::Quaterniond qa(Ta.linear()), qb(Tb.linear());
          Eigen::Quaterniond qm = qa.slerp(u, qb).normalized();
          p.insert(p.end(), {static_cast<float>(pos.x()), static_cast<float>(pos.y()),
                             static_cast<float>(pos.z())});
          q.insert(q.end(), {static_cast<float>(qm.w()), static_cast<float>(qm.x()),
                             static_cast<float>(qm.y()), static_cast<float>(qm.z())});
        }
        for (int j = 0; j < group.dof; ++j)
          seeds.push_back(clamp_joint(j, (1.0 - u) * plan_start[j] + u * goal[j]));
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
      req.batch_size = interior;
      group.batch_ik->solve(req);
      const auto bflags = group.ik_success.host(interior);
      if (std::any_of(bflags.begin(), bflags.end(), [](uint8_t f) { return f == 0; })) continue;
      const auto brows = group.ik_solution.host(static_cast<size_t>(interior) * group.dof);
      std::vector<std::vector<float>> chain;
      chain.reserve(n_steps);
      chain.push_back(plan_start);
      bool continuous = true;
      for (int i = 0; i < interior; ++i) {
        std::vector<float> row(group.dof);
        double max_step = 0.0;
        for (int j = 0; j < group.dof; ++j) {
          row[j] = brows[i * group.dof + j];
          max_step = std::max(max_step, std::abs(double(row[j]) - double(chain.back()[j])));
        }
        if (max_step > 0.35) {
          continuous = false;
          break;
        }
        chain.push_back(std::move(row));
      }
      if (!continuous) continue;
      double tail_step = 0.0;
      for (int j = 0; j < group.dof; ++j)
        tail_step = std::max(tail_step, std::abs(double(goal[j]) - double(chain.back()[j])));
      if (tail_step > 0.35) continue;
      chain.push_back(goal);
      const auto inv = check_batched(chain);
      if (std::any_of(inv.begin(), inv.end(), [](uint8_t v) { return v != 0; })) continue;
      bool edges_ok = true;
      for (size_t i = 0; i + 1 < chain.size(); ++i) {
        if (!edge_clear(chain[i], chain[i + 1], /*endpoints_checked=*/true)) {
          edges_ok = false;
          break;
        }
      }
      if (!edges_ok) continue;
      auto sc = shortcut_polyline(std::move(chain));
      if (used_start_escape) sc.insert(sc.begin(), start);
      const auto build_started = Clock::now();
      std::string err;
      Trajectory cand;
      if (build_smooth_polyline_trajectory(sc, cand, err)) {
        result.timing.graph_ms = elapsed_ms(roadmap_started) - elapsed_ms(build_started);
        result.timing.trajopt_ms = elapsed_ms(build_started);
        result.trajectory = std::move(cand);
        result.success = true;
        result.mesh_validated = mesh_along_path;
        result.message = "稠密笛卡尔走廊规划成功，轨迹已通过全环境验收";
        RCLCPP_INFO(logger,
                    "【OPT · 稠密笛卡尔走廊】通过 ｜ dz=%.0f mm ｜ 原始 %d 点 -> 捷径 %zu 点 ｜ %.2f s",
                    arc_dz * 1000.0, n_steps, sc.size(),
                    seconds(result.trajectory.points.back().time_from_start));
        return true;
      }
    }
  }
  return false;
}

}  // namespace curobo_ros_cpp
