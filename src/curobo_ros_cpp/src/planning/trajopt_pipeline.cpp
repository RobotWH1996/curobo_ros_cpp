// SPDX-License-Identifier: Apache-2.0
// 调度 IK 与双向 PRM，保留显式选择的旧配置分支。
#include "planner_diagnostics.hpp"
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iterator>
#include <limits>
#include <random>
#include <rclcpp/rclcpp.hpp>
#include <sstream>
#include <utility>

namespace curobo_ros_cpp {

PlanResult NativePlanner::solve(Group &group, const JointMap &state,
                                const std::vector<std::vector<float>> &goals, int attempts,
                                bool pose, bool allow_graph, bool rrt_on_first_attempt,
                                CandidateValidation validation, bool upright_preference_active) {
  PlanResult result;
  // 只判自碰。环境裕度擦碰保留给 PRM 的起点脱困流程。
  const auto start_check = Clock::now();
  const auto start_hit = robot_.check(state, group.name, false, false, payloads_);
  result.timing.check_ms = elapsed_ms(start_check);
  if (start_hit) {
    result.start_in_collision = true;
    result.message = "FCL start collision | time=0.000000 s | " + start_hit->message();
    return result;
  }
  const bool mesh_along_path = validation == CandidateValidation::MeshAlongPath;
  const auto current = positions(group, state);
  group.start.upload(current);
  std::vector<float> prm_goal;
  std::vector<float> failed_direct_goals;
  std::vector<std::vector<float>> upright_direct_goals;
  std::vector<std::vector<std::vector<float>>> salvaged_rrt_paths;
  auto collect_rrt_paths = [&] {
    auto paths = group.planner->last_rrt_paths();
    for (auto &path : paths)
      if (path.size() >= 2) salvaged_rrt_paths.push_back(std::move(path));
  };
  // With staged planning, spend the retry budget on IK until the first usable
  // goal set, then reuse that set for one direct solve and one fallback pass.
  const bool direct_biprm = allow_graph && settings.graph == "biprm";
  const bool staged = allow_graph && settings.graph == "opt_biprm";
  std::vector<std::vector<float>> staged_goals;
  Clock::time_point direct_started{};
  // Only unloaded dual-arm pose queries may bypass the upright-biased direct solve.
  const bool prm_first = allow_graph && pose && settings.graph == "prm_first" &&
                         group.name == "both_arms" && payloads_.empty();
  const bool rrt_enabled = allow_graph && (settings.graph == "rrt" ||
                                          (staged && settings.prm.rrt_rescue) ||
                                          (prm_first && settings.prm.rrt_rescue));
  std::vector<float> tried_prm_goal;
  int upright_direct_solves = 0;
  int total_rrt_calls = 0;
  const auto logger = rclcpp::get_logger("curobo_motion_planning_node");
  std::string last_failure = "未能生成可执行轨迹。";
  std::string rejected_start_detail;
  int pass_limit = attempts;
  for (int attempt = 0; attempt < pass_limit; ++attempt) {
    const bool rescue = !staged_goals.empty();
    const bool retry_without_upright = !staged && upright_preference_active && upright_direct_solves == 1;
    const bool graph_only = !staged && upright_preference_active && upright_direct_solves >= 2;
    if (graph_only && !rrt_enabled) break;
    auto reject = [&](std::string reason) {
      last_failure = std::move(reason);
      RCLCPP_DEBUG(logger, "【OPT 规划】%s的%s规划第 %d 次尝试失败，共允许尝试 %d 次。%s",
                   group.name.c_str(), pose ? "位姿" : "关节", attempt + 1, pass_limit,
                   last_failure.c_str());
    };
    result.timing.attempts = attempt + 1;
    std::vector<std::vector<float>> valid_goals = goals;
    if (rescue) {
      // Count the failed direct pass including its acceptance checks, excluding IK and graph search.
      RCLCPP_INFO(logger, "【TrajOpt 回退】group=%s ｜ 首轮耗时 %.3f ms ｜ 转入直线走廊 / 双向 PRM",
                  group.name.c_str(), elapsed_ms(direct_started));
      valid_goals = std::move(staged_goals);
    } else if ((retry_without_upright || (graph_only && total_rrt_calls == 0)) &&
        !upright_direct_goals.empty()) {
      valid_goals = upright_direct_goals;
    } else if (pose) {
      const auto before = Clock::now();
      group.ik_current.upload(current);
      auto proximal_weight = [&](int j) -> double {
        if (group.dof % 7 != 0) return 1.0;
        static constexpr double kArmWeights[7] = {4.0, 4.0, 3.0, 3.0, 1.0, 1.0, 0.5};
        return kArmWeights[j % 7];
      };
      auto run_ik_pass = [&](const float *seed_ptr, int seed_off) {
        curobo::robot::IkSolveRequest ik;
        ik.goal_positions = group.ik_goals.get();
        ik.goal_quaternions = group.ik_quaternions.get();
        ik.seed_positions = seed_ptr;
        ik.current_positions = group.ik_current.get();
        ik.solution = group.ik_solution.get();
        ik.success = group.ik_success.get();
        ik.position_error = group.ik_position_error.get();
        ik.orientation_error = group.ik_orientation_error.get();
        ik.collision_cost = group.ik_collision.get();
        ik.num_solutions = group.ik_seeds;
        ik.seed_offset = seed_off;
        group.ik->solve(ik);
        const auto flags = group.ik_success.host(group.ik_seeds);
        const auto solutions = group.ik_solution.host(group.ik_seeds * group.dof);
        return std::make_pair(flags, solutions);
      };

      auto weighted_dist_q = [&](const std::vector<float> &q) -> double {
        double sq = 0.0;
        for (int j = 0; j < group.dof; ++j) {
          const double d = static_cast<double>(q[j]) - current[j];
          sq += proximal_weight(j) * d * d;
        }
        return sq;
      };
      auto proximal_span_q = [&](const std::vector<float> &q) -> double {
        double span = 0.0;
        for (int j = 0; j < group.dof; ++j)
          if (group.dof % 7 != 0 || (j % 7) < 4)
            span = std::max(span, std::abs(static_cast<double>(q[j]) - current[j]));
        return span;
      };

      // Rank all passing IK candidates by shoulder-elbow weighted geodesic distance to current
      // so TrajOpt/PRM stay on the same kinematic branch instead of grabbing random elbow-flipped seeds.
      auto extract_sorted_valid = [&](const std::vector<uint8_t> &flags,
                                      const std::vector<float> &solutions,
                                      std::vector<std::vector<float>> &pool_out,
                                      int &checked_out, std::string &first_col_out,
                                      size_t cap) {
        std::vector<int> passing;
        passing.reserve(group.ik_seeds);
        for (int seed = 0; seed < group.ik_seeds; ++seed)
          if (flags[seed]) passing.push_back(seed);
        auto geodesic_dist = [&](int seed) -> double {
          double sq = 0.0;
          for (int j = 0; j < group.dof; ++j) {
            const double d = static_cast<double>(solutions[seed * group.dof + j]) - current[j];
            sq += proximal_weight(j) * d * d;
          }
          return sq;
        };
        std::stable_sort(passing.begin(), passing.end(),
                         [&](int a, int b) { return geodesic_dist(a) < geodesic_dist(b); });
        JointMap full = state;
        for (const int seed : passing) {
          ++checked_out;
          std::vector<float> q;
          q.reserve(group.dof);
          for (int j = 0; j < group.dof; ++j) {
            q.push_back(solutions[seed * group.dof + j]);
            full[group.names[j]] = q.back();
          }
          if (const auto hit = robot_.check(full, group.name, true, false, payloads_)) {
            if (first_col_out.empty()) first_col_out = hit->first + " 与 " + hit->second;
          } else {
            pool_out.push_back(std::move(q));
            if (pool_out.size() >= cap) break;
          }
        }
      };

      auto finalize_valid_goals = [&](std::vector<std::vector<float>> &pool) {
        std::stable_sort(pool.begin(), pool.end(),
                         [&](const auto &a, const auto &b) { return weighted_dist_q(a) < weighted_dist_q(b); });
        valid_goals.clear();
        for (auto &q : pool) {
          bool dup = false;
          for (const auto &prev : valid_goals) {
            double max_diff = 0.0;
            for (int j = 0; j < group.dof; ++j)
              max_diff = std::max(max_diff, std::abs(double(prev[j]) - double(q[j])));
            if (max_diff < 0.03) {
              dup = true;
              break;
            }
          }
          if (!dup || valid_goals.empty()) {
            valid_goals.push_back(q);
            if (valid_goals.size() == static_cast<size_t>(group.seeds)) break;
          }
        }
      };

      auto [flags, solutions] = run_ik_pass(nullptr, attempt * group.ik_seeds);
      result.timing.ik_ms += elapsed_ms(before);
      valid_goals.clear();
      auto ik_passed = std::count_if(flags.begin(), flags.end(),
                                     [](uint8_t flag) { return flag != 0; });
      int checked = 0;
      auto check_started = Clock::now();
      std::string first_collision;
      std::vector<std::vector<float>> candidate_pool;
      extract_sorted_valid(flags, solutions, candidate_pool, checked, first_collision,
                           static_cast<size_t>(group.seeds * 4));
      finalize_valid_goals(candidate_pool);

      // Narrow-passage & branch-consistency rescue: if global artifact seeds yielded 0 valid
      // solutions OR only elbow-flipped branches (J1..J4 span > 1.4 rad), run a current-anchored
      // multi-scale perturbation IK pass around the current joint basin and re-rank.
      const double initial_span =
          valid_goals.empty() ? std::numeric_limits<double>::infinity()
                              : proximal_span_q(valid_goals.front());
      if ((valid_goals.empty() || initial_span > 1.4) && attempt == 0) {
        result.timing.check_ms += elapsed_ms(check_started);
        const auto local_before = Clock::now();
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
                                      ? (0.75 * double(current[j]) + 0.25 * double(group.default_position[j]))
                                      : double(current[j]);
            const double val = (s == 0) ? anchor : (anchor + nd(local_rng));
            local_seeds.push_back(static_cast<float>(
                std::clamp(val, double(group.lower[j]), double(group.upper[j]))));
          }
        }
        group.ik_seeds_buffer.upload(local_seeds);
        auto [lflags, lsolutions] = run_ik_pass(group.ik_seeds_buffer.get(), 0);
        result.timing.ik_ms += elapsed_ms(local_before);
        check_started = Clock::now();
        ik_passed += std::count_if(lflags.begin(), lflags.end(),
                                   [](uint8_t flag) { return flag != 0; });
        const size_t before_pool = candidate_pool.size();
        extract_sorted_valid(lflags, lsolutions, candidate_pool, checked, first_collision,
                             before_pool + static_cast<size_t>(group.seeds * 4));
        finalize_valid_goals(candidate_pool);
        if (!valid_goals.empty()) {
          const double new_span = proximal_span_q(valid_goals.front());
          if (!std::isfinite(initial_span)) {
            RCLCPP_INFO(logger,
                        "【OPT · 局部种子逆解】group=%s ｜ 当前构型邻域扰动逆解成功，获得 %zu 组同分支候选（近端跨度 %.2f rad）",
                        group.name.c_str(), valid_goals.size(), new_span);
          } else if (new_span + 0.15 < initial_span) {
            RCLCPP_INFO(logger,
                        "【OPT · 同分支逆解】group=%s ｜ 局部扰动改善近端跨度 %.2f -> %.2f rad",
                        group.name.c_str(), initial_span, new_span);
          }
        }
      }
      result.timing.check_ms += elapsed_ms(check_started);
      RCLCPP_DEBUG(logger, "【OPT 逆解】group=%s ｜ 初值 %d ｜ IK 候选 %zu ｜ 终点检查 %d"
                   " ｜ 通过并使用 %zu", group.name.c_str(), group.ik_seeds,
                   static_cast<size_t>(ik_passed), checked, valid_goals.size());
      if (valid_goals.empty()) {
        if (ik_passed) {
          reject("已算出目标关节角，但所有候选都在目标处发生碰撞。第一处碰撞为 " +
                 first_collision + "。");
        } else {
          RCLCPP_DEBUG(logger, "【OPT 逆解】%s", ik_failure_detail(group, group.ik_seeds, true).c_str());
          reject("逆运动学未找到满足目标位姿和约束的关节角。");
        }
        continue;
      }
    }
    if (valid_goals.empty()) {
      reject("请求没有提供关节目标。");
      continue;
    }
    if (staged && !rescue) {
      staged_goals = valid_goals;
      direct_started = Clock::now();
      pass_limit = attempt + 2;  // One graph pass if direct optimization or its validation fails.
    }
    // 复用首个合格 IK 目标。PRM 内部完成 C2、种子精修和原折线验收。
    if (direct_biprm || rescue || (prm_first && tried_prm_goal.empty())) {
      const char *phase = direct_biprm ? "双向 PRM" : (rescue ? "直线走廊 / 双向 PRM" : "首选 PRM");
      tried_prm_goal = valid_goals.front();
      const bool resume = !direct_biprm && (!rescue || rrt_enabled);
      std::vector<float> saved_p, saved_q;
      if (resume) {
        saved_p = group.ik_goals.host(3 * group.tools);
        saved_q = group.ik_quaternions.host(4 * group.tools);
      }
      const auto started = Clock::now();
      PlanResult first;
      try {
        first = plan_prm(group, state, tried_prm_goal, /*mesh_along_path=*/true);
      } catch (const std::runtime_error &error) {
        first.message = error.what();
      }
      const double ms = elapsed_ms(started);
      if (first.success) {
        first.timing.attempts = result.timing.attempts;
        first.timing.ik_ms += result.timing.ik_ms;
        first.timing.check_ms += result.timing.check_ms;
        first.timing.trajopt_ms += result.timing.trajopt_ms;
        first.timing.graph_ms += result.timing.graph_ms;
        RCLCPP_INFO(logger, "【%s】通过 ｜ %.2f ms ｜ %s", phase, ms, first.message.c_str());
        return first;
      }
      result.timing.graph_ms += ms;
      RCLCPP_WARN(logger, "【%s】%.2f ms ｜ %s ｜ %s", phase, ms, first.message.c_str(),
                  !resume ? "结束本轮搜索" : (rescue ? "进入 RRT 兜底" : "改用直接优化"));
      if (!resume) {
        result.message = first.message;
        return result;
      }
      // PRM may upload an escape or segment start to the shared solver buffer.
      group.start.upload(current);
      group.ik_goals.upload(saved_p);
      group.ik_quaternions.upload(saved_q);
    }
    if (upright_preference_active && pose && upright_direct_solves == 0)
      upright_direct_goals = valid_goals;
    if (retry_without_upright || (rescue && upright_preference_active)) {
      group.planner->set_tool_upright(std::vector<float>(group.tools, 0.F),
                                      std::vector<float>(group.tools, 1.F));
      failed_direct_goals.clear();
      if (!rescue)
        RCLCPP_INFO(logger, "【OPT · 竖直偏好】group=%s ｜ 取消偏好后重试直解 ｜ 上次失败：%s",
                  group.name.c_str(), last_failure.c_str());
    }
    std::vector<float> packed;
    for (int seed = 0; seed < group.seeds; ++seed) {
      const auto &q = valid_goals[seed % valid_goals.size()];
      packed.insert(packed.end(), q.begin(), q.end());
    }
    group.seed_goals.upload(packed);
    group.goal.upload(valid_goals.front());
    group.seed_valid.upload(std::vector<uint8_t>(group.seeds, 1));
    auto request = group.motion_request();
    request.finetune_attempts = (staged && !rescue) ? 0 : settings.finetune;
    request.outer_iterations = (staged && !rescue) ? 1 : -1;
    const bool legacy_rrt = upright_preference_active ? graph_only : attempt > 0 || rrt_on_first_attempt;
    request.allow_rrt = rrt_enabled && (staged ? rescue : legacy_rrt);
    const bool skip_direct = rescue || (request.allow_rrt && (graph_only || packed == failed_direct_goals));
    request.attempt_direct_trajectory_optimization = !skip_direct;
    if (graph_only)
      RCLCPP_INFO(logger, "【OPT · 竖直偏好】group=%s ｜ 直解尝试结束，进入 RRT",
                  group.name.c_str());
    else if (skip_direct && !rescue)
      RCLCPP_INFO(logger, "【OPT · 重试】group=%s ｜ 尝试=%d ｜ 关节候选相同，直接进入 RRT",
                  group.name.c_str(), attempt + 1);
    const auto before = Clock::now();
    if (upright_preference_active && !graph_only) ++upright_direct_solves;
    group.planner->plan_optimized(request, /*reset_rrt_samples=*/attempt == 0 || !request.allow_rrt);
    const bool success = group.success.host(1).front() != 0;
    if (!success && !skip_direct) failed_direct_goals = std::move(packed);
    const double total = elapsed_ms(before);
    if (staged)
      RCLCPP_DEBUG(logger, "【分阶段规划】%s %s solve_ms=%.3f success=%d",
                   group.name.c_str(), rescue ? "RRT" : "TrajOpt", total, int(success));
    const auto graph_timing = group.planner->last_trajopt_graph_timing();
    if (graph_timing.launches > 0)
      RCLCPP_DEBUG(logger, "【OPT · CUDA Graph】group=%s ｜ 尝试=%d ｜ 建图 %d 次 %.1f 毫秒"
                   " ｜ 执行与同步 %d 次 %.1f 毫秒", group.name.c_str(), attempt + 1,
                   graph_timing.captures, graph_timing.capture_ms,
                   graph_timing.launches, graph_timing.launch_and_wait_ms);
    const int rrt_calls = group.planner->last_rrt_calls();
    total_rrt_calls += rrt_calls;
    const double rrt_ms = group.planner->last_rrt_time() * 1000.;
    result.timing.graph_ms += rrt_ms;
    result.timing.trajopt_ms += std::max(0., total - rrt_ms);
    if (!success) {
      if (allow_graph && prm_goal.empty()) prm_goal = valid_goals.front();
      const auto cap_note = timeopt_capacity_note(group.planner->last_timeopt_capacity_diagnostics());
      const auto candidate_note =
          timeopt_candidate_note(group.planner->last_timeopt_candidate_diagnostics());
      const auto diagnostics = group.planner->last_rrt_diagnostics();
      const bool optimized_rrt_path = rrt_calls > 0 && diagnostics.paths_found > 0;
      if (!cap_note.empty())
        RCLCPP_WARN(logger, "【OPT · 缓冲容量】group=%s ｜ 尝试=%d ｜ 阶段=%s ｜%s",
                    group.name.c_str(), attempt + 1, optimized_rrt_path ? "RRT → TrajOpt" : "直接 TrajOpt",
                    cap_note.c_str());
      if (rrt_calls > 0) {
        auto reason = rrt_failure(diagnostics);
        if (diagnostics.valid_pairs == 0 && diagnostics.invalid_starts > 0) {
          if (rejected_start_detail.empty())
            rejected_start_detail = configuration_failure_detail(group, state, current);
          if (!rejected_start_detail.empty()) reason += " 起点：" + rejected_start_detail + "。";
        }
        if (diagnostics.valid_pairs == 0 && diagnostics.invalid_goals > 0) {
          const size_t count = std::min(valid_goals.size(), static_cast<size_t>(group.seeds));
          for (size_t i = 0; i < count; ++i) {
            const auto detail = configuration_failure_detail(group, state, valid_goals[i]);
            if (detail.empty()) continue;
            reason += " 目标候选 " + std::to_string(i + 1) + "：" + detail + "。";
            break;
          }
        }
        if (!cap_note.empty() || !candidate_note.empty())
          reason += optimized_rrt_path ? " RRT 路径后续 TrajOpt：" : " RRT 前的直接 TrajOpt：";
        reject(std::move(reason) + cap_note + candidate_note);
        if (optimized_rrt_path) {
          RCLCPP_WARN(logger,
                      "【OPT · RRT → TrajOpt】失败 ｜ group=%s ｜ 尝试=%d ｜ RRT路径数=%d "
                      "｜ 最长路径点数=%d ｜ RRT搜索轮数=%d ｜ cost=%.6g ｜ collision_cost=%.6g "
                      "｜ RRT_ms=%.1f ｜ TrajOpt_ms=%.1f%s",
                      group.name.c_str(), attempt + 1, diagnostics.paths_found,
                      diagnostics.max_path_points, diagnostics.iterations, group.cost.host(1).front(),
                      group.collision.host(1).front(), rrt_ms, std::max(0., total - rrt_ms),
                      candidate_note.c_str());
          if (allow_graph) {
            collect_rrt_paths();
          }
        }
        if (!pose && skip_direct && diagnostics.paths_found > 0 &&
            diagnostics.max_path_points == 2 && diagnostics.iterations == 0) {
          RCLCPP_INFO(logger, "【OPT · RRT】固定目标的直连初值未通过优化，进入 PRM");
          break;
        }
      } else {
        reject("直接优化未生成可执行轨迹，success=0" + cap_note + candidate_note);
      }
      RCLCPP_DEBUG(logger, "【OPT 规划】第 %d 次求解共耗时 %.1f 毫秒，其中 RRT 用时 %.1f 毫秒。",
                   attempt + 1, total, rrt_ms);
      continue;
    }
    auto candidate = output(group, true);
    JointMap endpoint = state;
    for (int j = 0; j < group.dof; ++j)
      endpoint[group.names[j]] = candidate.points.back().positions[j];
    const auto check = robot_.check(endpoint, group.name, true, false, payloads_);
    if (check) {
      reject(std::string(rrt_calls > 0 ? "RRT 找到了轨迹" : "直接优化找到了轨迹") +
             "，但在终点发现 " + check->first + " 与 " + check->second + " 发生碰撞。");
      continue;
    }
    if (validation != CandidateValidation::DenseGpu) {
      const auto check_started = Clock::now();
      const auto limits = dynamic_limits(group.name);
      try {
        if (trajectory_needs_retiming(candidate, group.names, limits))
          candidate = blend_trajectories({std::move(candidate)}, group.names, limits, {false}).trajectory;
        validate(group.name, state, candidate, true, std::nullopt, mesh_along_path);
        result.mesh_validated = mesh_along_path;
      } catch (const TrajectoryCandidateRejected &error) {
        result.timing.check_ms += elapsed_ms(check_started);
        reject(error.what());
        if (!skip_direct) failed_direct_goals = std::move(packed);
        if (prm_goal.empty()) prm_goal = valid_goals.front();
        if (allow_graph && rrt_calls > 0 && group.planner->last_rrt_diagnostics().paths_found > 0) {
          collect_rrt_paths();
        }
        RCLCPP_WARN(logger, "【OPT · 整轨验收】group=%s ｜ 尝试=%d ｜ %s",
                    group.name.c_str(), attempt + 1, error.what());
        continue;
      }
      result.timing.check_ms += elapsed_ms(check_started);
    } else {
      // TrajOpt/TimeOpt only validates discrete samples at interpolation_dt (e.g. 0.02 s unscaled /
      // 0.04 s scaled), while downstream validate() checks quintic interpolation at 0.005 s.
      // Screen dense 0.005 s GPU samples here so inter-knot sphere grazes retry inside solve()
      // (with RRT / fresh IK seeds) instead of failing later in arm_block().
      const auto check_started = Clock::now();
      const double end = seconds(candidate.points.back().time_from_start);
      const int dense_count = std::max(2, static_cast<int>(std::ceil(end / .005)) + 1);
      TrajectorySampler sampler(candidate);
      std::vector<float> dense_batch;
      dense_batch.reserve(size_t(std::min(dense_count, group.capacity)) * group.dof);
      bool dense_ok = true;
      for (int i = 0; i < dense_count && dense_ok; ++i) {
        const auto &value = sampler.sample(end * i / (dense_count - 1));
        for (int j = 0; j < group.dof; ++j) dense_batch.push_back(value.position[j]);
        if (dense_batch.size() == size_t(group.capacity) * group.dof || i == dense_count - 1) {
          dense_ok = group.valid(dense_batch);
          dense_batch.clear();
        }
      }
      result.timing.check_ms += elapsed_ms(check_started);
      if (!dense_ok) {
        reject("0.005 s 稠密 GPU 验收未通过（点间插值擦碰碰撞球）。");
        if (!skip_direct) failed_direct_goals = std::move(packed);
        if (allow_graph && prm_goal.empty()) prm_goal = valid_goals.front();
        if (allow_graph && rrt_calls > 0 && group.planner->last_rrt_diagnostics().paths_found > 0) {
          collect_rrt_paths();
        }
        RCLCPP_WARN(logger,
                    "【OPT · 稠密 GPU】group=%s ｜ 尝试=%d ｜ 0.005s 点间采样未通过 GPU 碰撞验收，自动重试",
                    group.name.c_str(), attempt + 1);
        continue;
      }
    }
    result.trajectory = std::move(candidate);
    result.success = true;
    result.message = "planning success";
    return result;
  }
  if (!allow_graph || staged) {
    result.message = last_failure;
    return result;
  }
  result.message = "轨迹规划共尝试 " + std::to_string(result.timing.attempts) + " 次。"
                   "最后一次尝试的结果是" + last_failure;
  if ((upright_preference_active && upright_direct_solves < 2) || prm_goal.empty() ||
      prm_goal == tried_prm_goal ||
      (settings.graph != "prm" && settings.graph != "prm_first" && total_rrt_calls == 0))
    return result;

  RCLCPP_INFO(logger, "【OPT · 回退】%s ｜ 改用窄通道走廊/双向PRM/RRT回收/PRM 搜索路径（回收 RRT 路径 %zu 条）｜ %s",
              pose ? "位姿规划" : "关节规划", salvaged_rrt_paths.size(), last_failure.c_str());
  const auto before_prm = Clock::now();
  PlanResult fallback;
  try {
    fallback = plan_prm(group, state, prm_goal, mesh_along_path, salvaged_rrt_paths);
  } catch (const std::runtime_error &error) {
    fallback.message = std::string("PRM 规划遇到异常。") + error.what();
    fallback.timing.graph_ms = elapsed_ms(before_prm);
  }
  const double fallback_ms = elapsed_ms(before_prm);
  const auto &timing = fallback.timing;
  if (fallback.success)
    RCLCPP_INFO(logger, "【OPT · PRM】通过 ｜ PRM 用时 %.1f ms ｜ 路网 %.1f ms ｜ "
                        "轨迹生成 %.1f ms ｜ 验收 %.1f ms ｜ %s",
                fallback_ms, timing.graph_ms, timing.trajopt_ms, timing.check_ms,
                fallback.message.c_str());
  else
    RCLCPP_WARN(logger, "【OPT · PRM】失败 ｜ PRM 用时 %.1f ms ｜ 路网 %.1f ms ｜ "
                        "轨迹生成 %.1f ms ｜ 验收 %.1f ms ｜ %s",
                fallback_ms, timing.graph_ms, timing.trajopt_ms, timing.check_ms,
                fallback.message.c_str());
  fallback.timing.ik_ms += result.timing.ik_ms;
  fallback.timing.graph_ms += result.timing.graph_ms;
  fallback.timing.trajopt_ms += result.timing.trajopt_ms;
  fallback.timing.check_ms += result.timing.check_ms;
  fallback.timing.attempts = result.timing.attempts;
  return fallback;
}

}  // namespace curobo_ros_cpp
