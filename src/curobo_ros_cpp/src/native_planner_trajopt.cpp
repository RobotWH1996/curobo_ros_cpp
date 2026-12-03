// SPDX-License-Identifier: Apache-2.0
// 执行轨迹优化、图搜索回退、预热与轨迹验收。
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iterator>
#include <limits>
#include <queue>
#include <random>
#include <rclcpp/rclcpp.hpp>
#include <sstream>
#include <utility>

namespace curobo_ros_cpp {
namespace {
std::string timeopt_capacity_note(const curobo::robot::TimeOptCapacityDiagnostics &diagnostics) {
  if (diagnostics.overflow_seeds == 0) return {};
  std::ostringstream note;
  note << " 附加诊断：TimeOpt 有 " << diagnostics.overflow_seeds
       << " 个候选超过稠密缓冲容量（容量 " << diagnostics.capacity
       << " 点，最多需要 " << diagnostics.max_required_samples
       << " 点，最长内部时长 " << std::fixed << std::setprecision(2)
       << diagnostics.max_duration_sec << " s）。";
  return note.str();
}

std::string timeopt_candidate_note(
    const std::vector<curobo::robot::TimeOptCandidateDiagnostics> &candidates) {
  using namespace curobo::robot;
  const std::array<std::pair<uint32_t, const char *>, 10> reasons{{
      {TIMEOPT_DENSE_WORLD, "环境碰撞"}, {TIMEOPT_DENSE_SELF, "自碰撞"},
      {TIMEOPT_DENSE_POSITION, "关节位置越限"}, {TIMEOPT_DENSE_VELOCITY, "关节速度越限"},
      {TIMEOPT_DENSE_ACCELERATION, "关节加速度越限"}, {TIMEOPT_DENSE_JERK, "关节加加速度越限"},
      {TIMEOPT_DENSE_EFFORT, "关节力矩越限"}, {TIMEOPT_DENSE_TOOL_PATH, "工具路径偏差越限"},
      {TIMEOPT_DENSE_NONFINITE, "数值非有限"}, {TIMEOPT_DENSE_COLLISION_LIMIT, "碰撞代价总和越限"},
  }};
  std::ostringstream note;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const auto &candidate = candidates[i];
    if (!candidate.active) continue;
    note << " ｜ 候选 " << i + 1 << " 位姿=" << (candidate.pose_valid ? "通过" : "拒绝")
         << " TimeOpt=" << (candidate.timeopt_valid ? "通过" : "拒绝")
         << " 采样点=" << candidate.samples << " 时长=" << candidate.duration_sec << " s";
    if (candidate.samples <= 0) {
      note << " 稠密验收=无有效采样";
      continue;
    }
    if (candidate.dense_reasons == 0) {
      note << " 稠密验收=通过";
      continue;
    }
    note << " 稠密验收=拒绝";
    for (const auto &[flag, label] : reasons)
      if (candidate.dense_reasons & flag) note << ' ' << label;
  }
  return note.str();
}

std::string rrt_failure(const curobo::robot::RrtDiagnostics &stats) {
  if (stats.requested_pairs == 0) return "RRT 没有可检查的起点和目标，未开始搜索。";
  if (stats.valid_pairs == 0) {
    const bool start_rejected = stats.invalid_starts == stats.requested_pairs;
    const bool goal_rejected = stats.invalid_goals == stats.requested_pairs;
    if (start_rejected && goal_rejected)
      return "RRT 起点和目标检查均失败，未开始搜索。";
    if (start_rejected) return "RRT 起点检查失败，未开始搜索。";
    if (goal_rejected) return "RRT 目标检查失败，未开始搜索。";
    return "RRT 没有找到一组同时通过检查的起点和目标，未开始搜索。";
  }
  if (stats.paths_found > 0) return "RRT 找到了路径，但后续优化未能生成可执行轨迹。";
  const auto iterations = "RRT 搜索了 " + std::to_string(stats.iterations) + " 轮";
  return iterations + (stats.trees_connected ? "，找到了连接，但路径未通过检查。"
                                             : "，没能找到从起点到目标的路径。");
}

}  // namespace

// 把产物里的原始上限乘上速度比例。速度、加速度、加加速度分别乘一次、两次、三次。
DynamicLimits NativePlanner::dynamic_limits(const std::string &group,
                                            std::optional<double> velocity_scale) {
  auto limits = get(group).limits;
  const double scale = velocity_scale.value_or(settings.velocity_scale);
  limits.velocity *= scale;
  limits.acceleration *= scale * scale;
  limits.jerk *= scale * scale * scale;
  return limits;
}
// 从 GPU 读回轨迹。需要降速时只拉长时间，不改路径形状。
Trajectory NativePlanner::output(Group &group, bool scaled) {
  const auto optimized = group.planner->timeopt_trajectory();
  int count = group.horizon;
  float dt = 0.;
  const float *p = group.trajectory_position.get(), *v = group.trajectory_velocity.get(),
              *a = group.trajectory_acceleration.get();
  if (optimized.sample_count) {
    check_cuda(cudaMemcpy(&count, optimized.sample_count, sizeof(count), cudaMemcpyDeviceToHost));
    check_cuda(cudaMemcpy(&dt, optimized.dt, sizeof(dt), cudaMemcpyDeviceToHost));
    p = optimized.position;
    v = optimized.velocity;
    a = optimized.acceleration;
  } else
    dt = group.trajectory_dt.host(1).front();
  if (count < 2 || count > group.capacity || !std::isfinite(dt) || dt <= 0)
    throw std::runtime_error("native solver returned invalid trajectory timing");
  std::vector<float> position(count * group.dof), velocity(position.size()),
      acceleration(position.size());
  check_cuda(
      cudaMemcpy(position.data(), p, position.size() * sizeof(float), cudaMemcpyDeviceToHost));
  check_cuda(
      cudaMemcpy(velocity.data(), v, velocity.size() * sizeof(float), cudaMemcpyDeviceToHost));
  check_cuda(cudaMemcpy(acceleration.data(), a, acceleration.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  const double scale = scaled ? settings.velocity_scale : 1.;
  Trajectory result;
  result.joint_names = group.names;
  for (int i = 0; i < count; ++i) {
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.time_from_start = duration(i * dt / scale);
    for (int j = 0; j < group.dof; ++j) {
      const auto at = i * group.dof + j;
      if (!std::isfinite(position[at]) || !std::isfinite(velocity[at]) ||
          !std::isfinite(acceleration[at]))
        throw std::runtime_error("native solver returned nonfinite trajectory");
      point.positions.push_back(position[at]);
      point.velocities.push_back(velocity[at] * scale);
      point.accelerations.push_back(acceleration[at] * scale * scale);
    }
    result.points.push_back(std::move(point));
  }
  return result;
}

// 先尝试轨迹优化。允许图搜索时，RRT 失败后还可以用 PRM。
PlanResult NativePlanner::solve(Group &group, const JointMap &state,
                                const std::vector<std::vector<float>> &goals, int attempts,
                                bool pose, bool allow_graph, bool rrt_on_first_attempt,
                                CandidateValidation validation, bool upright_preference_active) {
  PlanResult result;
  const bool mesh_along_path = validation == CandidateValidation::MeshAlongPath;
  const auto current = positions(group, state);
  group.start.upload(current);
  std::vector<float> prm_goal;
  std::vector<float> failed_direct_goals;
  std::vector<std::vector<float>> upright_direct_goals;
  const bool rrt_enabled = allow_graph && settings.graph == "rrt";
  int upright_direct_solves = 0;
  int total_rrt_calls = 0;
  const auto logger = rclcpp::get_logger("curobo_motion_planning_node");
  std::string last_failure = "未能生成可执行轨迹。";
  std::string rejected_start_detail;
  for (int attempt = 0; attempt < attempts; ++attempt) {
    const bool retry_without_upright = upright_preference_active && upright_direct_solves == 1;
    const bool graph_only = upright_preference_active && upright_direct_solves >= 2;
    if (graph_only && !rrt_enabled) break;
    auto reject = [&](std::string reason) {
      last_failure = std::move(reason);
      RCLCPP_DEBUG(logger, "【OPT 规划】%s的%s规划第 %d 次尝试失败，共允许尝试 %d 次。%s",
                   group.name.c_str(), pose ? "位姿" : "关节", attempt + 1, attempts,
                   last_failure.c_str());
    };
    result.timing.attempts = attempt + 1;
    std::vector<std::vector<float>> valid_goals = goals;
    if ((retry_without_upright || (graph_only && total_rrt_calls == 0)) &&
        !upright_direct_goals.empty()) {
      valid_goals = upright_direct_goals;
    } else if (pose) {
      const auto before = Clock::now();
      group.ik_current.upload(current);
      curobo::robot::IkSolveRequest ik;
      ik.goal_positions = group.ik_goals.get();
      ik.goal_quaternions = group.ik_quaternions.get();
      ik.seed_positions = nullptr;
      ik.current_positions = group.ik_current.get();
      ik.solution = group.ik_solution.get();
      ik.success = group.ik_success.get();
      ik.position_error = group.ik_position_error.get();
      ik.orientation_error = group.ik_orientation_error.get();
      ik.collision_cost = group.ik_collision.get();
      ik.num_solutions = group.ik_seeds;
      ik.seed_offset = attempt * group.ik_seeds;
      group.ik->solve(ik);
      const auto flags = group.ik_success.host(group.ik_seeds);
      const auto solutions = group.ik_solution.host(group.ik_seeds * group.dof);
      result.timing.ik_ms += elapsed_ms(before);
      valid_goals.clear();
      const auto ik_passed = std::count_if(flags.begin(), flags.end(),
                                           [](uint8_t flag) { return flag != 0; });
      int checked = 0;
      const auto check_started = Clock::now();
      std::string first_collision;
      JointMap full = state;
      for (int seed = 0; seed < group.ik_seeds; ++seed)
        if (flags[seed]) {
          ++checked;
          std::vector<float> q;
          q.reserve(group.dof);
          for (int j = 0; j < group.dof; ++j) {
            q.push_back(solutions[seed * group.dof + j]);
            full[group.names[j]] = q.back();
          }
          if (const auto hit = robot_.check(full, group.name, true, false, payloads_)) {
            if (first_collision.empty()) first_collision = hit->first + " 与 " + hit->second;
          } else {
            valid_goals.push_back(std::move(q));
            // Packing only uses the first group.seeds collision-free candidates.
            if (valid_goals.size() == static_cast<size_t>(group.seeds)) break;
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
    if (upright_preference_active && pose && upright_direct_solves == 0)
      upright_direct_goals = valid_goals;
    if (retry_without_upright) {
      group.planner->set_tool_upright(std::vector<float>(group.tools, 0.F),
                                      std::vector<float>(group.tools, 1.F));
      failed_direct_goals.clear();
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
    curobo::robot::MotionPlanningRequest request;
    request.start_position = group.start.get();
    request.goal_position = group.goal.get();
    request.seed_goal_positions = group.seed_goals.get();
    request.seed_valid = group.seed_valid.get();
    request.optimized_knots = group.knots_buffer.get();
    request.trajectory_position = group.trajectory_position.get();
    request.trajectory_velocity = group.trajectory_velocity.get();
    request.trajectory_acceleration = group.trajectory_acceleration.get();
    request.trajectory_jerk = group.trajectory_jerk.get();
    request.success = group.success.get();
    request.used_rrt = group.used_rrt.get();
    request.rrt_iterations = group.rrt_iterations.get();
    request.cost = group.cost.get();
    request.collision_cost = group.collision.get();
    request.trajectory_dt = group.trajectory_dt.get();
    request.finetune_attempts = settings.finetune;
    request.outer_iterations = -1;
    request.allow_rrt = rrt_enabled && (upright_preference_active
                                          ? graph_only : attempt > 0 || rrt_on_first_attempt);
    const bool skip_direct = request.allow_rrt && (graph_only || packed == failed_direct_goals);
    request.attempt_direct_trajectory_optimization = !skip_direct;
    if (graph_only)
      RCLCPP_INFO(logger, "【OPT · 竖直偏好】group=%s ｜ 直解尝试结束，进入 RRT",
                  group.name.c_str());
    else if (skip_direct)
      RCLCPP_INFO(logger, "【OPT · 重试】group=%s ｜ 尝试=%d ｜ 关节候选相同，直接进入 RRT",
                  group.name.c_str(), attempt + 1);
    const auto before = Clock::now();
    if (upright_preference_active && !graph_only) ++upright_direct_solves;
    group.planner->plan_optimized(request, /*reset_rrt_samples=*/attempt == 0 || !request.allow_rrt);
    const bool success = group.success.host(1).front() != 0;
    if (!success && !skip_direct) failed_direct_goals = std::move(packed);
    const double total = elapsed_ms(before);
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
      } catch (const TrajectoryCandidateRejected &error) {
        result.timing.check_ms += elapsed_ms(check_started);
        reject(error.what());
        if (!skip_direct) failed_direct_goals = std::move(packed);
        if (prm_goal.empty()) prm_goal = valid_goals.front();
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
      std::vector<std::vector<float>> dense_batch;
      dense_batch.reserve(std::min(dense_count, group.capacity));
      bool dense_ok = true;
      for (int i = 0; i < dense_count && dense_ok; ++i) {
        const auto &value = sampler.sample(end * i / (dense_count - 1));
        std::vector<float> row;
        row.reserve(group.dof);
        for (int j = 0; j < group.dof; ++j) row.push_back(static_cast<float>(value.position[j]));
        dense_batch.push_back(std::move(row));
        if (dense_batch.size() == static_cast<size_t>(group.capacity) || i == dense_count - 1) {
          if (!gpu_valid(group, dense_batch)) dense_ok = false;
          dense_batch.clear();
        }
      }
      result.timing.check_ms += elapsed_ms(check_started);
      if (!dense_ok) {
        reject("0.005 s 稠密 GPU 验收未通过（点间插值擦碰碰撞球）。");
        if (!skip_direct) failed_direct_goals = std::move(packed);
        if (allow_graph && prm_goal.empty()) prm_goal = valid_goals.front();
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
  if (!allow_graph) {
    result.message = last_failure;
    return result;
  }
  result.message = "轨迹规划共尝试 " + std::to_string(result.timing.attempts) + " 次。"
                   "最后一次尝试的结果是" + last_failure;
  if ((upright_preference_active && upright_direct_solves < 2) || prm_goal.empty() ||
      (settings.graph != "prm" && total_rrt_calls == 0))
    return result;

  RCLCPP_INFO(logger, "【OPT · 回退】%s ｜ 改用 PRM 搜索路径 ｜ %s",
              pose ? "位姿规划" : "关节规划", last_failure.c_str());
  const auto before_prm = Clock::now();
  PlanResult fallback;
  try {
    fallback = plan_prm(group, state, prm_goal, mesh_along_path);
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
// 关节目标直接优化，不经过逆解。
PlanResult NativePlanner::plan_joint(const std::string &name, const JointMap &state,
                                     const std::vector<double> &target, int attempts,
                                     bool mesh_along_path) {
  synchronize(name, state);
  auto &group = get(name);
  if (target.size() != group.names.size()) throw std::invalid_argument("joint goal size mismatch");
  JointMap final = state;
  std::vector<float> goal;
  for (size_t i = 0; i < target.size(); ++i) {
    if (!std::isfinite(target[i]))
      throw std::invalid_argument("nonfinite joint goal " + group.names[i]);
    if (target[i] < group.lower[i] - 1e-6 || target[i] > group.upper[i] + 1e-6) {
      PlanResult failure;
      failure.message = "目标关节 " + group.names[i] + " 超限，实际角度 " +
                        std::to_string(target[i]) + " 弧度，允许范围为 " +
                        std::to_string(group.lower[i]) + " 至 " +
                        std::to_string(group.upper[i]) + " 弧度。";
      return failure;
    }
    final[group.names[i]] = target[i];
    goal.push_back(target[i]);
  }
  PlanResult result;
  const auto check = robot_.check(final, name, true, false, payloads_);
  if (check) {
    result.message = "到达目标时，" + check->first + " 会与 " + check->second + " 发生碰撞。";
    return result;
  }
  std::map<std::string, Transform> target_poses;
  for (const auto &side : {"left_arm", "right_arm"})
    if (name == "both_arms" || name == side)
      target_poses[robot_.profile.tools.at(side)] = robot_.tool(final, side);
  const bool upright_preference_active =
      fill_targets(group, state, target_poses, /*prefer_tool_upright=*/true);
  auto validation = settings.vertical ? CandidateValidation::MeshEndpoints
                                      : CandidateValidation::DenseGpu;
  if (mesh_along_path) validation = CandidateValidation::MeshAlongPath;
  return solve(group, state, {goal}, attempts, false, true, false, validation, upright_preference_active);
}
// 位姿先逆解出关节目标，再做轨迹优化。
PlanResult NativePlanner::plan_pose(const std::string &name, const JointMap &state,
                                    const std::map<std::string, Transform> &targets, int attempts,
                                    bool rrt_on_first_attempt, bool validate_for_dispatch,
                                    bool prefer_tool_upright) {
  for (const auto &[tool, target] : targets) {
    const Eigen::Quaterniond q(target.linear());
    const auto &p = target.translation();
    RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"),
                 "【OPT 目标】%s的末端 %s 相对基座的目标坐标为 %.6f、%.6f、%.6f 米。"
                 "目标姿态的四元数按 x、y、z、w 顺序为 %.6f、%.6f、%.6f、%.6f。",
                 name.c_str(), tool.c_str(), p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w());
  }
  synchronize(name, state);
  auto &group = get(name);
  const bool upright_preference_active = fill_targets(group, state, targets, prefer_tool_upright);
  const auto validation = (validate_for_dispatch || (prefer_tool_upright && settings.vertical))
                              ? CandidateValidation::MeshEndpoints : CandidateValidation::DenseGpu;
  return solve(group, state, {}, attempts, true, true, rrt_on_first_attempt, validation,
               upright_preference_active);
}
// 多个位姿路点一次求解，供逐段拼接失败时回退。
PlanResult NativePlanner::plan_pose_waypoints(
    const std::string &name, const JointMap &state,
    const std::vector<std::map<std::string, Transform>> &targets) {
  const auto started = Clock::now();
  if (targets.size() < 2) throw std::invalid_argument("pose route needs multiple waypoints");
  synchronize(name, state);
  auto &group = get(name);
  const auto fixed = robot_.forward(state);
  std::vector<float> positions, quaternions;
  JointMap seed_state = state;
  std::vector<double> endpoint;
  for (size_t index = 0; index < targets.size(); ++index) {
    const auto &waypoint = targets[index];
    auto ik = inverse_kinematics(name, seed_state, waypoint, true);
    if (!ik.success) {
      ik.message = "Cartesian waypoint " + std::to_string(index + 1) + " | " + ik.message;
      return ik;
    }
    endpoint = ik.trajectory.points.back().positions;
    for (int j = 0; j < group.dof; ++j) seed_state[group.names[j]] = endpoint[j];
    for (const auto &tool : group.tool_names) {
      const auto found = waypoint.find(tool);
      const auto at = found == waypoint.end() ? fixed.at(tool) : found->second;
      Eigen::Quaterniond q(at.linear());
      for (int axis = 0; axis < 3; ++axis) positions.push_back(at.translation()[axis]);
      quaternions.insert(quaternions.end(), {static_cast<float>(q.w()), static_cast<float>(q.x()),
                                             static_cast<float>(q.y()), static_cast<float>(q.z())});
    }
  }
  DeviceArray<float> goal_positions(positions.size()), goal_quaternions(quaternions.size());
  goal_positions.upload(positions);
  goal_quaternions.upload(quaternions);
  group.start.upload(this->positions(group, state));
  std::vector<float> seeds;
  for (int seed = 0; seed < group.ik_seeds; ++seed)
    for (double value : endpoint) seeds.push_back(value);
  group.ik_seeds_buffer.upload(seeds);
  curobo::robot::WaypointMotionPlanningRequest request;
  request.positions = goal_positions.get();
  request.quaternions = goal_quaternions.get();
  request.num_waypoints = targets.size();
  request.path_position_tolerance = settings.position_tolerance;
  request.path_orientation_tolerance = settings.orientation_tolerance;
  request.final_position_tolerance = settings.position_tolerance;
  request.final_orientation_tolerance = settings.orientation_tolerance;
  auto &motion = request.motion;
  motion.goal_positions = group.ik_goals.get();
  motion.goal_quaternions = group.ik_quaternions.get();
  motion.current_position = group.start.get();
  motion.ik_seed_positions = group.ik_seeds_buffer.get();
  motion.optimized_knots = group.knots_buffer.get();
  motion.trajectory_position = group.trajectory_position.get();
  motion.trajectory_velocity = group.trajectory_velocity.get();
  motion.trajectory_acceleration = group.trajectory_acceleration.get();
  motion.trajectory_jerk = group.trajectory_jerk.get();
  motion.success = group.success.get();
  motion.cost = group.cost.get();
  motion.collision_cost = group.collision.get();
  motion.used_rrt = group.used_rrt.get();
  motion.rrt_iterations = group.rrt_iterations.get();
  motion.trajectory_dt = group.trajectory_dt.get();
  motion.max_attempts = 3;
  motion.finetune_attempts = settings.finetune;
  group.planner->plan_pose_waypoints(request);
  PlanResult result;
  result.timing.trajopt_ms = elapsed_ms(started);
  result.timing.attempts = 1;
  if (!group.success.host(1).front()) {
    const auto cap_note = timeopt_capacity_note(group.planner->last_timeopt_capacity_diagnostics());
    result.message = "TrajOpt rejected unified Cartesian route with " +
                     std::to_string(targets.size()) + " waypoints." + cap_note;
    if (!cap_note.empty())
      RCLCPP_WARN(rclcpp::get_logger("curobo_ros_cpp"),
                  "【OPT · 缓冲容量】group=%s ｜ 多路点规划失败%s", group.name.c_str(),
                  cap_note.c_str());
    return result;
  }
  result.trajectory = output(group, true);
  validate(name, state, result.trajectory);
  const double total = seconds(result.trajectory.points.back().time_from_start);
  const int count = std::max(2, static_cast<int>(std::ceil(total / .005)) + 1);
  int previous = 0;
  for (size_t index = 0; index < targets.size(); ++index) {
    const auto &waypoint = targets[index];
    bool reached = false;
    std::string first_collision;
    for (int i = previous; i < count; ++i) {
      const auto sample = sample_trajectory(result.trajectory, total * i / (count - 1));
      JointMap values = state;
      for (int j = 0; j < group.dof; ++j) values[group.names[j]] = sample.position[j];
      const auto actual = robot_.forward(values);
      bool close = true;
      for (const auto &tool : waypoint)
        close = close &&
                (actual.at(tool.first).translation() - tool.second.translation()).norm() <=
                    settings.position_tolerance &&
                Eigen::Quaterniond(actual.at(tool.first).linear())
                        .angularDistance(Eigen::Quaterniond(tool.second.linear())) <=
                    settings.orientation_tolerance;
      if (!close) continue;
      if (const auto hit = robot_.check(values, name, true, false, payloads_)) {
        if (first_collision.empty()) first_collision = hit->message();
        continue;
      }
      reached = true;
      previous = i;
      break;
    }
    if (!reached) {
      result.message = "Cartesian waypoint " + std::to_string(index + 1) +
                       (first_collision.empty() ? " outside pose tolerance"
                                                : " rejected by FCL: " + first_collision);
      return result;
    }
  }
  result.success = true;
  result.message = "unified Cartesian waypoint planning success";
  return result;
}
// 一批关节点的 GPU 碰撞检查，有一个失败就返回假。
bool NativePlanner::gpu_valid(Group &group, const std::vector<std::vector<float>> &samples,
                              size_t *first_violation, bool environment) {
  if (samples.empty()) return false;
  if (samples.size() > static_cast<size_t>(group.capacity))
    throw std::runtime_error("validation sample capacity exceeded");
  std::vector<float> positions;
  positions.reserve(samples.size() * group.dof);
  for (const auto &sample : samples)
    positions.insert(positions.end(), sample.begin(), sample.end());
  group.validate_position.upload(positions);
  const auto count = static_cast<int>(samples.size());
  if (environment)
    group.planner->validate_configurations(group.validate_position.get(), count,
                                           group.configuration_feasible.get());
  else
    group.planner->validate_configurations_self_only(group.validate_position.get(), count,
                                                     group.configuration_feasible.get());
  const auto violations = group.configuration_feasible.host(samples.size());
  const auto first = std::find_if(violations.begin(), violations.end(), [](uint8_t v) { return v != 0; });
  if (first == violations.end()) return true;
  if (first_violation) *first_violation = std::distance(violations.begin(), first);
  return false;
}
// 合并后的轨迹再查一遍限位和碰撞，接触段可以跳过环境。
void NativePlanner::validate(const std::string &name, const JointMap &state,
                             const Trajectory &trajectory, bool collision,
                             std::optional<double> velocity_scale, bool mesh_along_path,
                             const Payloads &grasp_targets, bool environment) {
  synchronize(name, state);
  auto &group = get(name);
  const auto &arm = robot_.profile.groups.at(name);
  validate_dynamics(trajectory, arm, dynamic_limits(name, velocity_scale));
  std::vector<size_t> columns;
  for (const auto &joint : group.names) {
    auto found = std::find(trajectory.joint_names.begin(), trajectory.joint_names.end(), joint);
    if (found == trajectory.joint_names.end()) throw std::runtime_error("validation joint missing");
    columns.push_back(found - trajectory.joint_names.begin());
  }
  std::vector<std::pair<std::string, size_t>> gripper_columns;
  if (collision)
    for (const auto &[group_name, joint] : robot_.profile.grippers) {
      const auto found = std::find(trajectory.joint_names.begin(), trajectory.joint_names.end(), joint);
      if (found != trajectory.joint_names.end())
        gripper_columns.emplace_back(joint, found - trajectory.joint_names.begin());
    }
  std::vector<std::vector<float>> samples;
  std::vector<std::string> fcl_joints;
  std::vector<size_t> fcl_columns;
  if (collision) {
    fcl_joints.reserve(group.names.size() + gripper_columns.size());
    fcl_columns.reserve(columns.size() + gripper_columns.size());
    for (size_t j = 0; j < columns.size(); ++j) {
      fcl_joints.push_back(group.names[j]);
      fcl_columns.push_back(columns[j]);
    }
    for (const auto &[joint, column] : gripper_columns) {
      fcl_joints.push_back(joint);
      fcl_columns.push_back(column);
    }
  }
  const double end = seconds(trajectory.points.back().time_from_start);
  const int count = std::max(2, static_cast<int>(std::ceil(end / .005)) + 1);
  TrajectorySampler sampler(trajectory);
  std::vector<double> fcl_times;
  std::vector<double> fcl_positions;
  if (collision) {
    const size_t expected = mesh_along_path ? static_cast<size_t>(count) : 2u;
    fcl_times.reserve(expected);
    fcl_positions.reserve(expected * fcl_columns.size());
  }
  const size_t fcl_stride = fcl_columns.size();
  for (int i = 0; i < count; ++i) {
    const double sample_time = end * i / (count - 1);
    const auto &value = sampler.sample(sample_time);
    std::vector<float> row;
    row.reserve(columns.size());
    for (size_t j = 0; j < columns.size(); ++j) {
      const auto position = value.position[columns[j]];
      const float lower = group.lower[j];
      const float upper = group.upper[j];
      if (!std::isfinite(position) || position < lower - 1e-6 || position > upper + 1e-6)
        throw TrajectoryCandidateRejected("joint position limit violation " + group.names[j] +
                                          " | time=" + std::to_string(sample_time) +
                                          " s | value=" + std::to_string(position) +
                                          " | allowed=[" + std::to_string(lower) +
                                          ", " + std::to_string(upper) + "]");
      row.push_back(position);
    }
    if (collision && (mesh_along_path || i == 0 || i == count - 1)) {
      bool changed = fcl_times.empty() || i == 0 || i == count - 1;
      if (!changed) {
        const size_t prev_offset = fcl_positions.size() - fcl_stride;
        for (size_t j = 0; j < fcl_stride; ++j) {
          if (std::abs(value.position[fcl_columns[j]] - fcl_positions[prev_offset + j]) > 1e-6) {
            changed = true;
            break;
          }
        }
      }
      if (changed) {
        fcl_times.push_back(sample_time);
        for (size_t col : fcl_columns) fcl_positions.push_back(value.position[col]);
      }
    }
    samples.push_back(std::move(row));
    if (samples.size() == static_cast<size_t>(group.capacity) || i == count - 1) {
      size_t first = 0;
      if (collision && !gpu_valid(group, samples, &first, environment)) {
        const auto batch_start = i + 1 - samples.size();
        std::ostringstream detail;
        detail << std::fixed << std::setprecision(6)
               << "GPU collision or joint-limit validation failed | interval=["
               << end * batch_start / (count - 1) << ", " << sample_time << "] s";
        try {
          const auto &failed = samples[first];
          const auto index = batch_start + first;
          const double failed_time = end * index / (count - 1);
          JointMap failed_state = state;
          size_t nearest = 0;
          float margin = std::numeric_limits<float>::infinity();
          for (size_t j = 0; j < failed.size(); ++j) {
            failed_state[group.names[j]] = failed[j];
            const float gap = std::min(failed[j] - group.lower[j], group.upper[j] - failed[j]);
            if (gap < margin) {
              margin = gap;
              nearest = j;
            }
          }
          detail << " | sample=" << index + 1 << '/' << count << " | time=" << failed_time
                 << " s | nearest_joint=" << group.names[nearest] << " q=" << failed[nearest]
                 << " allowed=[" << group.lower[nearest] << ", " << group.upper[nearest]
                 << "] | joint_margin_rad=" << margin;
          const auto &planned = sampler.sample(failed_time);
          for (const auto &[joint, column] : gripper_columns)
            failed_state[joint] = planned.position[column];
          const auto hit = robot_.check(failed_state, name, environment, false, payloads_, grasp_targets);
          detail << " | FCL_same_state=" << (hit ? hit->message() : "clear");
          auto right_knot = std::upper_bound(
              trajectory.points.begin(), trajectory.points.end(), failed_time,
              [](double t, const auto &entry) { return t < seconds(entry.time_from_start); });
          const size_t hi_knot = std::clamp<size_t>(
              static_cast<size_t>(std::distance(trajectory.points.begin(), right_knot)),
              1, trajectory.points.size() - 1);
          const size_t lo_knot = hi_knot - 1;
          auto knot_row = [&](size_t k) {
            std::vector<float> row;
            row.reserve(columns.size());
            for (size_t j = 0; j < columns.size(); ++j)
              row.push_back(static_cast<float>(trajectory.points[k].positions[columns[j]]));
            return row;
          };
          const bool lo_ok = gpu_valid(group, {knot_row(lo_knot)}, nullptr, environment);
          const bool hi_ok = gpu_valid(group, {knot_row(hi_knot)}, nullptr, environment);
          detail << " | bracket_knots=[" << lo_knot << ':' << (lo_ok ? "ok" : "FAIL")
                 << ", " << hi_knot << ':' << (hi_ok ? "ok" : "FAIL") << ']';
          for (const auto &[joint, column] : gripper_columns)
            detail << " | " << joint << " GPU_locked_m=" << state.at(joint)
                   << " planned_m=" << planned.position[column];
          const auto transforms = robot_.forward(failed_state);
          for (const auto &[side, tool] : robot_.profile.tools)
            if (name == "both_arms" || side == name)
              detail << " | " << side << "_tcp_xyz_m=["
                     << transforms.at(tool).translation().transpose() << ']';
          detail << " | q_rad=[";
          for (size_t j = 0; j < failed.size(); ++j)
            detail << (j ? ", " : "") << failed[j];
          detail << ']';
        } catch (const std::exception &error) {
          detail << " | diagnostic_error=" << error.what();
        }
        throw TrajectoryCandidateRejected(detail.str());
      }
      samples.clear();
    }
  }
  if (collision && !fcl_times.empty()) {
    if (const auto hit = robot_.check_batch(state, fcl_joints, fcl_positions, name, environment,
                                            false, payloads_, grasp_targets))
      throw TrajectoryCandidateRejected(
          "FCL trajectory collision | time=" + std::to_string(fcl_times[hit->sample_index]) +
          " s | " + hit->collision.message());
  }
}
// 重复一次小位移规划。第一次捕获 CUDA graph，之后只是重放。
void NativePlanner::warmup(const std::string &name, int iterations) {
  auto &group = get(name);
  JointMap state = robot_.defaults;
  synchronize(name, state);
  const auto start = positions(group, state);
  auto goal = start;
  goal[0] += .01F;
  std::vector<float> seeds;
  seeds.reserve(group.seeds * goal.size());
  for (int i = 0; i < group.seeds; ++i) seeds.insert(seeds.end(), goal.begin(), goal.end());
  group.start.upload(start);
  group.goal.upload(goal);
  group.seed_goals.upload(seeds);
  group.seed_valid.upload(std::vector<uint8_t>(group.seeds, 1));
  const auto logger = rclcpp::get_logger("curobo_motion_planning_node");
  for (int i = 0; i < iterations; ++i) {
    curobo::robot::MotionPlanningRequest request;
    request.start_position = group.start.get();
    request.goal_position = group.goal.get();
    request.seed_goal_positions = group.seed_goals.get();
    request.seed_valid = group.seed_valid.get();
    request.optimized_knots = group.knots_buffer.get();
    request.trajectory_position = group.trajectory_position.get();
    request.trajectory_velocity = group.trajectory_velocity.get();
    request.trajectory_acceleration = group.trajectory_acceleration.get();
    request.trajectory_jerk = group.trajectory_jerk.get();
    request.success = group.success.get();
    request.used_rrt = group.used_rrt.get();
    request.rrt_iterations = group.rrt_iterations.get();
    request.cost = group.cost.get();
    request.collision_cost = group.collision.get();
    request.trajectory_dt = group.trajectory_dt.get();
    request.allow_rrt = false;
    request.finetune_attempts = settings.finetune;
    request.outer_iterations = -1;
    group.planner->plan(request);
    const auto timing = group.planner->last_trajopt_graph_timing();
    if (timing.captures > 0)
      RCLCPP_INFO(logger, "【OPT · CUDA Graph 预热】group=%s ｜ 建图 %.1f 毫秒 ｜ 执行与同步 %.1f 毫秒",
                  name.c_str(), timing.capture_ms, timing.launch_and_wait_ms);
  }
}

std::vector<uint8_t> NativePlanner::configuration_violations(
    Group &group, const std::vector<std::vector<float>> &samples) {
  if (samples.empty()) return {};
  if (samples.size() > static_cast<size_t>(group.capacity))
    throw std::runtime_error("PRM sample capacity exceeded");
  std::vector<float> positions;
  positions.reserve(samples.size() * group.dof);
  for (const auto &sample : samples)
    positions.insert(positions.end(), sample.begin(), sample.end());
  group.validate_position.upload(positions);
  group.planner->classify_configurations(group.validate_position.get(), samples.size(),
                                         group.configuration_feasible.get());
  auto violations = group.configuration_feasible.host(samples.size());
  for (auto &value : violations) value = !value;
  return violations;
}

std::string NativePlanner::configuration_failure_detail(Group &group, const JointMap &state,
                                                         const std::vector<float> &position) {
  group.validate_position.upload(position);
  const auto report = group.planner->diagnose_rrt_state(group.validate_position.get());
  if (report.feasible) return {};
  std::ostringstream detail;
  auto separator = [&] {
    if (detail.tellp() > 0) detail << " ｜ ";
  };
  for (const auto &violation : report.joint_violations) {
    separator();
    const bool position_limit = violation.kind == curobo::robot::RrtJointViolationKind::POSITION;
    detail << "GPU " << (position_limit ? "关节位置" : "关节力矩") << ' '
           << group.names.at(violation.joint_index)
           << (std::isfinite(violation.value) ? " 越界" : " 非有限值")
           << "，数值=" << violation.value << "，允许=[" << violation.lower
           << ", " << violation.upper << ']' << (position_limit ? " rad" : " N·m");
  }
  const auto collision = [&](const char *kind, float cost) {
    if (cost <= 0. && std::isfinite(cost)) return;
    separator();
    detail << "GPU " << kind << (std::isfinite(cost) ? "，代价=" : "代价非有限，值=") << cost;
  };
  collision("环境碰撞", report.world_collision_cost);
  collision("自碰撞", report.self_collision_cost);
  const bool environment_hit = report.world_collision_cost > 0.;
  if ((environment_hit || report.self_collision_cost > 0.) &&
      std::all_of(position.begin(), position.end(), [](float value) { return std::isfinite(value); })) {
    JointMap full = state;
    for (size_t j = 0; j < position.size(); ++j) full[group.names[j]] = position[j];
    const auto hit = robot_.check(full, group.name, environment_hit, false, payloads_);
    separator();
    detail << "FCL 同姿态：" << (hit ? hit->message() : "几何检查通过");
  }
  if (detail.tellp() == 0)
    detail << "GPU 状态分类拒绝，关节违规数=" << report.joint_violations.size()
           << "，环境代价=" << report.world_collision_cost << "，自碰撞代价="
           << report.self_collision_cost;
  return detail.str();
}

// 优化失败后的 PRM 关节路径。RRT 走求解器内部，不进这个函数。
PlanResult NativePlanner::plan_prm(Group &group, const JointMap &state,
                                   const std::vector<float> &goal, bool mesh_along_path) {
  // 起点与终点先验收，端点无效时无需生成路网。
  const auto roadmap_started = Clock::now();
  const auto start = positions(group, state);
  PlanResult result;
  const auto endpoints = configuration_violations(group, {start, goal});
  for (size_t i = 0; i < endpoints.size(); ++i)
    if (endpoints[i]) {
      const auto *label = i == 0 ? "起点" : "目标";
      const auto detail = configuration_failure_detail(group, state, i == 0 ? start : goal);
      result.message = std::string("PRM ") + label + "检查失败：" +
                       (detail.empty() ? "GPU 首次分类拒绝，诊断复查通过" : detail);
      result.timing.graph_ms = elapsed_ms(roadmap_started);
      return result;
    }
  constexpr int random_samples = 180;
  std::vector<std::vector<float>> candidates;
  candidates.reserve(random_samples);
  std::mt19937 random(137);
  for (int i = 0; i < random_samples; ++i) {
    std::vector<float> q;
    for (const auto &name : group.names) {
      const auto bounds = robot_.limits.at(name);
      q.push_back(std::uniform_real_distribution<float>(bounds.first, bounds.second)(random));
    }
    candidates.push_back(std::move(q));
  }
  const auto invalid = configuration_violations(group, candidates);
  std::vector<std::vector<float>> nodes{start, goal};
  for (size_t i = 0; i < candidates.size(); ++i)
    if (!invalid[i]) nodes.push_back(std::move(candidates[i]));
  const auto distance = [](const auto &a, const auto &b) {
    double value = 0.;
    for (size_t i = 0; i < a.size(); ++i) value += (a[i] - b[i]) * (a[i] - b[i]);
    return std::sqrt(value);
  };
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
  const size_t capacity = group.capacity;
  while (!queue.empty()) {
    auto [cost, node] = queue.top();
    queue.pop();
    if (cost != costs[node]) continue;
    if (node == 1) break;
    std::vector<std::pair<double, int>> nearest;
    for (size_t i = 0; i < nodes.size(); ++i)
      if (i != static_cast<size_t>(node)) nearest.emplace_back(distance(nodes[node], nodes[i]), i);
    std::sort(nearest.begin(), nearest.end());
    std::vector<Edge> edges;
    std::vector<std::vector<float>> samples;
    for (size_t k = 0; k < std::min<size_t>(16, nearest.size()); ++k) {
      const auto [length, next] = nearest[k];
      const double new_cost = cost + length;
      if (new_cost >= costs[next]) continue;
      const int count = std::max(2, static_cast<int>(std::ceil(length / .025)) + 1);
      const size_t begin = samples.size();
      for (int i = 0; i < count; ++i) {
        std::vector<float> q;
        for (int j = 0; j < group.dof; ++j)
          q.push_back(nodes[node][j] +
                      static_cast<float>(i) / (count - 1) * (nodes[next][j] - nodes[node][j]));
        samples.push_back(std::move(q));
      }
      edges.push_back({next, new_cost, begin, samples.size()});
    }
    std::vector<uint8_t> violations;
    if (samples.size() <= capacity) {
      violations = configuration_violations(group, samples);
    } else {
      violations.reserve(samples.size());
      for (size_t begin = 0; begin < samples.size(); begin += capacity) {
        const size_t end = std::min(begin + capacity, samples.size());
        std::vector<std::vector<float>> batch(std::make_move_iterator(samples.begin() + begin),
                                              std::make_move_iterator(samples.begin() + end));
        const auto chunk = configuration_violations(group, batch);
        violations.insert(violations.end(), chunk.begin(), chunk.end());
      }
    }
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
    RCLCPP_DEBUG(logger, "【OPT 回退】PRM 采样了 %d 个关节姿态，其中 %zu 个通过检查。"
                         "尝试连接了 %zu 次，其中 %zu 次未通过检查。",
                 random_samples, nodes.size() - 2, checked_edges, blocked_edges);
    result.message = "PRM 没能找到从起点到目标的可行路径。";
    return result;
  }
  std::vector<std::vector<float>> path;
  for (int node = 1; node >= 0; node = parents[node]) path.insert(path.begin(), nodes[node]);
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
  const auto limits = dynamic_limits(group.name);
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
    validate(group.name, state, result.trajectory, true, std::nullopt, mesh_along_path);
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
