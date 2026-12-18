// SPDX-License-Identifier: Apache-2.0
// 接近与下探的工艺顺序和接近距离策略。保留现有调用入口。
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include "curobo_ros_cpp/detail/contact_axis.hpp"
#include "curobo_ros_cpp/detail/ik_branch.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <rclcpp/rclcpp.hpp>

namespace curobo_ros_cpp {
NativePlanner::ContactApproach NativePlanner::plan_contact_approach(
    const std::string &name, const JointMap &state,
    const std::map<std::string, Transform> &precontact,
    const std::map<std::string, Transform> &contact, const Payloads &grasp_targets,
    const std::function<void()> &check, bool rrt_on_first_attempt) {
  const auto &joints = robot_.profile.groups.at(name);
  const auto logger = rclcpp::get_logger("curobo_motion_planning_node");
  // Shortening the approach cannot change the final contact pose.
  if (name == "both_arms" && settings.graph == "none") {
    check();
    const auto poses = robot_.forward(state);
    for (const auto &arm : {"left_arm", "right_arm"}) {
      const auto &goal = contact.at(robot_.profile.tools.at(arm));
      const auto excess = robot_.reach_excess(arm, joints, poses, goal, settings.position_tolerance,
                                              settings.orientation_tolerance);
      if (excess && *excess > 1e-5) {
        ContactApproach rejected;
        rejected.precontact = precontact;
        rejected.approach.message = std::string(arm) + " contact beyond reach by " +
                                    std::to_string(1000. * *excess) + " mm after pose tolerances";
        return rejected;
      }
    }
  }
  auto &planning_group = get(name);

  auto contact_paths = [&](const JointMap &at) {
    const auto transforms = robot_.forward(at);
    std::vector<ContactPath> paths;
    // Single-arm artifacts include the stationary arm's frame as well.
    for (const auto &tool : planning_group.tool_names) {
      if (name != "both_arms" && tool != robot_.profile.tools.at(name)) continue;
      paths.push_back(linear_contact(tool, transforms.at(tool), contact.at(tool)));
    }
    return paths;
  };

  auto descend_from = [&](const std::vector<double> &candidate, double &descent_ms,
                          bool *defer = nullptr) {
    check();
    auto at = state;
    for (size_t i = 0; i < joints.size(); ++i) at[joints[i]] = candidate[i];
    const auto started = Clock::now();
    PlanResult descent;
    try {
      descent = interpolate_path(name, at, contact_paths(at), nullptr, defer != nullptr, defer);
      if (descent.success) {
        // 先按五次多项式峰值重定时，避免有限差分与样条插值 2~4% 误差触发不必要的下探构型回退。
        retime_dynamics(descent.trajectory, joints, dynamic_limits(name));
        validate(name, at, descent.trajectory, true, std::nullopt, /*mesh_along_path=*/true,
                 grasp_targets, /*environment=*/false);
        if (defer) *defer = false;
      }
    } catch (const NeedsContinuation &error) {
      if (!defer) throw;
      *defer = true;
      descent.message = error.what();
    } catch (const ContactPathFailure &error) {
      descent.success = false;
      descent.message = error.what();
    } catch (const TrajectoryCandidateRejected &error) {
      descent.success = false;
      descent.message = error.what();
    }
    descent_ms = elapsed_ms(started);
    return descent;
  };

  // Advance independent contact IK branches together. Each branch keeps its
  // own last accepted seed and bisection stack. No trajectory is accepted here.
  enum class IkPass { Endpoint, Continuation };
  auto solve_branches = [&](const std::vector<std::vector<double>> &tried,
                            std::vector<size_t> &indices, IkPass pass) {
    auto &g = planning_group;
    if (contact.size() != g.tool_names.size() || indices.size() < 2 ||
        indices.size() > size_t(std::min(2 * g.ik_seeds + 1, Group::kIkBatchCapacity / 4))) {
      if (pass == IkPass::Endpoint) indices.clear();
      return;
    }
    const auto started = Clock::now();
    synchronize(name, state);
    const auto wrists = wrist_coupling_columns(g.names, robot_.profile.groups);
    struct Lane {
      std::vector<ContactPath> paths;
      std::vector<float> seed;
      std::deque<double> pending;
      double previous = 0.;
      bool failed = false;
    };
    std::vector<Lane> lanes(indices.size());
    for (size_t i = 0; i < lanes.size(); ++i) {
      auto at = state;
      auto &lane = lanes[i];
      const auto &q = tried[indices[i]];
      for (size_t j = 0; j < q.size(); ++j) at[joints[j]] = q[j];
      lane.paths = contact_paths(at);
      lane.seed.assign(q.begin(), q.end());
      if (pass == IkPass::Endpoint) {
        lane.pending.push_back(1.);
        continue;
      }
      int count = 0;
      for (const auto &path : lane.paths) count = std::max(count, path.samples);
      for (int k = 1; k < count; ++k) lane.pending.push_back(double(k) / (count - 1));
    }
    size_t launches = 0, padded = 0;
    const auto solve_step = [&](const std::vector<size_t> &active, int seeds,
                                std::vector<std::vector<float>> &next) {
      // A change of batch size invalidates the captured LM and L-BFGS graphs.
      // Duplicate a live lane for padding so it cannot change the all-pass test.
      size_t count = lanes.size();
      while (count / 2 >= active.size()) count /= 2;
      ++launches;
      padded += count - active.size();
      std::vector<float> xyz, rot, current, guesses;
      xyz.reserve(count * g.tools * 3);
      rot.reserve(count * g.tools * 4);
      current.reserve(count * g.dof);
      guesses.reserve(count * g.dof * seeds);
      for (size_t slot = 0; slot < count; ++slot) {
        const auto &lane = lanes[active[std::min(slot, active.size() - 1)]];
        for (const auto &path : lane.paths) {
          const auto pose = path.pose_at(lane.pending.front());
          const Eigen::Quaternionf q = Eigen::Quaterniond(pose.linear()).cast<float>();
          for (int j = 0; j < 3; ++j) xyz.push_back(pose.translation()[j]);
          rot.insert(rot.end(), {q.w(), q.x(), q.y(), q.z()});
        }
        current.insert(current.end(), lane.seed.begin(), lane.seed.end());
        for (int s = 0; s < seeds; ++s)
          guesses.insert(guesses.end(), lane.seed.begin(), lane.seed.end());
      }
      g.ik_goals.upload(xyz);
      g.ik_quaternions.upload(rot);
      g.ik_current.upload(current);
      g.ik_seeds_buffer.upload(guesses);
      curobo::robot::IkSolveRequest request;
      request.goal_positions = g.ik_goals.get();
      request.goal_quaternions = g.ik_quaternions.get();
      request.current_positions = g.ik_current.get();
      request.seed_positions = g.ik_seeds_buffer.get();
      request.solution = g.ik_solution.get();
      request.success = g.ik_success.get();
      request.position_error = g.ik_position_error.get();
      request.orientation_error = g.ik_orientation_error.get();
      request.collision_cost = g.ik_collision.get();
      request.batch_size = count;
      request.num_solutions = seeds;
      (seeds == 1 ? g.batch_ik : g.refine_ik)->solve(request);
      const auto flags = g.ik_success.host(active.size() * seeds);
      const auto rows = g.ik_solution.host(flags.size() * g.dof);
      for (size_t k = 0; k < active.size(); ++k) {
        const auto i = active[k];
        double best = std::numeric_limits<double>::infinity();
        for (int s = 0; s < seeds; ++s) {
          const auto row = k * seeds + s;
          if (!flags[row]) continue;
          const auto begin = rows.begin() + row * g.dof;
          std::vector<float> q(begin, begin + g.dof);
          double distance = 0.;
          bool valid = true;
          for (int j = 0; j < g.dof; ++j) {
            valid = valid && q[j] >= g.lower[j] - 1e-6 && q[j] <= g.upper[j] + 1e-6;
            distance += std::pow(q[j] - lanes[i].seed[j], 2);
          }
          if (valid && distance < best && wrist_coupling_failure(wrists, q).empty()) {
            next[i] = std::move(q);
            best = distance;
          }
        }
      }
    };
    for (int calls = 1; ; ++calls) {
      check();
      std::vector<size_t> active, retry;
      for (size_t i = 0; i < lanes.size(); ++i)
        if (!lanes[i].failed && !lanes[i].pending.empty()) active.push_back(i);
      if (active.empty()) break;
      std::vector<std::vector<float>> next(lanes.size());
      solve_step(active, 1, next);
      for (auto i : active) if (next[i].empty()) retry.push_back(i);
      if (!retry.empty()) solve_step(retry, 4, next);
      if (pass == IkPass::Endpoint) {
        std::vector<size_t> pending;
        for (auto i : active) if (next[i].empty()) pending.push_back(indices[i]);
        RCLCPP_INFO(logger, "【下探 · 终点批查】分支 %zu ｜ 转续解 %zu ｜ %.1f ms",
                    indices.size(), pending.size(), elapsed_ms(started));
        indices = std::move(pending);
        return;
      }
      for (auto i : active) {
        auto &lane = lanes[i];
        const double alpha = lane.pending.front();
        bool ok = !next[i].empty();
        for (int j = 0; j < g.dof && ok; ++j)
          ok = std::abs(next[i][j] - lane.seed[j]) <= .15;
        if (ok) {
          lane.seed = std::move(next[i]);
          lane.previous = alpha;
          lane.pending.pop_front();
        } else if (alpha - lane.previous <= 1e-4 || calls >= 2000) {
          lane.failed = true;
        } else {
          lane.pending.push_front(.5 * (alpha + lane.previous));
        }
      }
    }
    std::vector<size_t> connected;
    for (size_t i = 0; i < lanes.size(); ++i)
      if (!lanes[i].failed) connected.push_back(indices[i]);
    // Preserve a scalar control for a fully negative batch and its IK diagnostic.
    if (connected.empty()) connected.push_back(indices.front());
    RCLCPP_INFO(logger, "【下探 · 并行续解】group=%s ｜ 分支 %zu ｜ 复核 %zu ｜ 耗时 %.1f ms ｜ 批次 %zu ｜ 补齐 %zu",
                name.c_str(), indices.size(), connected.size(), elapsed_ms(started), launches, padded);
    indices = std::move(connected);
  };
  auto try_precontact = [&](const std::map<std::string, Transform> &target, bool shortened,
                            bool probe = false) {
    check();
    ContactApproach result;
    result.precontact = target;
    const auto started = Clock::now();
    if (probe) {
      synchronize(name, state);
      const bool upright = fill_targets(planning_group, state, target, UprightMode::Preferred);
      result.approach = solve(planning_group, state, {}, 1, true, true, false,
                              CandidateValidation::MeshAlongPath, upright, nullptr, true);
    } else {
      result.approach = plan_pose(name, state, target, shortened ? 2 : 3, rrt_on_first_attempt,
                                  /*validate_for_dispatch=*/shortened, /*prefer_tool_upright=*/true);
    }
    result.approach_ms = elapsed_ms(started);
    if (!result.approach.success) return result;

    const auto &original = result.approach.trajectory.points.back().positions;
    bool pending_original = false;
    // A single-arm continuation often finishes before a new branch search.
    const bool parallel_ik = settings.graph == "none" && name == "both_arms";
    result.descent = descend_from(original, result.descent_ms,
                                  (parallel_ik || probe) ? &pending_original : nullptr);
    if (result.descent.success || probe) return result;
    const double original_descent_ms = result.descent_ms;
    RCLCPP_WARN(logger, "【下探 · 构型选择】group=%s ｜ %s ｜ %s", name.c_str(),
                pending_original ? "原构型待逐点复核" : "原构型下探失败", result.descent.message.c_str());

    const auto search_started = Clock::now();
    std::vector<std::vector<double>> candidates;
    const auto ik = inverse_kinematics(name, state, target, /*collision=*/true,
                                       /*prefer_nearby=*/true, &candidates);
    std::vector<std::vector<double>> tried{original};
    size_t checked = 0;
    size_t connected = 0;
    std::string last_alternative_failure = ik.success ? "" : ik.message;
    std::vector<size_t> deferred_ik;
    if (pending_original) deferred_ik.push_back(0);
    for (const auto &candidate : candidates) {
      const bool duplicate = std::any_of(tried.begin(), tried.end(), [&](const auto &previous) {
        for (size_t i = 0; i < candidate.size(); ++i)
          if (std::abs(candidate[i] - previous[i]) > 1e-3) return false;
        return true;
      });
      if (duplicate) continue;
      tried.push_back(candidate);
    }
    // Exhaust batch IK before subdividing a difficult path. Preserve the original
    // order for all candidates requiring sequential continuation.
    std::vector<size_t> endpoint_misses;
    if (parallel_ik && tried.size() > 2) {
      for (size_t i = 1; i < tried.size(); ++i) endpoint_misses.push_back(i);
      solve_branches(tried, endpoint_misses, IkPass::Endpoint);
    }
    size_t continued = 0;
    for (size_t i = 1; i < tried.size() + deferred_ik.size(); ++i) {
      if (i == tried.size()) solve_branches(tried, deferred_ik, IkPass::Continuation);
      const bool batch = i < tried.size();
      const size_t index = batch ? i : deferred_ik[i - tried.size()];
      const auto &candidate = tried[index];
      if (batch) ++checked;
      else ++continued;
      if (batch && std::binary_search(endpoint_misses.begin(), endpoint_misses.end(), index)) {
        deferred_ik.push_back(index);
        continue;
      }
      bool pending = false;
      auto descent = descend_from(candidate, result.descent_ms,
                                  batch && parallel_ik ? &pending : nullptr);
      if (pending) {
        deferred_ik.push_back(index);
        continue;
      }
      if (!index) {
        result.descent = std::move(descent);
        if (!result.descent.success) continue;
        result.approach_ms = elapsed_ms(started) - result.descent_ms;
        return result;
      }
      if (!descent.success) {
        last_alternative_failure = descent.message;
        continue;
      }
      ++connected;
      check();
      auto approach = plan_joint(name, state, candidate, 3, /*mesh_along_path=*/true);
      if (!approach.success) {
        last_alternative_failure = approach.message;
        continue;
      }
      // Use the cached descent only when joint planning reaches its exact start.
      const auto &endpoint = approach.trajectory.points.back().positions;
      if (endpoint != candidate) {
        descent = descend_from(endpoint, result.descent_ms);
        if (!descent.success) {
          last_alternative_failure = descent.message;
          continue;
        }
      }
      result.approach_ms = elapsed_ms(started) - result.descent_ms;
      result.approach = std::move(approach);
      result.descent = std::move(descent);
      RCLCPP_INFO(logger, "【下探 · 构型选择】group=%s ｜ 已换用通过下探验收的构型 ｜ 已检查 %zu 组 ｜ 逐点 %zu ｜ 搜索 %.1f ms",
                  name.c_str(), checked, continued, elapsed_ms(search_started));
      return result;
    }
    result.approach_ms += elapsed_ms(search_started);
    result.descent_ms = original_descent_ms;
    result.descent.message += " | 检查备选逆解=" + std::to_string(checked) +
                              " | 通过下探验收=" + std::to_string(connected);
    if (!last_alternative_failure.empty())
      result.descent.message += " | 最后一个备选结果：" + last_alternative_failure;
    return result;
  };

  const auto fallback_started = Clock::now();
  // The rigid tool pose is independent of the elbow branch. Confirm obstruction
  // with IK, self checks and the actual environment before shortening any stroke.
  const auto blocked_endpoint = [&] {
    check();
    return endpoint_blocked_by_environment(planning_group, state, precontact, grasp_targets);
  };
  const bool screen_first = !payloads_.empty() &&
                            rigid_tool_obstructed(planning_group, state, precontact, 0.);
  const bool deferred = screen_first && blocked_endpoint();
  ContactApproach primary;
  if (!deferred) {
    primary = try_precontact(precontact, false);
    if (primary.approach.success || screen_first || !blocked_endpoint()) return primary;
  }

  // Keep both TCPs on their original contact axes and preserve the contact endpoints.
  std::vector<std::pair<double, ToolPoses>> options;
  for (const double scale : contact_scales) {
    if (scale == 1.) continue;
    auto shortened = contact_axis_target(contact, precontact, scale);
    if (shortened.empty()) break;
    options.emplace_back(scale, std::move(shortened));
  }
  // Padding affects order only. Keep every candidate for ordinary validation.
  std::stable_partition(options.begin(), options.end(), [&](const auto &option) {
    return !rigid_tool_obstructed(planning_group, state, option.second, settings.position_tolerance);
  });
  // Only probe shortened strokes after the same endpoint obstruction checks.
  const bool probe_first = settings.graph == "none" && !payloads_.empty() && options.size() > 1;
  for (int pass = probe_first ? 0 : 1; pass <= 1; ++pass) {
    for (const auto &[scale, shortened] : options) {
      auto candidate = try_precontact(shortened, true, pass == 0);
      if (!candidate.approach.success || !candidate.descent.success) continue;
      check();
      try {
        validate(name, state, candidate.approach.trajectory, true, std::nullopt,
                 /*mesh_along_path=*/true);
      } catch (const TrajectoryCandidateRejected &error) {
        RCLCPP_DEBUG(logger, "【预接触 · 净空回退】group=%s ｜ %.0f%% 接近整轨验收失败 ｜ %s",
                     name.c_str(), scale * 100., error.what());
        continue;
      }
      candidate.shortened = true;
      candidate.approach_ms = elapsed_ms(fallback_started) - candidate.descent_ms;
      RCLCPP_INFO(logger, "【预接触 · 净空回退】group=%s ｜ 接近距离缩至 %.0f%%，通过接近与下探验收 ｜ %s %.1f ms",
                  name.c_str(), scale * 100., pass == 0 ? "C2" : "full", elapsed_ms(fallback_started));
      return candidate;
    }
  }
  if (deferred) primary = try_precontact(precontact, false);
  primary.approach_ms = elapsed_ms(fallback_started) - primary.descent_ms;
  return primary;
}
}  // namespace curobo_ros_cpp
