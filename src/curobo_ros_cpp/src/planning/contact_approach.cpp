// SPDX-License-Identifier: Apache-2.0
// 规划到达接触段起点的非接触轨迹，并检查接近条件。
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <rclcpp/rclcpp.hpp>

namespace curobo_ros_cpp {

NativePlanner::ContactApproach NativePlanner::plan_contact_approach(
    const std::string &name, const JointMap &state,
    const std::map<std::string, Transform> &precontact,
    const std::map<std::string, Transform> &contact, const Payloads &grasp_targets,
    const std::function<void()> &check, bool rrt_on_first_attempt) {
  const auto &joints = robot_.profile.groups.at(name);
  const auto logger = rclcpp::get_logger("curobo_motion_planning_node");

  auto descend_from = [&](const std::vector<double> &candidate, double &descent_ms_out) {
    check();
    auto at = state;
    for (size_t i = 0; i < joints.size(); ++i) at[joints[i]] = candidate[i];
    const auto started = Clock::now();
    PlanResult descent;
    try {
      descent = name == "both_arms" ? interpolate_both(at, contact)
                                    : interpolate(name, at, robot_.tool(at, name), contact.begin()->second);
      if (descent.success) {
        // 先按五次多项式峰值重定时，避免有限差分与样条插值 2~4% 误差触发不必要的下探构型回退。
        retime_dynamics(descent.trajectory, joints, dynamic_limits(name));
        validate(name, at, descent.trajectory, true, std::nullopt, /*mesh_along_path=*/true,
                 grasp_targets, /*environment=*/false);
      }
    } catch (const ContactPathFailure &error) {
      descent.success = false;
      descent.message = error.what();
    } catch (const TrajectoryCandidateRejected &error) {
      descent.success = false;
      descent.message = error.what();
    }
    descent_ms_out = elapsed_ms(started);
    return descent;
  };

  auto try_precontact = [&](const std::map<std::string, Transform> &active_pre,
                            int pose_attempts) -> ContactApproach {
    ContactApproach result;
    const auto approach_started = Clock::now();
    result.approach = plan_pose(name, state, active_pre, pose_attempts, rrt_on_first_attempt,
                                /*validate_for_dispatch=*/false, /*prefer_tool_upright=*/true);
    result.approach_ms = elapsed_ms(approach_started);
    if (!result.approach.success) return result;

    const auto &original = result.approach.trajectory.points.back().positions;
    result.descent = descend_from(original, result.descent_ms);
    if (result.descent.success) return result;
    const double original_descent_ms = result.descent_ms;
    RCLCPP_WARN(logger, "【下探 · 构型选择】group=%s ｜ 原构型下探失败 ｜ %s",
                name.c_str(), result.descent.message.c_str());

    const auto search_started = Clock::now();
    std::vector<std::vector<double>> candidates;
    const auto ik = inverse_kinematics(name, state, active_pre, /*collision=*/true,
                                       /*prefer_nearby=*/true, &candidates);
    std::vector<std::vector<double>> tried{original};
    size_t checked = 0;
    size_t connected = 0;
    std::string last_alternative_failure = ik.success ? "" : ik.message;
    for (const auto &candidate : candidates) {
      const bool duplicate = std::any_of(tried.begin(), tried.end(), [&](const auto &previous) {
        for (size_t i = 0; i < candidate.size(); ++i)
          if (std::abs(candidate[i] - previous[i]) > 1e-3) return false;
        return true;
      });
      if (duplicate) continue;
      tried.push_back(candidate);
      ++checked;
      auto descent = descend_from(candidate, result.descent_ms);
      if (!descent.success) {
        last_alternative_failure = descent.message;
        continue;
      }
      ++connected;
      check();
      auto approach = plan_joint(name, state, candidate);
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
      result.approach_ms += elapsed_ms(search_started) - result.descent_ms;
      result.approach = std::move(approach);
      result.descent = std::move(descent);
      RCLCPP_INFO(logger, "【下探 · 构型选择】group=%s ｜ 已换用通过下探验收的构型 ｜ 已检查 %zu 组",
                  name.c_str(), checked);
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

  auto primary = try_precontact(precontact, 3);
  if (primary.approach.start_in_collision ||
      (primary.approach.success && primary.descent.success)) return primary;

  // Narrow-clearance adaptive precontact backoff: when the requested precontact height collides
  // with an overhead structure (e.g. shelf ceiling / cabinet roof), automatically try scaled-back
  // precontact offsets along the exact contact -> precontact approach vector while keeping the
  // contact target unchanged and preserving full environment collision checking on approach.
  if (!primary.approach.success || !primary.descent.success) {
    static constexpr std::array<double, 3> kBackoffScales{0.80, 0.65, 0.50};
    constexpr double kMinApproachDistM = 0.045;
    double extra_approach_ms = 0., extra_descent_ms = 0.;
    for (double scale : kBackoffScales) {
      check();
      std::map<std::string, Transform> scaled_pre;
      bool valid_scale = true;
      double min_dist_mm = 1e9;
      for (const auto &[tool, pre_T] : precontact) {
        const auto it = contact.find(tool);
        if (it == contact.end()) {
          valid_scale = false;
          break;
        }
        const auto &con_T = it->second;
        const Eigen::Vector3d delta = pre_T.translation() - con_T.translation();
        const double scaled_dist = delta.norm() * scale;
        if (scaled_dist < kMinApproachDistM) {
          valid_scale = false;
          break;
        }
        min_dist_mm = std::min(min_dist_mm, scaled_dist * 1000.0);
        Transform T = Transform::Identity();
        T.translation() = con_T.translation() + scale * delta;
        const Eigen::Quaterniond qc(con_T.linear()), qp(pre_T.linear());
        T.linear() = qc.slerp(scale, qp).toRotationMatrix();
        scaled_pre.emplace(tool, T);
      }
      if (!valid_scale) continue;
      auto alt = try_precontact(scaled_pre, 3);
      extra_approach_ms += alt.approach_ms;
      extra_descent_ms += alt.descent_ms;
      if (alt.approach.success && alt.descent.success) {
        alt.approach_ms = primary.approach_ms + extra_approach_ms;
        alt.descent_ms = primary.descent_ms + extra_descent_ms;
        RCLCPP_INFO(logger,
                    "【接触接近 · 窄净空自适应】group=%s ｜ 原接近或下探不可行，沿接触轴缩减至 %.0f%%（%.1f mm）规划成功",
                    name.c_str(), scale * 100.0, min_dist_mm);
        return alt;
      }
    }
    primary.approach_ms += extra_approach_ms;
    primary.descent_ms += extra_descent_ms;
  }
  return primary;
}

}  // namespace curobo_ros_cpp
