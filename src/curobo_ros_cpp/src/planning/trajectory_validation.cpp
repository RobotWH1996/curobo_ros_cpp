// SPDX-License-Identifier: Apache-2.0
// 关节限位、GPU 批量碰撞检查、FCL 轨迹验收与失败诊断。
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iterator>
#include <limits>
#include <rclcpp/rclcpp.hpp>
#include <sstream>
#include <utility>

namespace curobo_ros_cpp {

std::vector<uint8_t> NativePlanner::Group::violations(const std::vector<float> &positions,
                                                       bool environment) {
  if (positions.empty()) return {};
  if (dof <= 0 || positions.size() % dof || positions.size() / dof > size_t(capacity))
    throw std::runtime_error("invalid validation batch size");
  const int count = static_cast<int>(positions.size() / dof);
  validate_position.upload(positions);
  if (environment)
    planner->validate_configurations(validate_position.get(), count, configuration_feasible.get());
  else
    planner->validate_configurations_self_only(validate_position.get(), count, configuration_feasible.get());
  return configuration_feasible.host(count);
}

bool NativePlanner::Group::valid(const std::vector<float> &positions, bool environment) {
  const auto hits = violations(positions, environment);
  return !hits.empty() && std::none_of(hits.begin(), hits.end(), [](uint8_t v) { return v != 0; });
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
  std::vector<float> samples;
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
    samples.reserve(size_t(std::min(count, group.capacity)) * columns.size());
    const size_t expected = mesh_along_path ? static_cast<size_t>(count) : 2u;
    fcl_times.reserve(expected);
    fcl_positions.reserve(expected * fcl_columns.size());
  }
  const size_t fcl_stride = fcl_columns.size();
  for (int i = 0; i < count; ++i) {
    const double sample_time = end * i / (count - 1);
    const auto &value = sampler.sample(sample_time);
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
      if (collision) samples.push_back(position);
    }
    if (!collision) continue;
    if (mesh_along_path || i == 0 || i == count - 1) {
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
    if (samples.size() == size_t(group.capacity) * columns.size() || i == count - 1) {
      const auto v = group.violations(samples, environment);
      const auto hit = std::find_if(v.begin(), v.end(), [](uint8_t x) { return x != 0; });
      if (hit != v.end()) {
        const size_t first = hit - v.begin();
        const auto batch_start = i + 1 - v.size();
        // Start-state margin-graze escape: if t=0 already grazes the inflated GPU sphere/voxel
        // margin while exact FCL mesh checking confirms ZERO physical collision, allow a short
        // FCL+GPU-self-verified escape prefix ONLY if the trajectory monotonically exits into
        // 100% strict GPU environment-valid free space and never re-enters collision.
        bool start_escape_ok = false;
        if (environment && batch_start == 0 && first == 0 &&
            group.valid(samples, /*environment=*/false)) {
          // 自碰撞检查覆盖设备缓冲，主机上的首轮环境检查结果仍然有效。
          size_t escape_idx = 0;
          while (escape_idx < v.size() && v[escape_idx] != 0) ++escape_idx;
          const double escape_time =
              escape_idx < v.size() ? (end * static_cast<double>(escape_idx) / (count - 1)) : 1e9;
          const bool tail_clear =
              escape_idx > 0 && escape_idx < v.size() &&
              escape_time <= 0.90 &&
              escape_idx <= std::max<size_t>(60, v.size() / 2) &&
              std::none_of(v.begin() + escape_idx, v.end(), [](uint8_t x) { return x != 0; });
          if (tail_clear) {
            bool prefix_fcl_clear = true;
            JointMap fcl_st = state;
            for (size_t k = 0; k < escape_idx; ++k) {
              const double tk = end * static_cast<double>(k) / (count - 1);
              for (size_t j = 0; j < columns.size(); ++j)
                fcl_st[group.names[j]] = samples[k * columns.size() + j];
              const auto &planned_k = sampler.sample(tk);
              for (const auto &[joint, column] : gripper_columns)
                fcl_st[joint] = planned_k.position[column];
              if (robot_.check(fcl_st, name, true, false, payloads_, grasp_targets)) {
                prefix_fcl_clear = false;
                break;
              }
            }
            if (prefix_fcl_clear) {
              start_escape_ok = true;
              RCLCPP_INFO(rclcpp::get_logger("curobo_motion_planning_node"),
                          "【验收 · 起点裕度脱困】group=%s ｜ 起点 FCL 无碰但存在 GPU 球壳擦碰，轨迹在 %.3f s 内脱困并全程通过后续 GPU+FCL 验收",
                          name.c_str(), escape_time);
            }
          }
        }
        if (!start_escape_ok) {
          std::ostringstream detail;
          detail << std::fixed << std::setprecision(6)
                 << "GPU collision or joint-limit validation failed | interval=["
                 << end * batch_start / (count - 1) << ", " << sample_time << "] s";
          try {
            const auto begin = samples.begin() + first * columns.size();
            const std::vector<float> failed(begin, begin + columns.size());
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
            const bool lo_ok = group.valid(knot_row(lo_knot), environment);
            const bool hi_ok = group.valid(knot_row(hi_knot), environment);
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

}  // namespace curobo_ros_cpp
