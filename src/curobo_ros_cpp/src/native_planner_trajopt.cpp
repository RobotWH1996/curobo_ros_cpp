// SPDX-License-Identifier: Apache-2.0
// 执行轨迹优化、预热与轨迹验收。
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include "curobo_ros_cpp/detail/c2_path.hpp"
#include "curobo_ros_cpp/detail/bend.hpp"
#include "curobo_ros_cpp/detail/ik_branch.hpp"
#include "curobo_ros_cpp/wrist_coupling.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <future>
#include <iomanip>
#include <iterator>
#include <limits>
#include <rclcpp/rclcpp.hpp>
#include <sstream>
#include <utility>

namespace curobo_ros_cpp {
namespace {
using JointPath = std::vector<std::vector<float>>;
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

struct CarryGeometry {
  double length_m = 0.;
  double peak_tilt_rad = 0.;
};

bool same_branch(const std::vector<float> &a, const std::vector<float> &b) {
  for (size_t i = 0; i < a.size(); ++i)
    if (std::abs(a[i] - b[i]) > .10) return false;
  return true;
}

bool similar_goal(const JointPath &goals, const std::vector<float> &q) {
  return std::any_of(goals.begin(), goals.end(), [&](const auto &other) { return same_branch(q, other); });
}

struct GoalScore {
  size_t index;
  double cost;
  double travel;
  double obstruction;
};

// Optimistic time for the slowest joint at its configured velocity and acceleration.
double motion_bound(const DynamicLimits &limits, const std::vector<float> &a,
                    const std::vector<float> &b, double &travel) {
  double peak = 0.;
  travel = 0.;
  for (size_t j = 0; j < a.size(); ++j) {
    const double delta = std::abs(b[j] - a[j]);
    const double v = limits.velocity[j], acc = limits.acceleration[j];
    const double t = delta <= v * v / acc ? 2. * std::sqrt(delta / acc) : delta / v + v / acc;
    peak = std::max(peak, t);
    travel += delta;
  }
  return peak;
}

constexpr double joint_detour_ratio = 1.35;

double joint_travel(const Trajectory &trajectory) {
  double total = 0.;
  for (size_t i = 1; i < trajectory.points.size(); ++i)
    for (size_t j = 0; j < trajectory.joint_names.size(); ++j)
      total += std::abs(trajectory.points[i].positions[j] - trajectory.points[i - 1].positions[j]);
  return total;
}

bool backtracks(const Trajectory &path, const RobotModel &robot) {
  const auto &points = path.points;
  // A straight motion of one arm must not hide a reversal of the other.
  for (const auto &w : wrist_coupling_columns(path.joint_names, robot.profile.groups)) {
    double chord = 0., length = 0.;
    for (const auto &axis : arm_columns(path.joint_names, robot.profile.groups.at(std::string(w.arm)))) {
      const auto j = axis.column;
      chord += std::abs(points.back().positions[j] - points.front().positions[j]);
      for (size_t i = 1; i < points.size(); ++i)
        length += std::abs(points[i].positions[j] - points[i - 1].positions[j]);
    }
    if (length > joint_detour_ratio * chord + 1e-5) return true;
  }
  return false;
}

// Replacement must save time or reduce motion without slowing the task.
bool improves_motion(double duration, double travel, double new_duration, double new_travel) {
  return (new_duration < .90 * duration && new_travel <= 1.05 * travel) ||
         (new_duration <= duration && new_travel < .95 * travel);
}

struct Shortcut {
  size_t first, last;
  double dt, gain;
};

// A single quintic must match the OPT position, velocity and acceleration
// at both knots. A hold or a stop is never inserted at either seam.
Trajectory bridge(const Trajectory &path, const Shortcut &cut) {
  Trajectory segment;
  segment.joint_names = path.joint_names;
  segment.points = {path.points[cut.first], path.points[cut.last]};
  segment.points.front().time_from_start = duration(0.);
  segment.points.back().time_from_start = duration(cut.dt);
  return segment;
}

// Necessary endpoint jerk and displacement bounds for a quintic shortcut.
// Reject gross violations before allocating a bridge. Survivors still have
// their continuous extrema checked by trajectory_needs_retiming.
static bool possible_bridge(const Trajectory &path, const Shortcut &cut, const DynamicLimits &limits) {
  const auto &a = path.points[cut.first], &b = path.points[cut.last];
  const size_t n = path.joint_names.size();
  if (a.velocities.size()!=n || b.velocities.size()!=n ||
      a.accelerations.size()!=n || b.accelerations.size()!=n) return true;
  const double h = seconds(duration(cut.dt)), h2 = h * h;
  for (size_t i = 0; i < path.joint_names.size(); ++i) {
    const double d = b.positions[i] - a.positions[i];
    if (std::abs(d) > 1.002 * h * limits.velocity[i]) return false;
    const double center = 60.*d - 30.*h*(a.velocities[i]+b.velocities[i])
                        + 6.*h2*(b.accelerations[i]-a.accelerations[i]);
    const double spread = 6.*h*(b.velocities[i]-a.velocities[i])
                        - 3.*h2*(a.accelerations[i]+b.accelerations[i]);
    if (std::abs(center) + std::abs(spread) > 1.002 * h2*h * limits.jerk[i]) return false;
  }
  return true;
}

// Rank intervals on relative time and joint travel saved. The duration
// ratios are proposals, all subject to the existing scaled dynamics limits.
std::vector<Shortcut> shortcuts(const Trajectory &path, const DynamicLimits &limits) {
  const auto &points = path.points;
  const size_t count = std::min<size_t>(12, points.size() - 1);
  const double total = seconds(points.back().time_from_start);
  std::vector<double> length(points.size());
  for (size_t i = 1; i < points.size(); ++i) {
    length[i] = length[i - 1];
    for (size_t j = 0; j < path.joint_names.size(); ++j)
      length[i] += std::abs(points[i].positions[j] - points[i - 1].positions[j]);
  }
  std::vector<Shortcut> options;
  if (length.back() < 1e-5) return options;
  for (size_t s = 0; s < count; ++s) {
    const size_t first = s * (points.size() - 1) / count;
    for (size_t e = s + 2; e <= count; ++e) {
      const size_t last = e * (points.size() - 1) / count;
      const double dt = seconds(points[last].time_from_start) - seconds(points[first].time_from_start);
      const double old_length = length[last] - length[first];
      double chord = 0.;
      for (size_t j = 0; j < path.joint_names.size(); ++j)
        chord += std::abs(points[last].positions[j] - points[first].positions[j]);
      for (double ratio : {.4, .55, .7, .85, 1.}) {
        Shortcut cut{first, last, dt * ratio, 0.};
        if ((1 - ratio)*dt/total + (old_length - chord)/length.back() < .025 - 1.e-9) break;
        if (!possible_bridge(path, cut, limits)) continue;
        const auto curve = bridge(path, cut);
        if (trajectory_needs_retiming(curve, path.joint_names, limits)) continue;
        TrajectorySampler sampler(curve);
        Eigen::VectorXd previous = sampler.sample(0.).position;
        double travel = 0.;
        for (int k = 1; k <= 16; ++k) {
          const auto &q = sampler.sample(cut.dt * k / 16.).position;
          travel += (q - previous).lpNorm<1>();
          previous = q;
        }
        if (travel > old_length) continue;
        cut.gain = (1 - ratio) * dt / total + (old_length - travel) / length.back();
        if (cut.gain > .025) options.push_back(cut);
        break;
      }
    }
  }
  std::stable_sort(options.begin(), options.end(), [](const auto &a, const auto &b) {
    return a.gain > b.gain;
  });
  return options;
}

Trajectory splice(const Trajectory &path, const Shortcut &cut) {
  const auto curve = bridge(path, cut);
  TrajectorySampler sampler(curve);
  auto result = path;
  auto &points = result.points;
  const double start = seconds(points[cut.first].time_from_start);
  const double saved = seconds(points[cut.last].time_from_start) - start - cut.dt;
  for (size_t i = cut.first + 1; i < cut.last; ++i) {
    auto &p = points[i];
    const double t = cut.dt * (i - cut.first) / (cut.last - cut.first);
    const auto &sample = sampler.sample(t);
    p.time_from_start = duration(start + t);
    p.positions.assign(sample.position.data(), sample.position.data() + sample.position.size());
    p.velocities.assign(sample.velocity.data(), sample.velocity.data() + sample.velocity.size());
    p.accelerations.assign(sample.acceleration.data(), sample.acceleration.data() + sample.acceleration.size());
  }
  for (size_t i = cut.last; i < points.size(); ++i)
    points[i].time_from_start = duration(seconds(points[i].time_from_start) - saved);
  return result;
}

bool keeps_posture(const RobotModel &robot, JointMap state, const Trajectory &a, const Trajectory &b,
                   const Shortcut &cut, double tolerance, bool full = false) {
  for (const auto &w : wrist_coupling_columns(a.joint_names, robot.profile.groups)) {
    const std::string side(w.arm);
    const auto columns = arm_columns(a.joint_names, robot.profile.groups.at(side));

    const auto axis = [&](const auto &point) {
      for (size_t j = 0; j < a.joint_names.size(); ++j) state[a.joint_names[j]] = point.positions[j];
      return robot.tool(state, side).linear()(2, 2);
    };
    const double sign = std::copysign(1., axis(a.points.back()));
    const auto measure = [&](const Trajectory &path) {
      const auto last = full ? path.points.size() - 1 : cut.last;
      double wrist = 0., vertical = 1.;
      for (const auto &joint : columns) {
        if (!joint.wrist()) continue;
        const auto col = joint.column;
        for (size_t i = cut.first + 1; i <= last; ++i)
          wrist += std::abs(path.points[i].positions[col] - path.points[i - 1].positions[col]);
      }
      for (size_t k = 0; k <= 24; ++k)
        vertical = std::min(vertical, sign * axis(path.points[cut.first + k * (last - cut.first) / 24]));
      return std::make_pair(wrist, std::acos(std::clamp(vertical, -1., 1.)));
    };
    const auto before = measure(a), after = measure(b);
    if (after.first > before.first + 1e-5 || after.second > before.second + tolerance) return false;
  }
  return true;
}

CarryGeometry carry_geometry(const RobotModel &robot, JointMap state, const Trajectory &trajectory,
                             const Payload &payload, double payload_sign) {
  CarryGeometry result;
  Eigen::Vector3d previous = robot.tool(state, payload.group).translation();
  for (const auto &point : trajectory.points) {
    for (size_t j = 0; j < trajectory.joint_names.size(); ++j)
      state[trajectory.joint_names[j]] = point.positions[j];
    const auto tool = robot.tool(state, payload.group);
    const Eigen::Vector3d normal = tool.linear() * payload.in_tool.linear().col(2);
    result.length_m += (tool.translation() - previous).norm();
    result.peak_tilt_rad = std::max(result.peak_tilt_rad,
                                    std::acos(std::clamp(payload_sign * normal.z(), -1., 1.)));
    previous = tool.translation();
  }
  return result;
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

// Screen the chord on the GPU and reuse its endpoint flags for fixed goals.
// A chord is only a proposal. Its timed curve still needs full dispatch checks.
Trajectory NativePlanner::direct_arm_motion(Group &group, const JointMap &state,
                                             const std::vector<float> &current, const std::vector<float> &goal,
                                             bool pose, std::vector<uint8_t> &hits) {
  const double length = joint_distance(current, goal);
  if (!wrist_coupling_failure(wrist_coupling_columns(group.names, robot_.profile.groups), current).empty())
    return Trajectory();
  if (length < 1.e-6) return Trajectory();
  const int intervals = std::max(2, static_cast<int>(std::ceil(length / .004)));
  if (intervals >= group.capacity) return Trajectory();
  const auto limits = dynamic_limits(group.name);
  std::vector<detail::AxisTiming> timing(group.dof);
  double total = 0.;
  for (int j = 0; j < group.dof; ++j) {
    const double d = std::abs(double(goal[j]) - current[j]);
    if (d == 0.) continue;
    timing[j] = detail::AxisTiming::solve(limits.velocity[j]/d, limits.acceleration[j]/d, limits.jerk[j]/d);
    timing[j].align_to_grid(settings.dt);
    total = std::max(total, timing[j].total);
  }
  const int ticks = std::lround(total / settings.dt);
  double speed2 = 0.;
  for (int j = 0; j < group.dof; ++j) {
    if (timing[j].total == 0.) continue;
    const double v = (double(goal[j])-current[j])/(timing[j].total-timing[j].accel);
    speed2 += v*v;
  }
  const int swept = std::max(2, int(std::ceil(total*std::sqrt(speed2)/.004)));
  const auto axis = [&](int schedule, int j, double t) {
    const double slack = total - timing[j].total;
    // First allow the shorter axes to finish early, then try a delayed start.
    const bool late = schedule == 2;
    return timing[j].at(t - (late ? slack : 0.));
  };
  // Probe the synchronous chord and monotone phase shifts in one batch.
  // Endpoints are shared and all probes can only disqualify a schedule.
  constexpr int steps = 32;
  const int schedules = ticks > 1 && swept < group.capacity && group.capacity >= 2 + 3*(steps-1) ? 3 : 1;
  const auto samples = [&](float *rows, int schedule, int n) {
    for (int k = 1; k < n; ++k)
      for (int j = 0; j < group.dof; ++j) {
        const double u = schedule ? axis(schedule, j, total*k/n).q : double(k)/n;
        *rows++ = current[j] + (double(goal[j])-current[j]) * u;
      }
  };
  const int count = 2+schedules*(steps-1);
  if (count > group.capacity) return Trajectory();
  std::vector<float> rows(count*group.dof);
  std::copy(current.begin(), current.end(), rows.begin());
  std::copy(goal.begin(), goal.end(), rows.end()-group.dof);
  for (int s = 0; s < schedules; ++s)
    samples(rows.data() + (1+s*(steps-1))*group.dof, s, steps);
  hits = gpu_violations(group, rows.data(), count, true);
  if (hits.front() || hits.back()) return Trajectory();
  int schedule = 0;
  for (; schedule < schedules; ++schedule) {
    auto first = hits.begin()+1+schedule*(steps-1);
    if (std::none_of(first, first+steps-1, [](auto v) { return v != 0; })) break;
  }
  if (schedule == schedules) return Trajectory();
  const int dense = schedule ? swept : intervals;
  rows.resize((dense-1)*group.dof);
  samples(rows.data(), schedule, dense);
  const auto bad = gpu_violations(group, rows.data(), dense-1, true);
  if (std::any_of(bad.begin(), bad.end(), [](auto v) { return v != 0; })) return Trajectory();
  if (pose) {
    auto end = state;
    for (int j = 0; j < group.dof; ++j) end[group.names[j]] = goal[j];
    const auto frames = robot_.forward(end);
    const auto p = group.ik_goals.host(3 * group.tools);
    const auto q = group.ik_quaternions.host(4 * group.tools);
    for (int i = 0; i < group.tools; ++i) {
      const auto &fk = frames.at(group.tool_names[i]);
      const Eigen::Vector3d pos(p[3*i], p[3*i+1], p[3*i+2]);
      const Eigen::Quaterniond rot(q[4*i], q[4*i+1], q[4*i+2], q[4*i+3]);
      if ((fk.translation() - pos).norm() > settings.position_tolerance ||
          rot.angularDistance(Eigen::Quaterniond(fk.linear())) > settings.orientation_tolerance)
        return Trajectory();
    }
  }
  try {
    Trajectory path;
    if (!schedule) {
      path = detail::blend_c2_path({current, goal}, group.names, limits,
                                    settings.dt, std::numeric_limits<double>::infinity(), 1.);
    } else {
      path.joint_names = group.names;
      path.points.reserve(ticks+1);
      for (int k = 0; k <= ticks; ++k) {
        auto &p = path.points.emplace_back();
        p.positions.reserve(group.dof);
        p.velocities.reserve(group.dof);
        p.accelerations.reserve(group.dof);
        p.time_from_start = duration(k * settings.dt);
        for (int j = 0; j < group.dof; ++j) {
          const auto x = axis(schedule, j, k*settings.dt);
          const double d = double(goal[j])-current[j];
          p.positions.push_back(k == ticks ? goal[j] : current[j]+x.q*d);
          p.velocities.push_back(k == ticks ? 0. : x.v*d);
          p.accelerations.push_back(k == ticks ? 0. : x.a*d);
        }
      }
      retime_dynamics(path, group.names, limits);
    }
    if (path.points.empty()) return Trajectory();
    if (settings.vertical) {
      auto at = state;
      for (const auto &arm : wrist_coupling_columns(group.names, robot_.profile.groups)) {
        const auto side = std::string(arm.arm);
        const auto vertical = [&](const auto &point) {
          for (int j = 0; j < group.dof; ++j) at[group.names[j]] = point.positions[j];
          return robot_.tool(at, side).linear()(2, 2);
        };
        const double sign = std::copysign(1., vertical(path.points.back()));
        const auto tilt = [&](const auto &point) {
          return std::acos(std::clamp(sign * vertical(point), -1., 1.));
        };
        const double bound = std::max(tilt(path.points.front()), tilt(path.points.back())) +
                             settings.orientation_tolerance;
        // Match the posture comparison used for Spatial's other shortcuts.
        for (size_t i = 1; i < 24; ++i)
          if (tilt(path.points[i * (path.points.size()-1) / 24]) > bound) return Trajectory();
      }
    }
    validate(group.name, state, path, true, std::nullopt, true);
    RCLCPP_INFO(rclcpp::get_logger("curobo_motion_planning_node"), "Direct schedule=%d", schedule);
    return path;
  } catch (const TrajectoryCandidateRejected &error) {
    RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"), "C2 direct rejected: %s", error.what());
    return Trajectory();
  }
}

// 先尝试轨迹优化。允许图搜索时，RRT 失败后还可以用 PRM。
PlanResult NativePlanner::solve(Group &group, const JointMap &state,
                                const std::vector<std::vector<float>> &goals, int attempts,
                                bool pose, bool primary_solve, bool rrt_on_first_attempt,
                                CandidateValidation validation, bool upright_preference_active,
                                const std::vector<float> *guide, bool c2_only) {
  PlanResult result;
  const bool mesh_along_path = validation == CandidateValidation::MeshAlongPath;
  const auto current = positions(group, state);
  const auto wrists = wrist_coupling_columns(group.names, robot_.profile.groups);
  if (const auto failure = wrist_coupling_failure(wrists, current); !failure.empty()) {
    result.message = "起点 " + failure;
    return result;
  }
  group.start.upload(current);
  std::vector<float> prm_goal;
  std::vector<JointPath> rrt_paths;
  std::vector<float> failed_direct_goals;
  std::vector<std::vector<float>> upright_direct_goals;
  const bool direct_only = settings.graph == "none";
  const bool rrt_enabled = primary_solve && settings.graph == "rrt";
  int upright_direct_solves = 0;
  int total_rrt_calls = 0;
  const auto logger = rclcpp::get_logger("curobo_motion_planning_node");
  std::string last_failure = "未能生成可执行轨迹。";
  std::string rejected_start_detail;
  const int direct_limit = upright_preference_active ? 2 : 1;
  // 外部位姿请求可换组逆解，内部过渡位姿只用调用方分配的求解次数。
  const int attempt_limit = direct_only && pose && primary_solve ? std::max(attempts, 6) : attempts;
  std::vector<std::vector<float>> tried_pose_goals;
  std::vector<std::vector<float>> alternative;
  double minimum_time = std::numeric_limits<double>::infinity();
  const IkBranchMetric branch(group.names, robot_.profile.groups);
  bool local_ik_tried = false;
  int next_seed_batch = 0;
  JointPath reserve_goals;
  for (int attempt = 0; attempt < attempt_limit; ++attempt) {
    const bool retry_without_upright = upright_preference_active && upright_direct_solves == 1;
    const bool upright_attempts_done = upright_preference_active && upright_direct_solves >= 2;
    const bool graph_only = rrt_enabled && upright_attempts_done;
    if (!rrt_enabled && !(direct_only && pose) && upright_attempts_done) break;
    if (direct_only && !pose && attempt >= direct_limit) break;
    auto reject = [&](std::string reason) {
      last_failure = std::move(reason);
      RCLCPP_DEBUG(logger, "【OPT 规划】%s的%s规划第 %d 次尝试失败，共允许尝试 %d 次。%s",
                   group.name.c_str(), pose ? "位姿" : "关节", attempt + 1, attempt_limit,
                   last_failure.c_str());
    };
    ++result.timing.attempts;
    std::vector<std::vector<float>> valid_goals = goals;
    using detail::BendPass;
    detail::BendScreen history;
    // A clearance probe is bounded to C2, including the interval pass.
    // Task-level precontact probes retain their ordinary screen only.
    const bool clearance_probe = !primary_solve && c2_only;
    auto quick_path = [&](const JointPath &screened, BendPass pass_kind = BendPass::Ordinary,
                          bool collect = false) {
      if (screened.empty() || attempt || !direct_only || (!primary_solve && !clearance_probe) ||
          guide || !mesh_along_path ||
          !upright_preference_active || world_points_.empty() || wrists.empty())
        return false;
      const auto started = Clock::now();
      const auto limits = dynamic_limits(group.name);
      const bool adaptive = pass_kind != BendPass::Ordinary;
      const auto check = [&](const float *p, int n) { return gpu_violations(group, p, n, true); };
      const auto tilt = [&](size_t side, const auto &mid, const auto &q) {
        const auto arm = std::string(wrists[side].arm);
        auto s = state;
        const double z = robot_.tool(s, arm).linear()(2, 2);
        double worst = 0.;
        for (double t : {.5, 1., 1.5}) {
          for (size_t j = 0; j < mid.size(); ++j)
            s[group.names[j]] = mid[j] + std::abs(t - 1) * ((t < 1 ? current[j] : q[j]) - mid[j]);
          worst = std::max(worst, std::acos(std::clamp(
                                      std::copysign(1., z) * robot_.tool(s, arm).linear()(2, 2), -1., 1.)));
        }
        for (size_t j = 0; j < q.size(); ++j)
          s[group.names[j]] = q[j];
        const auto bound = std::min(std::abs(z), std::abs(robot_.tool(s, arm).linear()(2, 2)));
        // Penalize J6/J7 excursions beyond the start-to-goal range. A departure
        // from the interval has to be traversed again on the way to the goal.
        double reversal = 0.;
        if (!pose) {
          for (size_t j : {wrists[side].j6, wrists[side].j7}) {
            const auto closest = std::clamp(mid[j], std::min(current[j], q[j]), std::max(current[j], q[j]));
            reversal += 2. * std::abs(mid[j] - closest);
          }
        }
        const double score = worst + reversal;
        return score +
               (score > std::acos(std::clamp(bound, 0., 1.)) + settings.orientation_tolerance ? 10. : 0.);
      };
      auto proposals =
          detail::rank_bends(current, screened, group.names, robot_.profile.groups, limits, group.capacity,
                             pose && !payloads_.empty(), check, pose, c2_only, pass_kind,
                             collect || adaptive ? &history : nullptr, group.lower, group.upper, tilt);
      // If a fixed joint return has clear bends, a later rejection may be
      // due to tilt or dynamics. Let TrajOpt repair those instead of detouring.
      if (!pose && collect && !proposals.empty())
        history.blocked.clear();
      const char *kind = pass_kind == BendPass::Guided     ? "guided"
                         : pass_kind == BendPass::Interval ? "interval"
                         : adaptive                        ? "adaptive"
                         : pose                            ? "pose"
                                                           : "joint";
      const auto xyz = group.ik_goals.host(3 * group.tools);
      const auto rot = group.ik_quaternions.host(4 * group.tools);
      size_t tilted = 0;
      const bool project = group.dof == 7 && robot_.profile.tools.count(group.name);
      // Preserve the unmodified pose path first. Correct interior tool axes
      // only after the ordinary C2 proposals miss, keeping both endpoints fixed.
      const bool interval = pass_kind == BendPass::Interval;
      if (!pose && interval) {
        // A clear chord can tilt the payload. Try the original and projected
        // knots, with both arms mapped by joint name in the joint path.
        const auto count = proposals.size();
        for (size_t i = 0; i < count; ++i) {
          auto adjusted = proposals[i];
          for (const auto &w : wrists) {
            const std::string arm(w.arm);
            const auto &names = robot_.profile.groups.at(arm);
            const auto cols = arm_columns(group.names, names);
            std::vector<float> start(7), end(7), mid(7);
            for (const auto &c : cols) {
              start[c.axis] = current[c.column];
              end[c.axis] = screened[adjusted.index][c.column];
              mid[c.axis] = adjusted.mid[c.column];
            }
            detail::project_axis(robot_, state, names, arm, start, end, mid);
            for (const auto &c : cols)
              adjusted.mid[c.column] = mid[c.axis];
          }
          proposals.push_back(std::move(adjusted));
        }
      }
      constexpr std::array<double, 5> scales{1., .75, .5, .375, .25};
      for (int pass = pose && project ? -1 : 0; pass < (interval ? 5 : project ? 2 : 1); ++pass) {
        for (const auto &b : proposals) {
          const auto &end = screened[b.index];
          JointPath knots = b.mid.empty() ? JointPath{current, end} : JointPath{current, b.mid, end};
          if (!b.second.empty())
            knots.insert(knots.end() - 1, b.second);
          if (project && pass >= 0) {
            if (knots.size() == 2) {
              knots.insert(knots.begin() + 1, current);
              for (int j = 0; j < 7; ++j)
                knots[1][j] = .5f * (end[j] + current[j]);
            }
            if (!pass) {
              detail::project_axis(robot_, state, group.names, group.name, current, end, knots[1]);
            } else {
              knots.insert(knots.begin() + 1, knots[1]);
              for (int i = 1; i <= 2; ++i) {
                const auto &anchor = i == 1 ? current : end;
                for (int j = 0; j < 7; ++j)
                  knots[i][j] = (2 * knots[i][j] + anchor[j]) / 3;
                detail::project_axis(robot_, state, group.names, group.name, current, end, knots[i]);
              }
            }
          }
          for (double rounding : scales) {
            if (interval && rounding != scales[pass])
              continue;
            if (!interval && rounding < .5)
              break;
            if (rounding < 1. && (knots.size() == 2 || (!pose && !adaptive) || (project && pass >= 0)))
              break;
            auto path = detail::blend_c2_path(knots, group.names, limits, settings.dt,
                                              std::numeric_limits<double>::infinity(), rounding);
            if (path.points.empty())
              continue;
            if (adaptive || group.dof == 7 || rounding < 1.) {
              if (path.points.size() > static_cast<size_t>(group.capacity))
                continue;
              std::vector<float> probe;
              probe.reserve(path.points.size() * group.dof);
              for (const auto &pt : path.points)
                probe.insert(probe.end(), pt.positions.begin(), pt.positions.end());
              const auto bad = gpu_violations(group, probe.data(), path.points.size(), true);
              if (std::any_of(bad.begin(), bad.end(), [](auto x) { return x != 0; }))
                continue;
            }
            if (!detail::check_bend_pose(robot_, state, path, group.tool_names, xyz, rot, settings)) {
              ++tilted;
              continue;
            }
            try {
              validate(group.name, state, path, true, std::nullopt, true);
            } catch (const TrajectoryCandidateRejected &error) {
              RCLCPP_DEBUG(logger, "curve refused i=%zu rounding=%.1f %.210s", b.index, rounding,
                           error.what());
              continue;
            }
            if (pose && group.name == "both_arms" && payloads_.empty()) {
              auto eased = detail::ease_wrist_reversals(path, wrists, limits, group.capacity,
                                                        settings.dt, check);
              if (!eased.points.empty() &&
                  detail::check_bend_pose(robot_, state, eased, group.tool_names, xyz, rot, settings)) {
                try {
                  validate(group.name, state, eased, true, std::nullopt, true);
                  path = std::move(eased);
                  RCLCPP_INFO(logger, "C2 both_arms wrist reversal reduced");
                } catch (const TrajectoryCandidateRejected &e) {
                  RCLCPP_DEBUG(logger, "C2 wrist adjustment refused, keeping validated path: %.150s",
                               e.what());
                }
              }
            }
            result.trajectory = std::move(path);
            result.timing.check_ms += elapsed_ms(started);
            result.timing.attempts = 0;
            result.success = true;
            result.message = "C2 bend";
            RCLCPP_INFO(logger, "C2 %s %s goal=%zu knots=%zu rounding=%.2f time=%.2f ms",
                        group.name.c_str(), kind, b.index, knots.size(), rounding,
                        elapsed_ms(started));
            return true;
          }
        }
      }
      result.timing.check_ms += elapsed_ms(started);
      RCLCPP_INFO(logger, "C2 miss %s %s proposals=%zu tilt=%zu %.2fms", group.name.c_str(),
                  kind, proposals.size(), tilted, elapsed_ms(started));
      return false;
    };
    if (!pose) {
      const bool dual = !attempt && !c2_only && group.name == "both_arms" && !payloads_.empty();
      if (quick_path(valid_goals, BendPass::Ordinary, dual) || c2_only)
        return result;
      if (!history.blocked.empty() &&
          (quick_path(valid_goals, BendPass::Guided) || quick_path(valid_goals, BendPass::Interval)))
        return result;
    }
    if ((retry_without_upright || (graph_only && total_rrt_calls == 0)) &&
        !upright_direct_goals.empty()) {
      valid_goals = upright_direct_goals;
    } else if (!reserve_goals.empty()) {
      valid_goals = std::move(reserve_goals);
      reserve_goals.clear();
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
      next_seed_batch = std::max(next_seed_batch, attempt);
      ik.seed_offset = next_seed_batch++ * group.ik_seeds;
      group.ik->solve(ik);
      const auto flags = group.ik_success.host(group.ik_seeds);
      const auto solutions = group.ik_solution.host(group.ik_seeds * group.dof);
      result.timing.ik_ms += elapsed_ms(before);
      valid_goals.clear();
      IkScreen stats;
      const auto screen = [&](const auto &batch_flags, const auto &batch_solutions) {
        const auto check_started = Clock::now();
        const auto *tried = direct_only && attempt >= direct_limit ? &tried_pose_goals : nullptr;
        collect_ik(group, state, batch_flags, batch_solutions, true, false, valid_goals, stats, tried);
        result.timing.check_ms += elapsed_ms(check_started);
        std::stable_sort(valid_goals.begin(), valid_goals.end(), [&](const auto &a, const auto &b) {
          return branch.score(current, a) < branch.score(current, b);
        });
      };
      screen(flags, solutions);
      if (!local_ik_tried && (valid_goals.empty() ||
          branch.proximal_span(current, valid_goals.front()) > ik_proximal_jump_rad)) {
        local_ik_tried = true;
        const auto local_started = Clock::now();
        group.ik_seeds_buffer.upload(make_local_ik_seeds(current, group.lower, group.upper, group.ik_seeds));
        ik.seed_positions = group.ik_seeds_buffer.get();
        ik.seed_offset = 0;
        group.ik->solve(ik);
        const auto local_flags = group.ik_success.host(group.ik_seeds);
        const auto local_solutions = group.ik_solution.host(group.ik_seeds * group.dof);
        result.timing.ik_ms += elapsed_ms(local_started);
        screen(local_flags, local_solutions);
      }
      const bool paired = !attempt && (!c2_only || clearance_probe) &&
                          group.name == "both_arms" && payloads_.empty();
      if (!attempt && quick_path(JointPath(valid_goals.begin(),
                                           valid_goals.begin() + std::min<size_t>(4, valid_goals.size())),
                                 BendPass::Ordinary, paired))
        return result;
      const JointPath near(valid_goals.begin(),
                           valid_goals.begin() + (paired ? std::min<size_t>(2, valid_goals.size()) : 0));
      if (!history.blocked.empty() && quick_path(near, BendPass::Guided))
        return result;
      if (!attempt && valid_goals.size() > 4 &&
          quick_path(JointPath(valid_goals.begin() + 4,
                               valid_goals.begin() + std::min<size_t>(8, valid_goals.size()))))
        return result;
      if (paired && quick_path(near, BendPass::Adaptive))
        return result;
      if (!history.blocked.empty() && quick_path(near, BendPass::Interval))
        return result;
      if (c2_only)
        return result;
      if (direct_only && primary_solve && attempt == 0 && group.seeds > 1 &&
          payloads_.empty() && valid_goals.size() > static_cast<size_t>(group.seeds)) {
        std::vector<float> distinct;
        JointPath extra;
        if (valid_goals.size() > 12 && group.seeds <= 12) valid_goals.resize(12);
        const auto extra_batch = [&] {
          const auto extra_started = Clock::now();
          ik.seed_positions = nullptr;
          ik.seed_offset = next_seed_batch++ * group.ik_seeds;
          group.ik->solve(ik);
          const auto extra_flags = group.ik_success.host(group.ik_seeds);
          const auto extra_solutions = group.ik_solution.host(group.ik_seeds * group.dof);
          result.timing.ik_ms += elapsed_ms(extra_started);
          screen(extra_flags, extra_solutions);
        };
        if (!world_points_.empty()) {
          const auto limit = valid_goals.size() + 4;
          extra_batch();
          // Keep one independent elbow branch before the ranking cap discards it.
          const auto second = std::find_if(valid_goals.begin(), valid_goals.end(), [&](const auto &q) {
            return branch.proximal_span(valid_goals.front(), q) > ik_proximal_jump_rad;
          });
          if (second != valid_goals.end()) distinct = *second;
          if (valid_goals.size() > limit) {
            extra.assign(valid_goals.begin() + limit, valid_goals.end());
            valid_goals.resize(limit);
          }
        }
        const auto check_started = Clock::now();
        // Chord checks are for ranking only. OPT and final validation still use the full scene.
        const auto rank = [&] {
          const size_t steps = std::min<size_t>(11, group.capacity / valid_goals.size());
          JointPath chord;
          chord.reserve(steps * valid_goals.size());
          for (const auto &q : valid_goals) {
            for (size_t k = 1; k <= steps; ++k) {
              auto &row = chord.emplace_back(group.dof);
              for (int j = 0; j < group.dof; ++j)
                row[j] = current[j] + (q[j] - current[j]) * (static_cast<float>(k) / (steps + 1));
            }
          }
          const auto violations = configuration_violations(group, chord);
          std::vector<GoalScore> scores;
          scores.reserve(valid_goals.size());
          for (size_t i = 0; i < valid_goals.size(); ++i) {
            const auto begin = violations.begin() + i * steps;
            const auto blocked = std::count(begin, begin + steps, uint8_t{1});
            double travel;
            const double peak = motion_bound(group.limits, current, valid_goals[i], travel);
            const double wrist = branch.wrist_travel(current, valid_goals[i]);
            minimum_time = std::min(minimum_time, peak / settings.velocity_scale);
            const double route = .025 * blocked + (blocked > 1 ? .55 : 0.);
            scores.push_back({i, peak + .125 * travel + .225 * wrist + route, travel,
                              steps ? double(blocked) / steps : 0.});
          }
          std::stable_sort(scores.begin(), scores.end(), [](const auto &a, const auto &b) {
            return a.cost < b.cost;
          });
          return scores;
        };
        const auto scores = rank();
        const auto &best = scores.front();
        const size_t keep = group.seeds;
        JointPath selected(valid_goals.begin(), valid_goals.begin() + keep);
        if (best.index >= keep) selected.back() = valid_goals[best.index];
        if (!distinct.empty() &&
            branch.proximal_span(selected.front(), selected.back()) < ik_proximal_jump_rad &&
            branch.proximal_span(current, selected.back()) > ik_proximal_jump_rad)
          selected.front() = distinct;
        // Preserve the nearest solution, but do not spend a second slot on
        // almost the same obstructed chord when a clearer branch is available.
        if (keep > 1 && same_branch(selected.front(), selected.back())) {
          const auto original = std::find_if(scores.begin(), scores.end(),
              [&](const GoalScore &s) { return valid_goals[s.index] == selected.back(); });
          if (original != scores.end() && original->obstruction > 0.) {
            for (const auto &s : scores) {
              if (s.obstruction < original->obstruction &&
                  !similar_goal(selected, valid_goals[s.index])) {
                selected.back() = valid_goals[s.index];
                break;
              }
            }
          }
        }
        // Keep a distinct screened endpoint for a detour challenge, regardless
        // of whether the collision geometry came from a cloud or a model.
        for (const auto &score : scores) {
          const auto &q = valid_goals[score.index];
          if (similar_goal(selected, q) || similar_goal(alternative, q)) continue;
          alternative.push_back(q);
          if (alternative.size() == keep) break;
        }
        result.timing.check_ms += elapsed_ms(check_started);
        // If most samples are blocked, compare two more IK batches before
        // committing to costly local repair of the same elbow branch.
        if (!world_points_.empty() && group.name != "both_arms" && best.obstruction >= .5) {
          valid_goals.insert(valid_goals.end(), extra.begin(), extra.end());
          extra_batch();
          extra_batch();
          const auto started = Clock::now();
          std::vector<std::pair<double, size_t>> candidates;
          for (const auto &entry : rank()) {
            if (entry.travel <= 1.05 * best.travel && entry.obstruction <= .5 * best.obstruction)
              candidates.emplace_back(entry.cost + entry.obstruction, entry.index);
          }
          std::sort(candidates.begin(), candidates.end());
          for (size_t i = 0; i < std::min(keep, candidates.size()); ++i)
            selected[i] = valid_goals[candidates[i].second];
          // Try the remaining screened branch before drawing another IK batch.
          for (size_t i = keep; i < std::min(2 * keep, candidates.size()); ++i)
            reserve_goals.push_back(valid_goals[candidates[i].second]);
          result.timing.check_ms += elapsed_ms(started);
        }
        valid_goals = std::move(selected);
      }
      if (valid_goals.size() > static_cast<size_t>(group.seeds))
        valid_goals.resize(group.seeds);
      RCLCPP_DEBUG(logger, "【OPT 逆解】group=%s ｜ IK 候选 %zu ｜ 终点检查 %d ｜ 通过并使用 %zu",
                   group.name.c_str(), stats.passed, stats.checked, valid_goals.size());
      if (valid_goals.empty()) {
        if (!stats.first_wrist_failure.empty()) {
          reject("无可用逆解候选：" + stats.first_wrist_failure +
                 (stats.first_collision.empty() ? "" : "；其他候选目标碰撞：" + stats.first_collision));
        } else if (stats.passed && !stats.first_collision.empty()) {
          reject("已算出目标关节角，但所有候选都在目标处发生碰撞。第一处碰撞为 " +
                 stats.first_collision + "。");
        } else if (stats.passed) {
          RCLCPP_DEBUG(logger, "【OPT 逆解】本组初值没有产生新的可用关节构型。");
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
    if (pose && direct_only && primary_solve && attempt == 0 && !guide && payloads_.empty() &&
        validation == CandidateValidation::MeshAlongPath && !wrists.empty() && !upright_preference_active) {
      // Check the selected IK branch without spending an OPT attempt.
      const auto begin = Clock::now();
      std::vector<uint8_t> hits;
      auto path = direct_arm_motion(group, state, current, valid_goals.front(), true, hits);
      result.timing.check_ms += elapsed_ms(begin);
      if (!path.points.empty()) {
        result.timing.attempts = 0;
        result.success = true;
        result.trajectory = std::move(path);
        result.message = "C2 direct";
        RCLCPP_INFO(logger, "C2 direct accepted group=%s", group.name.c_str());
        return result;
      }
    }
    if (upright_preference_active && pose && upright_direct_solves == 0)
      upright_direct_goals = valid_goals;
    if (pose && direct_only && !retry_without_upright)
      tried_pose_goals.insert(tried_pose_goals.end(), valid_goals.begin(), valid_goals.end());
    bool clearance_available = false;
    if (retry_without_upright) {
      group.planner->set_tool_upright(std::vector<float>(group.tools, 0.F),
                                      std::vector<float>(group.tools, 1.F));
      failed_direct_goals.clear();
      RCLCPP_INFO(logger, "【OPT · 竖直偏好】group=%s ｜ 取消偏好后重试直解 ｜ 上次失败：%s",
                  group.name.c_str(), last_failure.c_str());
      if (primary_solve && direct_only && !pose && payloads_.empty() && group.batch_ik &&
          (group.name == "both_arms" || robot_.profile.tools.count(group.name)) && mesh_along_path) {
        // Reuse the same fixed endpoints and scene. No segment is dispatched
        // until the complete trajectory has passed validation.
        auto route = plan_joint_return(group, state, current, valid_goals.front());
        result.timing += route.timing;
        if (route.success) {
          --result.timing.attempts;  // No ordinary second attempt was needed.
          route.timing = result.timing;
          return route;
        }
        // A separate clearance solve is still available. Avoid spending
        // another full repair cycle on the same rejected joint chord.
        clearance_available = route.timing.attempts > 0 && group.name != "both_arms";
        group.start.upload(current);
      }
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
    const bool more_branches = (pose && attempt + 1 < attempt_limit &&
                                (!reserve_goals.empty() || world_points_.empty() || attempt > 0)) ||
                               (!primary_solve && goals.size() > 1) ||
                               clearance_available || guide || validation == CandidateValidation::ReturnSegment ||
                               (!pose && upright_preference_active && attempt == 0 && attempts > 1);
    if (direct_only && !group.probes.empty() && ((primary_solve && (pose || attempt == 0)) || more_branches)) {
      group.planner->plan_with_seed_proposal(request, [&] {
        if (guide) return *guide;
        return link_seed(group, state, current, packed);
      }, more_branches);
    } else {
      group.planner->plan_optimized(request, /*reset_rrt_samples=*/attempt == 0 || !request.allow_rrt);
    }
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
    const auto capture_rrt_paths = [&] {
      if (rrt_calls == 0 || group.planner->last_rrt_diagnostics().paths_found == 0) return;
      for (auto &path : group.planner->last_rrt_paths()) {
        if (rrt_paths.size() >= 8) break;
        if (path.size() < 2 || path.size() > 128 ||
            std::any_of(path.begin(), path.end(), [&](const auto &q) {
              return q.size() != current.size() ||
                     std::any_of(q.begin(), q.end(), [](float v) { return !std::isfinite(v); });
            }) || joint_distance(path.front(), current) > 1e-4) continue;
        const auto target = std::find_if(valid_goals.begin(), valid_goals.end(), [&](const auto &q) {
          return joint_distance(path.back(), q) <= 1e-4;
        });
        if (target == valid_goals.end()) continue;
        path.front() = current;
        path.back() = *target;
        if (std::find(rrt_paths.begin(), rrt_paths.end(), path) == rrt_paths.end())
          rrt_paths.push_back(std::move(path));
      }
    };
    const double rrt_ms = group.planner->last_rrt_time() * 1000.;
    result.timing.graph_ms += rrt_ms;
    result.timing.trajopt_ms += std::max(0., total - rrt_ms);
    if (!success) {
      capture_rrt_paths();
      if (primary_solve && prm_goal.empty()) prm_goal = valid_goals.front();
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
      capture_rrt_paths();
      reject(std::string(rrt_calls > 0 ? "RRT 找到了轨迹" : "直接优化找到了轨迹") +
             "，但在终点发现 " + check->first + " 与 " + check->second + " 发生碰撞。");
      continue;
    }
    if (validation == CandidateValidation::MeshAlongPath || validation == CandidateValidation::MeshEndpoints) {
      const auto check_started = Clock::now();
      const auto limits = dynamic_limits(group.name);
      try {
        if (trajectory_needs_retiming(candidate, group.names, limits))
          candidate = blend_trajectories({std::move(candidate)}, group.names, limits, {false}).trajectory;
        validate(group.name, state, candidate, true, std::nullopt, mesh_along_path);
      } catch (const TrajectoryCandidateRejected &error) {
        capture_rrt_paths();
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
      std::string wrist_failure;
      for (const auto &point : candidate.points) {
        wrist_failure = wrist_coupling_failure(wrists, point.positions);
        if (!wrist_failure.empty()) {
          wrist_failure += " | knot time=" + std::to_string(seconds(point.time_from_start)) + " s";
          break;
        }
      }
      bool dense_ok = wrist_failure.empty();
      for (int i = 0; i < dense_count && dense_ok; ++i) {
        const double t = end * i / (dense_count - 1);
        const auto &value = sampler.sample(t);
        wrist_failure = wrist_coupling_failure(wrists, value.position);
        if (!wrist_failure.empty()) {
          wrist_failure += " | time=" + std::to_string(t) + " s";
          dense_ok = false;
          break;
        }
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
        capture_rrt_paths();
        reject(wrist_failure.empty() ? "0.005 s 稠密 GPU 验收未通过（点间插值擦碰碰撞球）。"
                                     : wrist_failure);
        if (!skip_direct) failed_direct_goals = std::move(packed);
        if (primary_solve && prm_goal.empty()) prm_goal = valid_goals.front();
        RCLCPP_WARN(logger, "【OPT · 稠密验收】group=%s ｜ 尝试=%d ｜ %s",
                    group.name.c_str(), attempt + 1, last_failure.c_str());
        continue;
      }
    }
    // A second dense collision solve can cost as much as the first. For
    // sensed geometry, require actual backtracking as well as a slow path.
    if (!alternative.empty() && seconds(candidate.points.back().time_from_start) > 1.45 * minimum_time &&
        (world_points_.empty() || backtracks(candidate, robot_))) {
      // 长路径只追加一批不同构型，要求通过同一验收且在运动时长和行程上有实质改善。
      auto second = solve(group, state, alternative, 1, false, false, false,
                          CandidateValidation::MeshAlongPath, false);
      result.timing += second.timing;
      if (second.success) {
        const double t = seconds(candidate.points.back().time_from_start);
        const double dt = seconds(second.trajectory.points.back().time_from_start);
        const double q = joint_travel(candidate);
        const double dq = joint_travel(second.trajectory);
        if (improves_motion(t, q, dt, dq)) {
          RCLCPP_INFO(logger, "【OPT · 逆解择优】%s ｜ %.3f → %.3f s ｜ %.3f → %.3f rad",
                      group.name.c_str(), t, dt, q, dq);
          candidate = std::move(second.trajectory);
        }
      }
    }
    result.trajectory = std::move(candidate);
    result.success = true;
    result.message = "planning success";
    return result;
  }
  if (!primary_solve) {
    result.message = last_failure;
    return result;
  }
  result.message = "轨迹规划共尝试 " + std::to_string(result.timing.attempts) + " 次。"
                   "最后一次尝试的结果是" + last_failure;
  if ((upright_preference_active && upright_direct_solves < 2) ||
      (prm_goal.empty() && rrt_paths.empty()) ||
      (settings.graph != "prm" && total_rrt_calls == 0))
    return result;

  RCLCPP_INFO(logger, "【OPT · 回退】%s ｜ 改用 PRM 搜索路径 ｜ %s",
              pose ? "位姿规划" : "关节规划", last_failure.c_str());
  const auto before_prm = Clock::now();
  PlanResult fallback;
  try {
    fallback = plan_prm(group, state, prm_goal.empty() ? rrt_paths.front().back() : prm_goal, rrt_paths);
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

// Keep the dominant bends of an existing OPT solution. Never shortcut across
// a contact or a workflow seam: this is called for one free motion only.
static JointPath c2_anchors(const Trajectory &path) {
  const auto &points = path.points;
  const auto at = [&](size_t k) {
    return Eigen::Map<const Eigen::VectorXd>(points[k].positions.data(), path.joint_names.size());
  };
  const auto a = at(0);
  const Eigen::VectorXd d = at(points.size() - 1) - a;
  const double square = d.squaredNorm();
  if (square < 1.e-10) return {};
  double error = 1.e-10;
  size_t split = 0;
  for (size_t i = 1; i + 1 < points.size(); ++i) {
    const Eigen::VectorXd x = at(i) - a;
    const auto u = std::clamp(x.dot(d) / square, 0., 1.);
    const double e = (x - u * d).squaredNorm();
    if (e > error) { error = e; split = i; }
  }
  if (!split) return {};
  JointPath anchors;
  for (auto i : {size_t(0), split, points.size() - 1})
    anchors.emplace_back(points[i].positions.begin(), points[i].positions.end());
  return anchors;
}

void NativePlanner::shorten_arm_motion(Group &group, const JointMap &state, PlanResult &result) {
  const auto &name = group.name;
  const auto begun = Clock::now();
  const auto limits = dynamic_limits(name);
  const auto &timing = result.timing;
  const double spent = timing.ik_ms + timing.trajopt_ms + timing.check_ms;
  // Admit the polishing batch once. Rechecking the clock between successful
  // cuts made identical inputs alternate between one and two shortcuts.
  // Reserve time for dispatch and bound the expensive full-path checks.
  constexpr double admission_ms = 420.;
  // A loaded return can overlap the already submitted approach. Give a
  // confirmed detour a fixed validation budget independent of elapsed time.
  const bool carry = name == "both_arms" && !payloads_.empty();
  if (!carry && spent >= admission_ms) return;
  const int passes = carry ? 4 : 2;
  int validations_left = passes;
  for (int pass = 0; pass < passes && validations_left; ++pass) {
    const auto &input = result.trajectory;
    const double travel = joint_travel(input);
    const auto cuts = shortcuts(input, limits);
    JointPath samples;
    constexpr size_t steps = 32;
    for (const auto &cut : cuts) {
      if (samples.size() + steps > static_cast<size_t>(group.capacity)) break;
      const auto curve = bridge(input, cut);
      TrajectorySampler sampler(curve);
      for (size_t k = 1; k <= steps; ++k) {
        const auto &q = sampler.sample(cut.dt * k / (steps + 1)).position;
        samples.emplace_back(q.data(), q.data() + q.size());
      }
    }
    const auto bad = configuration_violations(group, samples);
    bool changed = false;
    for (size_t i = 0; i < samples.size() / steps && validations_left; ++i) {
      const auto first = bad.begin() + i * steps;
      if (std::any_of(first, first + steps, [](auto v) { return v != 0; })) continue;
      auto path = splice(input, cuts[i]);
      if (joint_travel(path) > travel ||
          !keeps_posture(robot_, state, input, path, cuts[i], settings.orientation_tolerance)) continue;
      --validations_left;
      try {
        validate(name, state, path, true, std::nullopt, true);
      } catch (const TrajectoryCandidateRejected &) {
        continue;
      }
      RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"),
                   "【OPT · 局部优化】%s ｜ %.3f → %.3f s ｜ %.3f → %.3f rad", name.c_str(),
                   seconds(input.points.back().time_from_start), seconds(path.points.back().time_from_start),
                   travel, joint_travel(path));
      result.trajectory = std::move(path);
      changed = true;
      break;
    }
    if (!changed) break;
  }
  // Compare with the incumbent after local cuts. A shorter corner is only
  // useful when its timing and posture still improve on the incumbent.
  {
    const auto &original = result.trajectory;
    const double budget = seconds(original.points.back().time_from_start);
    const auto anchors = c2_anchors(original);
    const double length = joint_travel(original);
    for (const double scale : {1., .5, .25}) {
      if (anchors.empty()) break;
      try {
        auto c2 = detail::blend_c2_path(anchors, group.names, limits, settings.dt, budget, scale);
        if (c2.points.empty()) break;
        if (joint_travel(c2) > length) break;
        std::vector<float> probe;
        const size_t steps = std::min(size_t(32), c2.points.size() - 1);
        probe.reserve(steps * group.dof);
        for (size_t i = 1; i < steps; ++i) {
          const auto &q = c2.points[i * (c2.points.size() - 1) / steps].positions;
          probe.insert(probe.end(), q.begin(), q.end());
        }
        const auto hits = gpu_violations(group, probe.data(), steps - 1, true);
        if (std::any_of(hits.begin(), hits.end(), [](uint8_t x) { return x != 0; })) continue;
        if (!keeps_posture(robot_, state, original, c2, {}, settings.orientation_tolerance, true)) continue;
        validate(name, state, c2, true, std::nullopt, true);
        RCLCPP_INFO(rclcpp::get_logger("curobo_motion_planning_node"),
                    "C2 blend accepted group=%s scale=%.2f time=%.3f -> %.3f", name.c_str(),
                    scale, budget, seconds(c2.points.back().time_from_start));
        result.trajectory = std::move(c2);
        break;
      } catch (const TrajectoryCandidateRejected &error) {
        RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"), "C2 blend rejected: %s", error.what());
      }
    }
  }
  result.timing.trajopt_ms += elapsed_ms(begun);
}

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
  if (const auto failure = wrist_coupling_failure(
          wrist_coupling_columns(group.names, robot_.profile.groups), target); !failure.empty()) {
    result.message = "目标 " + failure;
    return result;
  }
  const auto check = robot_.check(final, name, true, false, payloads_);
  if (check) {
    result.message = "到达目标时，" + check->first + " 会与 " + check->second + " 发生碰撞。";
    return result;
  }
  // Use the same GPU test as dense dispatch validation. A different interior
  // seed cannot repair a collision at a prescribed joint endpoint.
  double endpoint_ms = 0.;
  if (mesh_along_path && settings.graph == "none") {
    const auto begin = Clock::now();
    const auto start = positions(group, state);
    std::vector<uint8_t> invalid;
    if (payloads_.empty() && attempts > 0 && (name == "both_arms" || robot_.profile.tools.count(name))) {
      auto direct = direct_arm_motion(group, state, start, goal, false, invalid);
      if (!direct.points.empty()) {
        result.success = true;
        result.trajectory = std::move(direct);
        result.message = "C2 direct";
        result.timing.check_ms = elapsed_ms(begin);
        RCLCPP_INFO(rclcpp::get_logger("curobo_motion_planning_node"), "C2 direct accepted group=%s", name.c_str());
        return result;
      }
    }
    if (invalid.empty()) invalid = gpu_violations(group, {start, goal}, true);
    if (invalid.front() || invalid.back()) {
      result.message = std::string(invalid[0] ? "固定起点未通过碰撞验收：" : "固定终点未通过碰撞验收：") +
                       configuration_failure_detail(group, state, invalid[0] ? start : goal);
      result.timing.check_ms = elapsed_ms(begin);
      return result;
    }
    endpoint_ms = elapsed_ms(begin);
  }
  std::map<std::string, Transform> target_poses;
  for (const auto &side : {"left_arm", "right_arm"})
    if (name == "both_arms" || name == side)
      target_poses[robot_.profile.tools.at(side)] = robot_.tool(final, side);
  const bool upright_preference_active =
      fill_targets(group, state, target_poses, UprightMode::Preferred);
  const auto validation = mesh_along_path ? CandidateValidation::MeshAlongPath
                                          : CandidateValidation::MeshEndpoints;
  result = solve(group, state, {goal}, attempts, false, true, false, validation, upright_preference_active);
  result.timing.check_ms += endpoint_ms;
  if (result.success && result.timing.attempts == 1 && payloads_.empty() &&
      (name == "both_arms" || robot_.profile.tools.count(name)) && group.batch_ik &&
      mesh_along_path && attempts > 1 && settings.graph == "none") {
    const auto start = positions(group, state);
    double chord;
    const auto lower = motion_bound(group.limits, start, goal, chord) / settings.velocity_scale;
    const double duration = seconds(result.trajectory.points.back().time_from_start);
    const double length = joint_travel(result.trajectory);
    // Only challenge an unusually long detour. The incumbent stays valid
    // if there is no shorter, fully checked alternative.
    if (lower > 0. && duration > 2. * lower && length > joint_detour_ratio * chord) {
      auto better = plan_joint_return(group, state, start, goal);
      result.timing += better.timing;
      if (better.success && improves_motion(duration, length,
              seconds(better.trajectory.points.back().time_from_start), joint_travel(better.trajectory)))
        result.trajectory = std::move(better.trajectory);
    }
  }
  const auto held = std::find_if(payloads_.begin(), payloads_.end(), [&](const auto &object) {
    return object.group == name;
  });
  const auto carry_validation = CandidateValidation::MeshAlongPath;
  if (!result.success && settings.graph == "none" &&
      (mesh_along_path || held != payloads_.end() || name == "both_arms")) {
    const auto start = positions(group, state);
    const auto invalid = configuration_violations(group, {start, goal});
    if (invalid[0] || invalid[1]) {
      const auto index = invalid[0] ? 0 : 1;
      const auto detail = configuration_failure_detail(group, state, index == 0 ? start : goal);
      result.message += (index == 0 ? " 固定起点未通过碰撞验收：" : " 固定终点未通过碰撞验收：") + detail;
    } else {
      try_clearance_opt(group, state, target_poses, goal, true, result);
      if (!result.success && name == "both_arms") try_paired_opt(state, target, {}, true, result);
    }
  }
  if (result.success && name == "both_arms" && !payloads_.empty() && mesh_along_path &&
      settings.graph == "none" && result.timing.attempts > 1 && backtracks(result.trajectory, robot_))
  {
    auto shorter = result;
    shorten_arm_motion(group, state, shorter);
    result.timing = shorter.timing;
    if (seconds(shorter.trajectory.points.back().time_from_start) <
        seconds(result.trajectory.points.back().time_from_start)) {
      const auto frames = robot_.forward(state);
      const bool improves = std::all_of(payloads_.begin(), payloads_.end(), [&](const auto &load) {
        const auto &tool = frames.at(robot_.profile.tools.at(load.group));
        const double sign = std::copysign(1., (tool.linear() * load.in_tool.linear())(2, 2));
        const auto before = carry_geometry(robot_, state, result.trajectory, load, sign);
        const auto after = carry_geometry(robot_, state, shorter.trajectory, load, sign);
        return after.length_m <= before.length_m + 1e-5 &&
               after.peak_tilt_rad <= before.peak_tilt_rad + 1e-5;
      });
      if (improves) result.trajectory = std::move(shorter.trajectory);
    }
  }
  if (result.success && upright_preference_active && held != payloads_.end()) {
    const auto start_tool = robot_.tool(state, name);
    const auto goal_tool = target_poses.at(robot_.profile.tools.at(name));
    const double tool_sign = std::copysign(1., start_tool.linear()(2, 2));
    const double level = std::min(tool_sign * start_tool.linear()(2, 2),
                                  tool_sign * goal_tool.linear()(2, 2));
    const Eigen::Vector3d local_normal = held->in_tool.linear().col(2);
    const double start_z = (start_tool.linear() * local_normal).z();
    const double goal_z = (goal_tool.linear() * local_normal).z();
    const double payload_sign = std::copysign(1., start_z);
    const double payload_level = std::min(payload_sign * start_z, payload_sign * goal_z);
    if (level >= 0.9 && payload_level >= 0.9) {
      const auto geometry_start = Clock::now();
      const double chord = (goal_tool.translation() - start_tool.translation()).norm();
      const double endpoint_tilt = std::acos(std::min(1., payload_level));
      const auto cost = [&](const CarryGeometry &geometry) {
        return std::max(0., geometry.length_m - chord) +
               0.5 * held->size.norm() * std::max(0., geometry.peak_tilt_rad - endpoint_tilt);
      };
      const auto incumbent = carry_geometry(robot_, state, result.trajectory, *held, payload_sign);
      const double original = cost(incumbent);
      result.timing.check_ms += elapsed_ms(geometry_start);
      if (original > .5 * chord && fill_targets(group, state, target_poses, UprightMode::Relaxed)) {
        auto challenger = solve(group, state, {goal}, 1, false, false, false, carry_validation, true);
        fill_targets(group, state, target_poses, UprightMode::Preferred);
        result.timing += challenger.timing;
        if (challenger.success) {
          const auto checked = Clock::now();
          const auto geometry = carry_geometry(robot_, state, challenger.trajectory, *held, payload_sign);
          result.timing.check_ms += elapsed_ms(checked);
          if (geometry.length_m < incumbent.length_m && cost(geometry) < original &&
              improves_motion(seconds(result.trajectory.points.back().time_from_start), original,
                              seconds(challenger.trajectory.points.back().time_from_start), cost(geometry))) {
            result.trajectory = std::move(challenger.trajectory);
            RCLCPP_INFO(rclcpp::get_logger("curobo_motion_planning_node"),
                        "【OPT · 持件轨迹优化】%s ｜ TCP %.3f → %.3f m ｜ 峰值倾斜 %.1f → %.1f°",
                        name.c_str(), incumbent.length_m, geometry.length_m,
                        incumbent.peak_tilt_rad * 180. / M_PI, geometry.peak_tilt_rad * 180. / M_PI);
          }
        }
      }
    }
  }
  if (result.success && result.timing.attempts > 0 && payloads_.empty() && mesh_along_path && settings.graph == "none" &&
      (name == "both_arms" || robot_.profile.tools.count(name)) && attempts > 1)
    shorten_arm_motion(group, state, result);
  return result;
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
  if (payloads_.empty() && (validate_for_dispatch || prefer_tool_upright)) {
    if (const auto collision = robot_.check(state, "both_arms", true, false, {})) {
      PlanResult failure;
      failure.message = "固定起点未通过双臂 FCL 检查：" + collision->message();
      return failure;
    }
  }
  Timing passage_timing;
  const auto finish = [&](PlanResult plan) {
    if (plan.success && payloads_.empty() && settings.graph == "none" && attempts > 1 &&
        (validate_for_dispatch || prefer_tool_upright) &&
        (name == "both_arms" || robot_.profile.tools.count(name)) && backtracks(plan.trajectory, robot_))
      shorten_arm_motion(group, state, plan);
    return plan;
  };
  const bool can_try_passage = settings.graph == "none" && payloads_.empty() &&
      (static_boxes_.size() >= 4 || !probe_voxels_.empty()) &&
      validate_for_dispatch && attempts > 1 && robot_.profile.tools.count(name) &&
      targets.size() == 1 && targets.count(robot_.profile.tools.at(name));
  // A raw mesh or ESDF can show a rim without side walls (e.g. open
  // shelving). Preserve a successful direct solution in that case.
  if (can_try_passage && !world_) {
    auto entry = plan_passage_entry(group, state, targets.begin()->second, prefer_tool_upright);
    if (entry.success) return finish(std::move(entry));
    passage_timing = entry.timing;
    synchronize(name, state);
  }
  const bool upright_preference_active = fill_targets(group, state, targets,
      prefer_tool_upright ? UprightMode::Preferred : UprightMode::Automatic);
  const auto validation = (validate_for_dispatch || prefer_tool_upright)
                              ? CandidateValidation::MeshAlongPath : CandidateValidation::DenseGpu;
  // Re-seeding IK cannot move a rigid tool link at an exact tool pose.
  const auto proposal = settings.graph == "none" && payloads_.empty()
                            ? clearance_ik_targets(group, state, targets)
                            : std::map<std::string, Transform>{};
  auto result = solve(group, state, {}, proposal.empty() ? attempts : 1, true, proposal.empty(),
                      rrt_on_first_attempt, validation, upright_preference_active);
  result.timing += passage_timing;
  if (!result.success && settings.graph == "none" && !targets.empty()) {
    const auto start = positions(group, state);
    if (configuration_violations(group, {start}).front()) {
      result.message += " 固定起点未通过碰撞验收：" + configuration_failure_detail(group, state, start);
      return result;
    }
    if (can_try_passage && world_) {
      auto entry = plan_passage_entry(group, state, targets.begin()->second, prefer_tool_upright);
      entry.timing += result.timing;
      if (entry.success) return finish(std::move(entry));
      result.timing = entry.timing;
      synchronize(name, state);
      fill_targets(group, state, targets,
                   prefer_tool_upright ? UprightMode::Preferred : UprightMode::Automatic);
    }
    if (!proposal.empty()) {
      const bool paired = name == "both_arms" && targets.size() == 2;
      const auto mode = prefer_tool_upright ? UprightMode::Preferred : UprightMode::Automatic;
      // The clearance offset is only an IK proposal. Validate the end against
      // the original request even when the fast path passes all collision tests.
      const auto try_proposal = [&](bool quick) {
        const bool upright = fill_targets(group, state, proposal, mode);
        auto trial = solve(group, state, {}, quick ? 1 : attempts, true, false, false,
                           CandidateValidation::MeshAlongPath, upright, nullptr, quick);
        fill_targets(group, state, targets, mode);
        result.timing += trial.timing;
        if (!trial.success) return false;
        auto end = state;
        for (int j = 0; j < group.dof; ++j)
          end[group.names[j]] = trial.trajectory.points.back().positions[j];
        const auto actual = robot_.forward(end);
        const bool within = std::all_of(targets.begin(), targets.end(), [&](const auto &item) {
          const auto &pose = actual.at(item.first);
          return (pose.translation() - item.second.translation()).norm() <= settings.position_tolerance &&
                 Eigen::Quaterniond(pose.linear()).angularDistance(Eigen::Quaterniond(item.second.linear())) <=
                     settings.orientation_tolerance;
        });
        if (!within) return false;
        trial.timing = result.timing;
        result = std::move(trial);
        return true;
      };
      if (paired) {
        if (upright_preference_active && !world_points_.empty() && try_proposal(true))
          return finish(std::move(result));
        try_paired_opt(state, {}, targets, prefer_tool_upright, result);
        if (result.success) return finish(std::move(result));
      }
      if (try_proposal(false)) return finish(std::move(result));
    } else if (result.timing.trajopt_ms > 0.) {
      try_clearance_opt(group, state, targets, {}, prefer_tool_upright, result);
    }
    if (!result.success && name == "both_arms" && (proposal.empty() || targets.size() != 2))
      try_paired_opt(state, {}, targets, prefer_tool_upright, result);
  }
  return finish(std::move(result));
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
  validate(name, state, result.trajectory, true, std::nullopt, /*mesh_along_path=*/true);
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
  const auto violations = gpu_violations(group, samples, environment);
  const auto first = std::find_if(violations.begin(), violations.end(), [](uint8_t v) { return v != 0; });
  if (first == violations.end()) return true;
  if (first_violation) *first_violation = std::distance(violations.begin(), first);
  return false;
}

std::vector<uint8_t> NativePlanner::gpu_violations(
    Group &group, const std::vector<std::vector<float>> &samples, bool environment) {
  if (samples.empty()) return {};
  if (samples.size() > static_cast<size_t>(group.capacity))
    throw std::runtime_error("validation sample capacity exceeded");
  std::vector<float> positions;
  positions.reserve(samples.size() * group.dof);
  for (const auto &sample : samples)
    positions.insert(positions.end(), sample.begin(), sample.end());
  if (positions.size() != samples.size() * group.dof)
    throw std::invalid_argument("invalid validation sample shape");
  return gpu_violations(group, positions.data(), static_cast<int>(samples.size()), environment);
}

std::vector<uint8_t> NativePlanner::gpu_violations(
    Group &group, const float *rows, int count, bool environment) {
  check_cuda(cudaMemcpy(group.validate_position.get(), rows,
                        count * group.dof * sizeof(float), cudaMemcpyHostToDevice));
  if (environment)
    group.planner->validate_configurations(group.validate_position.get(), count,
                                           group.configuration_feasible.get());
  else
    group.planner->validate_configurations_self_only(group.validate_position.get(), count,
                                                     group.configuration_feasible.get());
  return group.configuration_feasible.host(count);
}
// 合并后的轨迹再查一遍限位和碰撞，接触段可以跳过环境。
void NativePlanner::validate(const std::string &name, const JointMap &state,
                             const Trajectory &trajectory, bool collision,
                             std::optional<double> velocity_scale, bool mesh_along_path,
                             const Payloads &grasp_targets, bool environment, bool check_static_geometry) {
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
  auto wrists = wrist_coupling_columns(group.names, robot_.profile.groups);
  for (auto &wrist : wrists) {
    wrist.j6 = columns[wrist.j6];
    wrist.j7 = columns[wrist.j7];
  }
  for (const auto &point : trajectory.points) {
    if (const auto failure = wrist_coupling_failure(wrists, point.positions); !failure.empty())
      throw TrajectoryCandidateRejected(failure + " | knot time=" +
                                        std::to_string(seconds(point.time_from_start)) + " s");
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
  const double sample_period = mesh_along_path ? .002 : .005;
  const int count = std::max(2, static_cast<int>(std::ceil(end / sample_period)) + 1);
  TrajectorySampler sampler(trajectory);
  std::vector<double> fcl_times;
  std::vector<double> fcl_positions;
  if (collision) {
    const size_t expected = mesh_along_path ? static_cast<size_t>(count) : 2u;
    samples.reserve(count * columns.size());
    fcl_times.reserve(expected);
    fcl_positions.reserve(expected * fcl_columns.size());
  }
  const size_t fcl_stride = fcl_columns.size();
  for (int i = 0; i < count; ++i) {
    const double sample_time = end * i / (count - 1);
    const auto &value = sampler.sample(sample_time);
    if (const auto failure = wrist_coupling_failure(wrists, value.position); !failure.empty())
      throw TrajectoryCandidateRejected(failure + " | time=" + std::to_string(sample_time) + " s");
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
  }
  if (!collision) return;
  // Both validators read immutable samples. Join before using the robot for
  // diagnostics, and require both results before releasing the trajectory.
  auto geometry = std::async(mesh_along_path ? std::launch::async : std::launch::deferred, [&] {
    return robot_.check_batch(state, fcl_joints, fcl_positions, name, environment,
                              false, payloads_, grasp_targets, check_static_geometry);
  });
  const auto stride = columns.size();
  for (int batch_start = 0; batch_start < count; batch_start += group.capacity) {
    const int n = std::min(group.capacity, count - batch_start);
    const auto begin = samples.data() + batch_start * stride;
    const auto flags = gpu_violations(group, begin, n, environment);
    const auto violation = std::find_if(flags.begin(), flags.end(), [](uint8_t flag) { return flag != 0; });
    if (violation != flags.end()) {
      geometry.get();
      const size_t first = violation - flags.begin();
      const double sample_time = end * (batch_start + n - 1) / (count - 1);
      std::ostringstream detail;
      detail << std::fixed << std::setprecision(6)
             << "GPU collision or joint-limit validation failed | interval=["
             << end * batch_start / (count - 1) << ", " << sample_time << "] s";
      try {
        const std::vector<float> failed(begin + first * stride, begin + (first + 1) * stride);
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
  }
  if (const auto hit = geometry.get()) {
    throw TrajectoryCandidateRejected(
        "FCL trajectory collision | time=" + std::to_string(fcl_times[hit->sample_index]) +
        " s | " + hit->collision.message());
  }
}
// 重复一次小位移规划。第一次捕获 CUDA graph，之后只是重放。
void NativePlanner::warmup(const std::string &name, int iterations) {
  // A dual-only caller may still enter paired OPT on its first difficult pose.
  if (name == "both_arms" && settings.graph == "none" && iterations > 0 &&
      missing_paired_group().empty()) {
    for (const auto *side : {"left_arm", "right_arm"}) {
      if (groups_.count(side)) continue;
      const auto start = Clock::now();
      warmup(side, iterations);
      RCLCPP_INFO(rclcpp::get_logger("curobo_motion_planning_node"),
                  "OPT paired warmup %s total=%.2f ms", side, elapsed_ms(start));
    }
  }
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

}  // namespace curobo_ros_cpp
