// SPDX-License-Identifier: Apache-2.0
// 按时间采样轨迹，拼接路段，展开关节并叠加夹爪动作。
#include "trajectory_data.hpp"

namespace curobo_ros_cpp {

namespace {
void segment_coefficients(const trajectory_msgs::msg::JointTrajectoryPoint &first,
                          const trajectory_msgs::msg::JointTrajectoryPoint &last, double h,
                          Eigen::MatrixXd &coefficients) {
  const auto n = first.positions.size();
  coefficients.setZero(n, 6);
  coefficients.col(0) = trajectory_data::vector(first.positions);
  const bool have_v = first.velocities.size() == n && last.velocities.size() == n;
  const bool have_a = have_v && first.accelerations.size() == n && last.accelerations.size() == n;
  if (have_v) {
    const auto v0 = trajectory_data::vector(first.velocities), v1 = trajectory_data::vector(last.velocities);
    coefficients.col(1) = v0 * h;
    if (have_a) {
      const auto a0 = trajectory_data::vector(first.accelerations), a1 = trajectory_data::vector(last.accelerations);
      coefficients.col(2) = .5 * a0 * h * h;
      const Eigen::VectorXd c0 = trajectory_data::vector(last.positions) - coefficients.leftCols(3).rowwise().sum();
      const Eigen::VectorXd c1 = v1 * h - coefficients.col(1) - 2 * coefficients.col(2);
      const Eigen::VectorXd c2 = a1 * h * h - 2 * coefficients.col(2);
      coefficients.col(3) = 10 * c0 - 4 * c1 + .5 * c2;
      coefficients.col(4) = -15 * c0 + 7 * c1 - c2;
      coefficients.col(5) = 6 * c0 - 3 * c1 + .5 * c2;
    } else {
      const Eigen::VectorXd delta = trajectory_data::vector(last.positions) - trajectory_data::vector(first.positions);
      coefficients.col(2) = 3 * delta - (2 * v0 + v1) * h;
      coefficients.col(3) = -2 * delta + (v0 + v1) * h;
    }
  } else
    coefficients.col(1) = trajectory_data::vector(last.positions) - trajectory_data::vector(first.positions);
}
}  // namespace

TrajectorySampler::TrajectorySampler(const Trajectory &trajectory) : tr(trajectory) {
  if (tr.points.size() < 2) throw std::runtime_error("trajectory requires two points");
}

void TrajectorySampler::load_segment(double time) {
  auto right = std::upper_bound(
      tr.points.begin(), tr.points.end(), time,
      [](double t, const auto &entry) { return t < seconds(entry.time_from_start); });
  index = static_cast<size_t>(std::distance(tr.points.begin(), right));
  index = std::clamp<size_t>(index, 1, tr.points.size() - 1) - 1;
  const auto &first = tr.points[index];
  const auto &last = tr.points[index + 1];
  start = seconds(first.time_from_start);
  end = seconds(last.time_from_start);
  const double h = end - start;
  if (!(h > 0.) || first.positions.size() != tr.joint_names.size() ||
      last.positions.size() != tr.joint_names.size())
    throw std::runtime_error("invalid trajectory layout or clock at " + std::to_string(time));
  segment_coefficients(first, last, h, coefficients);
}

const TrajectorySample &TrajectorySampler::sample(double time) {
  if (coefficients.cols() == 0 || (index > 0 && time < start) ||
      (index + 2 < tr.points.size() && time >= end))
    load_segment(time);
  const double h = end - start;
  const double u = (time - start) / h;
  const double u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u;
  const double inv_h = 1. / h, inv_h2 = inv_h * inv_h, inv_h3 = inv_h2 * inv_h;
  const Eigen::Index rows = coefficients.rows();
  if (values.position.size() != rows) {
    values.position.resize(rows);
    values.velocity.resize(rows);
    values.acceleration.resize(rows);
    values.jerk.resize(rows);
  }
  const double *c0 = coefficients.col(0).data();
  const double *c1 = coefficients.col(1).data();
  const double *c2 = coefficients.col(2).data();
  const double *c3 = coefficients.col(3).data();
  const double *c4 = coefficients.col(4).data();
  const double *c5 = coefficients.col(5).data();
  double *pos = values.position.data();
  double *vel = values.velocity.data();
  double *acc = values.acceleration.data();
  double *jrk = values.jerk.data();
  for (Eigen::Index r = 0; r < rows; ++r) {
    const double a0 = c0[r], a1 = c1[r], a2 = c2[r], a3 = c3[r], a4 = c4[r], a5 = c5[r];
    const double p = a0 + a1 * u + a2 * u2 + a3 * u3 + a4 * u4 + a5 * u5;
    const double v = (a1 + 2. * a2 * u + 3. * a3 * u2 + 4. * a4 * u3 + 5. * a5 * u4) * inv_h;
    const double a = (2. * a2 + 6. * a3 * u + 12. * a4 * u2 + 20. * a5 * u3) * inv_h2;
    const double j = (6. * a3 + 24. * a4 * u + 60. * a5 * u2) * inv_h3;
    if (!std::isfinite(p) || !std::isfinite(v) || !std::isfinite(a) || !std::isfinite(j))
      throw std::runtime_error("nonfinite trajectory polynomial");
    pos[r] = p;
    vel[r] = v;
    acc[r] = a;
    jrk[r] = j;
  }
  return values;
}
TrajectorySample sample_trajectory(const Trajectory &tr, double time) {
  return TrajectorySampler(tr).sample(time);
}
// 各段关节名必须一致，时间按上一段终点顺延。
Trajectory concatenate(const std::vector<Trajectory> &segments) {
  Trajectory result;
  double offset = 0.;
  for (const auto &segment : segments) {
    if (segment.points.empty()) throw std::runtime_error("empty trajectory segment");
    if (result.joint_names.empty()) {
      result.joint_names = segment.joint_names;
      result.header = segment.header;
    }
    if (segment.joint_names != result.joint_names)
      throw std::runtime_error("trajectory joint order mismatch");
    const auto first = seconds(segment.points.front().time_from_start);
    double previous = -1.;
    if (!result.points.empty() &&
        (trajectory_data::vector(result.points.back().positions) - trajectory_data::vector(segment.points.front().positions))
                .cwiseAbs()
                .maxCoeff() > 1e-3)
      throw std::runtime_error("trajectory position discontinuity");
    for (size_t i = 0; i < segment.points.size(); ++i) {
      const double relative = seconds(segment.points[i].time_from_start) - first;
      if (relative <= previous) throw std::runtime_error("nonmonotonic segment");
      previous = relative;
      if (!result.points.empty() && i == 0) continue;
      auto packed = segment.points[i];
      packed.time_from_start = duration(offset + relative);
      result.points.push_back(std::move(packed));
    }
    offset += previous;
  }
  return result;
}
// 只保留指定关节列，时间和导数一起裁剪。
Trajectory select_joints(const Trajectory &tr, const std::vector<std::string> &names) {
  const auto selected = trajectory_data::columns(tr, names);
  Trajectory result;
  result.header = tr.header;
  result.joint_names = names;
  for (const auto &entry : tr.points) {
    trajectory_msgs::msg::JointTrajectoryPoint packed;
    packed.time_from_start = entry.time_from_start;
    for (auto i : selected) {
      packed.positions.push_back(entry.positions.at(i));
      if (!entry.velocities.empty()) packed.velocities.push_back(entry.velocities.at(i));
      if (!entry.accelerations.empty()) packed.accelerations.push_back(entry.accelerations.at(i));
    }
    result.points.push_back(std::move(packed));
  }
  return result;
}
// 求解器轨迹补成全身关节。没规划到的关节保持不动。
Trajectory expand_trajectory(const Trajectory &tr, const std::vector<std::string> &names,
                             const JointMap &held) {
  Trajectory result;
  result.header = tr.header;
  result.joint_names = names;
  std::vector<size_t> source;
  for (const auto &name : tr.joint_names) {
    auto found = std::find(names.begin(), names.end(), name);
    if (found == names.end()) throw std::runtime_error("active joint absent from output");
    source.push_back(found - names.begin());
  }
  for (const auto &entry : tr.points) {
    trajectory_msgs::msg::JointTrajectoryPoint packed;
    packed.time_from_start = entry.time_from_start;
    for (const auto &name : names) packed.positions.push_back(held.at(name));
    packed.velocities.resize(names.size(), 0.);
    packed.accelerations.resize(names.size(), 0.);
    for (size_t i = 0; i < source.size(); ++i) {
      packed.positions[source[i]] = entry.positions.at(i);
      if (!entry.velocities.empty()) packed.velocities[source[i]] = entry.velocities.at(i);
      if (!entry.accelerations.empty()) packed.accelerations[source[i]] = entry.accelerations.at(i);
    }
    result.points.push_back(std::move(packed));
  }
  return result;
}
// 夹爪单独插补，手臂关节速度保持为零。
Trajectory gripper_trajectory(const std::vector<std::string> &names, const JointMap &initial,
                              const std::string &joint, double target, double time, double dt) {
  if (time <= 0 || dt <= 0 || !std::isfinite(time))
    throw std::runtime_error("invalid gripper timing");
  Trajectory result;
  result.joint_names = names;
  const auto selected = trajectory_data::columns(result, {joint}).front();
  const auto count = std::max<size_t>(2, static_cast<size_t>(std::ceil(time / dt)) + 1);
  const double delta = target - initial.at(joint);
  for (size_t i = 0; i < count; ++i) {
    const double t = time * i / (count - 1), u = t / time;
    trajectory_msgs::msg::JointTrajectoryPoint packed;
    for (const auto &name : names) packed.positions.push_back(initial.at(name));
    packed.velocities.resize(names.size(), 0.);
    packed.accelerations.resize(names.size(), 0.);
    packed.positions[selected] +=
        delta * (10 * std::pow(u, 3) - 15 * std::pow(u, 4) + 6 * std::pow(u, 5));
    packed.velocities[selected] =
        delta * (30 * u * u - 60 * u * u * u + 30 * std::pow(u, 4)) / time;
    packed.accelerations[selected] =
        delta * (60 * u - 180 * u * u + 120 * u * u * u) / (time * time);
    packed.time_from_start = duration(t);
    result.points.push_back(std::move(packed));
  }
  return result;
}
// 张开动作叠到手臂轨迹开头，不单独占用一段。
void overlay_gripper(Trajectory &tr, const std::string &joint, double start, double target,
                     double until) {
  if (until <= 0) return;
  const auto selected = trajectory_data::columns(tr, {joint}).front();
  // 采样时刻必须等于 ROS 实际保存的纳秒时间。短段的五次插值会将位置误差放大为 O(h^-3) 的 jerk。
  until = seconds(duration(until));
  if (until == 0.) throw std::invalid_argument("gripper duration below clock resolution");
  auto found = std::lower_bound(
      tr.points.begin(), tr.points.end(), until,
      [](const auto &entry, double t) { return seconds(entry.time_from_start) < t; });
  if (found != tr.points.end() && found != tr.points.begin()) {
    const double prev = seconds((found - 1)->time_from_start);
    const double next = seconds(found->time_from_start);
    // 避免在臂节点旁切出微小段。只向后调整夹爪到位时刻，保留手臂节点和总时长。
    constexpr double min_gap = .0002;
    until = seconds(duration(std::max(until, prev + min_gap)));
    if (next - until < min_gap) {
      until = next;
    } else {
      tr.points.insert(found, trajectory_data::point(sample_trajectory(tr, until), until));
    }
  }
  for (auto &entry : tr.points) {
    const double u = std::clamp(seconds(entry.time_from_start) / until, 0., 1.),
                 delta = target - start;
    entry.positions[selected] =
        start + delta * (10 * u * u * u - 15 * std::pow(u, 4) + 6 * std::pow(u, 5));
    if (entry.velocities.empty()) entry.velocities.resize(tr.joint_names.size(), 0.);
    if (entry.accelerations.empty()) entry.accelerations.resize(tr.joint_names.size(), 0.);
    entry.velocities[selected] =
        delta * (30 * u * u - 60 * u * u * u + 30 * std::pow(u, 4)) / until;
    entry.accelerations[selected] =
        delta * (60 * u - 180 * u * u + 120 * u * u * u) / (until * until);
  }
}
// 在指定时刻插入停留，后面的时间整体后移。
void insert_hold(Trajectory &tr, double at, double time) {
  if (time <= 0) return;
  auto found =
      std::min_element(tr.points.begin(), tr.points.end(), [&](const auto &a, const auto &b) {
        return std::abs(seconds(a.time_from_start) - at) <
               std::abs(seconds(b.time_from_start) - at);
      });
  if (found == tr.points.end() || std::abs(seconds(found->time_from_start) - at) > 1e-6)
    throw std::runtime_error("hold requires an existing knot");
  for (double value : found->velocities)
    if (std::abs(value) > 1e-5) throw std::runtime_error("hold requires zero velocity");
  for (double value : found->accelerations)
    if (std::abs(value) > 1e-5) throw std::runtime_error("hold requires zero acceleration");
  const auto index = std::distance(tr.points.begin(), found);
  auto held = *found;
  held.time_from_start = duration(at + time);
  for (size_t i = index + 1; i < tr.points.size(); ++i)
    tr.points[i].time_from_start = duration(seconds(tr.points[i].time_from_start) + time);
  tr.points.insert(tr.points.begin() + index + 1, std::move(held));
}
// 末尾再停一段，给夹爪稳定用。
void append_hold(Trajectory &tr, double time) {
  insert_hold(tr, seconds(tr.points.back().time_from_start), time);
}

}  // namespace curobo_ros_cpp
