// SPDX-License-Identifier: Apache-2.0
// 沿已验证路径生成五次插值、连续平滑和转角过渡轨迹，并检查动态限位。
#include "roadmap.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace curobo_ros_cpp {

// Jerk-limited local blending for short PRM paths (zero to three interior knots).
// Integrate trapezoidal acceleration around each corner. Symmetry makes the
// entry and exit positions lie on the original segments. Validate the new
// curved path independently, including the interior of each transition.
Trajectory detail::blend_prm_path(const std::vector<std::vector<float>> &path, const std::vector<std::string> &names,
                          const DynamicLimits &limits, double dt, double budget) {
  using Vec = Eigen::VectorXd;
  const size_t n = path.size(), dof = names.size();
  if (n < 2 || n > 5) return Trajectory();
  std::vector<Vec> q, v(n + 1, Vec::Zero(dof));
  for (const auto &row : path)
    q.emplace_back(Eigen::Map<const Eigen::VectorXf>(row.data(), dof).cast<double>());
  std::array<double, 5> nominal{}, span{}, half{}, best_span{}, best_half{};
  for (size_t i = 1; i < n; ++i)
    nominal[i] = std::max(0.1, std::sqrt((q[i] - q[i-1]).cwiseAbs().cwiseQuotient(limits.acceleration).maxCoeff()));
  const double ramp = n == 2 ? 0.20 : 0.08;  // Fraction of transition at either end spent ramping acceleration.
  double best = budget;
  // Search relative segment durations. For each ratio compute the smallest
  // uniform time scale satisfying all velocity, acceleration and jerk limits.
  for (double r : {0.45, 0.6, 0.75, 0.9, 1., 1.15, 1.35, 1.6, 2.}) {
    for (double s : {0.45, 0.6, 0.75, 0.9, 1., 1.15, 1.35, 1.6, 2.}) {
      if ((n <= 3 && s != 1.) || (n == 2 && r != 1.)) continue;
      // 五点路径的额外首段是脱困段，末段保持标称比例，避免搜索维数随路点增加。
      span = {0., nominal[1], r * nominal[2], s * nominal[3], nominal[4]};
      double velocity_scale = 0., length = 0.;
      for (size_t i = 1; i < n; ++i) {
        v[i] = (q[i] - q[i-1]) / span[i];
        length += span[i];
        velocity_scale = std::max(velocity_scale, v[i].cwiseAbs().cwiseQuotient(limits.velocity).maxCoeff());
      }
      for (double fraction : {0.32, 0.41, 0.49, 0.55, 0.62, 0.68, 0.75}) {
        if (n > 3 && fraction > 0.49) continue;
        for (size_t i = 1; i + 1 < n; ++i)
          half[i] = fraction * std::min(span[i], span[i+1]);
        if (n == 2) {
          // 单条边让两端对称加减速，中间保留非零匀速区间。
          if (fraction >= .5) continue;
          half[0] = half[1] = fraction * span[1];
        } else {
          half[0] = std::min(0.55 * span[1], 0.99 * span[1] - half[1]);
          half[n-1] = std::min(0.55 * span[n-1], 0.99 * span[n-1] - half[n-2]);
        }
        double scale = velocity_scale;
        for (size_t i = 0; i < n; ++i) {
          const Vec change = (v[i+1] - v[i]).cwiseAbs() / (1. - ramp);
          const double h = 2. * half[i];
          scale = std::max({scale, std::sqrt(change.cwiseQuotient(limits.acceleration).maxCoeff() / h),
                            std::cbrt(change.cwiseQuotient(limits.jerk).maxCoeff() / (ramp*h*h))});
        }
        const double time = (length + half[0] + half[n-1]) * scale;
        if (time >= best || time < 0.01) continue;
        best = time;
        for (size_t i = 0; i < n; ++i) {
          best_span[i] = scale * span[i];
          best_half[i] = scale * half[i];
        }
      }
    }
  }
  if (best >= budget) return Trajectory();
  for (size_t i = 1; i < n; ++i) v[i] = (q[i] - q[i-1]) / best_span[i];
  Trajectory out;
  out.joint_names = names;
  double t = 0.;
  Vec p = q.front(), speed = v.front(), acc = v.front();
  auto append = [&] {
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.time_from_start = duration(t);
    pt.positions.assign(p.data(), p.data() + dof);
    pt.velocities.assign(speed.data(), speed.data() + dof);
    pt.accelerations.assign(acc.data(), acc.data() + dof);
    out.points.push_back(std::move(pt));
  };
  // Explicit samples at each jerk switch preserve the cubic under quintic interpolation.
  auto integrate = [&](double interval, const Vec &jerk) {
    const int steps = std::max(1, int(std::ceil(interval / dt)));
    const double h = interval / steps;
    for (int k = 0; k < steps; ++k) {
      p += h * (speed + h * (0.5 * acc + (h / 6.) * jerk));
      speed += h * (acc + (0.5 * h) * jerk);
      acc += h * jerk;
      t += h;
      append();
    }
  };
  append();
  for (size_t i = 0; i < n; ++i) {
    if (i > 0) integrate(best_span[i] - best_half[i-1] - best_half[i], v[0]);
    const double h = 2. * best_half[i];
    const Vec jerk = (v[i+1] - v[i]) / (h*h*ramp*(1. - ramp));
    integrate(h * ramp, jerk);
    integrate(h * (1. - 2.*ramp), v[0]);
    integrate(h * ramp, -jerk);
  }
  retime_dynamics(out, names, limits);
  return out;
}

double NativePlanner::Roadmap::segment_time(const Row &q0, const Row &q1) const {
  double seg_dur = 0.08;
  for (int j = 0; j < group.dof; ++j) {
    const double dq = std::abs(double(q1[j]) - double(q0[j]));
    if (dq <= 1e-9) continue;
    seg_dur = std::max({seg_dur,
                        1.875 * dq / limits.velocity[j],
                        std::sqrt(5.7735026919 * dq / limits.acceleration[j]),
                        std::cbrt(60.0 * dq / limits.jerk[j])});
  }
  return seg_dur;
}

bool NativePlanner::Roadmap::build_stop_trajectory(
    const Path &poly, Trajectory &out_traj, std::string &err_out, bool full_mesh) {
  Trajectory stitched;
  stitched.joint_names = group.names;
  double t_offset = 0.0;
  for (size_t s = 0; s + 1 < poly.size(); ++s) {
    const auto &q0 = poly[s];
    const auto &q1 = poly[s + 1];
    const double seg_dur = segment_time(q0, q1);
    const int npts = std::max(5, static_cast<int>(std::ceil(seg_dur / planner.settings.dt)) + 1);
    for (int k = (s == 0 ? 0 : 1); k < npts; ++k) {
      const double u = static_cast<double>(k) / (npts - 1);
      const double sv = 10.0 * u * u * u - 15.0 * u * u * u * u + 6.0 * u * u * u * u * u;
      const double ds = (30.0 * u * u - 60.0 * u * u * u + 30.0 * u * u * u * u) / seg_dur;
      const double dds = (60.0 * u - 180.0 * u * u + 120.0 * u * u * u) / (seg_dur * seg_dur);
      trajectory_msgs::msg::JointTrajectoryPoint pt;
      pt.time_from_start = duration(t_offset + u * seg_dur);
      pt.positions.resize(group.dof);
      pt.velocities.resize(group.dof);
      pt.accelerations.resize(group.dof);
      for (int j = 0; j < group.dof; ++j) {
        const double dq = double(q1[j]) - double(q0[j]);
        pt.positions[j] = double(q0[j]) + sv * dq;
        pt.velocities[j] = ds * dq;
        pt.accelerations[j] = dds * dq;
      }
      stitched.points.push_back(std::move(pt));
    }
    t_offset += seg_dur;
  }
  retime_dynamics(stitched, group.names, limits);
  try {
    planner.validate(group.name, state, stitched, true, std::nullopt, full_mesh);
    out_traj = std::move(stitched);
    return true;
  } catch (const std::runtime_error &err) {
    err_out = err.what();
    return false;
  }
}

bool NativePlanner::Roadmap::build_smooth_polyline_trajectory(
    const Path &poly, Trajectory &out_traj, std::string &err_out) {
  if (poly.size() < 2) return false;
  std::vector<double> cum(poly.size(), 0.0);
  for (size_t i = 1; i < poly.size(); ++i)
    cum[i] = cum[i - 1] + euclid_len(poly[i - 1], poly[i]);
  const double total_len = cum.back();
  const int k_samples =
      std::clamp(static_cast<int>(std::ceil(total_len / 0.03)) + 1, 17, 161);
  std::vector<Eigen::VectorXd> dense(k_samples, Eigen::VectorXd(group.dof));
  size_t seg = 0;
  for (int i = 0; i < k_samples; ++i) {
    const double target_s = total_len * static_cast<double>(i) / (k_samples - 1);
    while (seg + 1 < poly.size() - 1 && cum[seg + 1] < target_s) ++seg;
    const double seg_len = cum[seg + 1] - cum[seg];
    const double alpha = seg_len > 1e-9 ? std::clamp((target_s - cum[seg]) / seg_len, 0.0, 1.0) : 0.0;
    for (int j = 0; j < group.dof; ++j)
      dense[i][j] = (1.0 - alpha) * double(poly[seg][j]) + alpha * double(poly[seg + 1][j]);
  }
  // Optional gentle interior Laplacian smoothing, kept ONLY if every smoothed point stays GPU-valid.
  if (k_samples >= 5) {
    auto smoothed = dense;
    for (int pass = 0; pass < 2; ++pass) {
      auto next = smoothed;
      for (int i = 1; i + 1 < k_samples; ++i)
        next[i] = 0.25 * smoothed[i - 1] + 0.5 * smoothed[i] + 0.25 * smoothed[i + 1];
      smoothed = std::move(next);
    }
    std::vector<std::vector<float>> sm_rows;
    sm_rows.reserve(k_samples);
    bool in_limits = true;
    for (int i = 0; i < k_samples && in_limits; ++i) {
      std::vector<float> row(group.dof);
      for (int j = 0; j < group.dof; ++j) {
        if (smoothed[i][j] < group.lower[j] || smoothed[i][j] > group.upper[j]) {
          in_limits = false;
          break;
        }
        row[j] = static_cast<float>(smoothed[i][j]);
      }
      sm_rows.push_back(std::move(row));
    }
    if (in_limits) {
      const auto inv = check_batched(sm_rows);
      if (std::none_of(inv.begin(), inv.end(), [](uint8_t v) { return v != 0; }))
        dense = std::move(smoothed);
    }
  }
  auto gradient = [](const std::vector<Eigen::VectorXd> &vals, double step) {
    const size_t n = vals.size();
    std::vector<Eigen::VectorXd> g(n);
    g.front() = (-3.0 * vals[0] + 4.0 * vals[1] - vals[2]) / (2.0 * step);
    g.back() = (3.0 * vals[n - 1] - 4.0 * vals[n - 2] + vals[n - 3]) / (2.0 * step);
    for (size_t i = 1; i + 1 < n; ++i) g[i] = (vals[i + 1] - vals[i - 1]) / (2.0 * step);
    return g;
  };
  const auto base_tangents = gradient(dense, 1.0);
  // Try C2 cubic-Hermite with decreasing tangent overshoot; if narrow ceiling still rejects
  // spline overshoot, fall back to zero-overshoot piecewise-quintic along exact verified edges.
  for (double tscale : {1.0, 0.35}) {
    double dur = 0.12;
    for (int j = 0; j < group.dof; ++j) {
      double travel = 0.0;
      for (int i = 1; i < k_samples; ++i) travel += std::abs(dense[i][j] - dense[i - 1][j]);
      if (travel <= 1e-9) continue;
      dur = std::max({dur,
                      1.875 * travel / limits.velocity[j],
                      std::sqrt(5.7735026919 * travel / limits.acceleration[j]),
                      std::cbrt(60.0 * travel / limits.jerk[j])});
    }
    std::vector<Eigen::VectorXd> pos, vel, acc;
    int count = 17;
    double sample_dt = planner.settings.dt;
    bool retimed = false;
    for (int iter = 0; iter < 10; ++iter) {
      count = std::max(17, static_cast<int>(std::ceil(dur / planner.settings.dt)) + 1);
      if (count > 4500) break;
      sample_dt = dur / (count - 1);
      pos.clear();
      pos.reserve(count);
      for (int i = 0; i < count; ++i) {
        const double u = static_cast<double>(i) / (count - 1);
        const double warp = 10.0 * u * u * u - 15.0 * u * u * u * u + 6.0 * u * u * u * u * u;
        const double idx = warp * (k_samples - 1);
        const int left = std::clamp(static_cast<int>(std::floor(idx)), 0, k_samples - 2);
        const double v = idx - left;
        pos.push_back((2.0 * v * v * v - 3.0 * v * v + 1.0) * dense[left] +
                      (v * v * v - 2.0 * v * v + v) * (tscale * base_tangents[left]) +
                      (-2.0 * v * v * v + 3.0 * v * v) * dense[left + 1] +
                      (v * v * v - v * v) * (tscale * base_tangents[left + 1]));
      }
      vel = gradient(pos, sample_dt);
      vel.front().setZero();
      vel.back().setZero();
      acc = gradient(vel, sample_dt);
      acc.front().setZero();
      acc.back().setZero();
      const auto jrk = gradient(acc, sample_dt);
      double peak = 0.0;
      for (int i = 0; i < count; ++i) {
        for (int j = 0; j < group.dof; ++j) {
          peak = std::max(peak, std::abs(vel[i][j]) / limits.velocity[j]);
          peak = std::max(peak, std::sqrt(std::abs(acc[i][j]) / limits.acceleration[j]));
          peak = std::max(peak, std::cbrt(std::abs(jrk[i][j]) / limits.jerk[j]));
        }
      }
      if (peak <= 1.001) {
        if (iter == 0 && peak > 1e-4 && peak < 0.96 && dur * peak > 0.12) {
          dur = std::max(0.12, dur * peak * 1.03);
          continue;
        }
        retimed = true;
        break;
      }
      dur = dur * peak * 1.02;
    }
    if (!retimed) continue;
    Trajectory traj;
    traj.joint_names = group.names;
    traj.points.reserve(count);
    for (int i = 0; i < count; ++i) {
      trajectory_msgs::msg::JointTrajectoryPoint pt;
      pt.time_from_start = duration(sample_dt * i);
      pt.positions.assign(pos[i].data(), pos[i].data() + group.dof);
      pt.velocities.assign(vel[i].data(), vel[i].data() + group.dof);
      pt.accelerations.assign(acc[i].data(), acc[i].data() + group.dof);
      traj.points.push_back(std::move(pt));
    }
    retime_dynamics(traj, group.names, limits);
    try {
      planner.validate(group.name, state, traj, true, std::nullopt, mesh_along_path);
      out_traj = std::move(traj);
      return true;
    } catch (const std::runtime_error &err) {
      err_out = err.what();
    }
  }
  return build_stop_trajectory(poly, out_traj, err_out, mesh_along_path);
}

}  // namespace curobo_ros_cpp
