// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "curobo_ros_cpp/trajectory.hpp"
#include <algorithm>
#include <cmath>

namespace curobo_ros_cpp::detail {
// Unit-distance S motion. A shorter axis can wait before or after moving
// without changing either endpoint or reversing the joint.
struct AxisTiming {
  double ramp, accel, total;
  static AxisTiming solve(double v, double a, double j) {
    double tj = std::min(a / j, std::sqrt(v / j));
    double ta = tj + std::max(tj, v / a);
    double cruise = 1. / v - ta;
    if (cruise <= 0.) {
      tj = std::min(a / j, std::cbrt(.5 / j));
      ta = std::max(2. * tj, .5 * (tj + std::sqrt(tj*tj + 4./(j*tj))));
      cruise = 0.;
    }
    return {tj, ta, 2. * ta + cruise};
  }

  void align_to_grid(double dt) {
    const auto up = [dt](double t) { return std::ceil(t/dt)*dt; };
    const double hold = up(accel - 2.*ramp), coast = up(total - 2.*accel);
    ramp = up(ramp);
    accel = 2.*ramp + hold;
    total = 2.*accel + coast;
  }

  struct State { double q, v, a; };
  State at(double t) const {
    if (t <= 0.) return {0.,0.,0.};
    if (t >= total) return {1.,0.,0.};
    const bool reverse = t > .5 * total;
    if (reverse) t = total - t;
    const double vmax = 1. / (total - accel);
    const double jerk = vmax / (ramp * (accel - ramp));
    State x;
    if (t < ramp) {
      x = {jerk*t*t*t/6., jerk*t*t/2., jerk*t};
    } else if (t < accel - ramp) {
      const double a = jerk*ramp;
      x = {a*(.5*t*(t-ramp) + ramp*ramp/6.), a*(t-.5*ramp), a};
    } else {
      const double u = std::max(0., accel - t);
      x = {vmax*(t-.5*accel) + jerk*u*u*u/6., vmax-.5*jerk*u*u, jerk*u};
    }
    return reverse ? State{1.-x.q,x.v,-x.a} : x;
  }
};

// Jerk-limited local blending for short joint paths (zero to three interior knots).
// Integrate trapezoidal acceleration around each corner. Symmetry makes the
// entry and exit positions lie on the original segments. Validate the new
// curved path independently, including the interior of each transition.
inline Trajectory blend_c2_path(const std::vector<std::vector<float>> &path, const std::vector<std::string> &names,
                          const DynamicLimits &limits, double dt, double budget, double corner_scale) {
  using Vec = Eigen::VectorXd;
  const size_t n = path.size(), dof = names.size();
  if (n < 2 || n > 5 || !(corner_scale > 0. && corner_scale <= 1.)) return Trajectory();
  std::vector<Vec> q, v(n + 1, Vec::Zero(dof));
  for (const auto &row : path)
    q.emplace_back(Eigen::Map<const Eigen::VectorXf>(row.data(), dof).cast<double>());
  std::array<double, 5> nominal{}, span{}, half{}, best_span{}, best_half{};
  for (size_t i = 1; i < n; ++i)
    nominal[i] = std::max(0.1, std::sqrt((q[i] - q[i-1]).cwiseAbs().cwiseQuotient(limits.acceleration).maxCoeff()));
  double ramp = 0.08;
  double best = budget;
  // Direct edge: solve one rest-to-rest S curve for normalized progress.
  // All axes share the same scalar position, including jerk-limited moves.
  if (n == 2) {
    const Vec delta = (q[1]-q[0]).cwiseAbs();
    if (delta.maxCoeff() < 1.e-6) return Trajectory();
    const double speed_limit = 1. / delta.cwiseQuotient(limits.velocity).maxCoeff();
    const double acceleration = 1. / delta.cwiseQuotient(limits.acceleration).maxCoeff();
    const double jerk = 1. / delta.cwiseQuotient(limits.jerk).maxCoeff();
    const auto timing = AxisTiming::solve(speed_limit, acceleration, jerk);
    ramp = timing.ramp / timing.accel;
    best_half[0] = best_half[1] = .5 * timing.accel;
    best_span[1] = timing.total - timing.accel;
    best = timing.total;
  } else {
    // Search relative segment durations. For each ratio compute the smallest
    // uniform time scale satisfying all velocity, acceleration and jerk limits.
    for (double r : {0.45, 0.6, 0.75, 0.9, 1., 1.15, 1.35, 1.6, 2.}) {
      for (double s : {0.45, 0.6, 0.75, 0.9, 1., 1.15, 1.35, 1.6, 2.}) {
        if (n == 3 && s != 1.) continue;
        span = {0., nominal[1], r * nominal[2], s * nominal[3], nominal[4]};
        double velocity_scale = 0., length = 0.;
        for (size_t i = 1; i < n; ++i) {
          v[i] = (q[i] - q[i-1]) / span[i];
          length += span[i];
          velocity_scale = std::max(velocity_scale, v[i].cwiseAbs().cwiseQuotient(limits.velocity).maxCoeff());
        }
        // Per-corner velocity changes do not depend on the blend width.
        std::array<double, 5> acc_ratio{}, jerk_ratio{};
        for (size_t i = 0; i < n; ++i) {
          const auto change = (v[i+1] - v[i]).cwiseAbs();
          acc_ratio[i] = change.cwiseQuotient(limits.acceleration).maxCoeff();
          jerk_ratio[i] = change.cwiseQuotient(limits.jerk).maxCoeff();
        }
        for (double fraction : {0.32, 0.41, 0.49, 0.55, 0.62, 0.68, 0.75}) {
          if (n > 3 && fraction > 0.49) continue;
          for (size_t i = 1; i + 1 < n; ++i)
            half[i] = corner_scale * fraction * std::min(span[i], span[i+1]);
          half[0] = std::min(0.55 * span[1], 0.99 * span[1] - half[1]);
          half[n-1] = std::min(0.55 * span[n-1], 0.99 * span[n-1] - half[n-2]);
          double a = 0., j = 0.;
          for (size_t i = 0; i < n; ++i) {
            const double h = 2. * half[i];
            a = std::max(a, acc_ratio[i] / h);
            j = std::max(j, jerk_ratio[i] / (h*h));
          }
          // On (0, 1/2] the acceleration bound rises and the jerk bound
          // falls. Their intersection gives r²/(1-r) = j²/a³.
          if (j <= 0.) continue;
          const double rj = std::min(.5, 2.*j / (j + std::sqrt(j*j + 4.*a*a*a)));
          const double scale = std::max({velocity_scale, std::sqrt(a/(1.-rj)),
                                         std::cbrt(j/(rj*(1.-rj)))});
          const double time = (length + half[0] + half[n-1]) * scale;
          if (time >= best || time < 0.01) continue;
          best = time;
          ramp = rj;
          for (size_t i = 0; i < n; ++i) {
            best_span[i] = scale * span[i];
            best_half[i] = scale * half[i];
          }
        }
      }
    }
  }
  if (best >= budget || best < 0.01) return Trajectory();
  for (size_t i = 1; i < n; ++i) v[i] = (q[i] - q[i-1]) / best_span[i];
  Trajectory out;
  out.joint_names = names;
  out.points.reserve(size_t(std::ceil(best/dt)) + 4*n);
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
    if (interval < 1.e-8) return;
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
  // Eliminate integration round-off at the rest-to-rest boundary.
  auto &last = out.points.back();
  last.positions.assign(path.back().begin(), path.back().end());
  last.velocities.assign(dof, 0.);
  last.accelerations.assign(dof, 0.);
  retime_dynamics(out, names, limits);
  if (seconds(last.time_from_start) >= budget) return Trajectory();
  return out;
}

}  // namespace curobo_ros_cpp::detail
