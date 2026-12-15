// SPDX-License-Identifier: Apache-2.0
// 动态限位、时间缩放和多段轨迹平滑。
#include "trajectory_data.hpp"

namespace curobo_ros_cpp {

namespace {
struct JointPoly {
  double c1, c2, c3, c4, c5;
};

void selected_segment_polys(const trajectory_msgs::msg::JointTrajectoryPoint &first,
                            const trajectory_msgs::msg::JointTrajectoryPoint &last, double h,
                            const std::vector<size_t> &selected, std::vector<JointPoly> &out) {
  const auto n = first.positions.size();
  const bool have_v = first.velocities.size() == n && last.velocities.size() == n;
  const bool have_a = have_v && first.accelerations.size() == n && last.accelerations.size() == n;
  out.resize(selected.size());
  for (size_t j = 0; j < selected.size(); ++j) {
    const size_t k = selected[j];
    const double p0 = first.positions[k], p1 = last.positions[k];
    double c1 = 0., c2 = 0., c3 = 0., c4 = 0., c5 = 0.;
    if (have_v) {
      const double v0 = first.velocities[k], v1 = last.velocities[k];
      c1 = v0 * h;
      if (have_a) {
        const double a0 = first.accelerations[k], a1 = last.accelerations[k];
        c2 = .5 * a0 * h * h;
        const double r0 = p1 - p0 - c1 - c2;
        const double r1 = v1 * h - c1 - 2. * c2;
        const double r2 = a1 * h * h - 2. * c2;
        c3 = 10. * r0 - 4. * r1 + .5 * r2;
        c4 = -15. * r0 + 7. * r1 - r2;
        c5 = 6. * r0 - 3. * r1 + .5 * r2;
      } else {
        const double delta = p1 - p0;
        c2 = 3. * delta - (2. * v0 + v1) * h;
        c3 = -2. * delta + (v0 + v1) * h;
      }
    } else {
      c1 = p1 - p0;
    }
    if (!std::isfinite(p0) || !std::isfinite(c1) || !std::isfinite(c2) || !std::isfinite(c3) ||
        !std::isfinite(c4) || !std::isfinite(c5))
      throw std::runtime_error("nonfinite trajectory polynomial");
    out[j] = {c1, c2, c3, c4, c5};
  }
}

template <class Check>
void sample_dynamics(const Trajectory &tr, const std::vector<std::string> &arm,
                     double step, Check check) {
  trajectory_data::check_time(tr);
  const auto selected = trajectory_data::columns(tr, arm);
  const auto end = seconds(tr.points.back().time_from_start);
  const auto count = std::max<size_t>(2, static_cast<size_t>(std::ceil(end / step)) + 1);
  std::vector<double> times;
  times.reserve(tr.points.size() + count);
  for (const auto &entry : tr.points) times.push_back(seconds(entry.time_from_start));
  for (size_t i = 0; i < count; ++i) times.push_back(end * i / (count - 1));
  std::sort(times.begin(), times.end());
  times.erase(std::unique(times.begin(), times.end()), times.end());
  std::vector<JointPoly> polys;
  size_t seg = 0;
  const size_t last_seg = tr.points.size() - 2;
  double seg_start = seconds(tr.points[0].time_from_start);
  double seg_end = seconds(tr.points[1].time_from_start);
  selected_segment_polys(tr.points[0], tr.points[1], seg_end - seg_start, selected, polys);
  for (const double time : times) {
    while (seg < last_seg && time >= seg_end) {
      ++seg;
      seg_start = seg_end;
      seg_end = seconds(tr.points[seg + 1].time_from_start);
      selected_segment_polys(tr.points[seg], tr.points[seg + 1], seg_end - seg_start, selected, polys);
    }
    const double h = seg_end - seg_start;
    const double inv_h = 1. / h, inv_h2 = inv_h * inv_h, inv_h3 = inv_h2 * inv_h;
    const double u = (time - seg_start) * inv_h;
    const double u2 = u * u, u3 = u2 * u, u4 = u2 * u2;
    for (size_t i = 0; i < selected.size(); ++i) {
      const auto &p = polys[i];
      const double v = (p.c1 + 2. * p.c2 * u + 3. * p.c3 * u2 + 4. * p.c4 * u3 + 5. * p.c5 * u4) * inv_h;
      const double a = (2. * p.c2 + 6. * p.c3 * u + 12. * p.c4 * u2 + 20. * p.c5 * u3) * inv_h2;
      const double j = (6. * p.c3 + 24. * p.c4 * u + 60. * p.c5 * u2) * inv_h3;
      check(time, i, v, a, j);
    }
  }
}
}  // namespace

// 按固定步长采样，超出动态上限就失败。
void validate_dynamics(const Trajectory &tr, const std::vector<std::string> &arm,
                       const DynamicLimits &limits, double step) {
  sample_dynamics(tr, arm, step, [&](double time, size_t i, double velocity, double acceleration,
                                    double jerk) {
    const auto verify = [&](const char *quantity, double measured, double limit) {
      if (std::abs(measured) > limit * 1.015 + 1e-5)
        throw TrajectoryCandidateRejected(std::string("trajectory ") + quantity + " limit exceeded " +
                                 arm[i] + " | time=" + std::to_string(time) +
                                 " s | value=" + std::to_string(measured) +
                                 " | absolute_limit=" + std::to_string(limit));
    };
    verify("velocity", velocity, limits.velocity[i]);
    verify("acceleration", acceleration, limits.acceleration[i]);
    verify("jerk", jerk, limits.jerk[i]);
  });
}

void stretch_trajectory(Trajectory &trajectory, double scale) {
  for (auto &point : trajectory.points) {
    point.time_from_start = duration(seconds(point.time_from_start) * scale);
    for (auto &velocity : point.velocities) velocity /= scale;
    for (auto &acceleration : point.accelerations) acceleration /= scale * scale;
  }
}

namespace {
// Derivatives in normalized segment time u. Each interval owns both endpoint extrema.
std::array<double, 3> segment_dynamic_peaks(const JointPoly &poly) {
  const double velocity_start = poly.c1, acceleration_start = 2. * poly.c2,
               jerk_start = 6. * poly.c3, jerk_linear = 24. * poly.c4,
               jerk_quadratic = 60. * poly.c5;
  const auto velocity = [&](double u) {
    return (((jerk_quadratic / 12. * u + jerk_linear / 6.) * u + jerk_start / 2.) * u +
            acceleration_start) * u + velocity_start;
  };
  const auto acceleration = [&](double u) {
    return ((jerk_quadratic / 3. * u + jerk_linear / 2.) * u + jerk_start) * u + acceleration_start;
  };
  const auto jerk = [&](double u) { return (jerk_quadratic * u + jerk_linear) * u + jerk_start; };
  double max_jerk = std::max(std::abs(jerk(0.)), std::abs(jerk(1.)));
  if (jerk_quadratic != 0.) {
    const double u = -jerk_linear / (2. * jerk_quadratic);
    if (0. < u && u < 1.) max_jerk = std::max(max_jerk, std::abs(jerk(u)));
  }

  // Zeros of jerk split acceleration into monotone pieces and give its extrema.
  std::array<double, 4> boundaries{0.};
  size_t count = 1;
  const auto add_root = [&](double u) {
    if (0. < u && u < 1.) boundaries[count++] = u;
  };
  if (jerk_quadratic == 0.) {
    if (jerk_linear != 0.) add_root(-jerk_start / jerk_linear);
  } else {
    const double discriminant = std::fma(-4. * jerk_quadratic, jerk_start, jerk_linear * jerk_linear);
    if (discriminant >= 0.) {
      const double numerator = -.5 * (jerk_linear + std::copysign(std::sqrt(discriminant), jerk_linear));
      add_root(numerator / jerk_quadratic);
      if (numerator != 0.) add_root(jerk_start / numerator);
    }
  }
  if (count == 3 && boundaries[1] > boundaries[2]) std::swap(boundaries[1], boundaries[2]);
  boundaries[count++] = 1.;
  double max_acceleration = std::abs(acceleration(0.));
  double max_velocity = std::abs(velocity(0.));
  for (size_t i = 1; i < count; ++i) {
    double left = boundaries[i - 1], right = boundaries[i];
    const double a_left = acceleration(left), a_right = acceleration(right);
    max_acceleration = std::max(max_acceleration, std::abs(a_right));
    max_velocity = std::max(max_velocity, std::abs(velocity(right)));
    if ((a_left < 0. && a_right > 0.) || (a_left > 0. && a_right < 0.)) {
      // A zero of acceleration inside this interval is also a velocity extremum.
      for (int iteration = 0; iteration < 40; ++iteration) {
        const double middle = (left + right) / 2.;
        if ((acceleration(middle) < 0.) == (a_left < 0.)) left = middle;
        else right = middle;
      }
      max_velocity = std::max(max_velocity, std::abs(velocity((left + right) / 2.)));
    }
  }
  return {max_velocity, max_acceleration, max_jerk};
}
}  // namespace

double retime_dynamics(Trajectory &trajectory, const std::vector<std::string> &arm,
                       const DynamicLimits &limits) {
  trajectory_data::check_time(trajectory);
  const auto selected = trajectory_data::columns(trajectory, arm);
  double scale = 1.;
  std::vector<JointPoly> polys;
  for (size_t i = 1; i < trajectory.points.size(); ++i) {
    const auto &first = trajectory.points[i - 1], &last = trajectory.points[i];
    const double h = seconds(last.time_from_start) - seconds(first.time_from_start);
    selected_segment_polys(first, last, h, selected, polys);
    for (size_t j = 0; j < selected.size(); ++j) {
      const auto [velocity, acceleration, jerk] = segment_dynamic_peaks(polys[j]);
      scale = std::max({scale, velocity / limits.velocity[j] / h,
                        std::sqrt(acceleration / limits.acceleration[j]) / h,
                        std::cbrt(jerk / limits.jerk[j]) / h});
    }
  }
  if (scale > 1.) {
    // Timestamps are rounded to nanoseconds when stretched.
    scale *= 1.01;
    stretch_trajectory(trajectory, scale);
  }
  return scale;
}

namespace {
std::pair<double, size_t> retiming_peak(const Trajectory &trajectory,
                                        const std::vector<size_t> &selected,
                                        const DynamicLimits &limits) {
  double worst_ratio = 1.;
  size_t worst_index = 0;
  std::vector<JointPoly> polys;
  for (size_t i = 0; i + 1 < trajectory.points.size(); ++i) {
    const double t0 = seconds(trajectory.points[i].time_from_start);
    const double t1 = seconds(trajectory.points[i + 1].time_from_start);
    const double h = t1 - t0;
    const double inv_h = 1. / h, inv_h2 = inv_h * inv_h, inv_h3 = inv_h2 * inv_h;
    selected_segment_polys(trajectory.points[i], trajectory.points[i + 1], h, selected, polys);
    for (size_t j = 0; j < selected.size(); ++j) {
      const auto [velocity, acceleration, jerk] = segment_dynamic_peaks(polys[j]);
      const double ratio = std::max({velocity * inv_h / limits.velocity[j],
                                     std::sqrt(acceleration * inv_h2 / limits.acceleration[j]),
                                     std::cbrt(jerk * inv_h3 / limits.jerk[j])});
      if (ratio > 1.001 && ratio * 1.02 > worst_ratio) {
        worst_ratio = ratio * 1.02;
        worst_index = i;
      }
    }
  }
  return {worst_ratio, worst_index};
}
}  // namespace

bool trajectory_needs_retiming(const Trajectory &trajectory,
                               const std::vector<std::string> &arm,
                               const DynamicLimits &limits) {
  trajectory_data::check_time(trajectory);
  return retiming_peak(trajectory, trajectory_data::columns(trajectory, arm), limits).first > 1.001;
}

// 合并连续路段，并记下每段在总时间轴上的边界。
BlendedTrajectory blend_trajectories(const std::vector<Trajectory> &segments,
                                     const std::vector<std::string> &arm,
                                     const DynamicLimits &limits,
                                     const std::vector<bool> &contacts,
                                     const std::map<std::string, std::pair<double, double>> &bounds) {
  auto source = concatenate(segments);
  trajectory_data::check_time(source);
  const auto selected = trajectory_data::columns(source, arm);
  std::vector<double> boundaries{0.};
  for (const auto &segment : segments)
    boundaries.push_back(
        seconds(duration(boundaries.back() + seconds(segment.points.back().time_from_start) -
                         seconds(segment.points.front().time_from_start))));
  struct Window {
    double left, right;
    std::array<double, 3> old_times, new_times;
    Trajectory curve;
  };
  std::vector<Window> windows;
  double shift = 0.;
  auto speed = [&](const TrajectorySample &value) {
    double squared = 0.;
    for (auto column : selected) squared += value.velocity[column] * value.velocity[column];
    return std::sqrt(squared);
  };
  TrajectorySampler source_sampler(source);
  for (size_t boundary = 1; boundary + 1 < boundaries.size(); ++boundary) {
    const double center = boundaries[boundary];
    std::vector<std::pair<double, double>> left, right;
    double max_left = 0., max_right = 0.;
    for (const auto &entry : source.points) {
      const double t = seconds(entry.time_from_start);
      if (t >= boundaries[boundary - 1] && t < center) {
        const double at = speed(source_sampler.sample(t));
        left.emplace_back(t, at);
        max_left = std::max(max_left, at);
      }
      if (t > center && t <= boundaries[boundary + 1]) {
        const double at = speed(source_sampler.sample(t));
        right.emplace_back(t, at);
        max_right = std::max(max_right, at);
      }
    }
    if (left.empty() || right.empty()) continue;
    auto before = std::find_if(left.rbegin(), left.rend(), [&](const auto &sample) {
      return sample.second >= std::max(.45 * max_left, 1e-5);
    });
    auto after = std::find_if(right.begin(), right.end(), [&](const auto &sample) {
      return sample.second >= std::max(.45 * max_right, 1e-5);
    });
    if (before == left.rend() || after == right.end()) continue;
    const double l = before->first, r = after->first;
    if (!windows.empty() && l < windows.back().right - 1e-8) continue;
    auto first = source_sampler.sample(l);
    auto middle = source_sampler.sample(center);
    auto last = source_sampler.sample(r);
    Eigen::VectorXd incoming = middle.position - first.position,
                    outgoing = last.position - middle.position;
    const double dl = incoming.norm(), dr = outgoing.norm();
    if (std::min(dl, dr) < 1e-7) continue;
    incoming /= dl;
    outgoing /= dr;
    const double pace = std::min(speed(first), speed(last));
    Eigen::VectorXd direction = incoming + outgoing;
    if (contacts.size() == segments.size()) {
      if (contacts[boundary] && !contacts[boundary - 1])
        direction = outgoing;
      else if (contacts[boundary - 1] && !contacts[boundary])
        direction = incoming;
    }
    if (direction.norm() < 1e-4 || incoming.dot(outgoing) < -.98) continue;
    direction.normalize();
    // 接缝加速度为零，五次 Bézier 两侧靠近接缝的控制点为
    // q ± v*h/5 和 q ± 2*v*h/5。用原窗口估算速度上限，保留接触方向。
    double entry_cap = pace, exit_cap = pace;
    for (size_t i = 0; i < selected.size() && !bounds.empty(); ++i) {
      const auto range = bounds.find(arm[i]);
      if (range == bounds.end()) continue;
      const auto j = selected[i];
      const double q = middle.position[j], d = direction[j];
      if (std::abs(d) < 1e-12) continue;
      const auto [lo, hi] = range->second;
      const double before_room = d > 0. ? q - lo : hi - q;
      const double after_room = d > 0. ? hi - q : q - lo;
      entry_cap = std::min(entry_cap, before_room / (.4 * std::abs(d) * (center - l)));
      exit_cap = std::min(exit_cap, after_room / (.4 * std::abs(d) * (r - center)));
    }
    const double through = std::min(entry_cap, exit_cap);
    if (through <= 1e-5) continue;
    middle.velocity = direction * through;
    middle.acceleration.setZero();
    // 受限侧沿用原时长，另一侧按实际过渡速度计算，避免先压缩再触发重定时。
    const double ld = entry_cap < pace ? center - l :
        std::min(center - l, std::max(.02, 1.1 * dl / std::max(.5 * (speed(first) + through), 1e-6)));
    const double rd = exit_cap < pace ? r - center :
        std::min(r - center, std::max(.02, 1.1 * dr / std::max(.5 * (speed(last) + through), 1e-6)));
    const std::array<double, 3> mapped{l + shift, l + shift + ld, l + shift + ld + rd};
    Trajectory curve;
    curve.joint_names = source.joint_names;
    curve.points = {trajectory_data::point(first, mapped[0]), trajectory_data::point(middle, mapped[1]), trajectory_data::point(last, mapped[2])};
    windows.push_back({l, r, {l, center, r}, mapped, curve});
    shift += ld + rd - (r - l);
  }
  auto map_time = [&](double t) {
    double value = t;
    for (const auto &window : windows) {
      if (t > window.right + 1e-9)
        value += (window.new_times[2] - window.new_times[0]) - (window.right - window.left);
      else if (t >= window.left - 1e-9) {
        const int half = t <= window.old_times[1] ? 0 : 1;
        return window.new_times[half] + (t - window.old_times[half]) *
                                            (window.new_times[half + 1] - window.new_times[half]) /
                                            (window.old_times[half + 1] - window.old_times[half]);
      }
    }
    return value;
  };
  std::set<double> source_times;
  for (const auto &entry : source.points) source_times.insert(seconds(entry.time_from_start));
  for (const auto &window : windows)
    for (double t : window.old_times) source_times.insert(t);
  Trajectory base;
  base.joint_names = source.joint_names;
  base.header = source.header;
  for (double time : source_times) {
    auto sample = source_sampler.sample(time);
    const double mapped = map_time(time);
    for (const auto &window : windows)
      if (time >= window.left - 1e-9 && time <= window.right + 1e-9) {
        sample = sample_trajectory(window.curve, mapped);
        break;
      }
    auto packed = trajectory_data::point(sample, mapped);
    if (!base.points.empty() && packed.time_from_start == base.points.back().time_from_start) {
      base.points.back() = std::move(packed);
    } else {
      base.points.push_back(std::move(packed));
    }
  }
  struct Bump {
    double center, width, amount;
  };
  std::vector<Bump> bumps;
  auto clock = [&](double t) {
    std::array<double, 3> result{t, 1., 0.};
    for (const auto &bump : bumps) {
      const double z = (t - bump.center) / bump.width, weight = bump.amount * std::exp(-.5 * z * z);
      result[0] +=
          bump.amount * bump.width * std::sqrt(M_PI / 2.) *
          (std::erf(z / std::sqrt(2.)) - std::erf(-bump.center / bump.width / std::sqrt(2.)));
      result[1] += weight;
      result[2] -= weight * z / bump.width;
    }
    return result;
  };
  Trajectory result;
  for (int iteration = 0; iteration < 24; ++iteration) {
    result = base;
    for (size_t i = 0; i < result.points.size(); ++i) {
      auto &entry = result.points[i];
      const auto warp = clock(seconds(base.points[i].time_from_start));
      const auto velocity = trajectory_data::vector(base.points[i].velocities);
      entry.velocities = trajectory_data::list(velocity / warp[1]);
      entry.accelerations = trajectory_data::list(trajectory_data::vector(base.points[i].accelerations) / (warp[1] * warp[1]) -
                                 velocity * warp[2] / std::pow(warp[1], 3));
      entry.time_from_start = duration(warp[0]);
    }
    const auto [worst_ratio, worst_index] = retiming_peak(result, selected, limits);
    if (worst_ratio <= 1.001) break;
    if (iteration == 23) throw TrajectoryCandidateRejected("local retiming failed dynamic limits");
    const double left = seconds(base.points[worst_index].time_from_start),
                 right = seconds(base.points[worst_index + 1].time_from_start),
                 center = (left + right) * .5;
    bumps.push_back(
        {center, std::max(.2, 2 * (right - left)), (worst_ratio - 1.) * clock(center)[1] * 1.08});
  }
  std::vector<double> mapped_boundaries;
  for (double boundary : boundaries) mapped_boundaries.push_back(clock(map_time(boundary))[0]);
  for (size_t i = 1; i + 1 < mapped_boundaries.size(); ++i)
    if (speed(sample_trajectory(result, mapped_boundaries[i])) < 1e-5)
      throw std::runtime_error("via waypoint cannot be passed continuously");
  validate_dynamics(result, arm, limits);
  return {std::move(result), std::move(mapped_boundaries)};
}

}  // namespace curobo_ros_cpp
