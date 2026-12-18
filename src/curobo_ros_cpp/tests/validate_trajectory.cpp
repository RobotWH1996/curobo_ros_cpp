// SPDX-License-Identifier: Apache-2.0
#include "curobo_ros_cpp/trajectory.hpp"
#include "curobo_ros_cpp/detail/c2_path.hpp"

using namespace curobo_ros_cpp;

int main() {
  // Check asymmetric rest-to-rest motions including zero coast and zero
  // constant-acceleration intervals. Each jerk switch must fall on a tick.
  for (double d : {.0001, .01, .1, .7, 3.}) {
    auto profile = detail::AxisTiming::solve(1./d, 3./d, 20./d);
    constexpr double dt = .02;
    profile.align_to_grid(dt);
    const int ticks = std::lround(profile.total / dt);
    const auto start = profile.at(-dt), end = profile.at(profile.total+dt);
    if (start.q != 0. || end.q != 1. || start.v || end.v || start.a || end.a)
      throw std::runtime_error("axis hold mismatch");
    for (int k = 1; k <= ticks; ++k) {
      const auto a = profile.at((k-1)*dt), b = profile.at(k*dt);
      const double jerk = (b.a-a.a)/dt;
      if (b.q + 1.e-12 < a.q || std::abs(b.v)*d > 1.+1.e-10 ||
          std::abs(b.a)*d > 3.+1.e-10 || std::abs(jerk)*d > 20.+1.e-10 ||
          std::abs(a.q+dt*(a.v+dt*(a.a/2.+dt*jerk/6.))-b.q) > 1.e-10 ||
          std::abs(a.v+dt*(a.a+dt*jerk/2.)-b.v) > 1.e-10)
        throw std::runtime_error("axis timing discontinuity or dynamic limit violation");
    }
  }
  const std::vector<std::string> axes{"a", "b"};
  const DynamicLimits bounds{Eigen::Vector2d(1.,2.), Eigen::Vector2d(3.,4.), Eigen::Vector2d(20.,32.)};
  // Exercise triangular jerk, constant acceleration and speed-limited cruise.
  for (const float distance : {.001f, .3f, 2.f}) {
    const auto path = detail::blend_c2_path({{0.f, 0.f}, {distance, -distance}}, axes, bounds, .02, 20., 1.);
    if (path.points.empty()) throw std::runtime_error("missing C2 chord");
    validate_dynamics(path, axes, bounds);
    double previous = 0.;
    for (const auto &p : path.points) {
      if (p.positions[0] < previous - 1.e-9 || std::abs(p.positions[0]+p.positions[1]) > 1.e-9)
        throw std::runtime_error("C2 chord reversal or drift");
      previous = p.positions[0];
    }
    if (previous != distance) throw std::runtime_error("incorrect C2 goal");
  }
  const std::vector<std::vector<float>> bend{{0.f,0.f},{.4f,0.f},{.4f,.4f}};
  double gap = 1.;
  for (double scale : {1., .5, .25}) {
    const auto path = detail::blend_c2_path(bend, axes, bounds, .02, 20., scale);
    if (path.points.empty()) throw std::runtime_error("missing C2 corner");
    validate_dynamics(path, axes, bounds);
    double nearest = 1.;
    for (const auto &p : path.points)
      nearest = std::min(nearest, std::hypot(p.positions[0] - .4, p.positions[1]));
    if (nearest >= gap) throw std::runtime_error("C2 corner not shrinking");
    gap = nearest;
    for (const auto *end : {&path.points.front(), &path.points.back()})
      for (size_t j = 0; j < axes.size(); ++j)
        if (end->velocities[j] != 0. || end->accelerations[j] != 0.)
          throw std::runtime_error("nonstationary C2 endpoint");
  }
  if (!detail::blend_c2_path(bend, axes, bounds, .02, .01, 1.).points.empty())
    throw std::runtime_error("C2 budget not enforced");

  Trajectory input;
  input.joint_names = {"joint"};
  // Acceleration in normalized time is .75 + 1.6u - 14.4u² + 12.8u³.
  // All nine old retiming samples pass, but the peak between them exceeds the limit.
  const double h = .16;
  auto &first = input.points.emplace_back();
  first.positions = {0.};
  first.velocities = {0.};
  first.accelerations = {.75};
  auto &last = input.points.emplace_back();
  last.time_from_start = duration(h);
  last.positions = {h * h * (.75 / 2. + 1.6 / 6. - 14.4 / 12. + 12.8 / 20.)};
  last.velocities = {h * (.75 + 1.6 / 2. - 14.4 / 3. + 12.8 / 4.)};
  last.accelerations = {.75 + 1.6 - 14.4 + 12.8};
  const DynamicLimits limits{Eigen::VectorXd::Constant(1, 2.),
                             Eigen::VectorXd::Constant(1, .75),
                             Eigen::VectorXd::Constant(1, 100.)};
  bool rejected = false;
  try {
    validate_dynamics(input, input.joint_names, limits);
  } catch (const TrajectoryCandidateRejected &error) {
    rejected = std::string(error.what()).find("trajectory acceleration limit exceeded") == 0;
  }
  if (!rejected) throw std::runtime_error("acceleration peak should reject the original trajectory");
  if (!trajectory_needs_retiming(input, input.joint_names, limits))
    throw std::runtime_error("retiming missed an acceleration peak between samples");

  const auto retimed = blend_trajectories({input}, input.joint_names, limits, {false}).trajectory;
  validate_dynamics(retimed, input.joint_names, limits, .0001);
  if (seconds(retimed.points.back().time_from_start) <= h ||
      std::abs(retimed.points.back().positions[0] - input.points.back().positions[0]) > 1e-12)
    throw std::runtime_error("retiming must slow down and retain the original endpoint");

  Trajectory left = retimed;
  left.joint_names = {"left"};
  Trajectory right = retimed;
  right.joint_names = {"right"};
  stretch_trajectory(right, 2.);
  const std::array<std::vector<std::string>, 2> arms{{{"left"}, {"right"}}};
  const auto paired = synchronized_phase({&left, &right}, arms, {});
  const double end = seconds(right.points.back().time_from_start);
  if (paired.joint_names != std::vector<std::string>{"left", "right"} ||
      seconds(paired.points.back().time_from_start) != end)
    throw std::runtime_error("paired trajectory order or timing mismatch");
  for (int i = 0; i <= 16; ++i) {
    const auto q = sample_trajectory(paired, end * i / 16.).position;
    if (std::abs(q[0] - q[1]) > 1e-7)
      throw std::runtime_error("synchronized arm paths drifted");
  }
  const auto parked = synchronized_phase({&left, nullptr}, arms, {{"right", .3}});
  for (const auto &point : parked.points)
    if (point.positions[1] != .3 || point.velocities[1] != 0. || point.accelerations[1] != 0.)
      throw std::runtime_error("stationary arm moved during synchronization");

  const auto stopped_leg = [](std::initializer_list<double> positions) {
    Trajectory leg;
    leg.joint_names = {"joint"};
    for (double position : positions) {
      auto &point = leg.points.emplace_back();
      point.positions = {position};
      point.velocities = {0.};
      point.accelerations = {0.};
      point.time_from_start = duration(2. * (leg.points.size() - 1));
    }
    return leg;
  };
  const auto inbound = stopped_leg({0., .1, .2});
  const auto outbound = stopped_leg({.2, .3, .4});
  const auto blended = blend_trajectories({inbound, outbound}, input.joint_names, limits, {false, false});
  const auto via = sample_trajectory(blended.trajectory, blended.boundaries.at(1));
  if (std::abs(via.position[0] - .2) > 1e-9 || via.velocity[0] <= 1e-5)
    throw std::runtime_error("stopped graph segments must blend through the exact moving via");
  validate_dynamics(blended.trajectory, input.joint_names, limits, .0001);
  for (double scale : {.5, .25}) {
    for (bool entering : {true, false}) {
      const auto path = blend_trajectories({inbound, outbound}, input.joint_names, limits,
                                           {!entering, entering}, scale);
      const auto join = sample_trajectory(path.trajectory, path.boundaries.at(1));
      if (std::abs(join.position[0] - .2) > 1e-9 || join.velocity[0] <= 1e-5 ||
          path.trajectory.points.front().positions != inbound.points.front().positions ||
          std::abs(path.trajectory.points.back().positions[0] - .4) > 1e-9)
        throw std::runtime_error("scaled window changed the via, stopped, or shifted an endpoint");
      validate_dynamics(path.trajectory, input.joint_names, limits, .0001);
    }
  }

  auto near_edge = stopped_leg({.2, .21, .3, .4});
  near_edge.points[1].time_from_start = duration(2. - 1e-9);
  near_edge.points[1].velocities = {.01};
  near_edge.points[2].velocities = {.06};
  const auto aligned = blend_trajectories({inbound, near_edge}, input.joint_names, limits,
                                          {false, true}, .5);
  if (aligned.trajectory.points.size() != inbound.points.size() + near_edge.points.size() ||
      aligned.boundaries.back() > 20. ||
      sample_trajectory(aligned.trajectory, aligned.boundaries[1]).velocity[0] <= 1e-5)
    throw std::runtime_error("a rounded blend edge introduced a stop or excessive retiming");
  validate_dynamics(aligned.trajectory, input.joint_names, limits, .0001);

  for (const auto &blocked : {stopped_leg({.2, .1}), stopped_leg({.2, .2})}) {
    for (double scale : {1., .5, .25}) {
      bool rejected = false;
      try {
        blend_trajectories({inbound, blocked}, input.joint_names, limits, {false, false}, scale);
      } catch (const TrajectoryCandidateRejected &error) {
        rejected = std::string(error.what()) == "via waypoint cannot be passed continuously";
      }
      if (!rejected) throw std::runtime_error("a reversing or stationary via must remain rejected");
    }
  }
}
