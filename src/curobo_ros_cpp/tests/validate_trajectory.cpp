// SPDX-License-Identifier: Apache-2.0
#include "curobo_ros_cpp/trajectory.hpp"

using namespace curobo_ros_cpp;

namespace {
// 接触段沿第二个关节反向进入。旧过渡速度会令接缝前的第二关节越过限位。
void check_position_aware_blend() {
  const DynamicLimits limits{Eigen::Vector2d(2., 2.), Eigen::Vector2d(8., 8.),
                             Eigen::Vector2d(90., 90.)};
  for (double sign : {-1., 1.}) {
    auto segment = [sign](double x, double y, double dx, double dy) {
      Trajectory tr;
      tr.joint_names = {"x", "y"};
      for (int i = 0; i <= 50; ++i) {
        const double t = i / 50.;
        const double p = t*t*t*(10. - 15.*t + 6.*t*t);
        const double v = 30.*t*t*(1.-t)*(1.-t);
        const double a = 60.*t*(1.-t)*(1.-2.*t);
        auto &pt = tr.points.emplace_back();
        pt.time_from_start = duration(t);
        pt.positions = {x + dx*p, sign*(y + dy*p)};
        pt.velocities = {dx*v, sign*dy*v};
        pt.accelerations = {dx*a, sign*dy*a};
      }
      return tr;
    };
    const auto before = segment(0., .999, .2, 0.);
    const auto after = segment(.2, .999, .12, -.12);
    const auto path = blend_trajectories({before, after}, before.joint_names, limits,
                                         {false, true}, {{"y", {-1., 1.}}});
    const auto at = sample_trajectory(path.trajectory, path.boundaries.at(1));
    if (at.velocity[0] <= 1.e-5 || std::abs(at.velocity[0] + sign*at.velocity[1]) > 1.e-6)
      throw std::runtime_error("lost contact direction or stopped at blend");
    TrajectorySampler sampler(path.trajectory);
    for (double t = 0.; t <= path.boundaries.back(); t += .0005)
      if (std::abs(sampler.sample(t).position[1]) > 1. + 1.e-8)
        throw std::runtime_error("blend crosses joint limit");
    validate_dynamics(path.trajectory, before.joint_names, limits, .0005);
  }
}

void check_gripper_overlay() {
  // 近距离预抓取中夹爪到位时间在一个臂关节节点之后约 43 微秒。
  const double until = .55 * .0036638760854362114 / .042;
  for (const double knot : {.047936, .047979329, .047979331, .048021, .035}) {
    Trajectory arm;
    arm.joint_names = {"arm", "gripper"};
    for (double t : {0., knot, .065, .1}) {
      auto &p = arm.points.emplace_back();
      p.time_from_start = duration(t);
      p.positions = {2.9 + .05*t, -.0036638760854362114};
      p.velocities = {.05, 0.};
      p.accelerations = {0., 0.};
    }
    const auto original = arm;
    overlay_gripper(arm, "gripper", arm.points.front().positions[1], 0., until);
    const DynamicLimits limits{Eigen::VectorXd::Constant(1, 2.),
                               Eigen::VectorXd::Constant(1, 6.),
                               Eigen::VectorXd::Constant(1, 62.5)};
    validate_dynamics(arm, {"arm"}, limits);
    if (trajectory_needs_retiming(arm, {"arm"}, limits))
      throw std::runtime_error("gripper overlay changed arm dynamics");
    for (double t : {0., knot, until, .055, .1}) {
      const auto a = sample_trajectory(original, t);
      const auto b = sample_trajectory(arm, t);
      if (std::abs(a.position[0]-b.position[0]) > 1e-12 ||
          std::abs(a.velocity[0]-b.velocity[0]) > 1e-9 ||
          std::abs(a.acceleration[0]-b.acceleration[0]) > 1e-6)
        throw std::runtime_error("gripper overlay changed arm motion");
    }
    if (arm.points.back().positions[1] != 0. || seconds(arm.points.back().time_from_start) != .1)
      throw std::runtime_error("gripper endpoint or arm duration changed");
  }
}
}  // namespace

int main() {
  check_position_aware_blend();
  check_gripper_overlay();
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
}
