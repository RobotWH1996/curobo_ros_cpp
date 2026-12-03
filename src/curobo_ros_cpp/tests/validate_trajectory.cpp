// SPDX-License-Identifier: Apache-2.0
#include "curobo_ros_cpp/trajectory.hpp"

using namespace curobo_ros_cpp;

int main() {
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
