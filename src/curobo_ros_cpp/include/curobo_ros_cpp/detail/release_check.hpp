// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "curobo_ros_cpp/native_planner.hpp"

namespace curobo_ros_cpp {
// Only a near-vertical release stroke may leave the contact region. Lateral
// transfers and wrist rotations must still clear the entire frozen scene.
inline bool release_lift(const Transform &placed, const Transform &target,
                         const PlannerSettings &settings) {
  const Eigen::Vector3d delta = target.translation() - placed.translation();
  const Eigen::Vector3d local = placed.linear().transpose() * delta;
  return delta.z() > delta.head<2>().norm() &&
         std::min(delta.head<2>().norm(), local.head<2>().norm()) <= settings.path_tolerance &&
         Eigen::Quaterniond(placed.linear()).angularDistance(Eigen::Quaterniond(target.linear())) <=
             settings.orientation_tolerance;
}

inline void validate_release_exit(NativePlanner &planner, const std::string &group,
                                  const JointMap &opened, const Trajectory &path) {
  Trajectory hold;
  hold.joint_names = path.joint_names;
  auto p = path.points.back();
  p.velocities.assign(p.positions.size(), 0.);
  p.accelerations.assign(p.positions.size(), 0.);
  p.time_from_start = duration(0.);
  hold.points.push_back(p);
  p.time_from_start = duration(planner.settings.dt);
  hold.points.push_back(p);
  planner.validate(group, opened, hold, true, std::nullopt, true);
}
}  // namespace curobo_ros_cpp
