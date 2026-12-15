// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curobo_robot_runtime/motion_planner.h>
#include <string>
#include <vector>

namespace curobo_ros_cpp {

std::string timeopt_capacity_note(const curobo::robot::TimeOptCapacityDiagnostics &diagnostics);
std::string timeopt_candidate_note(
    const std::vector<curobo::robot::TimeOptCandidateDiagnostics> &candidates);

std::string rrt_failure(const curobo::robot::RrtDiagnostics &stats);

}  // namespace curobo_ros_cpp
