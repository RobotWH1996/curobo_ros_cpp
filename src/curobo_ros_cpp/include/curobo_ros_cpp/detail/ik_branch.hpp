// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "curobo_ros_cpp/wrist_coupling.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <iomanip>
#include <sstream>
#include <random>
#include <string>
#include <vector>

namespace curobo_ros_cpp {

inline constexpr double ik_proximal_jump_rad = 1.4;

inline double joint_distance(const std::vector<float> &a, const std::vector<float> &b) {
  double squared = 0.;
  for (size_t j = 0; j < a.size(); ++j) {
    const double delta = static_cast<double>(b[j]) - a[j];
    squared += delta * delta;
  }
  return std::sqrt(squared);
}

template <typename Positions>
std::string wrist_coupling_failure(const std::vector<WristCouplingColumns> &wrists,
                                   const Positions &positions) {
  constexpr double degrees_per_radian = 180. / 3.14159265358979323846;
  for (const auto &wrist : wrists) {
    const double j6 = positions[wrist.j6];
    const double j7 = positions[wrist.j7];
    const double margin = wrist_coupling_margin(wrist.arm, j6, j7);
    if (margin >= -wrist_coupling_tolerance) continue;
    std::ostringstream detail;
    detail << std::fixed << std::setprecision(6)
           << wrist.arm << " J6/J7 coupled soft limit | J6=" << j6 * degrees_per_radian
           << " deg | J7=" << j7 * degrees_per_radian
           << " deg | margin=" << margin * degrees_per_radian << " deg";
    return detail.str();
  }
  return {};
}

class IkBranchMetric {
 public:
  IkBranchMetric(const std::vector<std::string> &names,
                 const std::map<std::string, std::vector<std::string>> &groups)
      : weights_(names.size(), 1.), wrists_(wrist_coupling_columns(names, groups)) {
    constexpr std::array<double, 7> arm_weights{4., 4., 3., 3., 1., 1., .5};
    for (const char *arm : {"left_arm", "right_arm"}) {
      const auto group = groups.find(arm);
      if (group == groups.end() || group->second.size() < arm_weights.size()) continue;
      for (const auto &joint : arm_columns(names, group->second)) {
        if (joint.axis >= arm_weights.size()) continue;
        weights_[joint.column] = arm_weights[joint.axis];
        (joint.wrist() ? distal_ : proximal_).push_back(joint.column);
      }
    }
  }

  double score(const std::vector<float> &start, const std::vector<float> &candidate) const {
    double cost = 0.;
    for (size_t i = 0; i < weights_.size(); ++i) {
      const double delta = double(candidate[i]) - double(start[i]);
      cost += weights_[i] * delta * delta;
    }
    // A small ranking penalty favors clearance to the firmware wrist boundary.
    // Callers apply the hard coupling limit before ranking.
    constexpr double preferred_margin = .08726646259971647;  // 5 degrees.
    for (const auto &wrist : wrists_) {
      const auto margin = wrist_coupling_margin(wrist.arm, candidate[wrist.j6], candidate[wrist.j7]);
      const double deficit = std::max(0., preferred_margin - margin);
      cost += 4. * deficit * deficit;
    }
    return cost;
  }

  double wrist_travel(const std::vector<float> &start, const std::vector<float> &end) const {
    double distance = 0.;
    for (const auto column : distal_) distance += std::abs(end[column] - start[column]);
    return distance;
  }

  double proximal_span(const std::vector<float> &start,
                       const std::vector<float> &candidate) const {
    double span = 0.;
    for (const auto column : proximal_)
      span = std::max(span, std::abs(double(candidate[column]) - double(start[column])));
    return span;
  }

 private:
  std::vector<double> weights_;
  std::vector<size_t> proximal_, distal_;
  std::vector<WristCouplingColumns> wrists_;
};

inline std::vector<float> make_local_ik_seeds(const std::vector<float> &start,
                                               const std::vector<float> &lower,
                                               const std::vector<float> &upper, int count) {
  constexpr std::array<float, 3> sigmas{.05F, .14F, .28F};
  constexpr float max_delta = .56F;
  std::mt19937 random(7919);
  std::normal_distribution<float> noise;
  std::vector<float> seeds;
  seeds.reserve(static_cast<size_t>(count) * start.size());
  for (int seed = 0; seed < count; ++seed)
    for (size_t joint = 0; joint < start.size(); ++joint) {
      const float delta = seed == 0 ? 0.F : noise(random) * sigmas[(seed - 1) % sigmas.size()];
      seeds.push_back(std::clamp(start[joint] + std::clamp(delta, -max_delta, max_delta),
                                 lower[joint], upper[joint]));
    }
  return seeds;
}

}  // namespace curobo_ros_cpp
