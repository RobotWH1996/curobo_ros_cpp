// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <Eigen/Core>
#include <algorithm>

namespace curobo_ros_cpp::detail {
// Smoothstep's peak slope is 1.5. The two half-intervals impose
// opposite limits on the bend that preserves the chord's direction.
inline double monotone_bend(double delta, double phase, double offset) {
  const double span = delta / 1.5;
  const double a = -span * phase, b = span * (1. - phase);
  return std::clamp(offset, std::min(a, b), std::max(a, b));
}

// The input is the negative central difference of a sampled collision
// penalty. Tangential steering leaves the first-order descent unchanged.
template <class Emit>
void collision_directions(Eigen::VectorXd descent, const Emit &emit) {
  if (descent.isZero()) return;
  descent.normalize();
  emit(descent);
  for (Eigen::Index j = 0; j < descent.size(); ++j) {
    Eigen::VectorXd tangent = -descent[j] * descent;
    tangent[j] += 1.;
    if (tangent.isZero()) continue;
    emit(descent + tangent);
    emit(descent - tangent);
  }
}
}  // namespace curobo_ros_cpp::detail
