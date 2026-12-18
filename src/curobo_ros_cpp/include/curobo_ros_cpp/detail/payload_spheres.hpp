// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <curobo_robot_runtime/attachment.h>

namespace curobo_ros_cpp::detail {
inline std::vector<curobo::robot::CollisionSphere> cover_payload_box(
    const Eigen::Vector3d &size, int capacity) {
  if (!size.allFinite() || (size.array() <= 0.).any() ||
      size.maxCoeff() > std::numeric_limits<float>::max())
    throw std::invalid_argument("payload dimensions must be finite and positive");
  if (capacity < 1) throw std::runtime_error("payload link has no attachment sphere slots");

  std::array<int, 3> divisions{1, 1, 1};
  double best_expansion = std::numeric_limits<double>::infinity();
  double best_radius = std::numeric_limits<double>::infinity();
  for (int x = 1; x <= capacity; ++x)
    for (int y = 1; y <= capacity / x; ++y)
      for (int z = 1; z <= capacity / (x * y); ++z) {
        const Eigen::Vector3d cell(size.x() / x, size.y() / y, size.z() / z);
        const double radius = cell.norm() * .5;
        // The largest excess over an actual box dimension is on the shortest cell axis.
        const double expansion = 2. * radius - cell.minCoeff();
        if (expansion < best_expansion || (expansion == best_expansion && radius < best_radius)) {
          best_expansion = expansion;
          best_radius = radius;
          divisions = {x, y, z};
        }
      }

  const auto [nx, ny, nz] = divisions;
  const Eigen::Vector3d cell(size.x() / nx, size.y() / ny, size.z() / nz);
  std::vector<curobo::robot::CollisionSphere> spheres;
  spheres.reserve(nx * ny * nz);
  const double padded_radius = best_radius + .001;
  for (int x = 0; x < nx; ++x)
    for (int y = 0; y < ny; ++y)
      for (int z = 0; z < nz; ++z) {
        const Eigen::Vector3d center = cell.cwiseProduct(Eigen::Vector3d(x + .5, y + .5, z + .5)) -
                                       size * .5;
        const Eigen::Vector3f packed = center.cast<float>();
        // Include the furthest corner of every cell, even after packing its center as floats.
        const double required_radius = padded_radius + (center - packed.cast<double>()).norm();
        float radius = static_cast<float>(required_radius);
        if (radius < required_radius)
          radius = std::nextafter(radius, std::numeric_limits<float>::infinity());
        spheres.push_back({{packed.x(), packed.y(), packed.z()}, radius});
      }
  return spheres;
}
}  // namespace curobo_ros_cpp::detail
