// SPDX-License-Identifier: Apache-2.0
#include "curobo_ros_cpp/detail/contact_axis.hpp"
#include "curobo_ros_cpp/detail/cloud_passage.hpp"
#include "curobo_ros_cpp/detail/collision_descent.hpp"
#include "curobo_ros_cpp/wrist_coupling.hpp"
#include <stdexcept>

using namespace curobo_ros_cpp;

static void check_cloud_passage() {
  using V = Eigen::Vector3d;
  constexpr double pitch = .02;
  const V target(.9, .2, 1.2), outside(.35, .2, 1.2);
  std::vector<V> rim, points;
  for (int i = -10; i <= 10; ++i)
    for (int j = -10; j <= 10; ++j) {
      points.push_back(target + pitch * V(7, i, j));
      if (std::max(std::abs(i), std::abs(j)) >= 9)
        rim.push_back(target + pitch * V(-10, i, j));
    }
  if (!detail::cloud_slabs(points, pitch, 32).empty())
    throw std::runtime_error("a single plane cannot define a cavity");
  points.insert(points.end(), rim.begin(), rim.end());
  const auto slabs = detail::cloud_slabs(points, pitch, 5);
  if (slabs.size() != 5 || !detail::cloud_slabs(points, pitch, 4).empty())
    throw std::runtime_error("cloud cover ignored obstacle capacity");
  points.push_back(target + V(-.10, .12, .12));
  if (!detail::cloud_slabs(points, pitch, 5).empty())
    throw std::runtime_error("uncovered voxel was dropped");
  const auto extra = detail::cloud_slabs(points, pitch, 6);
  if (extra.size() != 6) throw std::runtime_error("failed to preserve a protrusion");
  for (const auto &p : points)
    if (std::none_of(extra.begin(), extra.end(), [&](const detail::CloudSlab &s) {
          return ((p - s.center.cast<double>()).cwiseAbs().array() + .5 * pitch <=
                  .5 * s.size.cast<double>().array()).all();
        })) throw std::runtime_error("missing cell in GPU envelope");

  const Eigen::AngleAxisd yaw(.35, V::UnitZ());
  for (V &p : rim) p = yaw * p;
  const auto delta = detail::cloud_passage_exit(yaw * target, yaw * outside, rim, pitch, .005);
  if (delta.norm() < .2 || delta.normalized().dot(yaw * (-V::UnitX())) < .99)
    throw std::runtime_error("incorrect exit direction for a rotated opening");
  rim.push_back(yaw * (target + V(-.04, 0., 0.)));
  if (!detail::cloud_passage_exit(yaw * target, yaw * outside, rim, pitch, .005).isZero())
    throw std::runtime_error("center obstruction ignored");
}

int main() {
  for (double delta : {-1., 0., 1.}) {
    for (double phase : {.125, .5, .875}) {
      for (double bend : {-2., -.1, .1, 2.}) {
        const double offset = detail::monotone_bend(delta, phase, bend);
        double previous = 0.;
        for (int i = 1; i <= 128; ++i) {
          const double u = i / 128.;
          const double t = u < phase ? u / phase : (1. - u) / (1. - phase);
          const double q = delta * u + offset * t * t * (3. - 2. * t);
          if ((q - previous) * delta < -1e-12 || (delta == 0. && q != 0.))
            throw std::runtime_error("monotone seed reversed a joint");
          previous = q;
        }
        if (previous != delta) throw std::runtime_error("monotone seed moved its endpoint");
      }
    }
  }
  for (int n : {7, 14}) {
    Eigen::VectorXd g = Eigen::VectorXd::Zero(n);
    int count = 0;
    detail::collision_directions(g, [&](const auto &) { ++count; });
    if (count) throw std::runtime_error("flat cost invented a steering direction");
    g[0] = 3.;
    g[n - 1] = -4.;
    Eigen::VectorXd sum = Eigen::VectorXd::Zero(n);
    detail::collision_directions(g, [&](const Eigen::VectorXd &d) {
      if (std::abs(d.dot(g) - g.norm()) > 1e-10) throw std::runtime_error("lost descent");
      sum += d;
      ++count;
    });
    if (count != 2 * n + 1 || !sum.isApprox(count * g.normalized()))
      throw std::runtime_error("unbalanced steering directions");
  }
  check_cloud_passage();
  const auto indices = arm_columns({"j6", "j1", "j5", "j7", "head"},
                                   {"j1", "j2", "j3", "j4", "j5", "j6", "j7"});
  if (indices.size() != 4 || indices[0].wrist() || indices[0].column != 1 ||
      !indices[1].wrist() || indices[1].column != 2 || indices[2].column != 0 ||
      !indices[3].wrist() || indices[3].column != 3)
    throw std::runtime_error("model arm layout mixed up chain order and trajectory columns");

  const ToolPoses contact{{"left", Transform::Identity()}, {"right", Transform::Identity()}};
  auto requested = contact;
  requested.at("left").translation().z() = .10;
  requested.at("right").translation().x() = .08;
  const auto both = contact_axis_target(contact, requested, .65);
  if (std::abs(both.at("left").translation().z() - .065) > 1e-10 ||
      std::abs(both.at("right").translation().x() - .052) > 1e-10 ||
      !contact_axis_target(contact, requested, .50).empty())
    throw std::runtime_error("contact policy must preserve both axes and minimum stroke");
}
