// SPDX-License-Identifier: Apache-2.0
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include "curobo_ros_cpp/detail/collision_descent.hpp"
#include <algorithm>
#include <cmath>
#include <rclcpp/rclcpp.hpp>

namespace curobo_ros_cpp {
namespace {
using Vec = Eigen::Vector3d;
struct Contact {
  std::string link;
  Vec local = Vec::Zero(), normal = Vec::Zero();
  double depth = 0., radius = 0., phase = 0.;
};

// The signed distance inside a box uses the nearest face. A clamped point
// alone would give a zero direction at exactly the most obstructed samples.
struct Obstacles {
  struct Box { Vec center, half; Eigen::Matrix3d rotation; };
  std::vector<Box> boxes;
  const std::vector<Vec> &voxels;
  double half_pitch;

  Obstacles(const std::vector<curobo::robot::Cuboid> &fixed,
            const std::vector<curobo::robot::Cuboid> &placed,
            const std::vector<Vec> &points, double pitch) : voxels(points), half_pitch(pitch / 2.) {
    for (const auto *set : {&fixed, &placed}) {
      for (const auto &box : *set) {
        const auto &p = box.pose.position;
        const auto &q = box.pose.quaternion;
        const auto &d = box.dimensions;
        boxes.push_back({{p[0], p[1], p[2]}, {d[0]/2., d[1]/2., d[2]/2.},
                         Eigen::Quaterniond(q[0], q[1], q[2], q[3]).normalized().toRotationMatrix()});
      }
    }
  }

  void probe(const std::string &link, const Transform &frame, const Eigen::Vector4d &sphere,
             double phase, Contact &hit) const {
    const Vec center = frame * sphere.head<3>();
    const double radius = sphere.w();
    const auto test = [&](const Vec &local, const Vec &half, const Eigen::Matrix3d *rotation) {
      const Vec gap = local.cwiseAbs() - half;
      Eigen::Index axis;
      const double face = gap.maxCoeff(&axis);
      if (face >= radius - hit.depth) return;
      Vec normal = Vec::Zero();
      double distance = face;
      if (face <= 0.) {
        normal[axis] = std::copysign(1., local[axis]);
      } else {
        normal = local - local.cwiseMax(-half).cwiseMin(half);
        distance = normal.norm();
        if (distance >= radius - hit.depth) return;
        normal /= distance;
      }
      if (rotation) normal = *rotation * normal;
      hit = {link, sphere.head<3>(), normal, radius - distance, radius, phase};
    };
    for (const auto &box : boxes)
      test(box.rotation.transpose() * (center - box.center), box.half, &box.rotation);
    const double range = radius + half_pitch;
    auto it = std::lower_bound(voxels.begin(), voxels.end(), center.x() - range,
                               [](const Vec &p, double x) { return p.x() < x; });
    for (; it != voxels.end() && it->x() <= center.x() + range; ++it) {
      if (std::abs(it->y() - center.y()) <= range && std::abs(it->z() - center.z()) <= range)
        test(center - *it, Vec::Constant(half_pitch), nullptr);
    }
  }

  template <class Probes>
  Contact rigid_hit(const Probes &links, const std::map<std::string, Transform> &frames,
                    const std::string &tool, const Transform &shift, double margin) const {
    Contact hit;
    for (const auto &link : links) {
      if (!link.fixed_to_tool || link.tool != tool) continue;
      const Transform frame = shift * frames.at(link.name);
      for (auto sphere : link.spheres) {
        sphere.w() += margin;
        probe(link.name, frame, sphere, 1., hit);
      }
    }
    return hit;
  }
};
}  // namespace

bool NativePlanner::near_obstacle(const Group &group, const JointMap &state) const {
  const Obstacles scene(static_boxes_, placed_boxes_, probe_voxels_, world_pitch_);
  const auto frames = robot_.forward(state);
  Contact hit;
  for (const auto &link : group.probes) {
    const auto &frame = frames.at(link.name);
    for (auto sphere : link.spheres) {
      sphere.w() += settings.position_tolerance;
      scene.probe(link.name, frame, sphere, 0., hit);
      if (hit.depth > 0.) return true;
    }
  }
  return false;
}

bool NativePlanner::rigid_tool_obstructed(const Group &group, const JointMap &state,
                                          const std::map<std::string, Transform> &targets,
                                          double margin) const {
  const Obstacles scene(static_boxes_, placed_boxes_, probe_voxels_, world_pitch_);
  const auto frames = robot_.forward(state);
  for (const auto &[tool, pose] : targets) {
    const Transform shift = pose * frames.at(tool).inverse();
    if (scene.rigid_hit(group.probes, frames, tool, shift, margin).depth > 0.) return true;
  }
  return false;
}

std::vector<float> NativePlanner::link_seed(const Group &group, const JointMap &state,
                                            const std::vector<float> &start,
                                            const std::vector<float> &goals) const {
  if (static_boxes_.empty() && placed_boxes_.empty() && probe_voxels_.empty()) return {};
  const Obstacles scene(static_boxes_, placed_boxes_, probe_voxels_, world_pitch_);
  std::vector<float> paths(group.seeds * group.horizon * group.dof);
  auto sample = state;
  bool changed = false;
  std::map<std::string, Contact> worst;
  for (int seed = 0; seed < group.seeds; ++seed) {
    const auto *goal = goals.data() + seed * group.dof;
    const auto at = [&](double u) {
      for (int j = 0; j < group.dof; ++j)
        sample[group.names[j]] = (1. - u) * start[j] + u * goal[j];
      return robot_.forward(sample);
    };
    auto *path = paths.data() + seed * group.horizon * group.dof;
    for (int i = 0; i < group.horizon; ++i) {
      const float u = float(i) / (group.horizon - 1);
      for (int j = 0; j < group.dof; ++j) path[i * group.dof + j] = (1.F - u) * start[j] + u * goal[j];
    }
    // Repeated IK endpoints share the same chord within this solve only.
    const bool repeated = seed > 0 && std::equal(goal, goal + group.dof, goal - group.dof);
    if (!repeated) {
      worst.clear();
      for (int i = 1; i < group.knots; ++i) {
        const double u = double(i) / group.knots;
        const auto poses = at(u);
        for (const auto &link : group.probes) {
          auto &hit = worst[link.tool];
          const auto &frame = poses.at(link.name);
          for (const auto &sphere : link.spheres) scene.probe(link.name, frame, sphere, u, hit);
        }
      }
    }
    for (const auto &[tool, hit] : worst) {
      if (hit.depth <= 0.) continue;
      const auto poses = at(hit.phase);
      const Vec p = poses.at(hit.link) * hit.local;
      // The point Jacobian is evaluated at the actual link contact, not the TCP.
      Eigen::VectorXd normal_jacobian(group.dof);
      constexpr double step = 1e-5;
      for (int j = 0; j < group.dof; ++j) {
        auto displaced = sample;
        displaced[group.names[j]] += step;
        const Vec dp = robot_.forward(displaced).at(hit.link) * hit.local - p;
        normal_jacobian[j] = hit.normal.dot(dp) / step;
      }
      if (normal_jacobian.squaredNorm() < 1e-10) continue;
      const double clearance = hit.depth + std::max(settings.position_tolerance, hit.radius / 2.);
      const double gain = clearance * (1. + seed % 2) /
                          (normal_jacobian.squaredNorm() + clearance * clearance);
      Eigen::VectorXd gradient = normal_jacobian * gain;
      // Advance or delay the highest-leverage moving joint on alternate seeds.
      if (seed % 2) {
        int best = -1;
        double best_gain = 0.;
        for (int j = 0; j < group.dof; ++j) {
          const double gain = std::abs(gradient[j] * (goal[j] - start[j]));
          if (gain > best_gain) { best = j; best_gain = gain; }
        }
        if (best >= 0) {
          const double delta = goal[best] - start[best];
          gradient[best] = std::copysign(std::abs(delta) * (delta * gradient[best] > 0. ?
                                             1. - hit.phase : hit.phase), gradient[best]);
        }
        // Only change a redundant slot. Each distinct IK branch retains
        // its original avoidance direction and full range of motion.
        if (repeated) {
          Eigen::VectorXd monotone = gradient;
          for (int j = 0; j < group.dof; ++j)
            monotone[j] = detail::monotone_bend(goal[j] - start[j], hit.phase, gradient[j]);
          if (normal_jacobian.dot(monotone) >= clearance) gradient = monotone;
        }
      }
      for (int i = 1; i + 1 < group.horizon; ++i) {
        const double u = double(i) / (group.horizon - 1);
        const double x = u < hit.phase ? u / hit.phase : (1. - u) / (1. - hit.phase);
        for (int j = 0; j < group.dof; ++j) {
          auto &q = path[i * group.dof + j];
          q = std::clamp(float(q + gradient[j] * x * x * (3. - 2. * x)), group.lower[j], group.upper[j]);
        }
      }
      changed = true;
      RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"),
                   "OPT seed link=%s u=%.3f depth=%.4f normal=[%.3f %.3f %.3f]",
                   hit.link.c_str(), hit.phase, hit.depth, hit.normal.x(), hit.normal.y(), hit.normal.z());
    }
  }
  if (!changed) return {};
  return paths;
}

std::map<std::string, Transform> NativePlanner::clearance_ik_targets(
    const Group &group, const JointMap &state, const std::map<std::string, Transform> &targets) const {
  const Obstacles scene(static_boxes_, placed_boxes_, probe_voxels_, world_pitch_);
  const auto frames = robot_.forward(state);
  auto proposal = targets;
  bool changed = false;
  for (auto &[tool, pose] : proposal) {
    const Transform shift = pose * frames.at(tool).inverse();
    const auto hit = scene.rigid_hit(group.probes, frames, tool, shift, 0.);
    if (hit.depth <= 0.) continue;
    const Vec arm = shift * frames.at(hit.link) * hit.local - pose.translation();
    const Vec axis = arm.cross(hit.normal);
    // Use the existing task tolerances as a trust region, leaving room for IK error.
    const double angle = .9 * settings.orientation_tolerance;
    if (axis.norm() > 1e-8)
      pose.linear() = Eigen::AngleAxisd(angle, axis.normalized()) * pose.linear();
    pose.translation() += .9 * settings.position_tolerance * hit.normal;
    changed = true;
    RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"),
                "OPT endpoint link=%s depth=%.4f normal=[%.3f %.3f %.3f]",
                hit.link.c_str(), hit.depth, hit.normal.x(), hit.normal.y(), hit.normal.z());
  }
  if (!changed) return {};
  return proposal;
}
}  // namespace curobo_ros_cpp
