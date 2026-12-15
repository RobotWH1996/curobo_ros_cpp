// SPDX-License-Identifier: Apache-2.0
// 用机器人连杆网格或碰撞球识别本体点，保留保守的过滤超时处理。
#include "mesh_queries.hpp"
#include <algorithm>
#include <fcl/narrowphase/detail/primitive_shape_algorithm/sphere_triangle.h>
#include <limits>

namespace curobo_ros_cpp {

namespace {
// 点云滤除在连杆局部坐标系中进行，网格不需要逐点复制或变换。
// 以球心到 OBB 的最短距离剪枝，叶节点沿用 FCL 的球-三角形相交判定。
bool near_surface(const Transform &at, const fcl::Sphered &probe, const MeshGeometry &mesh) {
  const double radius = probe.radius + 1e-7;
  std::vector<int> stack{0};
  while (!stack.empty()) {
    const auto &node = mesh.model->getBV(stack.back());
    stack.pop_back();
    const auto &box = node.bv.obb;
    const Eigen::Vector3d local = box.axis.transpose() * (at.translation() - box.To);
    if ((local.cwiseAbs() - box.extent).cwiseMax(0.).squaredNorm() > radius * radius) continue;
    if (node.isLeaf()) {
      const auto &tri = mesh.faces.at(node.primitiveId());
      const auto &a = mesh.vertices.at(tri[0]);
      const auto &b = mesh.vertices.at(tri[1]);
      const auto &c = mesh.vertices.at(tri[2]);
      // FCL 的投影测试会把法向为零的退化面判为命中，不能据此删除环境点。
      if ((b - a).cross(c - a).squaredNorm() == 0.) continue;
      if (fcl::detail::sphereTriangleIntersect<double>(probe, at, a, b, c, nullptr, nullptr, nullptr))
        return true;
    } else {
      stack.push_back(node.leftChild());
      stack.push_back(node.rightChild());
    }
  }
  return false;
}

bool inside_mesh(const Eigen::Vector3d &point, const MeshGeometry &mesh) {
  const Eigen::Vector3d direction =
      Eigen::Vector3d(1., .1732050807569, .2718281828459).normalized();
  std::vector<double> hits;
  // 沿原射线遍历 FCL 已建好的局部 OBB 树。包围盒只作宽筛，叶子仍按原三角形求交。
  std::vector<int> stack{0};
  while (!stack.empty()) {
    const auto &node = mesh.model->getBV(stack.back());
    stack.pop_back();
    if (!node.isLeaf()) {
      const auto &box = node.bv.obb;
      const Eigen::Vector3d local = box.axis.transpose() * (point - box.To);
      const Eigen::Vector3d ray = box.axis.transpose() * direction;
      double lo = 0., hi = std::numeric_limits<double>::infinity();
      for (int k = 0; k < 3; ++k) {
        const double extent = box.extent[k] + 1e-7;
        if (std::abs(ray[k]) < 1e-14) {
          if (std::abs(local[k]) > extent) hi = -1.;
        } else {
          const double a = (-extent - local[k]) / ray[k], b = (extent - local[k]) / ray[k];
          lo = std::max(lo, std::min(a, b));
          hi = std::min(hi, std::max(a, b));
        }
        if (lo > hi) break;
      }
      if (lo <= hi) {
        stack.push_back(node.leftChild());
        stack.push_back(node.rightChild());
      }
      continue;
    }
    const auto &face = mesh.faces.at(node.primitiveId());
    const auto &a = mesh.vertices.at(face[0]);
    const auto edge1 = mesh.vertices.at(face[1]) - a;
    const auto edge2 = mesh.vertices.at(face[2]) - a;
    const Eigen::Vector3d h = direction.cross(edge2);
    const double determinant = edge1.dot(h);
    if (std::abs(determinant) < 1e-12) continue;
    const auto s = point - a;
    const double u = s.dot(h) / determinant;
    if (u < -1e-10 || u > 1. + 1e-10) continue;
    const Eigen::Vector3d q = s.cross(edge1);
    const double v = direction.dot(q) / determinant;
    if (v < -1e-10 || u + v > 1. + 1e-10) continue;
    const double t = edge2.dot(q) / determinant;
    if (t > 1e-10) hits.push_back(t);
  }
  std::sort(hits.begin(), hits.end());
  hits.erase(std::unique(hits.begin(), hits.end(),
                         [](double a, double b) { return std::abs(a - b) < 1e-8; }),
             hits.end());
  return hits.size() % 2 == 1;
}
}  // namespace

// 判断点是否落在运动连杆里。预算用完就停，剩下的点不算本体。
std::vector<bool> RobotModel::self_mask(const std::vector<Point> &points, const JointMap &state,
                                        const std::string &group, double padding, double budget_ms,
                                        bool &timed_out) const {
  return self_mask_for_voxels(points, state, group, padding, budget_ms, timed_out, {});
}

std::vector<bool> RobotModel::self_mask_for_voxels(
    const std::vector<Point> &points, const JointMap &state, const std::string &group,
    double padding, double budget_ms, bool &timed_out, const std::vector<size_t> &slots,
    const std::vector<bool> &protected_points) const {
  if (!protected_points.empty() && protected_points.size() != points.size())
    throw std::invalid_argument("protected point count mismatch");
  if (!slots.empty() && slots.size() != points.size())
    throw std::invalid_argument("voxel slot count mismatch");
  std::vector<bool> has_environment(slots.empty() ? 0 : points.size());
  std::lock_guard<std::mutex> guard(query_mutex_);
  const auto started = Clock::now();
  const auto transforms = forward(state);
  const auto moving = moving_links(group);
  std::vector<bool> remove(points.size(), false);
  timed_out = false;
  struct Box {
    Eigen::Vector3d lower, upper;
    Transform inverse;
    const MeshGeometry *mesh;
  };
  std::vector<Box> boxes;
  for (const auto &mesh : meshes_) {
    if (!moving.count(mesh.link)) continue;
    const auto &pose = transforms.at(mesh.link);
    Eigen::Vector3d lower = Eigen::Vector3d::Constant(1e9);
    Eigen::Vector3d upper = Eigen::Vector3d::Constant(-1e9);
    for (int corner = 0; corner < 8; ++corner) {
      const Eigen::Vector3d local((corner & 1) ? mesh.upper.x() : mesh.lower.x(),
                                  (corner & 2) ? mesh.upper.y() : mesh.lower.y(),
                                  (corner & 4) ? mesh.upper.z() : mesh.lower.z());
      const Eigen::Vector3d world = pose * local;
      lower = lower.cwiseMin(world);
      upper = upper.cwiseMax(world);
    }
    lower.array() -= padding;
    upper.array() += padding;
    boxes.push_back({lower, upper, pose.inverse(), &mesh});
  }
  const fcl::Sphered probe(std::max(padding, 1e-9));
  for (size_t i = 0; i < points.size(); ++i) {
    if (!protected_points.empty() && protected_points[i]) continue;
    // 代表点是该槽的第一个环境点。找到它之后，其余样本不再影响选择。
    if (!slots.empty() && has_environment.at(slots[i])) continue;
    if (budget_ms > 0. && elapsed_ms(started) > budget_ms) {
      timed_out = true;
      break;
    }
    const Eigen::Vector3d world = points[i].cast<double>();
    for (size_t box_index = 0; box_index < boxes.size(); ++box_index) {
      const auto &box = boxes[box_index];
      if ((world.array() < box.lower.array()).any() || (world.array() > box.upper.array()).any())
        continue;
      const Eigen::Vector3d point = box.inverse * world;
      const auto &mesh = *box.mesh;
      if ((point.array() < (mesh.lower.array() - padding)).any() ||
          (point.array() > (mesh.upper.array() + padding)).any())
        continue;
      Transform at = Transform::Identity();
      at.translation() = point;
      if (near_surface(at, probe, mesh) ||
          (mesh.watertight && inside_mesh(point, mesh))) {
        remove[i] = true;
        break;
      }
    }
    if (!slots.empty() && !remove[i]) has_environment[slots[i]] = true;
  }
  return remove;
}
std::vector<bool> RobotModel::self_sphere_mask(const std::vector<Point> &points,
                                               const JointMap &state,
                                               const std::string &group,
                                               const std::vector<size_t> &slots,
                                               const std::vector<bool> &protected_points) const {
  if ((!slots.empty() && slots.size() != points.size()) ||
      (!protected_points.empty() && protected_points.size() != points.size()))
    throw std::invalid_argument("self-filter point count mismatch");
  std::vector<bool> has_environment(slots.empty() ? 0 : points.size());
  const auto transforms = forward(state);
  struct LinkSpheres {
    Eigen::Vector3d lower = Eigen::Vector3d::Constant(1e9);
    Eigen::Vector3d upper = Eigen::Vector3d::Constant(-1e9);
    std::vector<Sphere> spheres;
  };
  std::vector<LinkSpheres> groups;
  Eigen::Vector3d all_lower = Eigen::Vector3d::Constant(1e9);
  Eigen::Vector3d all_upper = Eigen::Vector3d::Constant(-1e9);
  size_t total_spheres = 0;
  for (const auto &link : moving_links(group)) {
    const auto found = self_filter_spheres_.find(link);
    if (found == self_filter_spheres_.end() || found->second.empty()) continue;
    const auto &pose = transforms.at(link);
    LinkSpheres entry;
    entry.spheres.reserve(found->second.size());
    for (const auto &sphere : found->second) {
      const Eigen::Vector3d center = pose * sphere.center;
      const double radius = std::sqrt(sphere.radius_squared);
      const Eigen::Vector3d offset(radius, radius, radius);
      entry.lower = entry.lower.cwiseMin(center - offset);
      entry.upper = entry.upper.cwiseMax(center + offset);
      entry.spheres.push_back({center, sphere.radius_squared, sphere.physical_radius});
    }
    all_lower = all_lower.cwiseMin(entry.lower);
    all_upper = all_upper.cwiseMax(entry.upper);
    total_spheres += entry.spheres.size();
    groups.push_back(std::move(entry));
  }
  if (total_spheres == 0) throw std::runtime_error("no self-filter collision spheres for " + group);
  std::vector<bool> mask(points.size(), false);
  for (size_t i = 0; i < points.size(); ++i) {
    if (!protected_points.empty() && protected_points[i]) continue;
    if (!slots.empty() && has_environment.at(slots[i])) continue;
    const Eigen::Vector3d point = points[i].cast<double>();
    if ((point.array() < all_lower.array()).any() || (point.array() > all_upper.array()).any()) {
      if (!slots.empty()) has_environment[slots[i]] = true;
      continue;
    }
    for (const auto &entry : groups) {
      if ((point.array() < entry.lower.array()).any() || (point.array() > entry.upper.array()).any())
        continue;
      if (std::any_of(entry.spheres.begin(), entry.spheres.end(), [&](const Sphere &sphere) {
            return (point - sphere.center).squaredNorm() < sphere.radius_squared;
          })) {
        mask[i] = true;
        break;
      }
    }
    if (!slots.empty() && !mask[i]) has_environment[slots[i]] = true;
  }
  return mask;
}

}  // namespace curobo_ros_cpp
