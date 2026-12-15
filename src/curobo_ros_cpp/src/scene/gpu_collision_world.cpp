// SPDX-License-Identifier: Apache-2.0
// 构建碰撞场景，处理点云、静态障碍、放置物及携物状态。
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace curobo_ros_cpp {
namespace {
Transform native_pose(const curobo::robot::Pose &pose) {
  Transform at = Transform::Identity();
  at.translation() = Eigen::Vector3d(pose.position[0], pose.position[1], pose.position[2]);
  at.linear() = Eigen::Quaterniond(pose.quaternion[0], pose.quaternion[1], pose.quaternion[2],
                                   pose.quaternion[3])
                    .normalized()
                    .toRotationMatrix();
  return at;
}
curobo::robot::Pose native_pose(const Transform &pose) {
  curobo::robot::Pose result;
  for (int i = 0; i < 3; ++i) result.position[i] = pose.translation()[i];
  Eigen::Quaterniond q(pose.linear());
  result.quaternion = {static_cast<float>(q.w()), static_cast<float>(q.x()),
                       static_cast<float>(q.y()), static_cast<float>(q.z())};
  return result;
}
curobo::robot::Mesh box_mesh(const curobo::robot::Cuboid &box) {
  curobo::robot::Mesh mesh;
  mesh.name = box.name;
  mesh.pose = box.pose;
  for (int x : {-1, 1})
    for (int y : {-1, 1})
      for (int z : {-1, 1})
        mesh.vertices.push_back({x * box.dimensions[0] * .5F, y * box.dimensions[1] * .5F,
                                 z * box.dimensions[2] * .5F});
  mesh.triangles = {{{0, 4, 6}}, {{0, 6, 2}}, {{1, 3, 7}}, {{1, 7, 5}}, {{0, 1, 5}}, {{0, 5, 4}},
                    {{2, 6, 7}}, {{2, 7, 3}}, {{0, 2, 3}}, {{0, 3, 1}}, {{4, 5, 7}}, {{4, 7, 6}}};
  return mesh;
}
}  // namespace
// 静态盒子和网格只记录下来，下次重建场景时一并放进 GPU。
void NativePlanner::load_static_scene(const std::string &file) {
  const auto config = file.empty() ? YAML::Node(YAML::NodeType::Map) : YAML::LoadFile(file);
  std::vector<curobo::robot::Cuboid> boxes;
  std::vector<curobo::robot::Mesh> meshes;
  for (const auto &entry : config["cuboid"]) {
    curobo::robot::Cuboid box;
    box.name = entry.first.as<std::string>();
    const auto pose = entry.second["pose"].as<std::vector<float>>();
    if (pose.size() != 7) throw std::invalid_argument("static obstacle pose requires 7 values");
    for (int i = 0; i < 3; ++i) {
      box.dimensions[i] = entry.second["dims"][i].as<float>();
      box.pose.position[i] = pose[i];
    }
    for (int i = 0; i < 4; ++i) box.pose.quaternion[i] = pose[3 + i];
    boxes.push_back(box);
  }
  for (const auto &entry : config["mesh"]) {
    curobo::robot::Mesh mesh;
    mesh.name = entry.first.as<std::string>();
    const auto value = entry.second;
    if (!value["vertices"] || !value["faces"])
      throw std::invalid_argument("static mesh requires offline scene export");
    for (const auto &row : value["vertices"])
      mesh.vertices.push_back(row.as<std::array<float, 3>>());
    for (const auto &row : value["faces"])
      mesh.triangles.push_back(row.as<std::array<int32_t, 3>>());
    const auto pose = value["pose"].as<std::vector<float>>();
    for (int i = 0; i < 3; ++i) mesh.pose.position[i] = pose.at(i);
    for (int i = 0; i < 4; ++i) mesh.pose.quaternion[i] = pose.at(i + 3);
    meshes.push_back(std::move(mesh));
  }
  for (const auto &kind : {"sphere", "capsule", "cylinder", "voxel"})
    if (config[kind] && config[kind].size())
      throw std::invalid_argument("static primitive or voxel scene requires offline scene export");
  static_boxes_.swap(boxes);
  static_meshes_.swap(meshes);
  try {
    rebuild_world(world_state());
  } catch (...) {
    static_boxes_.swap(boxes);
    static_meshes_.swap(meshes);
    throw;
  }
}
// 放下的物体留在场景里，直到本任务结束被恢复。
void NativePlanner::add_placed_object(const Transform &pose, const Eigen::Vector3d &size) {
  curobo::robot::Cuboid box;
  box.name = "placed_" + std::to_string(placed_boxes_.size());
  box.pose = native_pose(pose);
  for (int i = 0; i < 3; ++i) box.dimensions[i] = size[i];
  if (placed_boxes_.size() >= max_placed_objects ||
      static_boxes_.size() + placed_boxes_.size() >= static_cast<size_t>(scene_->config().max_cuboids))
    throw std::runtime_error("placed object capacity exceeded");
  auto candidate = world_state();
  candidate.placed.push_back(std::move(box));
  rebuild_world(std::move(candidate));
}
// 拷贝当前障碍和已放置物体，供任务结束后恢复。
WorldState NativePlanner::world_state() const {
  return {world_points_, world_pitch_,      world_mode_,
          world_center_, world_dimensions_, placed_boxes_};
}
// 抓放结束或失败后回到任务开始时的障碍。
void NativePlanner::restore_world(const WorldState &state) {
  rebuild_world(state);
}
// 去掉已放置物体并重建场景。
void NativePlanner::clear_placed_objects() {
  if (world_valid_ && placed_boxes_.empty()) return;
  auto candidate = world_state();
  candidate.placed.clear();
  rebuild_world(std::move(candidate));
}
// 清空点云障碍，静态场景仍然保留。
void NativePlanner::clear_world() {
  rebuild_world({{}, world_pitch_, world_mode_, world_center_, world_dimensions_, placed_boxes_});
}
void NativePlanner::require_valid_world() const {
  if (!world_valid_) throw std::runtime_error("collision world requires successful rebuild");
  if (!payloads_valid_) throw std::runtime_error("collision payloads require successful update");
}
// 点云、静态物体、已放置物体和携物合成当前 GPU 场景。
void NativePlanner::rebuild_world(WorldState candidate) {
  ++world_generation_;
  world_valid_ = false;
  const auto &capacity = scene_->config();
  const bool has_points = !candidate.points.empty();
  const bool voxel = has_points && candidate.mode == "voxel";
  if (static_boxes_.size() + candidate.placed.size() > static_cast<size_t>(capacity.max_cuboids) ||
      static_meshes_.size() + (has_points && !voxel) > static_cast<size_t>(capacity.max_meshes))
    throw std::runtime_error("collision world exceeds obstacle capacity");
  if (has_points && (!std::isfinite(candidate.pitch) || candidate.pitch <= 0. ||
                     (candidate.mode != "mesh" && candidate.mode != "voxel")))
    throw std::invalid_argument("invalid pointcloud collision spacing or mode");

  std::vector<Eigen::Vector3d> vertices;
  std::vector<fcl::Triangle> faces;
  auto add_geometry = [&](const curobo::robot::Mesh &mesh) {
    const auto transform = native_pose(mesh.pose);
    const int offset = vertices.size();
    for (const auto &p : mesh.vertices)
      vertices.push_back(transform * Eigen::Vector3d(p[0], p[1], p[2]));
    for (const auto &face : mesh.triangles)
      faces.emplace_back(face[0] + offset, face[1] + offset, face[2] + offset);
  };
  for (const auto &mesh : static_meshes_) add_geometry(mesh);
  for (const auto &box : static_boxes_) add_geometry(box_mesh(box));
  for (const auto &box : candidate.placed) add_geometry(box_mesh(box));
  std::vector<Eigen::Vector3d> fcl_voxels;
  curobo::robot::Mesh mesh;
  curobo::robot::VoxelGrid grid;
  if (voxel) {
    const Eigen::Array3d shape = (candidate.dimensions.array() / candidate.pitch - 1e-9).ceil();
    if (!candidate.center.allFinite() || !shape.allFinite() || (shape <= 0.).any())
      throw std::invalid_argument("ESDF center and dimensions must be finite, dimensions positive");
    if (capacity.max_voxel_grids < 1 || shape.prod() > capacity.max_voxels_per_grid)
      throw std::runtime_error("pointcloud ESDF exceeds voxel capacity");
    const Eigen::Vector3d lower = candidate.center - shape.matrix() * candidate.pitch * .5;
    std::vector<Point> occupied;
    for (const auto &point : candidate.points) {
      const Eigen::Array3d index =
          ((point.cast<double>() - lower).array() / candidate.pitch).floor();
      if ((index >= 0.).all() && (index < shape).all())
        occupied.push_back(index.cast<float>().matrix());
    }
    fcl_voxels = voxel_centers(occupied, 1.);
    for (auto &center : fcl_voxels) center = lower + center * candidate.pitch;
    grid.name = "environment";
    for (int i = 0; i < 3; ++i) {
      grid.pose.position[i] = candidate.center[i];
      grid.dimensions[i] = shape[i] * candidate.pitch;
    }
    grid.voxel_size = candidate.pitch;
    grid.esdf = point_esdf(candidate.points, candidate.center, candidate.dimensions, candidate.pitch);
  } else if (has_points) {
    mesh = voxel_mesh(candidate.points, candidate.pitch, &fcl_voxels);
  }
  // All geometry and capacity checks precede mutation of the active GPU scene.
  scene_->clear();
  world_.reset();
  for (const auto &static_mesh : static_meshes_) scene_->add_mesh(static_mesh);
  for (const auto &box : static_boxes_) scene_->add_cuboid(box);
  for (const auto &box : candidate.placed) scene_->add_cuboid(box);
  if (voxel)
    world_ = scene_->add_voxel_grid(grid);
  else if (has_points)
    world_ = scene_->add_mesh(mesh);
  if (faces.empty() && fcl_voxels.empty())
    robot_.clear_environment();
  else
    robot_.set_environment(std::move(vertices), std::move(faces), std::move(fcl_voxels),
                           candidate.pitch);
  placed_boxes_ = std::move(candidate.placed);
  world_points_ = std::move(candidate.points);
  world_pitch_ = candidate.pitch;
  world_mode_ = std::move(candidate.mode);
  world_center_ = candidate.center;
  world_dimensions_ = candidate.dimensions;
  world_valid_ = true;
}
// 换一帧点云。mesh 和 voxel 的差别在重建时处理。
void NativePlanner::set_world(const std::vector<Point> &points, double pitch,
                              const std::string &mode, const Eigen::Vector3d &center,
                              const Eigen::Vector3d &dimensions) {
  if (world_valid_ && pitch == world_pitch_ && mode == world_mode_ && center == world_center_ &&
      dimensions == world_dimensions_) {
    if (points.size() == world_points_.size() &&
        std::equal(points.begin(), points.end(), world_points_.begin(),
                   [](const Point &a, const Point &b) { return a == b; }))
      return;
    if (mode == "mesh" && same_voxel_occupancy(points, world_points_, pitch)) {
      world_points_ = points;
      return;
    }
  }
  rebuild_world({points, pitch, mode, center, dimensions, placed_boxes_});
}
// 更新手上的工件，并让碰撞世界跟着变。
void NativePlanner::set_payloads(const Payloads &payloads) {
  payloads_valid_ = false;
  auto apply = [&](auto &groups) {
    for (auto &entry : groups) {
      auto &group = *entry.second;
      for (const auto &side : {"left_arm", "right_arm"})
        group.planner->detach_object(robot_.profile.payload_link(side));
      for (const auto &payload : payloads) {
        curobo::robot::SphereAttachment attachment;
        attachment.link_name = robot_.profile.payload_link(payload.group);
        const auto &value = payload.in_tool;
        const Eigen::Quaterniond q(value.linear());
        attachment.object_in_link.position = {static_cast<float>(value.translation().x()),
                                              static_cast<float>(value.translation().y()),
                                              static_cast<float>(value.translation().z())};
        attachment.object_in_link.quaternion = {
            static_cast<float>(q.w()), static_cast<float>(q.x()), static_cast<float>(q.y()),
            static_cast<float>(q.z())};
        const int cap = std::max(1, group.planner->attachment_sphere_capacity(attachment.link_name));
        // Aspect-ratio-aware face-inscribed sphere packing:
        // Avoids inflating thin plates by 2x+ vertically (unlike fixed 3x3x3) while tightly covering
        // all 6 faces (+2mm safety padding) and interior within the preallocated GPU sphere budget.
        const Eigen::Vector3d sz = payload.size.cwiseMax(1e-3);
        const double d_min = sz.minCoeff();
        const double d_max = sz.maxCoeff();
        const double r_base = std::min(0.5 * d_min, 0.5 * d_max / 2.5) + 0.002;
        const Eigen::Vector3d c_max(
            std::max(0.0, 0.5 * sz.x() - r_base),
            std::max(0.0, 0.5 * sz.y() - r_base),
            std::max(0.0, 0.5 * sz.z() - r_base));
        int best_nx = 1, best_ny = 1, best_nz = 1;
        double best_r = std::numeric_limits<double>::infinity();
        double best_gap = std::numeric_limits<double>::infinity();
        for (int nx = 1; nx <= cap; ++nx) {
          if (c_max.x() < 1e-4 && nx > 1) break;
          for (int ny = 1; ny <= cap / nx; ++ny) {
            if (c_max.y() < 1e-4 && ny > 1) break;
            for (int nz = 1; nz <= cap / (nx * ny); ++nz) {
              if (c_max.z() < 1e-4 && nz > 1) break;
              const double hx = (nx > 1) ? (c_max.x() / (nx - 1)) : c_max.x();
              const double hy = (ny > 1) ? (c_max.y() / (ny - 1)) : c_max.y();
              const double hz = (nz > 1) ? (c_max.z() / (nz - 1)) : c_max.z();
              const double r_gap = std::sqrt(hx * hx + hy * hy + hz * hz);
              const double r_eff = std::max(r_base, r_gap);
              if (r_eff < best_r - 1e-5 ||
                  (std::abs(r_eff - best_r) <= 1e-5 && r_gap < best_gap - 1e-5)) {
                best_r = r_eff;
                best_gap = r_gap;
                best_nx = nx;
                best_ny = ny;
                best_nz = nz;
              }
            }
          }
        }
        const float radius = static_cast<float>(best_r);
        auto coord = [](int idx, int n, double cm) -> float {
          if (n <= 1) return 0.F;
          return static_cast<float>(-cm + 2.0 * cm * static_cast<double>(idx) / (n - 1));
        };
        for (int x = 0; x < best_nx; ++x)
          for (int y = 0; y < best_ny; ++y)
            for (int z = 0; z < best_nz; ++z)
              attachment.spheres.push_back(
                  {{coord(x, best_nx, c_max.x()), coord(y, best_ny, c_max.y()),
                    coord(z, best_nz, c_max.z())},
                   radius});
        group.planner->attach_object(attachment);
      }
    }
  };
  apply(groups_);
  apply(mpc_groups_);
  payloads_ = payloads;
  payloads_valid_ = true;
}
}  // namespace curobo_ros_cpp
