// SPDX-License-Identifier: Apache-2.0
// 构造体素网格和 ESDF 距离场，比较占据状态并排除指定区域。
#include "voxel_hash.hpp"
#include "curobo_ros_cpp/pointcloud.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace curobo_ros_cpp {

namespace {
using Grid = std::unordered_set<std::array<int64_t, 3>, detail::GridHash>;
Eigen::Vector3d voxel_origin(const std::vector<Point> &points, double pitch) {
  Eigen::Vector3d origin = points.front().cast<double>();
  for (const auto &point : points) origin = origin.cwiseMin(point.cast<double>());
  return origin.array() - pitch;
}
Grid occupied_voxels(const std::vector<Point> &points, const Eigen::Vector3d &origin, double pitch) {
  Grid voxels;
  voxels.reserve(points.size());
  for (const auto &point : points) {
    std::array<int64_t, 3> key;
    for (int axis = 0; axis < 3; ++axis)
      key[axis] = static_cast<int64_t>(std::floor((point[axis] - origin[axis]) / pitch));
    voxels.insert(key);
  }
  return voxels;
}
void fill_centers(const Grid &voxels, const Eigen::Vector3d &origin, double pitch,
                  std::vector<Eigen::Vector3d> &centers) {
  centers.reserve(voxels.size());
  for (const auto &key : voxels)
    centers.emplace_back(origin.x() + (static_cast<double>(key[0]) + .5) * pitch,
                         origin.y() + (static_cast<double>(key[1]) + .5) * pitch,
                         origin.z() + (static_cast<double>(key[2]) + .5) * pitch);
}
}  // namespace

// 每个保留点生成一个立方体，拼成环境网格。
curobo::robot::Mesh voxel_mesh(const std::vector<Point> &points, double pitch,
                               std::vector<Eigen::Vector3d> *centers) {
  if (centers) centers->clear();
  curobo::robot::Mesh mesh;
  mesh.name = "environment";
  if (points.empty()) return mesh;
  const auto origin = voxel_origin(points, pitch);
  const auto voxels = occupied_voxels(points, origin, pitch);
  if (centers) fill_centers(voxels, origin, pitch, *centers);
  // Faces are emitted only at occupied/empty interfaces, matching Mesh.from_pointcloud.
  constexpr std::array<std::array<int, 3>, 8> corners{
      {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
  constexpr std::array<std::array<int, 4>, 6> faces{
      {{0, 4, 7, 3}, {1, 2, 6, 5}, {0, 1, 5, 4}, {3, 7, 6, 2}, {0, 3, 2, 1}, {4, 5, 6, 7}}};
  constexpr std::array<std::array<int, 3>, 6> neighbors{
      {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}}};
  // The cross product must point from the occupied voxel to its empty neighbor.
  // Validate the exact triangle indices used below, including both halves of each quad.
  constexpr int split[2][3] = {{0, 1, 2}, {0, 2, 3}};
  static_assert([&] {
    for (size_t f = 0; f < faces.size(); ++f) {
      for (const auto &tri : split) {
        const auto &a = corners[faces[f][tri[0]]];
        const auto &b = corners[faces[f][tri[1]]];
        const auto &c = corners[faces[f][tri[2]]];
        for (int axis = 0; axis < 3; ++axis) {
          const int u = (axis + 1) % 3, v = (axis + 2) % 3;
          const int normal = (b[u] - a[u]) * (c[v] - a[v]) - (b[v] - a[v]) * (c[u] - a[u]);
          if (normal != neighbors[f][axis]) return false;
          if (normal && 2 * a[axis] - 1 != normal) return false;
        }
      }
    }
    return true;
  }(), "Voxel face winding must point toward the empty neighbor");
  std::unordered_map<std::array<int64_t, 3>, int32_t, detail::GridHash> vertex_map;
  std::vector<std::array<int64_t, 3>> ordered(voxels.begin(), voxels.end());
  std::sort(ordered.begin(), ordered.end());
  for (const auto &voxel : ordered)
    for (size_t face = 0; face < 6; ++face) {
      auto neighbor = voxel;
      for (int axis = 0; axis < 3; ++axis) neighbor[axis] += neighbors[face][axis];
      if (voxels.count(neighbor)) continue;
      std::array<int32_t, 4> indices;
      for (int corner = 0; corner < 4; ++corner) {
        auto key = voxel;
        for (int axis = 0; axis < 3; ++axis) key[axis] += corners[faces[face][corner]][axis];
        const auto found = vertex_map.emplace(key, static_cast<int32_t>(mesh.vertices.size()));
        indices[corner] = found.first->second;
        if (found.second)
          mesh.vertices.push_back({static_cast<float>(origin.x() + key[0] * pitch),
                                   static_cast<float>(origin.y() + key[1] * pitch),
                                   static_cast<float>(origin.z() + key[2] * pitch)});
      }
      for (const auto &tri : split)
        mesh.triangles.push_back({indices[tri[0]], indices[tri[1]], indices[tri[2]]});
    }
  return mesh;
}

std::vector<Eigen::Vector3d> voxel_centers(const std::vector<Point> &points, double pitch) {
  std::vector<Eigen::Vector3d> centers;
  if (points.empty()) return centers;
  const auto origin = voxel_origin(points, pitch);
  const auto voxels = occupied_voxels(points, origin, pitch);
  fill_centers(voxels, origin, pitch, centers);
  return centers;
}

bool same_voxel_occupancy(const std::vector<Point> &first, const std::vector<Point> &second,
                          double pitch) {
  if (first.empty() || second.empty()) return first.empty() && second.empty();
  const auto origin = voxel_origin(first, pitch);
  return origin == voxel_origin(second, pitch) &&
      occupied_voxels(first, origin, pitch) == occupied_voxels(second, origin, pitch);
}

// 去掉工件包围盒里的点，避免把手上或已放下的物体再当成障碍。
std::vector<Point> exclude_box(const std::vector<Point> &points, const Transform &at,
                               const Eigen::Vector3d &size) {
  std::vector<Point> result;
  result.reserve(points.size());
  const auto inverse = at.inverse();
  for (const auto &point : points)
    if (((inverse * point.cast<double>()).array().abs() > size.array() * .5).any())
      result.push_back(point);
  return result;
}

// 体素模式使用的距离场。网格模式不走这里。
std::vector<float> point_esdf(const std::vector<Point> &points, const Eigen::Vector3d &center,
                              const Eigen::Vector3d &dimensions, double pitch) {
  const Eigen::Array3d extent = (dimensions.array() / pitch - 1e-9).ceil();
  if (!center.allFinite() || !std::isfinite(pitch) || pitch <= 0. ||
      !extent.allFinite() || (extent <= 0.).any())
    throw std::invalid_argument("ESDF dimensions must be finite and positive");
  if (extent.prod() > 4000000) throw std::runtime_error("invalid ESDF capacity");
  const Eigen::Array3i shape = extent.cast<int>();
  const size_t count = static_cast<size_t>(shape.x()) * shape.y() * shape.z();
  const Eigen::Vector3d lower = center - shape.cast<double>().matrix() * pitch * .5;
  std::vector<float> distance(count, 1e10f);
  std::vector<bool> inside(count, false);
  const auto offset = [&](int x, int y, int z) {
    return (static_cast<size_t>(x) * shape.y() + y) * shape.z() + z;
  };
  for (const auto &point : points) {
    const Eigen::Array3d cell = ((point.cast<double>() - lower).array() / pitch).floor();
    if ((cell >= 0.).all() && (cell < extent).all()) {
      const Eigen::Array3i index = cell.cast<int>();
      distance[offset(index.x(), index.y(), index.z())] = 0.;
      inside[offset(index.x(), index.y(), index.z())] = true;
    }
  }
  if (std::none_of(inside.begin(), inside.end(), [](bool value) { return value; }))
    return std::vector<float>(count, 5.F);
  if (std::all_of(inside.begin(), inside.end(), [](bool value) { return value; })) {
    for (int x = 0; x < shape.x(); ++x)
      for (int y = 0; y < shape.y(); ++y)
        for (int z = 0; z < shape.z(); ++z) {
          const float steps = std::min({x + 1, shape.x() - x, y + 1, shape.y() - y, z + 1,
                                        shape.z() - z});
          distance[offset(x, y, z)] = -steps * static_cast<float>(pitch);
        }
    return distance;
  }
  auto edt = [&](std::vector<float> distance) {
    // Exact separable squared Euclidean distance transform.
    for (int axis = 0; axis < 3; ++axis) {
      const int a = (axis + 1) % 3, b = (axis + 2) % 3, n = shape[axis];
      std::vector<float> source(n), transformed(n), boundaries(n + 1);
      std::vector<int> sites(n);
      for (int ia = 0; ia < shape[a]; ++ia)
        for (int ib = 0; ib < shape[b]; ++ib) {
          Eigen::Array3i index;
          index[a] = ia;
          index[b] = ib;
          for (int q = 0; q < n; ++q) {
            index[axis] = q;
            source[q] = distance[offset(index.x(), index.y(), index.z())];
          }
          int k = 0;
          sites[0] = 0;
          boundaries[0] = -std::numeric_limits<float>::infinity();
          boundaries[1] = std::numeric_limits<float>::infinity();
          for (int q = 1; q < n; ++q) {
            float intersection;
            do {
              const int site = sites[k];
              intersection =
                  ((source[q] + q * q) - (source[site] + site * site)) / (2.f * (q - site));
              if (intersection <= boundaries[k])
                --k;
              else
                break;
            } while (k >= 0);
            ++k;
            sites[k] = q;
            boundaries[k] = intersection;
            boundaries[k + 1] = std::numeric_limits<float>::infinity();
          }
          k = 0;
          for (int q = 0; q < n; ++q) {
            while (boundaries[k + 1] < q) ++k;
            const auto delta = q - sites[k];
            transformed[q] = delta * delta + source[sites[k]];
          }
          for (int q = 0; q < n; ++q) {
            index[axis] = q;
            distance[offset(index.x(), index.y(), index.z())] = transformed[q];
          }
        }
    }
    return distance;
  };
  auto outside = edt(distance);
  for (size_t i = 0; i < count; ++i) distance[i] = inside[i] ? 1e10F : 0.F;
  auto inward = edt(distance);
  for (size_t i = 0; i < count; ++i)
    distance[i] = static_cast<float>((std::sqrt(outside[i]) - std::sqrt(inward[i])) * pitch);
  return distance;
}

}  // namespace curobo_ros_cpp
