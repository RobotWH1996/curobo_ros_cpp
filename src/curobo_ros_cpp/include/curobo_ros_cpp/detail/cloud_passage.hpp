// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace curobo_ros_cpp::detail {

struct CloudSlab {
  Eigen::Vector3f center;
  Eigen::Vector3f size;
};

// A single rectilinear cavity may have a fully occluded interior wall.
// Look for the back plane and a U-shaped rim in the *same* voxel grid.
// Keep a cover only if every measured cell is contained in a solid slab.
inline std::vector<CloudSlab> cloud_slabs(const std::vector<Eigen::Vector3d> &voxels, double pitch,
                                          size_t capacity) {
  using Vec = Eigen::Vector3d;
  if (voxels.empty() || !(pitch > 0.) || capacity < 5) return {};
  Vec low = voxels.front(), high = low;
  for (const auto &p : voxels) {
    low = low.cwiseMin(p);
    high = high.cwiseMax(p);
  }
  low.array() -= pitch / 2.;
  high.array() += pitch / 2.;
  const Vec size = high - low;
  if (size.minCoeff() < 8 * pitch) return {};
  std::vector<CloudSlab> best;
  int best_support = 0;
  for (int k = 0; k < 3; ++k) {
    const int u = (k + 1) % 3, v = (k + 2) % 3;
    for (int sign : {-1, 1}) {
      const auto depth = [&](const Vec &p) { return sign > 0 ? p[k] - low[k] : high[k] - p[k]; };
      const auto central = [&](const Vec &p, int axis) {
        return std::abs((p[axis] - low[axis]) / size[axis] - .5) < .22;
      };
      double back = size[k];
      int support = 0;
      for (const auto &p : voxels) {
        if (!central(p, u) || !central(p, v)) continue;
        back = std::min(back, depth(p) - .5 * pitch);
        ++support;
      }
      if (support < 12 || back < .6 * size[k]) continue;
      std::array<double, 4> thickness{};
      std::array<int, 4> rim{};
      for (const auto &p : voxels) {
        if (depth(p) >= back) continue;
        for (int i : {u, v}) {
          if (!central(p, i == u ? v : u)) continue;
          const bool positive = p[i] > (low[i] + high[i]) * .5;
          const int face = 2 * int(i == v) + int(positive);
          const double d = positive ? high[i] - p[i] : p[i] - low[i];
          if (d >= .4 * size[i]) continue;
          thickness[face] = std::max(thickness[face], d + pitch / 2.);
          if (depth(p) < 3 * pitch) ++rim[face];
        }
      }
      if (std::count_if(rim.begin(), rim.end(), [](int n) { return n >= 5; }) < 3) continue;
      for (int i = 0; i < 4; ++i) {
        if (thickness[i] == 0.) thickness[i] = thickness[i ^ 1];
        support += rim[i];
      }
      if (support <= best_support) continue;
      std::vector<CloudSlab> slabs;
      const auto add = [&](int axis, bool upper, double width) {
        Vec l = low, h = high;
        if (upper)
          l[axis] = high[axis] - width;
        else
          h[axis] = low[axis] + width;
        slabs.push_back({((l + h) * .5).cast<float>(), ((h - l).array() + 2e-6).matrix().cast<float>()});
      };
      add(k, sign > 0, size[k] - back);
      for (int i = 0; i < 4; ++i) add(i < 2 ? u : v, i % 2, thickness[i]);
      // Test the exact float geometry sent to CUDA. A protrusion must
      // keep its entire occupied cell, even if only one point supports it.
      bool covered = true;
      for (const Vec &p : voxels) {
        const auto contains = [&](const CloudSlab &s) {
          return ((p - s.center.cast<double>()).cwiseAbs().array() + pitch / 2. <=
                  .5 * s.size.cast<double>().array())
              .all();
        };
        if (std::any_of(slabs.begin(), slabs.end(), contains)) continue;
        const CloudSlab cell{p.cast<float>(), Eigen::Vector3f::Constant(float(pitch + 2e-6))};
        if (slabs.size() >= capacity || !contains(cell)) {
          covered = false;
          break;
        }
        slabs.push_back(cell);
      }
      if (covered) {
        best_support = support;
        best = std::move(slabs);
      }
    }
  }
  return best;
}

// A single view can miss the inside walls. Look for opposing edges and
// a third face in the same frontal slice without filling occluded space.
inline Eigen::Vector3d cloud_passage_exit(const Eigen::Vector3d &p, const Eigen::Vector3d &toward,
                                          const std::vector<Eigen::Vector3d> &voxels, double pitch,
                                          double padding) {
  using Vec = Eigen::Vector3d;
  const Vec move = toward - p;
  const double span = move.norm();
  if (voxels.empty() || !(pitch > 0.) || span < 4 * pitch) return Vec::Zero();
  std::vector<Vec> local;
  for (const auto &center : voxels)
    if ((center - p).squaredNorm() <= 3 * span * span) local.push_back(center - p);
  constexpr int min_support = 5;
  if (local.size() < 4 * min_support) return Vec::Zero();
  struct Slice {
    std::array<int, 4> edge{};
    int count = 0;
  };
  constexpr int headings = 36;
  const int depth_bins = std::min(256., std::ceil(span / pitch) + 2.);
  std::vector<Slice> bins(depth_bins);
  Vec best = Vec::Zero();
  double score = 0.;
  // Gravity supplies the up direction. Scan horizontal normals at 5 degree
  // intervals and orient each towards the other endpoint.
  for (int k = 0; k < headings; ++k) {
    const double yaw = k * std::acos(-1.) / headings;
    Vec axis(std::cos(yaw), std::sin(yaw), 0.);
    if (move.dot(axis) < 0.) axis = -axis;
    const double available = move.dot(axis) - padding;
    if (available <= 3 * pitch) continue;
    const Vec side(-axis.y(), axis.x(), 0.);
    std::fill(bins.begin(), bins.end(), Slice{});
    double limit = available;
    int ahead = 0;
    for (const Vec &v : local) {
      const double d = v.dot(axis);
      if (d < 0.) continue;
      const double u = side.dot(v), z = v.z();
      if (std::hypot(u, z) < 1.5 * pitch) limit = std::min(limit, d);
      if (std::max(std::abs(u), std::abs(z)) > span) continue;
      ++ahead;
      if (d >= pitch * depth_bins) continue;
      const int idx = std::min(depth_bins - 1, int(d / pitch));
      auto &bin = bins[idx];
      ++bin.count;
      if (std::abs(u) >= 2 * pitch && std::abs(z) < 3 * pitch) ++bin.edge[u > 0.];
      if (std::abs(z) >= 2 * pitch && std::abs(u) < 3 * pitch) ++bin.edge[2 + (z > 0.)];
    }
    ahead -= bins[0].count + bins[1].count + bins[2].count;
    for (int i = 2; i + 1 < depth_bins; ++i) {
      ahead -= bins[i + 1].count;
      const double reach = (i + 2) * pitch + padding;
      if (reach >= available) break;
      int support = 0;
      for (int e = 0; e < 4; ++e)
        support += bins[i - 1].edge[e] + bins[i].edge[e] + bins[i + 1].edge[e] >= min_support;
      if (support < 3 || ahead > bins[i].count / 2) continue;
      const double weight = bins[i].count + .5 * (bins[i - 1].count + bins[i + 1].count);
      if (weight > score) {
        // A blocked high-confidence opening must not be replaced by a
        // weaker oblique slice that happens to miss the obstruction.
        if (reach < limit)
          best = reach * axis;
        else
          best.setZero();
        score = weight;
      }
    }
  }
  return best;
}
}  // namespace curobo_ros_cpp::detail
