// SPDX-License-Identifier: Apache-2.0
// 解析传感器点云、坐标变换、裁剪和本体过滤。
#include "voxel_hash.hpp"
#include "curobo_ros_cpp/pointcloud.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <sensor_msgs/msg/point_field.hpp>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace curobo_ros_cpp {

namespace {
uint64_t unsigned_value(const uint8_t *data, size_t width, bool big_endian) {
  uint64_t value = 0;
  for (size_t i = 0; i < width; ++i)
    value |= static_cast<uint64_t>(data[big_endian ? width - 1 - i : i]) << (8 * i);
  return value;
}
float float_value(const uint8_t *data, bool big_endian) {
  const auto bits = static_cast<uint32_t>(unsigned_value(data, 4, big_endian));
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}
bool protected_label(const uint8_t *data, const sensor_msgs::msg::PointField *field,
                     bool big_endian) {
  if (!field) return false;
  const auto type = field->datatype;
  const size_t width = (type <= 2) ? 1 : (type <= 4) ? 2 : 4;
  const uint64_t value = unsigned_value(data + field->offset, width, big_endian);
  if (type == sensor_msgs::msg::PointField::INT8) return static_cast<int8_t>(value) > 0;
  if (type == sensor_msgs::msg::PointField::INT16) return static_cast<int16_t>(value) > 0;
  if (type == sensor_msgs::msg::PointField::INT32) return static_cast<int32_t>(value) > 0;
  return value > 0;
}
}  // namespace

// 裁剪并判断本体，再为每个体素选择需要保留的代表点。
PreparedCloud prepare_cloud(const sensor_msgs::msg::PointCloud2 &message, const Transform &to_base,
                            const PointCloudSettings &settings, const RobotModel &robot,
                            const JointMap &joints, const std::string &group) {
  const auto started = Clock::now();
  PreparedCloud output;
  output.raw_count = static_cast<size_t>(message.width) * message.height;
  std::map<std::string, const sensor_msgs::msg::PointField *> fields;
  for (const auto &field : message.fields) fields[field.name] = &field;
  for (const auto &name : {"x", "y", "z"}) {
    if (!fields.count(name) || fields.at(name)->datatype != sensor_msgs::msg::PointField::FLOAT32 ||
        static_cast<size_t>(fields.at(name)->offset) + 4 > message.point_step)
      throw std::runtime_error("PointCloud2 requires float32 xyz");
  }
  const auto label = fields.count("label") ? fields.at("label") : nullptr;
  if (label && (label->count != 1 || label->datatype < 1 || label->datatype > 6 ||
                static_cast<size_t>(label->offset) + (label->datatype <= 2   ? 1
                                                      : label->datatype <= 4 ? 2
                                                                             : 4) >
                    message.point_step))
    throw std::runtime_error("invalid point-cloud label field");
  if (message.row_step < static_cast<size_t>(message.width) * message.point_step ||
      message.data.size() < static_cast<size_t>(message.row_step) * message.height)
    throw std::runtime_error("truncated PointCloud2 data");
  auto inside = [&](const Point &point) {
    if ((point.cast<double>().array() < settings.lower.array()).any() ||
        (point.cast<double>().array() > settings.upper.array()).any())
      return false;
    for (const auto &box : settings.exclude_boxes)
      if (point.x() >= box[0] && point.y() >= box[1] && point.z() >= box[2] &&
          point.x() <= box[3] && point.y() <= box[4] && point.z() <= box[5])
        return false;
    return true;
  };
  // 字段位置每帧只解析一次，按原始顺序直接写入裁剪后的点和保护标签。
  const auto x = fields.at("x")->offset;
  const auto y = fields.at("y")->offset;
  const auto z = fields.at("z")->offset;
  std::vector<Point> cropped;
  std::vector<bool> cropped_labels;
  cropped.reserve(output.raw_count);
  cropped_labels.reserve(output.raw_count);
  for (uint32_t row = 0; row < message.height; ++row) {
    for (uint32_t column = 0; column < message.width; ++column) {
      const auto *data = message.data.data() + static_cast<size_t>(row) * message.row_step +
                         static_cast<size_t>(column) * message.point_step;
      const Point sensor(float_value(data + x, message.is_bigendian),
                         float_value(data + y, message.is_bigendian),
                         float_value(data + z, message.is_bigendian));
      if (!sensor.allFinite()) continue;
      if (settings.filter) {
        const auto range = sensor.norm();
        if (range <= settings.min_range || range >= settings.max_range) continue;
      }
      const Point point = (to_base * sensor.cast<double>()).cast<float>();
      if (!inside(point)) continue;
      cropped.push_back(point);
      cropped_labels.push_back(protected_label(data, label, message.is_bigendian));
    }
  }
  output.cropped_count = cropped.size();
  output.crop_ms = elapsed_ms(started);
  const auto voxel_started = Clock::now();
  struct Slot {
    int plain = -1;
    int marked = -1;
  };
  std::unordered_map<std::array<int64_t, 3>, Slot, detail::GridHash> occupied;
  // 分槽不丢点。普通点和受保护点各保留一个代表，保持原始出现顺序。
  std::vector<size_t> selected, slots;
  slots.reserve(cropped.size());
  for (size_t i = 0; i < cropped.size(); ++i) {
    std::array<int64_t, 3> key;
    for (int axis = 0; axis < 3; ++axis)
      key[axis] = static_cast<int64_t>(std::floor(cropped[i][axis] / settings.pitch));
    auto &slot = occupied[key];
    int &chosen = cropped_labels[i] ? slot.marked : slot.plain;
    if (chosen < 0) {
      chosen = static_cast<int>(selected.size());
      selected.push_back(i);
    }
    slots.push_back(chosen);
  }
  output.voxel_ms = elapsed_ms(voxel_started);

  std::vector<bool> mesh_remove, sphere_remove;
  if (settings.self_filter_mode != "off") {
    if (!settings.self_filter_use_spheres || settings.self_filter_sphere_compare) {
      const auto mesh_started = Clock::now();
      if (settings.self_filter_sphere_compare) {
        // 比较模式需要逐点差异，不能跳过同槽内的点。
        mesh_remove = robot.self_mask(cropped, joints, group, settings.self_filter_padding,
                                      settings.self_filter_budget_ms, output.mesh_filter_timed_out);
      } else {
        mesh_remove = robot.self_mask_for_voxels(
            cropped, joints, group, settings.self_filter_padding, settings.self_filter_budget_ms,
            output.mesh_filter_timed_out, slots, cropped_labels);
      }
      output.mesh_filter_ms = elapsed_ms(mesh_started);
    }
    if (settings.self_filter_use_spheres || settings.self_filter_sphere_compare) {
      const auto sphere_started = Clock::now();
      sphere_remove = settings.self_filter_sphere_compare
                          ? robot.self_sphere_mask(cropped, joints, group)
                          : robot.self_sphere_mask(cropped, joints, group, slots, cropped_labels);
      output.sphere_filter_ms = elapsed_ms(sphere_started);
    }
    if (settings.self_filter_sphere_compare) {
      for (size_t i = 0; i < cropped.size(); ++i) {
        if (cropped_labels[i]) continue;
        if (mesh_remove[i] && sphere_remove[i]) ++output.both_removed;
        else if (mesh_remove[i]) output.mesh_only.push_back(cropped[i]);
        else if (sphere_remove[i]) output.sphere_only.push_back(cropped[i]);
      }
    }
  }
  output.self_filter_ms =
      settings.self_filter_use_spheres ? output.sphere_filter_ms : output.mesh_filter_ms;
  const auto &remove = settings.self_filter_use_spheres ? sphere_remove : mesh_remove;
  const auto is_robot_point = [&](size_t index) {
    return !remove.empty() && remove[index];
  };
  const auto select_started = Clock::now();
  if (!remove.empty()) {
    for (size_t i = 0; i < cropped.size(); ++i) {
      auto &chosen = selected[slots[i]];
      // 仅当原代表点属于本体才替换。超时未检查的点按环境保留。
      if (remove[chosen] && !remove[i]) chosen = i;
    }
  }
  // apply 下限额只应约束进入碰撞场景的环境点；observe 仍保留原始代表点。
  if (settings.self_filter_mode == "apply" && selected.size() > settings.max_points) {
    selected.erase(std::remove_if(selected.begin(), selected.end(), [&](size_t i) {
      if (!is_robot_point(i) || cropped_labels[i]) return false;
      output.removed.push_back(cropped[i]);
      return true;
    }), selected.end());
  }
  if (selected.size() > settings.max_points) {
    std::vector<size_t> limited;
    limited.reserve(settings.max_points);
    for (size_t i = 0; i < settings.max_points; ++i) {
      const size_t index = settings.max_points == 1
                               ? 0
                               : i * (selected.size() - 1) / (settings.max_points - 1);
      limited.push_back(selected[index]);
    }
    selected = std::move(limited);
  }
  for (const auto index : selected) {
    output.input.push_back(cropped[index]);
    if (is_robot_point(index) && !cropped_labels[index])
      output.removed.push_back(cropped[index]);
    else
      output.environment.push_back(cropped[index]);
  }
  // 超时只是没滤完。已经判定的本体点删掉，没来得及看的点留下来，不再整帧退回未过滤点云。
  output.points = settings.self_filter_mode == "observe" ? output.input : output.environment;
  output.voxel_ms += elapsed_ms(select_started);
  return output;
}

}  // namespace curobo_ros_cpp
