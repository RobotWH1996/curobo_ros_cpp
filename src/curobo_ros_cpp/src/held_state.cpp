// SPDX-License-Identifier: Apache-2.0
#include "curobo_ros_cpp/held_state.hpp"
#include "curobo_ros_cpp/robot_model.hpp"

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <system_error>
#include <unistd.h>

namespace curobo_ros_cpp {
namespace {
constexpr std::array<const char *, 2> arms{"left_arm", "right_arm"};

struct StoredPayload {
  Payload geometry;
  YAML::Node entry;
};

struct HeldState {
  std::map<std::string, StoredPayload> records;
  std::set<std::string> holding;
};

Eigen::Vector3d read_xyz(const YAML::Node &node) {
  if (!node.IsSequence() || node.size() != 3)
    throw std::invalid_argument("expected three xyz values");
  const auto xyz = vector3(node);
  if (!xyz.allFinite() || !xyz.cast<float>().allFinite())
    throw std::invalid_argument("xyz values are out of range");
  return xyz;
}

Transform read_pose(const YAML::Node &node) {
  const auto xyzw = node["quaternion_xyzw"];
  if (!xyzw.IsSequence() || xyzw.size() != 4)
    throw std::invalid_argument("expected four quaternion_xyzw values");
  const Eigen::Quaterniond rotation(xyzw[3].as<double>(), xyzw[0].as<double>(),
                                    xyzw[1].as<double>(), xyzw[2].as<double>());
  const double norm = rotation.norm();
  if (!std::isfinite(norm) || std::abs(norm - 1.) > 1e-6)
    throw std::invalid_argument("expected a unit quaternion");
  Transform pose = Transform::Identity();
  pose.translation() = read_xyz(node["xyz"]);
  pose.linear() = rotation.normalized().toRotationMatrix();
  return pose;
}

YAML::Node xyz_node(const Eigen::Vector3d &value) {
  YAML::Node node(std::array<double, 3>{value.x(), value.y(), value.z()});
  node.SetStyle(YAML::EmitterStyle::Flow);
  return node;
}

YAML::Node pose_node(const Transform &pose) {
  YAML::Node node;
  node["xyz"] = xyz_node(pose.translation());
  const Eigen::Quaterniond rotation(pose.linear());
  node["quaternion_xyzw"] =
      std::array<double, 4>{rotation.x(), rotation.y(), rotation.z(), rotation.w()};
  node["quaternion_xyzw"].SetStyle(YAML::EmitterStyle::Flow);
  return node;
}
HeldState read_held_state(const std::filesystem::path &path, const RobotProfile &profile,
                          std::optional<std::string> *previous = nullptr) {
  if (path.empty()) return {};
  try {
    const auto status = std::filesystem::symlink_status(path);
    if (!std::filesystem::exists(status)) return {};
    if (!std::filesystem::is_regular_file(status))
      throw std::invalid_argument("expected a regular file");
    const auto document = [&] {
      if (!previous) return YAML::LoadFile(path.string());
      std::ifstream input(path, std::ios::binary);
      if (!input) throw std::runtime_error("cannot read previous file for rollback");
      previous->emplace(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
      return YAML::Load(previous->value());
    }();
    if (!document.IsMap() || document["robot_id"].as<std::string>() != profile.id)
      throw std::invalid_argument("robot_id does not match the planning robot");
    const auto entries = document["payloads"];
    if (!entries.IsSequence())
      throw std::invalid_argument("payloads must be a sequence");
    HeldState state;
    const auto holding = document["holding"];
    for (const auto &entry : entries) {
      const auto group = entry["group"].as<std::string>();
      const auto tool = profile.tools.find(group);
      if ((group != "left_arm" && group != "right_arm") || tool == profile.tools.end() ||
          state.records.count(group))
        throw std::invalid_argument("unsupported or repeated arm: " + group);
      if (entry["tool_link"].as<std::string>() != tool->second)
        throw std::invalid_argument("tool_link does not match the planning robot: " + group);
      const auto size = read_xyz(entry["size"]);
      if ((size.array() <= 0.).any())
        throw std::invalid_argument("payload dimensions must be positive: " + group);
      state.records.emplace(group, StoredPayload{
          {group, size, read_pose(entry["in_tool"]), read_pose(entry["source_pose"])}, entry});
      if (!holding) state.holding.insert(group);
    }
    if (holding) {
      if (!holding.IsMap() || holding.size() != arms.size())
        throw std::invalid_argument("holding must define left_arm and right_arm");
      for (const auto *arm : arms) {
        const int value = holding[arm].as<int>();
        if (value != 0 && value != 1)
          throw std::invalid_argument(std::string("holding must be 0 or 1: ") + arm);
        if (value == 1) {
          if (!state.records.count(arm))
            throw std::invalid_argument(std::string("holding requires payload geometry: ") + arm);
          state.holding.insert(arm);
        }
      }
    }
    return state;
  } catch (const std::exception &error) {
    throw std::runtime_error("cannot load held state " + path.string() + ": " + error.what());
  }
}
}  // namespace

Payloads load_held_state(const std::filesystem::path &path, const RobotProfile &profile) {
  auto state = read_held_state(path, profile);
  Payloads payloads;
  for (const auto &arm : state.holding) payloads.push_back(std::move(state.records.at(arm).geometry));
  return payloads;
}

namespace {
std::string encode_held_state(HeldState state, const RobotProfile &profile,
                              const Payloads &payloads) {
  state.holding.clear();
  for (const auto &payload : payloads) {
    state.holding.insert(payload.group);
    YAML::Node entry;
    entry["group"] = payload.group;
    entry["tool_link"] = profile.tools.at(payload.group);
    entry["size"] = xyz_node(payload.size);
    entry["in_tool"] = pose_node(payload.in_tool);
    entry["source_pose"] = pose_node(payload.source_pose);
    state.records.insert_or_assign(payload.group, StoredPayload{payload, std::move(entry)});
  }
  YAML::Node document;
  document["robot_id"] = profile.id;
  for (const auto *arm : arms) document["holding"][arm] = state.holding.count(arm) ? 1 : 0;
  YAML::Node entries(YAML::NodeType::Sequence);
  for (const auto &record : state.records) entries.push_back(record.second.entry);
  document["payloads"] = entries;
  YAML::Emitter yaml;
  yaml.SetDoublePrecision(std::numeric_limits<double>::max_digits10);
  yaml << document;
  if (!yaml.good()) throw std::runtime_error("cannot encode held state: " + yaml.GetLastError());
  return std::string(yaml.c_str()) + "\n";
}

void write_held_state_file(const std::filesystem::path &path, const std::string &contents) {
  if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
  std::string temporary = path.string() + ".XXXXXX";
  const int fd = mkstemp(temporary.data());
  if (fd < 0)
    throw std::system_error(errno, std::generic_category(), "cannot create held state " + path.string());
  try {
    FILE *file = fdopen(fd, "w");
    if (!file) {
      const int error = errno;
      close(fd);
      throw std::system_error(error, std::generic_category(), "cannot open " + temporary);
    }
    int error = 0;
    if (std::fwrite(contents.data(), 1, contents.size(), file) != contents.size() ||
        std::fflush(file) != 0 || fsync(fd) != 0)
      error = errno ? errno : EIO;
    if (std::fclose(file) != 0 && error == 0) error = errno;
    if (error)
      throw std::system_error(error, std::generic_category(), "cannot write " + temporary);
    std::filesystem::rename(temporary, path);
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    throw;
  }
}
}  // namespace

void save_held_state(const std::filesystem::path &path, const RobotProfile &profile,
                     const Payloads &payloads, const std::function<void()> &publish_block) {
  if (path.empty()) {
    if (publish_block) publish_block();
    return;
  }
  std::optional<std::string> previous;
  auto state = read_held_state(path, profile, publish_block ? &previous : nullptr);
  write_held_state_file(path, encode_held_state(std::move(state), profile, payloads));
  if (!publish_block) return;
  try {
    publish_block();
  } catch (...) {
    try {
      if (previous) write_held_state_file(path, *previous);
      else std::filesystem::remove(path);
    } catch (const std::exception &error) {
      throw std::runtime_error(std::string("trajectory publication failed and held state rollback failed: ") +
                               error.what());
    }
    throw;
  }
}
}  // namespace curobo_ros_cpp
