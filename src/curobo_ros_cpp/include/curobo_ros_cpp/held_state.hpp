// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>
#include <functional>
#include "curobo_ros_cpp/types.hpp"

namespace curobo_ros_cpp {
struct RobotProfile;

Payloads load_held_state(const std::filesystem::path &path, const RobotProfile &profile);
void save_held_state(const std::filesystem::path &path, const RobotProfile &profile,
                     const Payloads &payloads, const std::function<void()> &publish_block = {});
}  // namespace curobo_ros_cpp
