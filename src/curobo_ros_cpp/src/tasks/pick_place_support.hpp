// SPDX-License-Identifier: Apache-2.0
// 每个抓放任务独占的场景恢复守卫与轨迹分块发布器。
#pragma once
#include "curobo_ros_cpp/node.hpp"
#include <algorithm>

namespace curobo_ros_cpp {

namespace tasks {
// 仅在同次调用、同一场景和载荷下复用整轨验收。expand_trajectory 只补静止夹爪，
// arm_path 会清零首尾导数，若这会改变插值曲线则仍应重验。
inline bool reusable_approach(const PlanResult &part, const std::vector<std::string> &arm) {
  const auto &path = part.trajectory;
  if (!part.success || !part.mesh_validated || path.joint_names != arm || path.points.empty())
    return false;
  auto stationary = [&](const auto &v) {
    return v.size() == arm.size() && std::all_of(v.begin(), v.end(), [](double x) { return x == 0.; });
  };
  for (const auto *pt : {&path.points.front(), &path.points.back()})
    if (!stationary(pt->velocities) || !stationary(pt->accelerations)) return false;
  return true;
}

struct RestoreWorld {
  NativePlanner *planner;
  rclcpp::Logger logger;
  Payloads payloads;
  std::optional<WorldState> world;
  uint64_t generation = 0;
  bool payloads_changed = false;

  void capture() {
    payloads = planner->payloads();
    world = planner->world_state();
    generation = planner->world_generation();
  }

  void set_payloads(const Payloads &value) {
    payloads_changed = true;
    planner->set_payloads(value);
  }

  void keep_payloads() { payloads_changed = false; }

  double finish() noexcept {
    if (!world) return 0.;
    auto previous = std::move(world);
    world.reset();
    const bool world_changed = planner->world_generation() != generation;
    if (!payloads_changed && !world_changed) return 0.;
    const auto started = Clock::now();
    try {
      if (payloads_changed) planner->set_payloads(payloads);
      if (world_changed) planner->restore_world(*previous);
    } catch (const std::exception &error) {
      RCLCPP_ERROR(logger, "Failed to restore planning scene: %s", error.what());
    } catch (...) {
      RCLCPP_ERROR(logger, "Unknown error restoring planning scene");
    }
    return elapsed_ms(started);
  }

  ~RestoreWorld() { finish(); }
};

// 同一任务的轨迹块共用首次发布时的时间戳，取消块也按顺序递增。
struct BlockStream {
  PlanningNode &node;
  const rclcpp::Publisher<interfaces::msg::TrajectoryBlock>::SharedPtr &publisher;
  const std::string &task_id;
  Trajectory &trajectory;
  bool enabled;
  uint32_t revision = 0;
  builtin_interfaces::msg::Time stamp{};

  void operator()(bool final, bool cancel) {
    if (!enabled) return;
    if (!revision) stamp = node.now();
    interfaces::msg::TrajectoryBlock block;
    block.task_id = task_id;
    block.block_index = ++revision;
    block.final = final;
    block.cancel = cancel;
    trajectory.header.frame_id = node.base;
    trajectory.header.stamp = stamp;
    block.trajectory = trajectory;
    publisher->publish(block);
  }
};
}  // namespace tasks

}  // namespace curobo_ros_cpp
