// SPDX-License-Identifier: Apache-2.0
// 单次请求共享的起终状态、搜索缓冲和轨迹验收步骤。
#pragma once
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include <rclcpp/rclcpp.hpp>

namespace curobo_ros_cpp {

namespace detail {
Trajectory blend_prm_path(const std::vector<std::vector<float>> &path,
                          const std::vector<std::string> &names, const DynamicLimits &limits,
                          double dt, double budget);
}

struct NativePlanner::Roadmap {
  using Row = std::vector<float>;
  using Path = std::vector<Row>;
  using Poses = std::map<std::string, Transform>;

  Roadmap(NativePlanner &planner, Group &group, const JointMap &state,
          const Row &goal, bool mesh_along_path);
  PlanResult run(const std::vector<Path> &salvaged_rrt_paths);

 private:
  bool prepare_endpoints();
  bool try_cartesian_corridor(const Poses &fk_start, const Poses &fk_goal);
  bool try_bidirectional(const Poses &fk_goal);
  bool try_escape_optimization(std::vector<Path> &effective_rrt_paths);
  void legacy_search(const Poses &fk_start, const Poses &fk_goal,
                     const std::vector<Path> &effective_rrt_paths);

  float clamp_joint(int j, double v) const;
  std::vector<uint8_t> check_batched(const Path &samples);
  double distance(const Row &a, const Row &b) const;
  static double euclid_len(const Row &a, const Row &b);
  bool edge_clear(const Row &a, const Row &b, bool endpoints_checked = false);
  Path shortcut_polyline(Path poly);

  double segment_time(const Row &q0, const Row &q1) const;
  bool build_stop_trajectory(const Path &poly, Trajectory &out_traj, std::string &err_out,
                             bool full_mesh);
  bool build_smooth_polyline_trajectory(const Path &poly, Trajectory &out_traj,
                                        std::string &err_out);
  NativePlanner &planner;
  Group &group;
  const JointMap &state;
  const Row &goal;
  const bool mesh_along_path;
  const bool staged;
  const Clock::time_point roadmap_started = Clock::now();
  const rclcpp::Logger logger = rclcpp::get_logger("curobo_motion_planning_node");
  const Row start;
  Row plan_start;
  JointMap plan_start_state;
  bool used_start_escape = false;
  Path escape_bridge_nodes;
  DynamicLimits limits;
  Row scratch;
  PlanResult result;
};

}  // namespace curobo_ros_cpp
