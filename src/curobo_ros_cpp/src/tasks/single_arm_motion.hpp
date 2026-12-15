// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pick_place_support.hpp"

namespace curobo_ros_cpp::tasks {

Trajectory without_wheel_joints(const Trajectory &trajectory);

// 一个实例只处理一次单臂抓取或放置，夹爪动作划分轨迹块。
struct SingleArmMotion {
  PlanningNode &node;
  TaskResult &result;
  JointMap &current;
  Payload &object;
  RestoreWorld &restore;
  const DynamicLimits &dynamic;
  const std::function<void(const std::string &, const std::string &)> &feedback;
  std::function<void()> check;
  std::function<void()> refresh_world;
  std::function<void(Trajectory)> commit;

  void pick(const interfaces::msg::PickTask &task, bool stop_at_pick);
  void place(const interfaces::msg::PlaceTask &task);
  Trajectory arm_block();

  const std::string &group = object.group;
  const std::string &tool = node.robot->profile.tools.at(group);
  const std::string &gripper = node.robot->profile.grippers.at(group);
  const std::vector<std::string> &names = node.robot->full_joint_names;

  struct ContactPath {
    Transform start, end;
  };
  std::vector<Trajectory> pending{};
  std::vector<bool> contacts{};
  std::vector<ContactPath> contact_paths{};
  std::vector<JointMap> stage_states{};
  std::vector<std::string> stages{};
  bool opening = false;
  double open_from = 0., open_to = 0.;

 private:
  void set_stage(const std::string &stage);
  void add_segment(PlanResult part, const std::string &stage, bool contact,
                   const Transform &start_pose, const Transform &end_pose, double wall_ms);
  void waypoint(const interfaces::msg::MotionWaypoint &target, const std::string &stage);
  void approach(const std::string &pre_stage, const Transform &pre,
                const std::string &stage, const Transform &target);
  void move_linear(const std::string &stage, const Transform &target);
  void actuate_gripper(double target, const std::string &stage);
};

}  // namespace curobo_ros_cpp::tasks
