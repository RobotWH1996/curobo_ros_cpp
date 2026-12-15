// SPDX-License-Identifier: Apache-2.0
// 发布目标标记、规划轨迹、RViz 路径和 MPC 预览。
#include "curobo_ros_cpp/node.hpp"
#include <tf2_eigen/tf2_eigen.hpp>

namespace curobo_ros_cpp {

// 发布本阶段目标坐标系，便于在 RViz 里核对抓取和放置位置。
void PlanningNode::publish_goals(const std::string &stage,
                                 const std::map<std::string, Transform> &goals) {
  if (!parameter<bool>("visualize_goal_waypoints", true)) return;
  visualization_msgs::msg::MarkerArray markers;
  int id = 0;
  for (const auto &goal : goals) {
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = base;
    marker.header.stamp = now();
    marker.ns = "goal_" + stage + "_" + goal.first;
    marker.id = id++;
    marker.type = marker.ARROW;
    marker.action = marker.ADD;
    marker.pose = pose_msg(goal.second);
    marker.scale.x = .08;
    marker.scale.y = .012;
    marker.scale.z = .012;
    marker.color.r = 1.;
    marker.color.g = .5;
    marker.color.a = 1.;
    markers.markers.push_back(marker);
  }
  goal_pub_->publish(markers);
}
namespace {
void append_delete_all(visualization_msgs::msg::MarkerArray &markers, const std::string &frame,
                       const std::string &ns) {
  visualization_msgs::msg::Marker clear;
  clear.header.frame_id = frame;
  clear.ns = ns;
  clear.action = visualization_msgs::msg::Marker::DELETEALL;
  markers.markers.push_back(clear);
}
}  // namespace
// 清掉上一次 OPT 绿线和 MPC 预测。两条线命名空间不同，只发新线不会盖掉旧线。
void PlanningNode::clear_path_markers() {
  visualization_msgs::msg::MarkerArray markers;
  for (const char *ns : {"left_arm", "right_arm", "curobo_mpc"}) append_delete_all(markers, base, ns);
  marker_pub_->publish(markers);
}
// 同时发轨迹话题、MoveIt 显示和末端折线。
void PlanningNode::publish(const std::string &group, const JointMap &start,
                           const Trajectory &trajectory, bool command) {
  auto output = trajectory;
  output.header.frame_id = base;
  output.header.stamp = now();
  if (command) trajectory_pub_->publish(output);
  if (!parameter<bool>("visualize_trajectory", true)) return;
  if (output.joint_names.size() == robot->profile.groups.at(group).size() && group != "both_arms")
    output = expand_trajectory(output, robot->profile.groups.at("both_arms"), start);
  moveit_msgs::msg::DisplayTrajectory display;
  display.model_id = robot_model_id_.empty() ? robot->profile.id : robot_model_id_;
  for (const auto &joint : start) {
    display.trajectory_start.joint_state.name.push_back(joint.first);
    display.trajectory_start.joint_state.position.push_back(joint.second);
  }
  moveit_msgs::msg::RobotTrajectory motion;
  motion.joint_trajectory = output;
  display.trajectory.push_back(motion);
  display_pub_->publish(display);
  if (parameter<bool>("compute_ee_paths", true)) {
    clear_path_markers();
    visualization_msgs::msg::MarkerArray markers;
    for (const auto &tool : robot->profile.tools) {
      if (group != "both_arms" && tool.first != group) continue;
      visualization_msgs::msg::Marker marker;
      marker.header = output.header;
      marker.ns = tool.first;
      marker.id = 0;
      marker.type = marker.LINE_STRIP;
      marker.action = marker.ADD;
      marker.pose.orientation.w = 1.;
      marker.scale.x = .005;
      marker.color.g = 1.;
      marker.color.a = 1.;
      for (size_t i = 0; i < trajectory.points.size(); i += 2) {
        auto state = start;
        for (size_t j = 0; j < trajectory.joint_names.size(); ++j)
          state[trajectory.joint_names[j]] = trajectory.points[i].positions[j];
        const auto at = robot->tool(state, tool.first);
        geometry_msgs::msg::Point p;
        p.x = at.translation().x();
        p.y = at.translation().y();
        p.z = at.translation().z();
        marker.points.push_back(p);
      }
      markers.markers.push_back(marker);
    }
    marker_pub_->publish(markers);
  }
}
// 每拍先清掉上一拍的预测和已经提交的绿线，再画当前预测。
void PlanningNode::publish_mpc_preview(const std::string &group, const JointMap &start,
                                       const Trajectory &trajectory,
                                       const std::map<std::string, Transform> &targets) {
  if (!parameter<bool>("visualize_trajectory", true) || trajectory.points.size() < 2) return;
  clear_path_markers();
  visualization_msgs::msg::MarkerArray markers;
  int id = 1;
  for (const auto &tool : robot->profile.tools) {
    if (group != "both_arms" && tool.first != group) continue;
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = base;
    marker.ns = "curobo_mpc";
    marker.id = id++;
    marker.type = marker.LINE_STRIP;
    marker.action = marker.ADD;
    marker.pose.orientation.w = 1.;
    marker.scale.x = .01;
    const bool right = tool.first == "right_arm";
    marker.color.r = right ? 1. : 0.;
    marker.color.g = right ? .25 : 1.;
    marker.color.b = right ? .85 : 0.;
    marker.color.a = 1.;
    for (size_t i = 0; i < trajectory.points.size(); ++i) {
      auto state = start;
      for (size_t j = 0; j < trajectory.joint_names.size() && j < trajectory.points[i].positions.size();
           ++j)
        state[trajectory.joint_names[j]] = trajectory.points[i].positions[j];
      const auto at = robot->tool(state, tool.first);
      geometry_msgs::msg::Point point;
      point.x = at.translation().x();
      point.y = at.translation().y();
      point.z = at.translation().z();
      marker.points.push_back(point);
    }
    if (marker.points.size() >= 2) markers.markers.push_back(std::move(marker));
  }
  int sphere = 100;
  for (const auto &target : targets) {
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = base;
    marker.ns = "curobo_mpc";
    marker.id = sphere++;
    marker.type = marker.SPHERE;
    marker.action = marker.ADD;
    marker.pose = pose_msg(target.second);
    marker.scale.x = marker.scale.y = marker.scale.z = .028;
    const bool right = target.first.find("right") != std::string::npos;
    marker.color.r = right ? 1. : 0.;
    marker.color.g = right ? .25 : 1.;
    marker.color.b = right ? .85 : 0.;
    marker.color.a = 1.;
    markers.markers.push_back(marker);
  }
  marker_pub_->publish(markers);
}

}  // namespace curobo_ros_cpp
