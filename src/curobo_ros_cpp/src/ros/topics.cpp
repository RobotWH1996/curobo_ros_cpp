// SPDX-License-Identifier: Apache-2.0
// 订阅关节反馈、点云和 MPC 目标，注册规划发布器。
#include "curobo_ros_cpp/node.hpp"
#include <algorithm>

namespace curobo_ros_cpp {

void PlanningNode::register_topics(const std::string &id) {
  callbacks_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
  rclcpp::SubscriptionOptions subscription_options;
  subscription_options.callback_group = callbacks_;
  joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      parameter<std::string>("joint_states_topic", "/joint_states"), 10,
      [this](sensor_msgs::msg::JointState::SharedPtr message) {
        std::lock_guard<std::mutex> guard(input_mutex_);
        const auto capture = rclcpp::Time(message->header.stamp).nanoseconds();
        const bool reported = message->velocity.size() == message->name.size() &&
                              std::any_of(message->velocity.begin(), message->velocity.end(),
                                          [](double value) { return std::abs(value) > 1e-4; });
        const auto received = Clock::now();
        const bool store_history = !payload_pose_joints_.empty();
        if (capture > observe_input_clock()) return;
        for (size_t i = 0; i < std::min(message->name.size(), message->position.size()); ++i) {
          const auto &name = message->name[i];
          const double position = message->position[i];
          const auto previous_capture = joint_capture_.find(name);
          const bool stamped = previous_capture != joint_capture_.end();
          // 乱序样本可补齐点云历史，实时缓存只接受该关节更新的时间戳。
          if (store_history && (!stamped || capture != previous_capture->second))
            joint_history_.record(name, capture, position);
          if (stamped && capture <= previous_capture->second) continue;
          const auto old = joints_.find(name);
          const double dt = stamped ? (capture - previous_capture->second) * 1e-9 : 0.;
          if (reported)
            joint_velocity_[name] = message->velocity[i];
          else if (old != joints_.end() && dt > 1e-4 && dt < .5) {
            const double delta = position - old->second;
            joint_velocity_[name] = std::abs(delta) < 1e-5 ? 0. : std::clamp(delta / dt, -10., 10.);
          } else if (dt >= .5 || old == joints_.end())
            joint_velocity_[name] = 0.;
          joints_[name] = position;
          joint_received_[name] = received;
          if (capture > 0) joint_capture_[name] = capture;
        }
        ++joint_epoch_;
        if (store_history) cloud_ready_.notify_all();
      },
      subscription_options);
  if (pointcloud_mode_ != PointCloudMode::Off)
    cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        parameter<std::string>("pointcloud_topic", "/all_points"), rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::PointCloud2::SharedPtr message) {
          {
            std::lock_guard<std::mutex> guard(input_mutex_);
            const auto &stamp = message->header.stamp;
            const int64_t capture = stamp.sec * 1'000'000'000LL + stamp.nanosec;
            const auto current = observe_input_clock();
            if (capture <= 0 || capture > current) return;
            if (payload_change_stamp_ && capture <= *payload_change_stamp_) return;
            if (cloud_ && capture <= rclcpp::Time(cloud_->header.stamp).nanoseconds()) return;
            cloud_ = message;
            cloud_time_ = Clock::now();
            ++prewarm_epoch_;
          }
          cloud_ready_.notify_all();
        },
        subscription_options);
  if (pointcloud_mode_ != PointCloudMode::Off && cloud_settings_.self_filter_mode != "off") {
    std::vector<std::string> views{"input", "removed", "environment"};
    if (cloud_settings_.self_filter_sphere_compare)
      views.insert(views.end(), {"mesh_only", "sphere_only"});
    for (const auto &name : views)
      self_filter_pubs_[name] = create_publisher<sensor_msgs::msg::PointCloud2>(
          std::string("/curobo/self_filter/") + name, 1);
  }
  target_sub_ = create_subscription<interfaces::msg::MpcTarget>(
      parameter<std::string>("mpc_target_topic", "/curobo/target"), 10,
      [this](interfaces::msg::MpcTarget::SharedPtr message) {
        std::lock_guard<std::mutex> guard(input_mutex_);
        target_ = message;
        target_time_ = Clock::now();
      },
      subscription_options);
  trajectory_pub_ = create_publisher<Trajectory>(
      parameter<std::string>("planned_trajectory_topic", "/curobo/planned_trajectory"), 1);
  const auto block_topic =
      parameter<std::string>("planned_trajectory_topic", "/curobo/planned_trajectory") + "/blocks";
  block_pub_ = create_publisher<interfaces::msg::TrajectoryBlock>(block_topic, 16);
  block_cancel_sub_ = create_subscription<interfaces::msg::TrajectoryBlock>(
      block_topic, 16, [this](interfaces::msg::TrajectoryBlock::ConstSharedPtr message) {
        if (!message->cancel || message->task_id.empty()) return;
        std::lock_guard<std::mutex> guard(block_cancel_mutex_);
        block_cancel_task_id_ = message->task_id;
      }, subscription_options);
  display_pub_ = create_publisher<moveit_msgs::msg::DisplayTrajectory>("/display_planned_path", 1);
  const auto marker = parameter<std::string>("trajectory_marker_topic", "");
  marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      marker.empty() ? "/" + id + "_motion_trajectory" : marker, 1);
  world_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/curobo/collision_world", 1);
  goal_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/curobo/goal_waypoints", 1);
  mpc_pub_ = create_publisher<interfaces::msg::MpcPlan>(
      parameter<std::string>("mpc_plan_topic", "/curobo/mpc_plan"), 1);
}

}  // namespace curobo_ros_cpp
