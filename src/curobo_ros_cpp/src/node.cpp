// SPDX-License-Identifier: Apache-2.0
// 注册 ROS 2 接口，维护反馈与场景缓存，处理规划服务和 Action 工作线程。
#include "curobo_ros_cpp/node.hpp"
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <algorithm>
#include <std_srvs/srv/set_bool.hpp>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <tf2_eigen/tf2_eigen.hpp>
#include <type_traits>
#include <utility>
#include "curobo_ros_cpp/held_state.hpp"
namespace curobo_ros_cpp {
namespace {
constexpr int kPickPlaceCloudWaitMs = 1000;
constexpr size_t kSceneCloudHistoryFrames = 128;
constexpr size_t kSceneCloudHistoryBytes = 64 * 1024 * 1024;

// 单路点的原轨迹能通过重定时预检就直接使用，否则仍走常规重定时。
Trajectory prepare_opt_trajectory(std::vector<Trajectory> &parts,
                                  const std::vector<std::string> &joints,
                                  const DynamicLimits &limits, const rclcpp::Logger &logger) {
  if (parts.size() == 1) {
    if (!trajectory_needs_retiming(parts.front(), joints, limits)) return std::move(parts.front());
    RCLCPP_DEBUG(logger, "【OPT · 拼接】单路点轨迹需要重定时");
  }
  return blend_trajectories(parts, joints, limits, std::vector<bool>(parts.size(), false)).trajectory;
}

std::string group_list(const std::vector<std::string> &groups) {
  std::string result;
  for (const auto &group : groups)
    result += (result.empty() ? "" : ", ") + group;
  return result.empty() ? "无" : result;
}

void log_opt_result(const rclcpp::Logger &logger, size_t waypoint, size_t count,
                    const PlanResult &result, double total_ms) {
  const auto &timing = result.timing;
  RCLCPP_INFO(logger,
              "【OPT · 求解】路点 %zu/%zu ｜ %s ｜ 尝试 %d ｜ IK %.1f ms ｜ 图搜索和回退 %.1f ms ｜ "
              "TrajOpt %.1f ms ｜ 碰撞检查 %.1f ms ｜ 本段 %.1f ms ｜ %zu 点 ｜ %s",
              waypoint, count, result.success ? "通过" : "失败", timing.attempts,
              timing.ik_ms, timing.graph_ms, timing.trajopt_ms, timing.check_ms, total_ms,
              result.trajectory.points.size(), result.message.c_str());
}
}  // namespace
// 按参数加载机器人和求解器。预热只覆盖配置里列出的规划组。
PlanningNode::PlanningNode(const rclcpp::NodeOptions &options)
    : Node("curobo_motion_planning_node",
           rclcpp::NodeOptions(options).automatically_declare_parameters_from_overrides(true)),
      tf_(get_clock()),
      listener_(tf_) {
  std::string step = "启动";
  std::string step_group;
  try {
  step = "点云模式";
  const bool legacy_cloud_config = has_parameter("use_pointcloud") ||
                                   has_parameter("require_pointcloud");
  std::string pointcloud_mode;
  if (legacy_cloud_config && !has_parameter("pointcloud_mode")) {
    const bool use_cloud = parameter<bool>("use_pointcloud", true);
    const bool require_cloud = parameter<bool>("require_pointcloud", false);
    if (!use_cloud && require_cloud)
      throw std::invalid_argument("use_pointcloud=false conflicts with require_pointcloud=true");
    pointcloud_mode = !use_cloud ? "off" : require_cloud ? "required" : "optional";
    declare_parameter<std::string>("pointcloud_mode", pointcloud_mode);
    RCLCPP_WARN(get_logger(), "【点云】旧参数已转为 pointcloud_mode=%s", pointcloud_mode.c_str());
  } else {
    pointcloud_mode = parameter<std::string>("pointcloud_mode", "optional");
    if (legacy_cloud_config)
      RCLCPP_WARN(get_logger(), "【点云】以 pointcloud_mode 为准，请移除 use_pointcloud 和 require_pointcloud");
  }
  if (pointcloud_mode == "off")
    pointcloud_mode_ = PointCloudMode::Off;
  else if (pointcloud_mode == "required")
    pointcloud_mode_ = PointCloudMode::Required;
  else if (pointcloud_mode == "optional")
    pointcloud_mode_ = PointCloudMode::Optional;
  else
    throw std::invalid_argument("pointcloud_mode must be off, optional or required");
  RCLCPP_INFO(get_logger(), "【点云】模式 %s", pointcloud_mode.c_str());
  RCLCPP_INFO(get_logger(), "【启动 · 加载】读取机器人模型、碰撞几何和 GPU 产物");
  step = "碰撞模型";
  const auto share = ament_index_cpp::get_package_share_directory("curobo_ros_cpp");
  const auto artifacts =
      parameter<std::string>("artifacts_directory", share + "/artifacts");
  const auto robot_file = parameter<std::string>("robot", "lycus.yml");
  const auto id = std::filesystem::path(robot_file).stem().string();
  const auto geometry = std::filesystem::path(artifacts) / "geometry" / id;
  cloud_settings_.self_filter_mode = parameter<std::string>("self_filter_mode", "apply");
  cloud_settings_.self_filter_padding = parameter<double>("self_filter_padding", .05);
  if (!std::isfinite(cloud_settings_.self_filter_padding) || cloud_settings_.self_filter_padding < 0.)
    throw std::invalid_argument("invalid self_filter_padding");
  const auto filter_geometry = parameter<std::string>("self_filter_geometry", "mesh");
  if (filter_geometry != "mesh" && filter_geometry != "sphere")
    throw std::invalid_argument("self_filter_geometry must be mesh or sphere");
  cloud_settings_.self_filter_use_spheres = filter_geometry == "sphere";
  cloud_settings_.self_filter_sphere_compare = parameter<bool>("self_filter_sphere_compare", false);
  const bool load_self_filter_spheres = pointcloud_mode_ != PointCloudMode::Off &&
      cloud_settings_.self_filter_mode != "off" &&
      (cloud_settings_.self_filter_use_spheres || cloud_settings_.self_filter_sphere_compare);
  const auto fcl_start = Clock::now();
  robot = std::make_unique<RobotModel>(
      (geometry / "robot.urdf").string(), (geometry / "robot.yml").string(),
      share + "/config/robots/" + id + ".yaml", share + "/config", geometry.string(),
      load_self_filter_spheres ? std::optional{cloud_settings_.self_filter_padding} : std::nullopt,
      parameter<double>("environment_clearance_m", 0.));
  RCLCPP_INFO(get_logger(), "【环境】附加净空 %.2f mm", 1000. * robot->environment_clearance_m);
  // Lycus 的只读轮关节不随机械臂轨迹下发，保留既有默认姿态处理。
  for (const auto &name : robot->required_joint_names)
    if (name.rfind("Wheel", 0) != 0) planning_joints_.insert(name);
  for (const auto &entry : robot->profile.groups)
    planning_joints_.insert(entry.second.begin(), entry.second.end());
  for (const auto &entry : robot->profile.grippers)
    planning_joints_.insert(entry.second);
  if (pointcloud_mode_ != PointCloudMode::Off && cloud_settings_.self_filter_mode != "off")
    for (const auto &entry : robot->profile.groups) {
      auto &names = self_filter_joints_[entry.first];
      names = robot->self_filter_joints(entry.first, cloud_settings_.self_filter_use_spheres,
                                       cloud_settings_.self_filter_sphere_compare);
      for (const auto &name : names) joint_history_.track(name);
    }
  for (const auto &entry : robot->profile.tools) {
    auto names = robot->tool_feedback_joints(entry.first);
    for (const auto &name : names)
      if (name.rfind("Wheel", 0) != 0) planning_joints_.insert(name);
    if (pointcloud_mode_ != PointCloudMode::Off) {
      for (const auto &name : names) joint_history_.track(name);
      payload_pose_joints_.emplace(entry.first, std::move(names));
    }
  }
  RCLCPP_INFO(get_logger(), "【初始化 · 碰撞模型】完成 ｜ 网格 %zu ｜ 耗时 %.1f 毫秒",
              robot->meshes().size(), elapsed_ms(fcl_start));
  step = "规划参数";
  PlannerSettings settings;
  settings.seeds = parameter<int>("trajopt_num_seeds", 2);
  settings.ik_seeds = parameter<int>("ik_num_seeds", 32);
  settings.iterations = parameter<int>("trajopt_num_iters", 50);
  settings.initial_check_interval = parameter<int>("trajopt_initial_check_interval", 25);
  settings.finetune = parameter<int>("trajopt_finetune_attempts", 0);
  settings.knots = parameter<int>("trajopt_num_control_points", 16);
  settings.interpolation_steps = parameter<int>("trajopt_interpolation_steps", 2);
  settings.interpolation_buffer_size = parameter<int>("trajopt_interpolation_buffer_size", 0);
  settings.mpc_knots = parameter<int>("mpc_num_control_points", 6);
  settings.mpc_iterations = parameter<int>("mpc_warm_start_iters", 50);
  settings.mpc_cold_iterations = parameter<int>("mpc_cold_start_iters", 100);
  settings.mpc_optimization_dt = parameter<double>("mpc_optimization_dt", .14);
  settings.mpc_collision_activation_distance =
      static_cast<float>(parameter<double>("mpc_collision_activation_distance", .005));
  if (!std::isfinite(settings.mpc_collision_activation_distance) ||
      settings.mpc_collision_activation_distance <= 0.F)
    throw std::invalid_argument("mpc_collision_activation_distance must be finite and positive");
  RCLCPP_INFO(get_logger(), "【MPC】环境碰撞激活距离 %.3f m",
              settings.mpc_collision_activation_distance);
  settings.graph = parameter<std::string>("trajopt_graph_planner", "none");
  settings.cuda_graph = parameter<bool>("use_cuda_graph", true);
  settings.vertical = parameter<bool>("keep_tool_z_vertical", true);
  settings.dt = parameter<double>("interpolation_dt", .02);
  settings.velocity_scale = parameter<double>("trajopt_velocity_scale", .5);
  settings.position_tolerance = parameter<double>("position_tolerance", .005);
  settings.orientation_tolerance = parameter<double>("orientation_tolerance", .05);
  settings.path_tolerance = parameter<double>("pick_place_path_tolerance", .01);
  settings.device = parameter<std::string>("mpc_device", "cuda:0");
  if (settings.dt <= 0 || settings.velocity_scale <= 0 || settings.velocity_scale > 1.)
    throw std::invalid_argument("invalid timing or velocity scale");
  const auto warp = std::filesystem::path(share).parent_path().parent_path() / "lib" / "warp.so";
  if (!std::getenv("CUROBO_WARP_LIBRARY")) setenv("CUROBO_WARP_LIBRARY", warp.c_str(), 0);
  step = "规划器";
  planner = std::make_unique<NativePlanner>(*robot, artifacts, settings);
  planner->max_placed_objects =
      static_cast<size_t>(std::max(0, parameter<int>("pick_place_max_placed_objects", 16)));
  step = "静态场景";
  const auto scene = parameter<std::string>("scene_model", "");
  if (!scene.empty()) {
    const auto exported =
        std::filesystem::path(artifacts) / "scenes" / std::filesystem::path(scene).filename();
    planner->load_static_scene(std::filesystem::exists(exported) ? exported.string() : scene);
  }
  step = "点云参数";
  base = parameter<std::string>("base_frame", "base_link");
  robot_model_id_ = parameter<std::string>("robot_model_id", "");
  const auto cloud_parent = parameter<std::string>("pointcloud_parent_frame", base);
  if (!cloud_parent.empty() && cloud_parent != base)
    throw std::invalid_argument("pointcloud_parent_frame must match base_frame");
  cloud_settings_.filter = parameter<bool>("filter_pointcloud", false);
  cloud_settings_.pitch = parameter<double>("pointcloud_pitch", .02);
  cloud_settings_.min_range = parameter<double>("pointcloud_min_range", .2);
  cloud_settings_.max_range = parameter<double>("pointcloud_max_range", 3.);
  cloud_settings_.max_points = parameter<int>("pointcloud_max_points", 40000);
  cloud_settings_.self_filter_budget_ms = parameter<double>("self_filter_max_processing_ms", 300.);
  auto vector_parameter = [&](const std::string &name, const std::vector<double> &fallback) {
    auto value = parameter<std::vector<double>>(name, fallback);
    if (value.size() != 3) throw std::invalid_argument(name + " requires three values");
    return Eigen::Vector3d(value[0], value[1], value[2]);
  };
  cloud_settings_.lower = vector_parameter("pointcloud_bounds_min", {0., -1.15, .2});
  cloud_settings_.upper = vector_parameter("pointcloud_bounds_max", {1.05, 1.15, 1.9});
  voxel_center_ = vector_parameter("pointcloud_voxel_center", {.2, 0., 1.});
  voxel_dimensions_ = vector_parameter("pointcloud_voxel_dims", {2., 2., 2.});
  cloud_mode_ = parameter<std::string>("pointcloud_collision", "mesh");
  cloud_frame_ = parameter<std::string>("pointcloud_child_frame", "auto");
  if (cloud_frame_ == "auto") cloud_frame_ = robot->profile.camera_frame;
  if (cloud_settings_.pitch <= 0 || cloud_settings_.max_points == 0)
    throw std::invalid_argument("invalid pointcloud settings");
  if (!std::isfinite(cloud_settings_.pitch) || !cloud_settings_.lower.allFinite() ||
      !cloud_settings_.upper.allFinite() ||
      (cloud_settings_.lower.array() >= cloud_settings_.upper.array()).any() ||
      !std::isfinite(cloud_settings_.self_filter_budget_ms) ||
      cloud_settings_.self_filter_budget_ms <= 0.)
    throw std::invalid_argument("invalid pointcloud geometry or filtering budget");
  if (cloud_mode_ != "mesh" && cloud_mode_ != "voxel")
    throw std::invalid_argument("pointcloud_collision must be mesh or voxel");
  if (cloud_settings_.self_filter_mode != "off" && cloud_settings_.self_filter_mode != "observe" &&
      cloud_settings_.self_filter_mode != "apply")
    throw std::invalid_argument("invalid self_filter_mode");
  auto boxes = parameter<std::string>("pointcloud_exclude_boxes", "");
  for (char &character : boxes)
    if (character == ',' || character == ';') character = ' ';
  std::istringstream box_stream(boxes);
  double coordinate;
  std::array<double, 6> box;
  size_t index = 0;
  while (box_stream >> coordinate) {
    box[index++] = coordinate;
    if (index == 6) {
      cloud_settings_.exclude_boxes.push_back(box);
      index = 0;
    }
  }
  if (index) throw std::invalid_argument("pointcloud_exclude_boxes requires groups of six values");
  step = "接口";
  step_group.clear();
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
  if (pointcloud_mode_ != PointCloudMode::Off) {
    auto cloud_qos = rclcpp::SensorDataQoS();
    if (parameter<bool>("pointcloud_reliable", false)) cloud_qos.reliable().keep_last(16);
    cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        parameter<std::string>("pointcloud_topic", "/all_points"), cloud_qos,
        [this](sensor_msgs::msg::PointCloud2::SharedPtr message) {
          {
            std::lock_guard<std::mutex> guard(input_mutex_);
            const auto &stamp = message->header.stamp;
            const int64_t capture = stamp.sec * 1'000'000'000LL + stamp.nanosec;
            const auto current = observe_input_clock();
            if (capture <= 0 || capture > current) return;
            if (payload_change_stamp_ && capture <= *payload_change_stamp_) return;
            // The recognition cloud can arrive after a newer ordinary frame.
            if (!message->data.empty() && message->data.size() <= kSceneCloudHistoryBytes) {
              if (scene_cloud_history_.try_emplace(capture, message).second) {
                scene_cloud_history_bytes_ += message->data.size();
                while (scene_cloud_history_.size() > kSceneCloudHistoryFrames ||
                       scene_cloud_history_bytes_ > kSceneCloudHistoryBytes) {
                  const auto oldest = scene_cloud_history_.begin();
                  scene_cloud_history_bytes_ -= oldest->second->data.size();
                  scene_cloud_history_.erase(oldest);
                }
              }
            }
            if (!cloud_ || capture > rclcpp::Time(cloud_->header.stamp).nanoseconds()) {
              cloud_ = message;
              cloud_time_ = Clock::now();
              ++prewarm_epoch_;
            }
          }
          cloud_ready_.notify_all();
        },
        subscription_options);
    const auto static_cloud_topic = parameter<std::string>("static_pointcloud_topic", "");
    if (!static_cloud_topic.empty()) {
      // 让感知端在发布队列中保留静态识别结果。环境建模只使用完整场景点云。
      static_cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
          static_cloud_topic, rclcpp::QoS(1).reliable(),
          [logger = get_logger()](const sensor_msgs::msg::PointCloud2 &message) {
            const auto capture = rclcpp::Time(message.header.stamp).nanoseconds();
            RCLCPP_DEBUG(logger, "【场景 · 静态识别结果】stamp_ns=%lld",
                         static_cast<long long>(capture));
          },
          subscription_options);
    }
  }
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
  execution = std::make_unique<Executor>(
      *this, robot->profile, parameter<bool>("execute_trajectory", false),
      parameter<bool>("switch_controllers", true), parameter<double>("execute_timeout", 60.));
  step = "轨迹优化";
  const auto warm = parameter<std::vector<std::string>>("trajopt_prewarm_groups", {"left_arm"});
  for (const auto &group : warm) {
    step_group = group;
    const auto stage = Clock::now();
    planner->initialize(group);
    planner->warmup(group, parameter<int>("warmup_iterations", 3));
    const auto label = arm_text(group);
    RCLCPP_INFO(get_logger(), "【初始化 · 轨迹优化】完成 ｜ 规划组 %s ｜ 耗时 %.1f 毫秒", label.c_str(),
                elapsed_ms(stage));
  }
  if (parameter<bool>("pick_place_ik_prewarm", true)) {
    step = "接触插补";
    for (const auto &group :
         parameter<std::vector<std::string>>("pick_place_ik_prewarm_modes", {"left_arm"})) {
      step_group = group;
      const auto stage = Clock::now();
      std::vector<int> samples;
      for (auto count : parameter<std::vector<int64_t>>("pick_place_ik_prewarm_samples", {33}))
        samples.push_back(count);
      planner->warmup_interpolation(group, samples);
      const auto label = arm_text(group);
      RCLCPP_INFO(get_logger(), "【初始化 · 接触插补】完成 ｜ 规划组 %s ｜ 耗时 %.1f 毫秒",
                  label.c_str(), elapsed_ms(stage));
    }
  }
  std::vector<std::string> mpc_warm;
  if (parameter<bool>("mpc_prewarm", false)) {
    step = "模型预测";
    const auto stage = Clock::now();
    mpc_warm = parameter<std::vector<std::string>>(
        "mpc_prewarm_modes", {"left_arm", "right_arm", "both_arms"});
    for (const auto &group : mpc_warm) {
      step_group = group;
      planner->initialize(group, true);
      std::map<std::string, Transform> targets;
      for (const auto &tool : robot->profile.tools)
        if (group == "both_arms" || tool.first == group)
          targets[tool.second] = robot->tool(robot->defaults, tool.first);
      planner->mpc_step(group, robot->defaults, targets, TrajectorySample{}, 0, true);
      planner->mpc_step(group, robot->defaults, targets, TrajectorySample{}, 0, true);
    }
    planner->reset_mpc();
    step_group.clear();
    RCLCPP_INFO(get_logger(), "【初始化 · 模型预测】完成 ｜ 耗时 %.1f 毫秒", elapsed_ms(stage));
  }
  step = "持物恢复";
  step_group.clear();
  const auto state_file = parameter<std::string>("held_state_file", "");
  held_state_file_ = state_file;
  if (state_file.rfind("~/", 0) == 0) {
    const char *home = std::getenv("HOME");
    if (!home || !*home) throw std::invalid_argument("held_state_file requires HOME to expand ~/");
    held_state_file_ = std::filesystem::path(home) / state_file.substr(2);
  }
  if (!held_state_file_.empty()) {
    held_payloads_ = load_held_state(held_state_file_, robot->profile);
    if (!held_payloads_.empty()) {
      planner->set_payloads(held_payloads_);
      std::lock_guard<std::mutex> guard(input_mutex_);
      payload_change_stamp_ = observe_input_clock();
    }
    RCLCPP_INFO(get_logger(), "【持物恢复】%s ｜ %s", held_payload_status().c_str(),
                held_state_file_.c_str());
  }
  step = "服务";
  services_.push_back(create_service<interfaces::srv::PlanJointGoal>(
      "plan_joint_goal",
      std::bind(&PlanningNode::plan_joint, this, std::placeholders::_1, std::placeholders::_2),
      rmw_qos_profile_services_default, callbacks_));
  services_.push_back(create_service<interfaces::srv::PlanPoseGoal>(
      "plan_pose_goal",
      std::bind(&PlanningNode::plan_pose, this, std::placeholders::_1, std::placeholders::_2),
      rmw_qos_profile_services_default, callbacks_));
  services_.push_back(create_service<interfaces::srv::ComputeIK>(
      "compute_ik",
      std::bind(&PlanningNode::compute_ik, this, std::placeholders::_1, std::placeholders::_2),
      rmw_qos_profile_services_default, callbacks_));
  using SetBool = std_srvs::srv::SetBool;
  auto confirm_service = [&](const std::string &name, const std::string &group) {
    services_.push_back(create_service<SetBool>(
      name,
      [this, group](const std::shared_ptr<SetBool::Request> request,
             std::shared_ptr<SetBool::Response> response) {
        auto lock = try_lock_service();
        if (!lock) {
          response->message = "planner busy";
          return;
        }
        if (group.empty() && held_payloads_.size() > 1) {
          response->message = "use the per-arm held-object services for dual pick";
          return;
        }
        auto matches = [&](const Payload &object) { return group.empty() || object.group == group; };
        const bool held = std::any_of(held_payloads_.begin(), held_payloads_.end(), matches);
        if (request->data) {
          if (!held) {
            response->message = "no held object registered for the requested arm";
            return;
          }
        } else if (held) {
          Payloads next = held_payloads_;
          next.erase(std::remove_if(next.begin(), next.end(), matches), next.end());
          try {
            planner->set_payloads(next);
            record_held_payloads(std::move(next));
            prepared_handoff_.reset();
            handoff_parent_.reset();
          } catch (const std::exception &error) {
            planner->set_payloads(held_payloads_);
            response->message = error.what();
            return;
          }
        }
        response->success = true;
        response->message = held_payload_status();
      },
      rmw_qos_profile_services_default, callbacks_));
  };
  confirm_service("confirm_held_object", "");
  confirm_service("confirm_held_object_left", "left_arm");
  confirm_service("confirm_held_object_right", "right_arm");
  action_callbacks_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  action_completion_timer_ = create_wall_timer(
      std::chrono::milliseconds(5), [this] { publish_action_completion(); }, action_callbacks_);
  add_action<interfaces::action::Pick>("pick");
  add_action<interfaces::action::DualPick>("dual_pick");
  add_action<interfaces::action::DualPlace>("dual_place");
  add_action<interfaces::action::Place>("place");
  add_action<interfaces::action::CloseLever>("close_lever");
  add_action<interfaces::action::CloseLever>("open_lever");
  add_action<interfaces::action::DualLever>("dual_open_lever");
  add_action<interfaces::action::DualLever>("dual_close_lever");
  add_action<interfaces::action::Handoff>("preplan_handoff");
  add_action<interfaces::action::Handoff>("dual_handoff");
  handoff_bridge_sub_ = create_subscription<std_msgs::msg::String>(
      parameter<std::string>("execution_status_topic", "/inex/execution_status"), 10,
      [this](const std_msgs::msg::String &message) { observe_handoff_bridge(message); },
      subscription_options);
  add_action<interfaces::action::PickPlace>("pick_place");
  add_action<interfaces::action::FollowMpc>("follow_mpc");
  RCLCPP_INFO(get_logger(),
              "【规划节点就绪】机器人 %s ｜ 基座 %s ｜ %s ｜ 启动 %.1f ms",
              id.c_str(), base.c_str(), execution->enabled() ? "控制器执行" : "仅规划",
              elapsed_ms(startup_time_));
  RCLCPP_INFO(get_logger(),
              "【规划节点 · 接口】服务 plan_pose_goal, plan_joint_goal, compute_ik ｜ "
              "Action follow_mpc, pick, dual_pick, place, dual_place, pick_place");
  RCLCPP_INFO(get_logger(),
              "【规划节点 · 预热】OPT 初始化组 [%s] ｜ MPC 预热组 [%s] ｜ OPT 图搜索 %s",
              group_list(warm).c_str(), group_list(mpc_warm).c_str(), planner->settings.graph.c_str());
  worker_ = std::thread([this] { run_action_worker(); });
  if (pointcloud_mode_ != PointCloudMode::Off && parameter<bool>("pointcloud_prewarm", true) &&
      !warm.empty()) {
    cloud_prewarm_group_ = warm.front();
    cloud_prewarm_thread_ = std::thread([this] { run_cloud_prewarm(); });
  }
  } catch (const std::exception &error) {
    if (step_group.empty())
      RCLCPP_FATAL(get_logger(), "【初始化 · %s】未完成 ｜ 错误：%s", step.c_str(), error.what());
    else {
      const auto label = arm_text(step_group);
      RCLCPP_FATAL(get_logger(), "【初始化 · %s】未完成 ｜ 规划组 %s ｜ 错误：%s", step.c_str(),
                   label.c_str(), error.what());
    }
    throw std::runtime_error("【初始化】未完成");
  }
}
void PlanningNode::prewarm_execution() {
  if (execution && execution->enabled()) {
    const auto group = parameter<std::string>("execute_prewarm_group", "left_arm");
    if (!group.empty()) {
      const auto stage = Clock::now();
      try {
        execution->prepare(group, [] { return !rclcpp::ok(); });
        RCLCPP_INFO(get_logger(), "【初始化 · 控制器】完成 ｜ 规划组 %s ｜ 耗时 %.1f 毫秒",
                    arm_text(group).c_str(), elapsed_ms(stage));
      } catch (const std::exception &error) {
        if (!rclcpp::ok()) return;
        RCLCPP_ERROR(get_logger(),
                     "【初始化 · 控制器】未完成 ｜ 规划组 %s ｜ %s。首次下发时会再试",
                     arm_text(group).c_str(), error.what());
      }
    }
  }
  if (!rclcpp::ok()) return;
  RCLCPP_INFO(get_logger(), "-------------初始化已完成，用时 %.1f ms--------------------------------",
              elapsed_ms(startup_time_));
}
// 停止下发并等动作线程结束，避免析构时还在访问求解器。
PlanningNode::~PlanningNode() {
  {
    std::lock_guard<std::mutex> guard(workers_mutex_);
    shutdown_ = true;
  }
  worker_ready_.notify_one();
  cloud_ready_.notify_all();
  execution->cancel();
  if (cloud_prewarm_thread_.joinable()) cloud_prewarm_thread_.join();
  if (worker_.joinable()) worker_.join();
}

// 通知后台点云预热线程有新状态变化（任务结束、持物释放或新点云）。
void PlanningNode::notify_prewarm() {
  {
    std::lock_guard<std::mutex> guard(input_mutex_);
    ++prewarm_epoch_;
  }
  cloud_ready_.notify_all();
}

void PlanningNode::clear_busy() {
  busy_.store(false);
  notify_prewarm();
}

// 正式同步服务加锁：仅被其他正式请求（Action 或同步服务）拒绝，不被后台点云预热抢占。
PlanningNode::ServiceLock PlanningNode::try_lock_service() {
  if (busy_.load() || service_busy_.exchange(true)) return {};
  if (busy_.load()) {
    service_busy_.store(false);
    notify_prewarm();
    return {};
  }
  ServiceLock guard;
  guard.node = this;
  std::unique_lock<std::mutex> lock(operation, std::defer_lock);
  while (!lock.try_lock()) {
    if (busy_.load() || shutdown_.load() || !rclcpp::ok()) {
      return {};
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (busy_.load() || shutdown_.load() || !rclcpp::ok()) return {};
  guard.lock = std::move(lock);
  return guard;
}

// 规划器空闲时后台预构建最新点云对应的碰撞世界，使正式规划请求直接命中缓存。
void PlanningNode::run_cloud_prewarm() {
  sensor_msgs::msg::PointCloud2::ConstSharedPtr last_done;
  sensor_msgs::msg::PointCloud2::ConstSharedPtr last_joint_retry_cloud;
  uint64_t last_epoch = 0;
  uint64_t last_joint_epoch = 0;
  int joint_retries = 0;
  bool retry_on_joint = false;
  while (rclcpp::ok() && !shutdown_.load()) {
    sensor_msgs::msg::PointCloud2::ConstSharedPtr candidate;
    uint64_t epoch = 0;
    {
      std::unique_lock<std::mutex> lock(input_mutex_);
      cloud_ready_.wait_for(lock, std::chrono::milliseconds(100), [&] {
        if (shutdown_.load() || !rclcpp::ok()) return true;
        if (busy_.load() || service_busy_.load()) return false;
        if (!cloud_ || cloud_ == last_done) return false;
        return prewarm_epoch_ != last_epoch ||
               (retry_on_joint && joint_epoch_ != last_joint_epoch);
      });
      if (shutdown_.load() || !rclcpp::ok()) break;
      if (busy_.load() || service_busy_.load()) continue;
      candidate = cloud_;
      epoch = prewarm_epoch_;
      if (!candidate || candidate == last_done) continue;
      const bool epoch_changed = epoch != last_epoch;
      const bool joint_changed = retry_on_joint && joint_epoch_ != last_joint_epoch;
      if (!epoch_changed && !joint_changed) continue;
      last_joint_epoch = joint_epoch_;
    }
    last_epoch = epoch;
    if (candidate != last_joint_retry_cloud) {
      last_joint_retry_cloud = candidate;
      joint_retries = 0;
    }
    retry_on_joint = false;

    std::unique_lock<std::mutex> op(operation, std::try_to_lock);
    if (!op.owns_lock()) continue;
    if (busy_.load() || service_busy_.load()) continue;
    const auto held = held_payloads_;
    if (held.size() != planner->payloads().size()) continue;
    const std::string group = held.empty() ? cloud_prewarm_group_ :
                              held.size() == 1 ? held.front().group : "both_arms";
    if (!robot->profile.groups.count(group)) continue;
    try {
      const bool uses_mesh_filter = cloud_settings_.self_filter_mode != "off" &&
          (!cloud_settings_.self_filter_use_spheres || cloud_settings_.self_filter_sphere_compare);
      if (uses_mesh_filter) {
        // Mesh filtering shares the FCL query lock. Do not contend with an active request.
        if (!held.empty()) continue;
        prepare_world(group, candidate, CloudFreshness::Latest, /*silent=*/true);
      } else {
        const auto generation = planner->world_generation();
        const auto mode = cloud_mode_;
        op.unlock();
        auto prepared = prepare_world_cloud(group, candidate, held, /*silent=*/true);
        if (!op.try_lock() || busy_.load() || service_busy_.load() ||
            held.size() != held_payloads_.size() || held.size() != planner->payloads().size() ||
            generation != planner->world_generation() || mode != cloud_mode_)
          continue;
        const double max_age_ms = parameter<double>("pick_place_cloud_max_age", 2.) * 1000.;
        {
          std::lock_guard<std::mutex> guard(input_mutex_);
          if (cloud_ != candidate || prewarm_epoch_ != epoch || !cloud_is_fresh(max_age_ms)) continue;
        }
        if (prepared) {
          commit_world_cloud(group, candidate, std::move(*prepared), /*silent=*/true);
          // A dual request cannot use a single arm's self mask. Prepare it
          // separately, without changing the active collision scene.
          if (held.empty() && group != "both_arms" && robot->profile.groups.count("both_arms") &&
              cached_aligned_) {
            const auto version = cached_generation_;
            op.unlock();
            auto dual = prepare_world_cloud("both_arms", candidate, {}, /*silent=*/true);
            if (!op.try_lock() || busy_.load() || service_busy_.load() ||
                !held_payloads_.empty() || !planner->payloads().empty() ||
                cached_message_ != candidate || !cached_aligned_ || version != cached_generation_ ||
                version != planner->world_generation()) continue;
            if (dual && dual->aligned) paired_cloud_ = std::move(dual);
          }
        }
      }
      if (cached_aligned_ && cached_message_ == candidate) {
        last_done = candidate;
        joint_retries = 0;
      } else if (joint_retries < 3) {
        // 关节历史尚未覆盖点云采集时刻时，等待后续关节反馈再有限次重试，避免空转。
        ++joint_retries;
        retry_on_joint = true;
      }
    } catch (...) {
      // TF 或点云瞬态未就绪时忽略，待下次点云或状态变化再唤醒。
    }
  }
}
// 用最新关节反馈覆盖默认值。fresh 时逐项检查年龄和数值。
JointMap PlanningNode::state(bool fresh) {
  const auto max_age_ms = fresh
      ? parameter<double>("pick_place_joint_state_max_age", 1.) * 1000. : 0.;
  if (fresh && (!std::isfinite(max_age_ms) || max_age_ms <= 0.))
    throw std::invalid_argument("pick_place_joint_state_max_age must be positive and finite");
  std::lock_guard<std::mutex> guard(input_mutex_);
  if (joints_.empty()) throw std::runtime_error("no joint_states received");
  if (fresh)
    for (const auto &joint : planning_joints_) {
      if (!joints_.count(joint) || !std::isfinite(joints_.at(joint)))
        throw std::runtime_error("missing or invalid planning joint feedback " + joint);
      if (elapsed_ms(joint_received_.at(joint)) > max_age_ms)
        throw std::runtime_error("planning joint feedback expired: " + joint);
    }
  auto result = robot->defaults;
  for (const auto &joint : joints_) result[joint.first] = joint.second;
  return result;
}
void PlanningNode::validate_start(const JointMap &expected, const Trajectory &trajectory,
                                 double gripper_tolerance) {
  const auto latest = state(true);
  const auto tolerance = [&](const std::string &name) {
    // 与轨迹桥默认起点容差一致，手臂为弧度，夹爪为米。
    return robot->profile.gripper_controllers.count(name) ? gripper_tolerance : .01;
  };
  for (const auto &name : planning_joints_)
    if (std::abs(latest.at(name) - expected.at(name)) > tolerance(name))
      throw std::runtime_error("planning start state changed before dispatch: " + name);
  const auto &first = trajectory.points.front();
  for (size_t i = 0; i < trajectory.joint_names.size(); ++i) {
    const auto &name = trajectory.joint_names[i];
    if (planning_joints_.count(name) &&
        std::abs(latest.at(name) - first.positions.at(i)) > tolerance(name))
      throw std::runtime_error("trajectory start differs from fresh joint feedback: " + name);
  }
}
// 感知位姿留在原坐标系，这里再用 TF 变到基座系。
Transform PlanningNode::in_base(const geometry_msgs::msg::PoseStamped &pose) {
  const auto value = transform(pose.pose);
  if (pose.header.frame_id.empty() || pose.header.frame_id == base) return value;
  const auto stamp = tf2::TimePoint(std::chrono::nanoseconds(
      rclcpp::Time(pose.header.stamp).nanoseconds()));
  return tf2::transformToEigen(tf_.lookupTransform(base, pose.header.frame_id, stamp,
                                                   tf2::durationFromSec(1.))) *
         value;
}
std::string PlanningNode::held_payload_status() const {
  std::vector<std::string> groups;
  for (const auto &object : held_payloads_) groups.push_back(object.group);
  return groups.empty() ? "not holding" : "holding " + group_list(groups);
}

void PlanningNode::record_held_payloads(Payloads payloads,
                                        const std::function<void()> &publish_block) {
  save_held_state(held_state_file_, robot->profile, payloads, publish_block);
  held_payloads_ = std::move(payloads);
  release_endpoint_.clear();
  released_objects_.clear();
  {
    std::lock_guard<std::mutex> guard(input_mutex_);
    payload_change_stamp_ = observe_input_clock();
    scene_cloud_history_.clear();
    scene_cloud_history_bytes_ = 0;
  }
  cached_aligned_ = false;
  RCLCPP_INFO(get_logger(), "【持物确认】%s", held_payload_status().c_str());
}

void PlanningNode::include_recent_placement(const JointMap &start, RestoreWorld &restore) {
  if (released_objects_.empty()) return;
  // 夹爪遮挡时点云可能漏掉刚释放的工件，仅在从原撤离终点继续规划时补入。
  for (const auto &name : planning_joints_) {
    const double tolerance = robot->profile.gripper_controllers.count(name) ? .002 : .01;
    if (std::abs(start.at(name) - release_endpoint_.at(name)) > tolerance) {
      released_objects_.clear();
      release_endpoint_.clear();
      return;
    }
  }
  restore.capture();
  for (const auto &object : released_objects_)
    planner->add_placed_object(object.source_pose, object.size);
  RCLCPP_INFO(get_logger(), "【OPT · 放置后回撤】已补入 %zu 个刚释放的工件盒", released_objects_.size());
}

int64_t PlanningNode::observe_input_clock() {
  const auto current = now().nanoseconds();
  if (joint_history_.observe_clock(current)) {
    joints_.clear();
    joint_velocity_.clear();
    joint_received_.clear();
    joint_capture_.clear();
    cloud_.reset();
    scene_cloud_history_.clear();
    scene_cloud_history_bytes_ = 0;
    // A payload transition from the previous clock epoch predates new-epoch captures.
    if (payload_change_stamp_) payload_change_stamp_ = 0;
  }
  return current;
}

bool PlanningNode::cloud_is_fresh(double max_age_ms) const {
  if (!cloud_ || elapsed_ms(cloud_time_) > max_age_ms) return false;
  const auto &stamp = cloud_->header.stamp;
  const int64_t capture = stamp.sec * 1'000'000'000LL + stamp.nanosec;
  const auto age = now().nanoseconds() - capture;
  return capture > 0 && age >= 0 && age <= max_age_ms * 1e6 &&
         (!payload_change_stamp_ || capture > *payload_change_stamp_);
}

// 处理一帧点云并写入碰撞场景。更新失败时终止本次规划。
const PreparedCloud &PlanningNode::update_world(const std::string &group, CloudFreshness freshness,
                                                bool require_cloud) {
  return prepare_world(group, select_cloud(freshness, require_cloud), freshness);
}

sensor_msgs::msg::PointCloud2::ConstSharedPtr PlanningNode::select_cloud(
    CloudFreshness freshness, bool require_cloud) {
  if (pointcloud_mode_ == PointCloudMode::Off) return {};
  const bool wait_for_fresh = freshness != CloudFreshness::Latest;
  const double max_age_ms = parameter<double>("pick_place_cloud_max_age", 2.) * 1000.;
  sensor_msgs::msg::PointCloud2::SharedPtr cloud;
  if (wait_for_fresh) {
    const int wait_limit_ms = freshness == CloudFreshness::WaitForPickPlace ? kPickPlaceCloudWaitMs
                           : parameter<int>("joint_plan_cloud_wait_ms", 5000);
    if (wait_limit_ms < 0)
      throw std::invalid_argument("joint_plan_cloud_wait_ms must be nonnegative");
    const auto wait_limit = std::chrono::milliseconds(wait_limit_ms);
    const auto wait_started = Clock::now();
    bool ready;
    double age_ms = 0.;
    double initial_receive_age_ms = -1.;
    double initial_capture_age_ms = -1.;
    const char *initial_rejection = nullptr;
    {
      std::unique_lock<std::mutex> lock(input_mutex_);
      const auto eligible = [&] { return cloud_is_fresh(max_age_ms); };
      if (!eligible()) {
        if (!cloud_) {
          initial_rejection = "缓存为空";
        } else {
          const auto capture = rclcpp::Time(cloud_->header.stamp).nanoseconds();
          initial_capture_age_ms = (now().nanoseconds() - capture) * 1e-6;
          initial_receive_age_ms = elapsed_ms(cloud_time_);
          if (capture <= 0 || initial_capture_age_ms < 0.)
            initial_rejection = "采集时间戳无效";
          else if (payload_change_stamp_ && capture <= *payload_change_stamp_)
            initial_rejection = "采集早于持物状态更新";
          else
            initial_rejection = "超过点云最大年龄";
        }
      }
      ready = cloud_ready_.wait_until(lock, wait_started + wait_limit, eligible);
      if (ready) {
        cloud = cloud_;
        age_ms = elapsed_ms(cloud_time_);
      }
    }
    const double wait_ms = elapsed_ms(wait_started);
    if (initial_rejection)
      RCLCPP_INFO(get_logger(),
                  "【场景 · 点云入口】%s ｜ 初始采集年龄 %.1f 毫秒 ｜ 初始接收年龄 %.1f 毫秒"
                  " ｜ 请求前缓存年龄上限 %.1f 毫秒 ｜ 最大等待 %d 毫秒",
                  initial_rejection, initial_capture_age_ms, initial_receive_age_ms,
                  max_age_ms, wait_limit_ms);
    if (!ready) {
      RCLCPP_WARN(get_logger(), "【场景 · 点云】等待 %.1f 毫秒后仍无新鲜点云", wait_ms);
      throw std::runtime_error("pointcloud unavailable: no recently captured frame within " +
                               std::to_string(wait_limit_ms) + " ms");
    }
    const auto capture = rclcpp::Time(cloud->header.stamp).nanoseconds();
    const double capture_age_ms = capture > 0 ? (now().nanoseconds() - capture) * 1e-6 : -1.;
    RCLCPP_INFO(get_logger(),
                "【场景 · 点云】等待 %.1f 毫秒 ｜ 接收年龄 %.1f 毫秒 ｜ 采集年龄 %.1f 毫秒",
                wait_ms, age_ms, capture_age_ms);
  } else {
    std::lock_guard<std::mutex> guard(input_mutex_);
    cloud = cloud_;
    if (!cloud && !cached_message_ && !require_cloud && pointcloud_mode_ == PointCloudMode::Optional &&
        !payload_change_stamp_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                           "【场景】尚未收到点云，使用静态场景");
      return {};
    }
    if (!cloud) throw std::runtime_error("pointcloud unavailable: no pointcloud received");
    if (!cloud_is_fresh(max_age_ms))
      throw std::runtime_error("pointcloud unavailable: expired or invalid capture/receive timestamp");
  }
  return cloud;
}

sensor_msgs::msg::PointCloud2::ConstSharedPtr PlanningNode::select_scene_cloud(
    const builtin_interfaces::msg::Time &stamp) {
  if (pointcloud_mode_ == PointCloudMode::Off)
    throw std::runtime_error("recognition scene requires pointcloud input");
  const int64_t capture = stamp.sec * 1'000'000'000LL + stamp.nanosec;
  if (capture <= 0 || stamp.nanosec >= 1'000'000'000U)
    throw std::invalid_argument("recognition scene requires a valid capture stamp");
  const double max_age_ns = parameter<double>("pick_place_cloud_max_age", 2.) * 1e9;
  if (!std::isfinite(max_age_ns) || max_age_ns <= 0.)
    throw std::invalid_argument("pick_place_cloud_max_age must be finite and positive");
  const auto deadline = Clock::now() + std::chrono::milliseconds(kPickPlaceCloudWaitMs);
  sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud;
  double age_ms = 0.;
  {
    std::unique_lock<std::mutex> lock(input_mutex_);
    const auto ready = [&] {
      if (shutdown_ || !rclcpp::ok())
        throw std::runtime_error("shutdown while waiting for the recognition scene");
      const auto age = observe_input_clock() - capture;
      if (age < 0)
        throw std::invalid_argument("recognition scene stamp is in the future");
      if (payload_change_stamp_ && capture <= *payload_change_stamp_)
        throw std::runtime_error("recognition scene predates the current held-object state");
      if (age > max_age_ns)
        throw std::runtime_error("recognition scene exceeds pick_place_cloud_max_age");
      const auto found = scene_cloud_history_.find(capture);
      if (found == scene_cloud_history_.end()) return false;
      cloud = found->second;
      age_ms = age * 1e-6;
      return true;
    };
    if (!cloud_ready_.wait_until(lock, deadline, ready))
      throw std::runtime_error("pointcloud unavailable: no frame matches recognition stamp " +
                               std::to_string(capture));
  }
  RCLCPP_INFO(get_logger(), "【场景 · 识别同帧】stamp_ns=%lld ｜ 采集年龄 %.1f 毫秒",
              static_cast<long long>(capture), age_ms);
  return cloud;
}

const PreparedCloud &PlanningNode::prepare_world(
    const std::string &group, const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud,
    CloudFreshness freshness, bool silent) {
  if (!cloud) return cached_cloud_;
  const bool same_cloud = cached_aligned_ && cached_message_ == cloud &&
                          cached_mode_ == cloud_mode_ &&
                          cached_payload_ == !planner->payloads().empty() &&
                          cached_generation_ == planner->world_generation();
  if (same_cloud && cached_group_ == group) {
    if (!silent)
      RCLCPP_INFO(get_logger(), "【场景】缓存命中 ｜ 保留 %zu ｜ 耗时 0.0 毫秒",
                  cached_cloud_.points.size());
    return cached_cloud_;
  }
  if (same_cloud && group == "both_arms" && paired_cloud_ && held_payloads_.empty()) {
    auto prepared = std::move(*paired_cloud_);
    prepared.started = Clock::now();
    return commit_world_cloud(group, cloud, std::move(prepared), silent);
  }
  auto prepared = prepare_world_cloud(group, cloud, held_payloads_, silent, freshness);
  if (!prepared) return cached_cloud_;
  return commit_world_cloud(group, cloud, std::move(*prepared), silent);
}

std::optional<PlanningNode::CloudPreparation> PlanningNode::prepare_world_cloud(
    const std::string &group, const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud,
    const Payloads &held, bool silent, CloudFreshness freshness) {
  const auto started = Clock::now();
  const auto capture = rclcpp::Time(cloud->header.stamp).nanoseconds();
  Transform at = Transform::Identity();
  const auto frame = cloud_frame_.empty() ? cloud->header.frame_id : cloud_frame_;
  if (frame != base) {
    // 抓放场景等 TF 覆盖原采集时刻，预热、MPC 和普通规划保留短等待。
    const bool wait_for_tf = freshness == CloudFreshness::WaitForPickPlace;
    at = tf2::transformToEigen(
        tf_.lookupTransform(base, frame, tf2::TimePoint(std::chrono::nanoseconds(capture)),
                            tf2::durationFromSec(wait_for_tf ? .5 : .025)));
    if (wait_for_tf) {
      const auto age = now().nanoseconds() - capture;
      if (age < 0 || age > parameter<double>("pick_place_cloud_max_age", 2.) * 1e9)
        throw std::runtime_error("pointcloud unavailable: stale or invalid capture time after TF wait");
    }
  }
  const double tf_ms = elapsed_ms(started);
  JointMap captured_payload_joints;
  double held_padding = 0.;
  double held_tool_z_offset = 0.;
  if (!held.empty()) {
    held_padding = parameter<double>("held_object_filter_padding", 0.);
    if (!std::isfinite(held_padding) || held_padding < 0.)
      throw std::invalid_argument("held_object_filter_padding must be finite and nonnegative");
    held_tool_z_offset = parameter<double>("held_object_filter_tool_z_offset", 0.);
    if (!std::isfinite(held_tool_z_offset))
      throw std::invalid_argument("held_object_filter_tool_z_offset must be finite");
    if (!capture) throw std::runtime_error("held-object filtering requires a pointcloud stamp");
    std::string missing;
    std::unique_lock<std::mutex> lock(input_mutex_);
    // A new cloud can arrive just before the joint sample that completes its bracket.
    const bool aligned = cloud_ready_.wait_for(lock, std::chrono::milliseconds(35), [&] {
      captured_payload_joints.clear();
      for (const auto &object : held)
        for (const auto &name : payload_pose_joints_.at(object.group)) {
          const auto position = joint_history_.position(name, capture);
          if (!position) {
            missing = name;
            return false;
          }
          captured_payload_joints.emplace(name, *position);
        }
      return true;
    });
    if (!aligned)
      throw std::runtime_error("held-object pose unavailable at pointcloud timestamp: " + missing);
  }
  JointMap filter_joints;
  auto settings = cloud_settings_;
  bool filter_aligned = true;
  if (const auto tracked = self_filter_joints_.find(group); tracked != self_filter_joints_.end()) {
    std::string missing;
    if (capture == 0) {
      missing = "点云无采集时间戳";
    } else {
      std::lock_guard<std::mutex> guard(input_mutex_);
      for (const auto &name : tracked->second) {
        const auto position = joint_history_.position(name, capture);
        if (!position) {
          missing = name;
          break;
        }
        filter_joints.emplace(name, *position);
      }
    }
    if (!missing.empty()) {
      if (silent) return std::nullopt;
      filter_aligned = false;
      settings.self_filter_mode = "off";
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
          "【场景 · 本体滤除】采集时刻无法对齐（%s），本帧保留所有点参与碰撞检查",
          missing.c_str());
    }
  }
  auto prepared = prepare_cloud(*cloud, at, settings, *robot, filter_joints, group);
  if (prepared.points.empty() && prepared.removed.empty())
    throw std::runtime_error("pointcloud has no usable points inside planning bounds");
  for (const auto &object : held) {
    const Transform tool_pose = robot->tool(captured_payload_joints, object.group);
    Transform filter_pose = tool_pose * object.in_tool;
    filter_pose.translation() += held_tool_z_offset * tool_pose.linear().col(2);
    const Eigen::Vector3d filter_size = object.size.array() + 2. * held_padding;
    const auto before = prepared.points.size();
    prepared.points = exclude_box(prepared.points, filter_pose, filter_size);
    prepared.environment = settings.self_filter_mode == "observe"
        ? exclude_box(prepared.environment, filter_pose, filter_size) : prepared.points;
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
        "【持物滤除】%s ｜ 工具 Z 偏移 %+.1f 毫米 ｜ 每面外扩 %.1f 毫米 ｜ 体素 %zu",
        object.group.c_str(), held_tool_z_offset * 1000., held_padding * 1000.,
        before - prepared.points.size());
  }
  return CloudPreparation{std::move(prepared), started, tf_ms, filter_aligned && capture != 0,
                          settings.self_filter_mode != "off"};
}

const PreparedCloud &PlanningNode::commit_world_cloud(
    const std::string &group, const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud,
    CloudPreparation candidate, bool silent) {
  auto &prepared = candidate.cloud;
  for (const auto &publisher : self_filter_pubs_)
    if (publisher.second->get_subscription_count()) {
      const auto &points = publisher.first == "input"     ? prepared.input
                           : publisher.first == "removed" ? prepared.removed
                           : publisher.first == "mesh_only" ? prepared.mesh_only
                           : publisher.first == "sphere_only" ? prepared.sphere_only
                                                          : prepared.environment;
      sensor_msgs::msg::PointCloud2 message;
      message.header = cloud->header;
      message.header.frame_id = base;
      message.height = 1;
      message.width = points.size();
      message.point_step = 12;
      message.row_step = 12 * points.size();
      message.is_dense = true;
      message.data.resize(message.row_step);
      for (int axis = 0; axis < 3; ++axis) {
        sensor_msgs::msg::PointField field;
        field.name = axis == 0 ? "x" : axis == 1 ? "y" : "z";
        field.offset = axis * 4;
        field.datatype = field.FLOAT32;
        field.count = 1;
        message.fields.push_back(field);
      }
      for (size_t i = 0; i < points.size(); ++i)
        for (int axis = 0; axis < 3; ++axis) {
          const float value = points[i][axis];
          std::memcpy(message.data.data() + i * 12 + axis * 4, &value, 4);
        }
      publisher.second->publish(message);
    }
  auto points = prepared.points;
  for (const auto &object : planner->payloads())
    if (std::none_of(held_payloads_.begin(), held_payloads_.end(),
                     [&](const Payload &held) { return held.group == object.group; }))
      points = exclude_box(points, object.source_pose, object.size);
  const auto world_started = Clock::now();
  const auto previous_generation = planner->world_generation();
  planner->set_world(points, cloud_settings_.pitch, cloud_mode_, voxel_center_,
                     voxel_dimensions_);
  const double world_ms = elapsed_ms(world_started);
  if (parameter<bool>("visualize_mesh_obstacles", false)) {
    visualization_msgs::msg::MarkerArray markers;
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = base;
    marker.header.stamp = now();
    marker.ns = "pointcloud";
    marker.id = 0;
    marker.type = marker.CUBE_LIST;
    marker.action = marker.ADD;
    marker.pose.orientation.w = 1.;
    marker.scale.x = marker.scale.y = marker.scale.z = cloud_settings_.pitch;
    marker.color.r = .7;
    marker.color.g = .3;
    marker.color.b = .2;
    marker.color.a = .35;
    for (const auto &point : points) {
      geometry_msgs::msg::Point p;
      p.x = point.x();
      p.y = point.y();
      p.z = point.z();
      marker.points.push_back(p);
    }
    markers.markers.push_back(marker);
    world_pub_->publish(markers);
  }
  if (!silent)
    RCLCPP_INFO_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "【场景】原始 %zu ｜ 裁剪后 %zu ｜ 保留 %zu ｜ 滤除本体 %zu ｜ 超时 %s ｜ "
        "TF %.1f ｜ 解码裁剪 %.1f ｜ 本体滤除 %s %.3f ｜ 体素降采样 %.1f ｜ "
        "环境%s %.1f ｜ 总耗时 %.1f 毫秒",
        prepared.raw_count, prepared.cropped_count, points.size(), prepared.removed.size(),
        !cloud_settings_.self_filter_use_spheres && prepared.mesh_filter_timed_out ? "是" : "否",
        candidate.tf_ms, prepared.crop_ms,
        !candidate.filter_enabled ? "关闭" :
        cloud_settings_.self_filter_use_spheres ? "碰撞球" : "网格",
        prepared.self_filter_ms, prepared.voxel_ms,
        planner->world_generation() == previous_generation ? "复用" : "重建",
        world_ms, elapsed_ms(candidate.started));
  if (cloud_settings_.self_filter_sphere_compare && candidate.filter_enabled)
    RCLCPP_INFO_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "【本体滤除对照】体素化前 ｜ 网格 %.3f ms（超时 %s）｜ 碰撞球 %.3f ms ｜ "
        "两者滤除 %zu ｜ 仅网格滤除 %zu ｜ 仅碰撞球滤除 %zu",
        prepared.mesh_filter_ms, prepared.mesh_filter_timed_out ? "是" : "否",
        prepared.sphere_filter_ms, prepared.both_removed, prepared.mesh_only.size(),
        prepared.sphere_only.size());
  paired_cloud_.reset();
  cached_cloud_ = std::move(prepared);
  cached_group_ = group;
  cached_mode_ = cloud_mode_;
  cached_message_ = cloud;
  cached_aligned_ = candidate.aligned;
  cached_payload_ = !planner->payloads().empty();
  cached_generation_ = planner->world_generation();
  return cached_cloud_;
}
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
// 逐个关节路点规划，再拼成一条轨迹。忙时直接拒绝。
void PlanningNode::plan_joint(
    const std::shared_ptr<interfaces::srv::PlanJointGoal::Request> request,
    std::shared_ptr<interfaces::srv::PlanJointGoal::Response> response) {
  const auto started = Clock::now();
  auto lock = try_lock_service();
  const double lock_ms = elapsed_ms(started);
  if (!lock) {
    response->message = "planner busy";
    RCLCPP_WARN(get_logger(), "【任务】规划器忙，本次关节规划未开始。加锁等待 %.1f 毫秒。", lock_ms);
    return;
  }
  const auto arm = arm_text(request->group_name);
  RCLCPP_INFO(get_logger(), "【任务】%s关节规划开始。加锁等待 %.1f 毫秒。", arm.c_str(), lock_ms);
  RCLCPP_DEBUG(get_logger(), "【OPT 规划】收到 %zu 个路点，图搜索配置为 %s，%s。",
               request->waypoints.size(), planner->settings.graph.c_str(),
               execution->enabled() ? "下发控制器" : "仅规划");
  try {
    if (execution->active()) throw std::runtime_error("execution busy");
    prepared_handoff_.reset();
    handoff_parent_.reset();
    execution->clear();
    auto phase_started = Clock::now();
    const auto &cloud = update_world(request->group_name, CloudFreshness::WaitForJointPlan);
    auto initial = state(true), current = initial;
    RestoreWorld restore{planner.get(), get_logger(), {}, std::nullopt};
    include_recent_placement(initial, restore);
    RCLCPP_INFO(get_logger(), "【OPT · 场景】输入 %zu 点 ｜ 保留 %zu 点 ｜ %.1f ms",
                cloud.raw_count, cloud.points.size(), elapsed_ms(phase_started));
    const bool single_waypoint = request->waypoints.size() == 1;
    std::vector<Trajectory> parts;
    for (const auto &waypoint : request->waypoints) {
      const size_t index = parts.size() + 1;
      auto target = current;
      const auto &group_joints = robot->profile.groups.at(request->group_name);
      if (waypoint.positions.size() != group_joints.size())
        throw std::invalid_argument("joint waypoint count mismatch");
      for (size_t j = 0; j < group_joints.size(); ++j)
        target[group_joints[j]] = waypoint.positions[j];
      std::map<std::string, Transform> goals;
      for (const auto &tool : robot->profile.tools)
        if (request->group_name == "both_arms" || tool.first == request->group_name)
          goals[tool.second] = robot->tool(target, tool.first);
      publish_goals("joint", goals);
      std::ostringstream joint_goal;
      for (size_t j = 0; j < group_joints.size(); ++j)
        joint_goal << (j == 0 ? "" : ", ") << group_joints[j] << '=' << waypoint.positions[j];
      RCLCPP_INFO(get_logger(), "【OPT · 目标】路点 %zu/%zu ｜ 关节目标 rad [%s]",
                  index, request->waypoints.size(), joint_goal.str().c_str());
      phase_started = Clock::now();
      auto result = planner->plan_joint(request->group_name, current, waypoint.positions, 3,
                                        /*mesh_along_path=*/single_waypoint);
      log_opt_result(get_logger(), index, request->waypoints.size(), result, elapsed_ms(phase_started));
      if (!result.success) throw std::runtime_error(result.message);
      for (size_t j = 0; j < result.trajectory.joint_names.size(); ++j)
        current[result.trajectory.joint_names[j]] = result.trajectory.points.back().positions[j];
      parts.push_back(std::move(result.trajectory));
    }
    if (parts.empty()) throw std::runtime_error("empty waypoints");
    phase_started = Clock::now();
    const auto &joints = robot->profile.groups.at(request->group_name);
    const auto limits = planner->dynamic_limits(request->group_name);
    // 单路点候选已在同一场景下通过整轨验收，原样下发。
    auto trajectory = single_waypoint ? std::move(parts.front())
                                     : prepare_opt_trajectory(parts, joints, limits, get_logger());
    const double blend_ms = elapsed_ms(phase_started);
    phase_started = Clock::now();
    if (!single_waypoint)
      planner->validate(request->group_name, initial, trajectory, true, std::nullopt,
                        /*mesh_along_path=*/true);
    const double validation_ms = single_waypoint ? 0. : elapsed_ms(phase_started);
    validate_start(initial, trajectory);
    publish(request->group_name, initial, trajectory, !execution->enabled());
    phase_started = Clock::now();
    execution->submit(request->group_name, trajectory, [] { return false; });
    RCLCPP_DEBUG(get_logger(),
                 "【OPT 输出】轨迹有 %zu 个点，时长 %.3f 秒。组装用时 %.1f 毫秒，验收用时 %.1f 毫秒。"
                 "%s，用时 %.1f 毫秒。",
                 trajectory.points.size(), seconds(trajectory.points.back().time_from_start),
                 blend_ms, validation_ms, execution->enabled() ? "控制器已接收" : "仅规划",
                 elapsed_ms(phase_started));
    response->success = true;
    response->message = "planning success";
    RCLCPP_INFO(get_logger(), "【任务】%s关节规划成功，用时 %.1f 毫秒。", arm.c_str(),
                elapsed_ms(started));
  } catch (const std::exception &error) {
    response->message = error.what();
    RCLCPP_ERROR(get_logger(), "【任务】%s关节规划失败，用时 %.1f 毫秒。%s", arm.c_str(),
                 elapsed_ms(started), error.what());
  }
}
// 逐个笛卡尔路点规划。段与段无法连续通过时改成一次多路点求解。
void PlanningNode::plan_pose(const std::shared_ptr<interfaces::srv::PlanPoseGoal::Request> request,
                             std::shared_ptr<interfaces::srv::PlanPoseGoal::Response> response) {
  const auto started = Clock::now();
  auto lock = try_lock_service();
  const double lock_ms = elapsed_ms(started);
  if (!lock) {
    response->message = "planner busy";
    RCLCPP_WARN(get_logger(), "【任务】规划器忙，本次位姿规划未开始。加锁等待 %.1f 毫秒。", lock_ms);
    return;
  }
  const auto arm = arm_text(request->group_name);
  RCLCPP_INFO(get_logger(), "【任务】%s位姿规划开始。加锁等待 %.1f 毫秒。", arm.c_str(), lock_ms);
  RCLCPP_DEBUG(get_logger(), "【OPT 规划】收到 %zu 个路点，图搜索配置为 %s，%s。",
               request->waypoints.size(), planner->settings.graph.c_str(),
               execution->enabled() ? "下发控制器" : "仅规划");
  try {
    if (execution->active()) throw std::runtime_error("execution busy");
    prepared_handoff_.reset();
    handoff_parent_.reset();
    execution->clear();
    auto phase_started = Clock::now();
    const auto &cloud = update_world(request->group_name);
    auto initial = state(true), current = initial;
    RestoreWorld restore{planner.get(), get_logger(), {}, std::nullopt};
    include_recent_placement(initial, restore);
    RCLCPP_INFO(get_logger(), "【OPT · 场景】输入 %zu 点 ｜ 保留 %zu 点 ｜ %.1f ms",
                cloud.raw_count, cloud.points.size(), elapsed_ms(phase_started));
    if (request->waypoints.empty() ||
        (!request->other_waypoints.empty() &&
         request->other_waypoints.size() != request->waypoints.size()))
      throw std::runtime_error("invalid pose waypoint counts");
    std::string tool = request->ee_link;
    if (tool.empty())
      tool = robot->profile.tools.at(request->group_name == "both_arms" ? "left_arm"
                                                                        : request->group_name);
    bool known_tool = false;
    for (const auto &entry : robot->profile.tools)
      if (entry.second == tool &&
          (request->group_name == "both_arms" || request->group_name == entry.first))
        known_tool = true;
    if (!known_tool)
      throw std::invalid_argument("tool frame does not belong to the requested group");
    if (!request->other_waypoints.empty() && request->group_name != "both_arms")
      throw std::invalid_argument("paired Cartesian waypoints require both_arms");
    const std::string opposite = tool == robot->profile.tools.at("left_arm")
                                     ? robot->profile.tools.at("right_arm")
                                     : robot->profile.tools.at("left_arm");
    const std::string other_tool =
        request->other_ee_link.empty() ? opposite : request->other_ee_link;
    if (!request->other_waypoints.empty() && other_tool != opposite)
      throw std::invalid_argument("secondary tool must be the opposite arm");
    const bool single_waypoint = request->waypoints.size() == 1;
    std::vector<Trajectory> parts;
    std::vector<std::map<std::string, Transform>> route;
    for (size_t i = 0; i < request->waypoints.size(); ++i) {
      std::map<std::string, Transform> targets{{tool, in_base(request->waypoints[i])}};
      if (!request->other_waypoints.empty())
        targets[other_tool] = in_base(request->other_waypoints[i]);
      route.push_back(targets);
      publish_goals("pose", targets);
      for (const auto &[link, pose] : targets) {
        const Eigen::Quaterniond rotation(pose.linear());
        RCLCPP_INFO(get_logger(),
                    "【OPT · 目标】路点 %zu/%zu ｜ %s @ %s ｜ xyz=(%.3f, %.3f, %.3f) m ｜ "
                    "xyzw=(%.3f, %.3f, %.3f, %.3f)",
                    i + 1, request->waypoints.size(), link.c_str(), base.c_str(),
                    pose.translation().x(), pose.translation().y(), pose.translation().z(),
                    rotation.x(), rotation.y(), rotation.z(), rotation.w());
      }
      phase_started = Clock::now();
      auto result = planner->plan_pose(request->group_name, current, targets, 3,
                                       /*rrt_on_first_attempt=*/false,
                                       /*validate_for_dispatch=*/single_waypoint);
      log_opt_result(get_logger(), i + 1, request->waypoints.size(), result, elapsed_ms(phase_started));
      if (!result.success) throw std::runtime_error(result.message);
      for (size_t j = 0; j < result.trajectory.joint_names.size(); ++j)
        current[result.trajectory.joint_names[j]] = result.trajectory.points.back().positions[j];
      parts.push_back(std::move(result.trajectory));
    }
    phase_started = Clock::now();
    Trajectory trajectory;
    if (single_waypoint) {
      trajectory = std::move(parts.front());
    } else {
      try {
        trajectory = prepare_opt_trajectory(parts, robot->profile.groups.at(request->group_name),
                                            planner->dynamic_limits(request->group_name), get_logger());
      } catch (const std::runtime_error &error) {
        if (std::string(error.what()) != "via waypoint cannot be passed continuously") throw;
        RCLCPP_WARN(get_logger(), "【OPT · 拼接】无法连续通过路点，改用联合多路点求解");
        const auto unified_started = Clock::now();
        auto unified = planner->plan_pose_waypoints(request->group_name, initial, route);
        log_opt_result(get_logger(), route.size(), route.size(), unified, elapsed_ms(unified_started));
        if (!unified.success) throw std::runtime_error(unified.message);
        trajectory = std::move(unified.trajectory);
      }
    }
    const double blend_ms = elapsed_ms(phase_started);
    phase_started = Clock::now();
    if (!single_waypoint)
      planner->validate(request->group_name, initial, trajectory, true, std::nullopt,
                        /*mesh_along_path=*/true);
    const double validation_ms = single_waypoint ? 0. : elapsed_ms(phase_started);
    validate_start(initial, trajectory);
    publish(request->group_name, initial, trajectory, !execution->enabled());
    phase_started = Clock::now();
    execution->submit(request->group_name, trajectory, [] { return false; });
    RCLCPP_DEBUG(get_logger(),
                 "【OPT 输出】轨迹有 %zu 个点，时长 %.3f 秒。组装用时 %.1f 毫秒，验收用时 %.1f 毫秒。"
                 "%s，用时 %.1f 毫秒。",
                 trajectory.points.size(), seconds(trajectory.points.back().time_from_start),
                 blend_ms, validation_ms, execution->enabled() ? "控制器已接收" : "仅规划",
                 elapsed_ms(phase_started));
    response->success = true;
    response->message = "planning success";
    RCLCPP_INFO(get_logger(), "【任务】%s位姿规划成功，用时 %.1f 毫秒。", arm.c_str(),
                elapsed_ms(started));
  } catch (const std::exception &error) {
    response->message = error.what();
    RCLCPP_ERROR(get_logger(), "【任务】%s位姿规划失败，用时 %.1f 毫秒。%s", arm.c_str(),
                 elapsed_ms(started), error.what());
  }
}
// 只返回逆解关节角，不生成轨迹，也不下发控制器。
void PlanningNode::compute_ik(const std::shared_ptr<interfaces::srv::ComputeIK::Request> request,
                              std::shared_ptr<interfaces::srv::ComputeIK::Response> response) {
  auto lock = try_lock_service();
  if (!lock) {
    response->message = "planner busy";
    return;
  }
  try {
    update_world(request->group_name);
    auto joints = state(true);
    auto result = planner->inverse_kinematics(
        request->group_name, joints,
        {{robot->profile.tools.at(request->group_name), in_base(request->pose)}});
    response->success = result.success;
    response->message = result.message;
    if (result.success) response->joint_angles = result.trajectory.points.back().positions;
  } catch (const std::exception &error) {
    response->message = error.what();
  }
}
void PlanningNode::run_action_worker() {
  while (true) {
    std::function<void()> action;
    {
      std::unique_lock<std::mutex> lock(workers_mutex_);
      worker_ready_.wait(lock, [this] { return shutdown_ || pending_action_; });
      if (shutdown_) return;
      action = std::exchange(pending_action_, {});
    }
    try {
      action();
    } catch (const std::exception &error) {
      RCLCPP_ERROR(get_logger(), "Action completion could not be queued: %s", error.what());
      clear_busy();
    } catch (...) {
      RCLCPP_ERROR(get_logger(), "Unknown Action completion error");
      clear_busy();
    }
  }
}

void PlanningNode::publish_action_completion() {
  std::function<void()> completion;
  {
    std::lock_guard<std::mutex> guard(workers_mutex_);
    completion = std::exchange(pending_completion_, {});
  }
  if (!completion) return;
  try {
    completion();
  } catch (const std::exception &error) {
    RCLCPP_ERROR(get_logger(), "Failed to finish Action: %s", error.what());
  } catch (...) {
    RCLCPP_ERROR(get_logger(), "Unknown error finishing Action");
  }
  // Goal admission runs in the same mutually exclusive callback group.
  clear_busy();
}

template <class Action>
void PlanningNode::complete_action(
    const std::shared_ptr<rclcpp_action::ServerGoalHandle<Action>> &handle,
    const std::shared_ptr<typename Action::Result> &result) {
  std::lock_guard<std::mutex> guard(workers_mutex_);
  pending_completion_ = [handle, result] {
    if (!rclcpp::ok() || !result || !handle->is_active()) return;
    if (handle->is_canceling()) {
      if (result->success) result->message = "Action cancelled";
      result->success = false;
      handle->canceled(result);
    } else if (result->success) {
      handle->succeed(result);
    } else {
      handle->abort(result);
    }
  };
}

template <class Action>
void PlanningNode::add_action(const std::string &name) {
  actions_.push_back(rclcpp_action::create_server<Action>(
      this, name,
      [this, name](const auto &, auto goal) {
        if (!std::isfinite(goal->timeout)) return rclcpp_action::GoalResponse::REJECT;
        if constexpr (std::is_same_v<Action, interfaces::action::CloseLever>) {
          if (name == "open_lever" ? !(goal->sweep_rad < 0.) : !(goal->sweep_rad > 0.))
            return rclcpp_action::GoalResponse::REJECT;
        }
        if constexpr (std::is_same_v<Action, interfaces::action::Handoff>) {
          if (goal->operation != interfaces::action::Handoff::Goal::COMMIT &&
              (name == "dual_handoff") != (goal->operation == prepare_dual_pick ||
                                            goal->operation == prepare_dual_close))
            return rclcpp_action::GoalResponse::REJECT;
        }
        if constexpr (std::is_same_v<Action, interfaces::action::DualLever>) {
          const bool opening = name == "dual_open_lever";
          const auto matches_direction = [&](double angle) { return opening ? angle < 0. : angle > 0.; };
          if (!matches_direction(goal->left.sweep_rad) || !matches_direction(goal->right.sweep_rad))
            return rclcpp_action::GoalResponse::REJECT;
        }
        if constexpr (!std::is_same_v<Action, interfaces::action::FollowMpc>) {
          if (goal->timeout < 0) return rclcpp_action::GoalResponse::REJECT;
          try {
            const auto wait = parameter<double>("gripper_wait_time", 1.);
            if (!std::isfinite(wait) || wait < 0) return rclcpp_action::GoalResponse::REJECT;
          } catch (...) {
            RCLCPP_ERROR(get_logger(), "Invalid gripper_wait_time parameter");
            return rclcpp_action::GoalResponse::REJECT;
          }
        }
        if (busy_.exchange(true)) return rclcpp_action::GoalResponse::REJECT;
        return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
      },
      [](auto) { return rclcpp_action::CancelResponse::ACCEPT; },
      [this](auto handle) {
        const auto started = Clock::now();
        auto fail = [this, handle](const char *message) noexcept {
          RCLCPP_ERROR(get_logger(), "Action worker failed: %s", message);
          try {
            auto result = std::make_shared<typename Action::Result>();
            result->success = false;
            result->message = message;
            complete_action<Action>(handle, result);
          } catch (const std::exception &error) {
            RCLCPP_ERROR(get_logger(), "Failed to finish Action: %s", error.what());
            clear_busy();
          } catch (...) {
            RCLCPP_ERROR(get_logger(), "Unknown error finishing Action");
            clear_busy();
          }
        };
        try {
          std::lock_guard<std::mutex> guard(workers_mutex_);
          pending_action_ = [this, handle, started, fail] {
            bool can_cancel_execution = false;
            std::shared_ptr<typename Action::Result> result;
            try {
              double timeout = handle->get_goal()->timeout;
              if constexpr (!std::is_same_v<Action, interfaces::action::FollowMpc>) {
                if (timeout == 0.) timeout = parameter<double>("pick_place_timeout", 180.);
                if (!std::isfinite(timeout) || timeout <= 0.)
                  throw std::invalid_argument("pick_place_timeout must be positive and finite");
              }
              auto check = [&] {
                if (shutdown_ || !rclcpp::ok() || handle->is_canceling())
                  throw std::runtime_error("Action cancelled");
                if (timeout > 0. && elapsed_ms(started) >= timeout * 1000.)
                  throw std::runtime_error("Action timeout");
              };
              std::unique_lock<std::mutex> lock(operation, std::defer_lock);
              while (!lock.try_lock()) {
                check();
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
              }
              check();
              can_cancel_execution = !execution->active();
              if constexpr (std::is_same_v<Action, interfaces::action::FollowMpc>) {
                prepared_handoff_.reset();
                handoff_parent_.reset();
                result = follow_mpc(handle, started);
              } else
                result = run_action<Action>(handle, timeout, started);
            } catch (const std::exception &error) {
              if (can_cancel_execution) execution->cancel();
              fail(error.what());
            } catch (...) {
              if (can_cancel_execution) execution->cancel();
              fail("Unknown Action exception");
            }
            if (result) complete_action<Action>(handle, result);
          };
          worker_ready_.notify_one();
        } catch (const std::exception &error) {
          fail(error.what());
        } catch (...) {
          fail("Failed to queue Action");
        }
      },
      rcl_action_server_get_default_options(), action_callbacks_));
}
template <class Action>
// 把抓取、放置或抓放目标交给 manipulate，返回结果，不在这里结束动作。
std::shared_ptr<typename Action::Result> PlanningNode::run_action(
    std::shared_ptr<rclcpp_action::ServerGoalHandle<Action>> handle, double timeout,
    Clock::time_point started) {
  auto goal = handle->get_goal();
  std::string task_id;
  constexpr char hex[] = "0123456789abcdef";
  for (auto byte : handle->get_goal_id()) {
    task_id += hex[byte >> 4];
    task_id += hex[byte & 15];
  }
  auto cancelled = [&] {
    if (shutdown_ || !rclcpp::ok() || handle->is_canceling()) return true;
    std::lock_guard<std::mutex> guard(block_cancel_mutex_);
    return block_cancel_task_id_ == task_id;
  };
  auto feedback = [&](const std::string &stage, const std::string &message) {
    auto value = std::make_shared<typename Action::Feedback>();
    value->stage = stage;
    value->message = message;
    handle->publish_feedback(value);
  };
  if constexpr (std::is_same_v<Action, interfaces::action::Handoff>) {
    return std::make_shared<typename Action::Result>(
        run_handoff(*goal, task_id, timeout, started, cancelled, feedback));
  } else {
    handoff_parent_.reset();
    prepared_handoff_.reset();
    TaskResult outcome;
    if constexpr (std::is_same_v<Action, interfaces::action::Pick>)
      outcome = manipulate(&goal->task, nullptr, timeout, cancelled, feedback, started, task_id,
                           goal->stop_at_pick);
    else if constexpr (std::is_same_v<Action, interfaces::action::Place>)
      outcome = manipulate(nullptr, &goal->task, timeout, cancelled, feedback, started, task_id);
    else if constexpr (std::is_same_v<Action, interfaces::action::CloseLever>) {
      auto stopped = [&] { return cancelled() || elapsed_ms(started) >= timeout * 1000.; };
      outcome = move_lever(*goal, task_id, stopped, feedback);
    }
    else if constexpr (std::is_same_v<Action, interfaces::action::DualPick> ||
                       std::is_same_v<Action, interfaces::action::DualPlace> ||
                       std::is_same_v<Action, interfaces::action::DualLever>) {
      auto stopped = [&] { return cancelled() || elapsed_ms(started) >= timeout * 1000.; };
      auto report = [&](const std::string &stage, const std::string &group, const std::string &message) {
        auto value = std::make_shared<typename Action::Feedback>();
        value->stage = stage;
        value->group_name = group;
        value->message = message;
        handle->publish_feedback(value);
      };
      auto dual = [&] {
        if constexpr (std::is_same_v<Action, interfaces::action::DualPick>)
          return dual_pick(*goal, task_id, started, stopped, report);
        else if constexpr (std::is_same_v<Action, interfaces::action::DualPlace>)
          return dual_place(*goal, task_id, started, stopped, report);
        else
          return dual_lever(*goal, task_id, stopped, report);
      }();
      if (!rclcpp::ok()) return nullptr;
      return std::make_shared<typename Action::Result>(std::move(dual));
    }
    else
      outcome = manipulate(&goal->pick, &goal->place, timeout, cancelled, feedback, started, task_id);
    std::optional<uint8_t> following;
    if constexpr (std::is_same_v<Action, interfaces::action::CloseLever>) {
      if (goal->publish_trajectory && goal->sweep_rad < 0.)
        following = interfaces::action::Handoff::Goal::PREPARE_PICK;
    } else if constexpr (std::is_same_v<Action, interfaces::action::Place> ||
                         std::is_same_v<Action, interfaces::action::PickPlace>) {
      following = interfaces::action::Handoff::Goal::PREPARE_CLOSE;
    }
    if (following && outcome.success && outcome.handoff_scene &&
        !outcome.trajectory.points.empty() && !execution->enabled()) {
      handoff_parent_ = HandoffParent{task_id, *following, outcome.trajectory.joint_names,
                                      outcome.trajectory.points.back().positions,
                                      std::move(outcome.handoff_scene)};
    }
    auto result = std::make_shared<typename Action::Result>();
    result->success = outcome.success;
    if constexpr (!std::is_same_v<Action, interfaces::action::DualPick> &&
                  !std::is_same_v<Action, interfaces::action::DualPlace> &&
                  !std::is_same_v<Action, interfaces::action::DualLever>) {
      result->execution_requested = outcome.execution_requested;
      result->execution_completed = outcome.execution_completed;
    }
    result->stage = outcome.stage;
    result->message = outcome.message;
    result->trajectory = std::move(outcome.trajectory);
    result->trajectories = std::move(outcome.trajectories);
    result->trajectory_stages = std::move(outcome.trajectory_stages);
    if (!rclcpp::ok()) return nullptr;
    return result;
  }
}
}  // namespace curobo_ros_cpp
