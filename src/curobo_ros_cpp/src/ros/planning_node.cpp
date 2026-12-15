// SPDX-License-Identifier: Apache-2.0
// 节点生命周期、配置、求解器预热与并发互斥。
#include "curobo_ros_cpp/node.hpp"
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <type_traits>
#include <utility>
#include "curobo_ros_cpp/held_state.hpp"

namespace curobo_ros_cpp {

namespace {
std::string group_list(const std::vector<std::string> &groups) {
  std::string result;
  for (const auto &group : groups)
    result += (result.empty() ? "" : ", ") + group;
  return result.empty() ? "无" : result;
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
      load_self_filter_spheres ? std::optional{cloud_settings_.self_filter_padding} : std::nullopt);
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
  settings.graph = parameter<std::string>("trajopt_graph_planner", settings.graph);
  auto &prm = settings.prm;
  prm.stages = parameter<std::vector<int64_t>>("prm_stages", prm.stages);
  prm.asymmetric_ratio = parameter<double>("prm_asymmetric_ratio", prm.asymmetric_ratio);
  prm.max_edges = parameter<int>("prm_max_edges", prm.max_edges);
  prm.per_goal = parameter<int>("prm_per_goal", prm.per_goal);
  prm.batch = parameter<int>("prm_batch", prm.batch);
  prm.trials = parameter<int>("prm_trials", prm.trials);
  prm.validations = parameter<int>("prm_validations", prm.validations);
  prm.candidates = parameter<int>("prm_candidates", prm.candidates);
  prm.neighbors = parameter<int>("prm_neighbors", prm.neighbors);
  prm.edge_step = parameter<double>("prm_edge_step", prm.edge_step);
  prm.probe_step = parameter<double>("prm_probe_step", prm.probe_step);
  prm.refine = parameter<bool>("prm_refine", prm.refine);
  prm.trajopt_first = parameter<bool>("prm_trajopt_first", prm.trajopt_first);
  prm.refine_iters = parameter<int>("prm_refine_iters", prm.refine_iters);
  prm.rrt_rescue = parameter<bool>("prm_rrt_rescue", prm.rrt_rescue);
  prm.weights = parameter<std::vector<double>>("prm_weights", prm.weights);
  settings.validate_graph();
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
  register_topics(id);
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
  register_services();
  register_actions();
  RCLCPP_INFO(get_logger(),
              "【规划节点就绪】机器人 %s ｜ 基座 %s ｜ %s ｜ 启动 %.1f ms",
              id.c_str(), base.c_str(), execution->enabled() ? "控制器执行" : "仅规划",
              elapsed_ms(startup_time_));
  RCLCPP_INFO(get_logger(),
              "【规划节点 · 接口】服务 plan_pose_goal, plan_joint_goal, compute_ik ｜ "
              "Action follow_mpc, pick, dual_pick, place, dual_place, open_lever, close_lever");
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

std::string PlanningNode::held_payload_status() const {
  std::vector<std::string> groups;
  for (const auto &object : held_payloads_) groups.push_back(object.group);
  return groups.empty() ? "not holding" : "holding " + group_list(groups);
}

void PlanningNode::record_held_payloads(Payloads payloads,
                                        const std::function<void()> &publish_block) {
  save_held_state(held_state_file_, robot->profile, payloads, publish_block);
  held_payloads_ = std::move(payloads);
  {
    std::lock_guard<std::mutex> guard(input_mutex_);
    payload_change_stamp_ = observe_input_clock();
  }
  cached_aligned_ = false;
  RCLCPP_INFO(get_logger(), "【持物确认】%s", held_payload_status().c_str());
}

}  // namespace curobo_ros_cpp
