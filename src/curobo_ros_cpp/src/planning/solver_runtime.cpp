// SPDX-License-Identifier: Apache-2.0
// 初始化 GPU 场景，加载分组产物并同步锁定关节。
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>

namespace curobo_ros_cpp {
namespace {
std::vector<float> tensor_file(const std::filesystem::path &root, const YAML::Node &value) {
  std::vector<float> result(value["bytes"].as<size_t>() / sizeof(float));
  std::ifstream file(root / value["file"].as<std::string>(), std::ios::binary);
  if (!file.read(reinterpret_cast<char *>(result.data()), result.size() * sizeof(float)))
    throw std::runtime_error("truncated model tensor");
  return result;
}
Eigen::VectorXd eigen(const std::vector<float> &values) {
  Eigen::VectorXd result(values.size());
  for (size_t i = 0; i < values.size(); ++i) result[i] = values[i];
  return result;
}
}  // namespace

void PlannerSettings::validate_graph() const {
  if (graph == "biprm" && prm.rrt_rescue)
    throw std::invalid_argument("biprm requires prm_rrt_rescue=false");
  if (graph != "biprm" && graph != "rrt" && graph != "prm" && graph != "prm_first" && graph != "opt_biprm")
    throw std::invalid_argument("unknown trajopt_graph_planner: " + graph);
  int64_t previous = 0;
  for (auto size : prm.stages) {
    if (size <= previous || size > 8192)
      throw std::invalid_argument("prm_stages must increase within [1,8192]");
    previous = size;
  }
  double weight_sum = 0.;
  for (double w : prm.weights) {
    if (!std::isfinite(w) || w < 0.) throw std::invalid_argument("invalid prm_weights");
    weight_sum += w;
  }
  if (prm.stages.empty() || prm.stages.size() > 8 ||
      !(prm.asymmetric_ratio >= 0. && prm.asymmetric_ratio <= 1.) ||
      !(prm.edge_step >= 0.001 && prm.edge_step <= 0.004) ||
      !(prm.probe_step >= 0.02 && prm.probe_step <= 1.) ||
      prm.weights.size() != 5 || !std::isfinite(weight_sum) || weight_sum <= 0. ||
      prm.max_edges < 1 || prm.max_edges > 65536 || prm.per_goal < 1 || prm.per_goal > 8192 ||
      prm.batch < 1 || prm.batch > 4096 || prm.neighbors < 1 || prm.neighbors > 128 ||
      prm.trials < 1 || prm.trials > 512 || prm.validations < 1 || prm.validations > 16 ||
      prm.refine_iters < 1 || prm.refine_iters > 1000 || prm.candidates < 1 || prm.candidates > 16)
    throw std::invalid_argument("invalid PRM budget, resolution or score parameters");
}

// Runtime 使用检查周期为单位。覆盖指定步数，不整除且会超过全局预算时用全局上限。
int PlannerSettings::refinement_rounds() const {
  if (iterations < 1 || prm.refine_iters < 1) throw std::invalid_argument("invalid iteration budget");
  const int interval = initial_check_interval > 0
                           ? std::min(initial_check_interval, iterations) : iterations;
  const int rounds = 1 + (std::min(prm.refine_iters, iterations) - 1) / interval;
  return rounds > iterations / interval ? -1 : rounds;
}

// 只创建空的 GPU 场景。规划组等到真正用到时再加载。
NativePlanner::NativePlanner(RobotModel &robot, std::string artifacts,
                             PlannerSettings configuration)
    : settings(std::move(configuration)), robot_(robot), artifacts_(std::move(artifacts)) {
  if (settings.device != "cuda:0")
    throw std::invalid_argument("mpc_device must be cuda:0 in the ROS native runtime");
  if (!std::isfinite(settings.dt) || settings.dt <= 0. ||
      settings.dt > std::numeric_limits<float>::max() || static_cast<float>(settings.dt) == 0.F)
    throw std::invalid_argument("interpolation_dt must be a positive, finite CUDA float");
  if (settings.iterations <= 0)
    throw std::invalid_argument("trajopt_num_iters must be positive");
  settings.validate_graph();
  check_cuda(cudaSetDevice(0));
  curobo::robot::SceneConfig scene;
  scene.max_cuboids = 32;
  scene.max_capsules = 0;
  scene.max_cylinders = 0;
  scene.max_meshes = 8;
  scene.max_voxel_grids = 1;
  scene.max_voxels_per_grid = 4000000;
  scene_ = std::make_unique<curobo::robot::Scene>(scene);
  if (!scene_->mesh_support_available())
    throw std::runtime_error("native runtime requires the Warp mesh backend");
}
NativePlanner::~NativePlanner() = default;
// 从导出目录读运动学、轨迹优化和逆解，并按控制点数分配缓冲。
std::unique_ptr<NativePlanner::Group> NativePlanner::create_group(const std::string &name,
                                                                  int knots, bool mpc_mode) {
  auto group = std::make_unique<Group>();
  group->name = name;
  group->knots = knots;
  const auto role_root =
      std::filesystem::path(artifacts_) / name / (mpc_mode ? "mpc" : "opt") / std::to_string(knots);
  const auto root = std::filesystem::exists(role_root)
                        ? role_root
                        : std::filesystem::path(artifacts_) / name / std::to_string(knots);
  group->metadata = YAML::LoadFile((root / "deployment.json").string());
  const auto &metadata = group->metadata;
  if ((metadata["group"] && metadata["group"].as<std::string>() != name) ||
      (metadata["role"] && metadata["role"].as<std::string>() != (mpc_mode ? "mpc" : "opt")))
    throw std::runtime_error("artifact planning group or solver role differs from configuration");
  if (const auto target = metadata["target_device"]; target && target["arch"]) {
    cudaDeviceProp device{};
    check_cuda(cudaGetDeviceProperties(&device, 0));
    const auto architecture = "sm_" + std::to_string(device.major) + std::to_string(device.minor);
    if (target["arch"].as<std::string>() != architecture)
      throw std::runtime_error("artifact GPU architecture differs from the runtime device");
  }
  const auto kin = YAML::LoadFile((root / "robot_kinematics_manifest.json").string());
  const auto trajopt = YAML::LoadFile((root / "robot_trajopt_manifest.json").string());
  group->interpolation_steps = trajopt["spline_layout"]["interpolation_steps"].as<int>();
  if (group->interpolation_steps < 1)
    throw std::runtime_error("artifact interpolation density is invalid");
  if (!mpc_mode && group->interpolation_steps != settings.interpolation_steps)
    throw std::runtime_error(
        "artifact interpolation density differs from configuration, export matching artifacts");
  const auto ik_manifest = YAML::LoadFile((root / "robot_ik_manifest.json").string());
  group->names = strings(kin["joint_names"]);
  group->tool_names = strings(kin["tool_frames"]);
  group->link_names = strings(kin["link_names"]);
  if (group->names != robot_.profile.groups.at(name))
    throw std::runtime_error("exported joint order differs from robot profile");
  group->dof = group->names.size();
  group->tools = group->tool_names.size();
  group->seeds = settings.seeds;
  group->ik_seeds = settings.ik_seeds;
  group->nominal_fixed = group->metadata["fixed_transforms"].as<std::vector<float>>();
  group->lower = group->metadata["position_lower"].as<std::vector<float>>();
  group->upper = group->metadata["position_upper"].as<std::vector<float>>();
  group->default_position = tensor_file(root, ik_manifest["tensors"]["default_joint_position"]);
  for (const auto &joint : group->metadata["dynamic_joints"]) {
    Group::FixedJoint parsed;
    parsed.source = joint["source"].as<std::string>();
    parsed.kind = joint["kind"].as<std::string>();
    parsed.xyz = vector3(joint["xyz"]);
    parsed.rpy = vector3(joint["rpy"]);
    parsed.axis = vector3(joint["axis"]).normalized();
    parsed.multiplier = joint["multiplier"].as<double>();
    parsed.offset = joint["offset"].as<double>();
    parsed.row = joint["row"].as<size_t>();
    parsed.fallback = group->metadata["default_positions"][parsed.source].as<double>();
    group->fixed_joints.push_back(std::move(parsed));
  }
  const auto limits = trajopt["tensors"];
  auto limit = [&](const std::string &field) {
    auto values = tensor_file(root, limits[field]);
    return eigen(std::vector<float>(values.begin() + group->dof, values.end())).cwiseAbs().eval();
  };
  group->limits = {limit("velocity_bounds"), limit("acceleration_bounds"), limit("jerk_bounds")};
  curobo::robot::MotionPlanningConfig configuration;
  auto &opt = configuration.trajectory_optimization;
  opt.num_seeds = settings.seeds;
  opt.num_knots = knots;
  opt.max_iterations = settings.iterations;
  opt.initial_check_interval =
      settings.initial_check_interval > 0
          ? std::clamp(settings.initial_check_interval, 1, settings.iterations)
          : settings.iterations;
  opt.finetune_attempts = settings.finetune;
  opt.position_tolerance = settings.position_tolerance;
  opt.orientation_tolerance = settings.orientation_tolerance;
  opt.execution_speed_scale = settings.velocity_scale;
  opt.interpolation_dt = settings.dt;
  const int artifact_capacity = trajopt["interpolation_buffer_size"].as<int>();
  if (!mpc_mode && settings.interpolation_buffer_size > 0) {
    const double artifact_dt = trajopt["interpolation_dt"].as<float>();
    const int artifact_min = trajopt["minimum_interpolation_buffer_size"].as<int>();
    const double required_samples = std::ceil(
        (static_cast<double>(artifact_min) - 1.) * artifact_dt / opt.interpolation_dt) + 1.;
    if (!std::isfinite(required_samples) || required_samples < 1. || required_samples > artifact_capacity)
      throw std::invalid_argument("interpolation_dt exceeds exported interpolation buffer capacity");
    opt.interpolation_buffer_size =
        std::clamp(settings.interpolation_buffer_size, static_cast<int>(required_samples), artifact_capacity);
  } else if (!mpc_mode && settings.interpolation_buffer_size < 0) {
    throw std::invalid_argument("trajopt_interpolation_buffer_size must be non-negative");
  }
  configuration.use_cuda_graph = settings.cuda_graph;
  configuration.inverse_kinematics.num_seeds = settings.ik_seeds;
  configuration.inverse_kinematics.lm_num_seeds = settings.ik_seeds;
  configuration.inverse_kinematics.max_goalset = 1;
  configuration.inverse_kinematics.position_tolerance = settings.position_tolerance;
  configuration.inverse_kinematics.orientation_tolerance = settings.orientation_tolerance;
  configuration.rrt.max_plans = settings.seeds;
  group->planner =
      std::make_unique<curobo::robot::MotionPlanner>(root.string(), configuration, scene_.get());
  group->kinematics = std::make_unique<curobo::robot::Kinematics>(root.string());
  auto ik_config = configuration.inverse_kinematics;
  group->ik = group->planner->create_inverse_kinematics(ik_config);
  if (!mpc_mode) {
    ik_config.num_seeds = 1;
    ik_config.lm_num_seeds = 1;
    ik_config.check_self_collision = false;
    group->contact_ik =
        std::make_unique<curobo::robot::InverseKinematics>(root.string(), ik_config, nullptr);
    ik_config.max_batch_size = Group::kIkBatchCapacity;
    group->batch_ik =
        std::make_unique<curobo::robot::InverseKinematics>(root.string(), ik_config, nullptr);
    ik_config.max_batch_size = 1;
    ik_config.num_seeds = 4;
    ik_config.lm_num_seeds = 4;
    ik_config.exit_early = false;
    group->refine_ik =
        std::make_unique<curobo::robot::InverseKinematics>(root.string(), ik_config, nullptr);
  }
  group->horizon = group->planner->info().trajectory_steps;
  group->capacity = group->planner->info().interpolation_buffer_size;
  if (group->capacity <= 0) group->capacity = artifact_capacity;
  // World masks preserve self-collision spheres, including the stationary arm and torso.
  std::set<int32_t> sphere_links;
  {
    const auto tensor = ik_manifest["tensors"]["link_sphere_map"];
    std::vector<int16_t> indices(tensor["bytes"].as<size_t>() / sizeof(int16_t));
    std::ifstream file(root / tensor["file"].as<std::string>(), std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(indices.data()), indices.size() * sizeof(int16_t)))
      throw std::runtime_error("invalid link sphere map");
    sphere_links.insert(indices.begin(), indices.end());
  }
  const auto moving_names = group->metadata["moving_links"].as<std::vector<std::string>>();
  for (const auto &link : group->link_names) {
    if (sphere_links.count(std::find(group->link_names.begin(), group->link_names.end(), link) -
                           group->link_names.begin()) &&
        std::find(moving_names.begin(), moving_names.end(), link) == moving_names.end())
      group->planner->set_link_collision_mask(link, 0U);
  }
  group->start.resize(group->dof);
  group->goal.resize(group->dof);
  group->seed_goals.resize(group->seeds * group->dof);
  if (!mpc_mode)
    group->seeded_paths.resize(size_t(group->seeds) * group->horizon * group->dof);
  group->ik_goals.resize(Group::kIkBatchCapacity * group->tools * 3);
  group->ik_quaternions.resize(Group::kIkBatchCapacity * group->tools * 4);
  group->ik_current.resize(group->dof);
  group->ik_seeds_buffer.resize(Group::kIkBatchCapacity * group->dof);
  group->ik_solution.resize(Group::kIkBatchCapacity * group->dof);
  group->ik_success.resize(Group::kIkBatchCapacity);
  group->ik_position_error.resize(Group::kIkBatchCapacity);
  group->ik_orientation_error.resize(Group::kIkBatchCapacity);
  group->ik_collision.resize(Group::kIkBatchCapacity);
  group->seed_valid.resize(group->seeds);
  group->success.resize(1);
  group->used_rrt.resize(1);
  group->rrt_iterations.resize(1);
  group->cost.resize(1);
  group->collision.resize(1);
  group->trajectory_dt.resize(1);
  group->knots_buffer.resize(knots * group->dof);
  const size_t outputs = static_cast<size_t>(group->capacity) * group->dof;
  group->trajectory_position.resize(outputs);
  group->trajectory_velocity.resize(outputs);
  group->trajectory_acceleration.resize(outputs);
  group->trajectory_jerk.resize(outputs);
  group->fk_position.resize(group->tools * 3);
  group->fk_quaternion.resize(group->tools * 4);
  group->fk_jacobian.resize(group->tools * 6 * group->dof);
  // OPT 每次最多检查 capacity 个构型，只有 MPC 需要多种子动力学缓冲。
  group->validate_position.resize(mpc_mode ? group->seeds * outputs : outputs);
  group->configuration_feasible.resize(group->capacity);
  if (mpc_mode) {
    group->validate_velocity.resize(group->seeds * outputs);
    group->validate_acceleration.resize(group->seeds * outputs);
    group->validate_jerk.resize(group->seeds * outputs);
    group->mpc_velocity.resize(group->dof);
    group->mpc_acceleration.resize(group->dof);
    group->mpc_jerk.resize(group->dof);
    curobo::robot::MpcConfig mpc;
    mpc.iterations = settings.mpc_iterations;
    mpc.trajectory_dt = settings.mpc_optimization_dt / group->interpolation_steps;
    mpc.collision_activation_distance = settings.mpc_collision_activation_distance;
    group->mpc = std::make_unique<curobo::robot::MpcController>(*group->planner, mpc);
  }
  return group;
}
// OPT 和 MPC 分开缓存，避免两套控制点数互相覆盖。
NativePlanner::Group &NativePlanner::get(const std::string &name, bool mpc) {
  if (!robot_.profile.groups.count(name))
    throw std::invalid_argument("unknown planning group " + name);
  auto &groups = mpc ? mpc_groups_ : groups_;
  auto found = groups.find(name);
  if (found == groups.end()) {
    auto group = create_group(name, mpc ? settings.mpc_knots : settings.knots, mpc);
    found = groups.emplace(name, std::move(group)).first;
    if (!payloads_.empty()) set_payloads(payloads_);
  }
  return *found->second;
}
// 触发该组加载。预热和第一次规划都会走到这里。
void NativePlanner::initialize(const std::string &group, bool mpc) { get(group, mpc); }
// 按求解器关节顺序取位置，缺的用默认值。
std::vector<float> NativePlanner::positions(const Group &group, const JointMap &state) const {
  std::vector<float> result;
  for (const auto &name : group.names) {
    auto found = state.find(name);
    if (found == state.end() || !std::isfinite(found->second))
      throw std::runtime_error("missing or nonfinite joint " + name);
    result.push_back(found->second);
  }
  return result;
}
// 把当前关节写进锁定关节和活动关节，保证模型和机器人一致。
void NativePlanner::synchronize(const std::string &name, const JointMap &state, bool mpc) {
  require_valid_world();
  auto &group = get(name, mpc);
  auto transforms = group.nominal_fixed;
  for (const auto &joint : group.fixed_joints) {
    auto value = state.find(joint.source);
    const double q = value == state.end() ? joint.fallback : value->second;
    if (!std::isfinite(q)) throw std::runtime_error("invalid fixed joint " + joint.source);
    auto at = origin(joint.xyz, joint.rpy);
    const double angle = q * joint.multiplier + joint.offset;
    if (joint.kind == "prismatic")
      at.translate(joint.axis * angle);
    else
      at.rotate(Eigen::AngleAxisd(angle, joint.axis));
    const size_t row = joint.row;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 4; ++j)
        transforms.at(row * 12 + i * 4 + j) = static_cast<float>(at.matrix()(i, j));
  }
  if (transforms != group.last_fixed) {
    group.planner->update_fixed_transforms(transforms);
    group.kinematics->update_fixed_transforms(transforms);
    if (group.contact_ik) group.contact_ik->update_fixed_transforms(transforms);
    if (group.refine_ik) group.refine_ik->update_fixed_transforms(transforms);
    if (group.batch_ik) group.batch_ik->update_fixed_transforms(transforms);
    if (group.mpc) group.mpc->update_fixed_transforms(transforms);
    group.last_fixed = std::move(transforms);
  }
}
}  // namespace curobo_ros_cpp
