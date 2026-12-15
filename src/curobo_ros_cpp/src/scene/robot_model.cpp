// SPDX-License-Identifier: Apache-2.0
// 加载机器人配置、URDF 及碰撞模型，解析关节反馈并计算 CPU 正运动学。
#include "collision_workers.hpp"
#include "mesh_queries.hpp"
#include <atomic>
#include <filesystem>
#include <fstream>
#include <future>
#include <sstream>
#include <unordered_map>

namespace curobo_ros_cpp {

namespace {
std::string substitute(std::string value, const std::string &key, const std::string &replacement) {
  const auto at = value.find(key);
  if (at != std::string::npos) value.replace(at, key.size(), replacement);
  return value;
}
Transform urdf_origin(const urdf::Pose &pose) {
  Transform result = Transform::Identity();
  result.linear() =
      Eigen::Quaterniond(pose.rotation.w, pose.rotation.x, pose.rotation.y, pose.rotation.z)
          .toRotationMatrix();
  result.translation() = Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
  return result;
}
}  // namespace

// 读取机器人名字表。关节顺序要和控制器一致。
RobotProfile::RobotProfile(const std::string &file) {
  const auto config = YAML::LoadFile(file);
  id = config["robot_id"].as<std::string>();
  groups["left_arm"] = strings(config["left_joints"]);
  groups["right_arm"] = strings(config["right_joints"]);
  groups["both_arms"] = groups.at("left_arm");
  groups["both_arms"].insert(groups["both_arms"].end(), groups["right_arm"].begin(),
                             groups["right_arm"].end());
  for (const auto &entry : config["ee_links"])
    tools[entry.first.as<std::string>()] = entry.second.as<std::string>();
  for (const auto &entry : config["gripper_joints"])
    grippers[entry.first.as<std::string>()] = entry.second.as<std::string>();
  for (const auto &entry : config["gripper_controllers"])
    gripper_controllers[entry.first.as<std::string>()] = entry.second.as<std::string>();
  const std::map<std::string, std::string> default_topics{
      {"left_arm", "/left_arm_controller/follow_joint_trajectory"},
      {"right_arm", "/right_arm_controller/follow_joint_trajectory"},
      {"both_arms", "/both_arms_controller/follow_joint_trajectory"}};
  const std::map<std::string, std::string> default_names{
      {"left_arm", "left_arm_controller"},
      {"right_arm", "right_arm_controller"},
      {"both_arms", "both_arms_controller"}};
  arm_controllers = default_topics;
  arm_controller_names = default_names;
  if (config["arm_controllers"])
    for (const auto &entry : config["arm_controllers"])
      arm_controllers[entry.first.as<std::string>()] = entry.second.as<std::string>();
  if (config["arm_controller_names"])
    for (const auto &entry : config["arm_controller_names"])
      arm_controller_names[entry.first.as<std::string>()] = entry.second.as<std::string>();
  if (config["posture_goals"])
    for (const auto &named : config["posture_goals"]) {
      JointMap goal;
      for (const auto &entry : named.second)
        goal[entry.first.as<std::string>()] = entry.second.as<double>();
      postures[named.first.as<std::string>()] = std::move(goal);
    }
  if (postures.count("l")) posture = postures.at("l");
  camera_frame = config["camera_optical_frame"].as<std::string>();
  camera_parent = config["camera_parent_frame"].as<std::string>();
  policy_file = config["fcl_self_collision"].as<std::string>();
  payload_pattern = config["payload_link"].as<std::string>();
  jaw_patterns = strings(config["jaw_links"]);
  gripper_base_pattern = config["gripper_base_link"].as<std::string>();
}
// 按规划组展开携物连杆名。
std::string RobotProfile::payload_link(const std::string &group) const {
  return substitute(payload_pattern, "{group}", group);
}
// 接触段需要放行的夹爪连杆。
std::vector<std::string> RobotProfile::contact_links(const std::string &group) const {
  const auto side = group.substr(0, group.find('_'));
  std::vector<std::string> result;
  for (const auto &pattern : jaw_patterns) result.push_back(substitute(pattern, "{side}", side));
  return result;
}

RobotModel::~RobotModel() = default;

std::set<std::string> detail::payload_contact_links(const RobotProfile &profile,
                                                     const std::string &group) {
  const auto side = group.substr(0, group.find('_'));
  std::set<std::string> allowed{profile.tools.at(group),
                                substitute(profile.gripper_base_pattern, "{side}", side)};
  for (const auto &name : profile.contact_links(group)) allowed.insert(name);
  return allowed;
}

// 读 URDF、默认姿态和碰撞网格，并建好允许忽略的连杆对。
RobotModel::RobotModel(const std::string &urdf, const std::string &robot_yaml,
                       const std::string &profile_file, const std::string &config_directory,
                       const std::string &geometry_directory,
                       std::optional<double> self_filter_sphere_padding)
    : profile(profile_file) {
  if (!urdf_.initFile(urdf)) throw std::runtime_error("cannot load URDF " + urdf);
  const auto kin = YAML::LoadFile(robot_yaml)["robot_cfg"]["kinematics"];
  base_ = kin["base_link"].as<std::string>();
  if (self_filter_sphere_padding) {
    const auto collision_spheres = kin["collision_spheres"];
    if (!collision_spheres.IsMap())
      throw std::runtime_error("sphere self-filter requires inline collision_spheres in " +
                               robot_yaml);
    const auto buffer = kin["collision_sphere_buffer"].as<double>(0.);
    for (const auto &entry : collision_spheres) {
      auto &spheres = self_filter_spheres_[entry.first.as<std::string>()];
      for (const auto &sphere : entry.second) {
        const auto center = sphere["center"];
        const auto radius = sphere["radius"].as<double>() + buffer;
        if (radius <= 0.) continue;
        const auto expanded = radius + *self_filter_sphere_padding;
        spheres.push_back({{center[0].as<double>(), center[1].as<double>(), center[2].as<double>()},
                           expanded * expanded, radius});
      }
    }
  }
  const auto names = strings(kin["cspace"]["joint_names"]);
  const auto positions = kin["cspace"]["default_joint_position"];
  for (size_t i = 0; i < names.size(); ++i) defaults[names[i]] = positions[i].as<double>();
  for (const auto &item : kin["lock_joints"])
    defaults[item.first.as<std::string>()] = item.second.as<double>();
  std::queue<urdf::LinkConstSharedPtr> pending;
  pending.push(urdf_.getLink(base_));
  while (!pending.empty()) {
    auto link = pending.front();
    pending.pop();
    if (!link) throw std::runtime_error("URDF base frame missing");
    for (const auto &child : link->child_links) {
      auto joint = child->parent_joint;
      joints_.push_back(joint);
      pending.push(child);
      if (joint->type != urdf::Joint::FIXED && !joint->mimic) {
        full_joint_names.push_back(joint->name);
        if (!defaults.count(joint->name)) defaults[joint->name] = 0.;
        if (joint->limits) {
          limits[joint->name] = {joint->limits->lower, joint->limits->upper};
          velocity_limits[joint->name] = joint->limits->velocity;
        }
      }
    }
  }
  const auto cache =
      YAML::LoadFile((std::filesystem::path(geometry_directory) / "geometry.yaml").string());
  for (const auto &entry : cache["meshes"]) {
    MeshGeometry mesh;
    mesh.link = entry["link"].as<std::string>();
    mesh.watertight = entry["watertight"].as<bool>();
    const auto vertices = entry["vertex_count"].as<size_t>();
    const auto faces = entry["face_count"].as<size_t>();
    std::vector<double> packed_vertices(vertices * 3);
    std::vector<int32_t> packed_faces(faces * 3);
    std::ifstream vertex_file(
        std::filesystem::path(geometry_directory) / entry["vertices"].as<std::string>(),
        std::ios::binary);
    std::ifstream face_file(
        std::filesystem::path(geometry_directory) / entry["faces"].as<std::string>(),
        std::ios::binary);
    if (!vertex_file.read(reinterpret_cast<char *>(packed_vertices.data()),
                          packed_vertices.size() * sizeof(double)) ||
        !face_file.read(reinterpret_cast<char *>(packed_faces.data()),
                        packed_faces.size() * sizeof(int32_t)))
      throw std::runtime_error("invalid exported robot geometry");
    for (size_t i = 0; i < vertices; ++i)
      mesh.vertices.emplace_back(packed_vertices[i * 3], packed_vertices[i * 3 + 1],
                                 packed_vertices[i * 3 + 2]);
    for (size_t i = 0; i < faces; ++i)
      mesh.faces.emplace_back(packed_faces[i * 3], packed_faces[i * 3 + 1],
                              packed_faces[i * 3 + 2]);
    if (mesh.vertices.empty()) throw std::invalid_argument("empty collision mesh");
    mesh.lower = mesh.vertices.front();
    mesh.upper = mesh.lower;
    for (const auto &point : mesh.vertices) {
      mesh.lower = mesh.lower.cwiseMin(point);
      mesh.upper = mesh.upper.cwiseMax(point);
    }
    if (mesh.faces.empty()) throw std::invalid_argument("empty collision mesh");
    meshes_.push_back(std::move(mesh));
  }
  // Each link owns its BVH. Build independent trees in parallel during startup.
  std::atomic_size_t next_mesh{0};
  const auto build_meshes = [&] {
    for (size_t i = next_mesh.fetch_add(1); i < meshes_.size(); i = next_mesh.fetch_add(1)) {
      auto &mesh = meshes_[i];
      mesh.model = detail::make_model(mesh.vertices, mesh.faces);
      mesh.object = std::make_unique<MeshCollisionObject>(mesh.model);
    }
  };
  std::vector<std::future<void>> mesh_builders;
  const auto builders = std::min(4u, std::max(1u, std::thread::hardware_concurrency()));
  for (unsigned i = 1; i < builders; ++i)
    mesh_builders.push_back(std::async(std::launch::async, build_meshes));
  build_meshes();
  for (auto &builder : mesh_builders) builder.get();
  std::set<std::string> collision_links;
  for (const auto &mesh : meshes_) collision_links.insert(mesh.link);
  required_joint_names = feedback_joints(collision_links);
  auto policy =
      YAML::LoadFile((std::filesystem::path(config_directory) / profile.policy_file).string());
  std::set<std::pair<std::string, std::string>> ignored;
  for (const auto &entry : policy["self_collision_ignore"]) {
    const auto first = entry.first.as<std::string>();
    for (const auto &second : strings(entry.second)) ignored.insert(std::minmax(first, second));
  }
  for (const auto &[group_name, names] : profile.groups) {
    auto &group = collision_groups_[group_name];
    const std::set<std::string> active(names.begin(), names.end());
    for (const auto &joint : joints_)
      if (active.count(joint->name) || group.moving_links.count(joint->parent_link_name))
        group.moving_links.insert(joint->child_link_name);
    const auto contacts = profile.contact_links(group_name);
    group.contact_links.insert(contacts.begin(), contacts.end());
    for (size_t i = 0; i < meshes_.size(); ++i) {
      const bool moving = group.moving_links.count(meshes_[i].link);
      if (moving) group.moving_meshes.push_back(i);
      for (size_t j = i + 1; j < meshes_.size(); ++j)
        if ((moving || group.moving_links.count(meshes_[j].link)) &&
            !ignored.count(std::minmax(meshes_[i].link, meshes_[j].link)))
          group.self_pairs.emplace_back(i, j);
    }
  }
  for (const auto &[group_name, tool_link] : profile.tools) {
    std::vector<urdf::JointConstSharedPtr> chain;
    auto link = urdf_.getLink(tool_link);
    while (link && link->name != base_ && link->parent_joint) {
      chain.push_back(link->parent_joint);
      link = urdf_.getLink(link->parent_joint->parent_link_name);
    }
    if (link && link->name == base_) {
      std::reverse(chain.begin(), chain.end());
      tool_chains_.emplace(group_name, std::move(chain));
    }
  }
  link_indices_[base_] = 0;
  for (size_t i = 0; i < full_joint_names.size(); ++i)
    full_joint_indices_[full_joint_names[i]] = i;
  compiled_joints_.reserve(joints_.size());
  for (const auto &joint : joints_) {
    const size_t parent_idx = link_indices_.at(joint->parent_link_name);
    const size_t child_idx = link_indices_.size();
    link_indices_.emplace(joint->child_link_name, child_idx);
    CompiledJoint compiled;
    compiled.parent_idx = parent_idx;
    compiled.child_idx = child_idx;
    compiled.origin = urdf_origin(joint->parent_to_joint_origin_transform);
    if (joint->type != urdf::Joint::FIXED) {
      const Eigen::Vector3d axis(joint->axis.x, joint->axis.y, joint->axis.z);
      if (joint->type == urdf::Joint::PRISMATIC) {
        compiled.kind = CompiledJoint::Kind::Prismatic;
        compiled.axis = axis;
      } else {
        compiled.kind = CompiledJoint::Kind::Revolute;
        compiled.axis = axis.normalized();
      }
      double multiplier = 1., offset = 0.;
      auto source = joint;
      std::set<std::string> visited;
      while (source->mimic) {
        if (!visited.insert(source->name).second) throw std::runtime_error("cyclic mimic joint");
        offset += multiplier * source->mimic->offset;
        multiplier *= source->mimic->multiplier;
        source = urdf_.getJoint(source->mimic->joint_name);
        if (!source) throw std::runtime_error("missing mimic source joint");
      }
      compiled.source_joint_idx = static_cast<int>(full_joint_indices_.at(source->name));
      compiled.multiplier = multiplier;
      compiled.offset = offset;
    }
    compiled_joints_.push_back(std::move(compiled));
  }
  mesh_link_indices_.reserve(meshes_.size());
  for (const auto &mesh : meshes_) mesh_link_indices_.push_back(link_indices_.at(mesh.link));
  const unsigned max_workers = std::min(6u, std::max(1u, std::thread::hardware_concurrency()));
  worker_meshes_.resize(max_workers);
  worker_poses_.resize(max_workers);
  worker_q_.resize(max_workers);
  for (unsigned w = 0; w < max_workers; ++w) {
    worker_meshes_[w].reserve(meshes_.size());
    for (const auto &mesh : meshes_) worker_meshes_[w].emplace_back(mesh.model);
    worker_poses_[w].resize(link_indices_.size(), Transform::Identity());
    worker_q_[w].resize(full_joint_names.size(), 0.);
  }
  batch_pool_ = std::make_unique<BatchPool>(max_workers);
}

// 解析 mimic 关节。visited 用来发现循环引用。
double RobotModel::joint_value(const std::string &name, const JointMap &values,
                               std::set<std::string> &visited) const {
  if (!visited.insert(name).second) throw std::runtime_error("cyclic mimic joint");
  const auto joint = urdf_.getJoint(name);
  if (joint->mimic)
    return joint_value(joint->mimic->joint_name, values, visited) * joint->mimic->multiplier +
           joint->mimic->offset;
  auto found = values.find(name);
  const double value = found == values.end() ? defaults.at(name) : found->second;
  if (!std::isfinite(value)) throw std::runtime_error("nonfinite joint " + name);
  return value;
}
// 沿 URDF 树计算每个连杆的基座系位姿。
std::map<std::string, Transform> RobotModel::forward(const JointMap &state) const {
  std::map<std::string, Transform> result;
  result[base_] = Transform::Identity();
  for (const auto &joint : joints_) {
    auto value = urdf_origin(joint->parent_to_joint_origin_transform);
    if (joint->type != urdf::Joint::FIXED) {
      std::set<std::string> visited;
      const auto q = joint_value(joint->name, state, visited);
      const Eigen::Vector3d axis(joint->axis.x, joint->axis.y, joint->axis.z);
      if (joint->type == urdf::Joint::PRISMATIC)
        value.translate(axis * q);
      else
        value.rotate(Eigen::AngleAxisd(q, axis.normalized()));
    }
    result[joint->child_link_name] = result.at(joint->parent_link_name) * value;
  }
  return result;
}
// 该组关节驱动到的连杆。过滤本体点云时只用这一部分。
std::set<std::string> RobotModel::moving_links(const std::string &group) const {
  return collision_groups_.at(group).moving_links;
}
std::set<std::string> RobotModel::feedback_joints(const std::set<std::string> &links) const {
  std::set<std::string> result, ancestors;
  for (const auto &name : links) {
    auto link = urdf_.getLink(name);
    while (link && link->parent_joint && ancestors.insert(link->name).second) {
      urdf::JointConstSharedPtr joint = link->parent_joint;
      if (joint->type != urdf::Joint::FIXED) {
        std::set<std::string> visited;
        while (joint->mimic) {
          if (!visited.insert(joint->name).second)
            throw std::runtime_error("cyclic mimic feedback dependency");
          joint = urdf_.getJoint(joint->mimic->joint_name);
          if (!joint) throw std::runtime_error("missing mimic source joint");
        }
        result.insert(joint->name);
      }
      link = urdf_.getLink(link->parent_joint->parent_link_name);
    }
  }
  return result;
}
std::set<std::string> RobotModel::self_filter_joints(const std::string &group, bool spheres,
                                                   bool compare) const {
  const auto moving = moving_links(group);
  std::set<std::string> links;
  if (!spheres || compare)
    for (const auto &mesh : meshes_)
      if (moving.count(mesh.link)) links.insert(mesh.link);
  if (spheres || compare)
    for (const auto &[link, geometry] : self_filter_spheres_)
      if (!geometry.empty() && moving.count(link)) links.insert(link);
  return feedback_joints(links);
}
std::vector<Eigen::Vector4d> RobotModel::gripper_spheres(
    const std::string &group, const std::map<std::string, Transform> &poses) const {
  auto links = profile.contact_links(group);
  links.push_back(substitute(profile.gripper_base_pattern, "{side}", group.substr(0, group.find('_'))));
  std::vector<Eigen::Vector4d> spheres;
  for (const auto &link : links) {
    const auto found = self_filter_spheres_.find(link);
    if (found == self_filter_spheres_.end()) continue;
    const auto &pose = poses.at(link);
    for (const auto &sphere : found->second) {
      const Eigen::Vector3d center = pose * sphere.center;
      spheres.emplace_back(center.x(), center.y(), center.z(), sphere.physical_radius);
    }
  }
  return spheres;
}
// 该组工具连杆的基座系位姿（仅沿目标单链计算，避免整机 map 分配）。
Transform RobotModel::tool(const JointMap &state, const std::string &group) const {
  const auto found = tool_chains_.find(group);
  if (found == tool_chains_.end()) return forward(state).at(profile.tools.at(group));
  Transform current = Transform::Identity();
  for (const auto &joint : found->second) {
    auto value = urdf_origin(joint->parent_to_joint_origin_transform);
    if (joint->type != urdf::Joint::FIXED) {
      std::set<std::string> visited;
      const auto q = joint_value(joint->name, state, visited);
      const Eigen::Vector3d axis(joint->axis.x, joint->axis.y, joint->axis.z);
      if (joint->type == urdf::Joint::PRISMATIC)
        value.translate(axis * q);
      else
        value.rotate(Eigen::AngleAxisd(q, axis.normalized()));
    }
    current = current * value;
  }
  return current;
}
std::set<std::string> RobotModel::tool_feedback_joints(const std::string &group) const {
  return feedback_joints({profile.tools.at(group)});
}

std::vector<double> RobotModel::pack_joint_values(const JointMap &state) const {
  std::vector<double> values(full_joint_names.size());
  for (size_t i = 0; i < full_joint_names.size(); ++i) {
    const auto &name = full_joint_names[i];
    const auto found = state.find(name);
    const double value = found == state.end() ? defaults.at(name) : found->second;
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite joint " + name);
    values[i] = value;
  }
  return values;
}

void RobotModel::forward_indexed(const std::vector<double> &joint_values,
                                 std::vector<Transform> &poses) const {
  poses.resize(link_indices_.size());
  poses[0] = Transform::Identity();
  for (const auto &joint : compiled_joints_) {
    Transform local = joint.origin;
    if (joint.kind != CompiledJoint::Kind::Fixed) {
      const double q = joint_values[joint.source_joint_idx] * joint.multiplier + joint.offset;
      if (joint.kind == CompiledJoint::Kind::Prismatic)
        local.translate(joint.axis * q);
      else
        local.rotate(Eigen::AngleAxisd(q, joint.axis));
    }
    poses[joint.child_idx] = poses[joint.parent_idx] * local;
  }
}

// 用关节速度上限把夹爪行程换成秒。
double RobotModel::gripper_duration(const std::string &joint, double start, double target) const {
  const double delta = std::abs(target - start);
  if (delta <= .0005) return 0.;
  const auto bounds = limits.at(joint);
  const auto speed = velocity_limits.at(joint);
  if (speed <= 0 || bounds.second <= bounds.first)
    throw std::runtime_error("invalid gripper limits");
  return std::max(
      {.02, .55 * delta / (bounds.second - bounds.first), 1.875 * delta / speed * 1.01});
}

}  // namespace curobo_ros_cpp
