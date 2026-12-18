// SPDX-License-Identifier: Apache-2.0
// 解析机器人配置和 URDF，计算 CPU 正运动学并执行 FCL 碰撞检查。
#include "curobo_ros_cpp/robot_model.hpp"

#include <atomic>
#include <condition_variable>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <queue>
#include <sstream>
#include <thread>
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
std::shared_ptr<fcl::BVHModel<fcl::OBBRSSd>> make_model(
    const std::vector<Eigen::Vector3d> &vertices, const std::vector<fcl::Triangle> &faces) {
  if (vertices.empty() || faces.empty()) throw std::invalid_argument("empty collision mesh");
  auto model = std::make_shared<fcl::BVHModel<fcl::OBBRSSd>>();
  model->beginModel(static_cast<int>(faces.size()), static_cast<int>(vertices.size()));
  model->addSubModel(vertices, faces);
  model->endModel();
  return model;
}
bool intersects(fcl::CollisionObjectd &first, fcl::CollisionObjectd &second) {
  fcl::CollisionResultd result;
  return fcl::collide(&first, &second, fcl::CollisionRequestd(), result) > 0;
}
// Prove a lower bound on separation by expanding B's OBBs in A's frame.
// If even a leaf pair is inconclusive, use the usual exact mesh test.
bool separated(const fcl::BVHModel<fcl::OBBRSSd> &a, int ia,
               const fcl::BVHModel<fcl::OBBRSSd> &b, int ib,
               const Eigen::Matrix3d &rotation, const Eigen::Vector3d &translation,
               double margin) {
  const auto &u = a.getBV(ia);
  const auto &v = b.getBV(ib);
  auto expanded = v.bv.obb;
  expanded.extent.array() += margin;
  if (!fcl::overlap(rotation, translation, u.bv.obb, expanded)) return true;
  if (u.isLeaf() && v.isLeaf()) return false;
  if (!u.isLeaf() && (v.isLeaf() || u.bv.obb.extent.squaredNorm() > v.bv.obb.extent.squaredNorm()))
    return separated(a, u.leftChild(), b, ib, rotation, translation, margin) &&
           separated(a, u.rightChild(), b, ib, rotation, translation, margin);
  return separated(a, ia, b, v.leftChild(), rotation, translation, margin) &&
         separated(a, ia, b, v.rightChild(), rotation, translation, margin);
}

// Valid only for one object pair in one batch worker.
struct GapWitness {
  fcl::Transform3d pose;
  double spare = 0.;
};

// The norm of an affine displacement is convex. Its maximum over the local
// bounding box is attained at a corner, even for coupled wrist rotations.
bool inside_gap(const GapWitness &gap, const Transform &relative, const MeshGeometry &mesh) {
  const Eigen::Matrix3d d = relative.linear() - gap.pose.linear();
  const Eigen::Vector3d t = relative.translation() - gap.pose.translation();
  const Eigen::Vector3d base = t + d * mesh.lower;
  const Eigen::Matrix3d span = d * (mesh.upper - mesh.lower).asDiagonal();
  const double bound = gap.spare * gap.spare;
  for (int j = 0; j < 4; ++j) {
    Eigen::Vector3d v = base;
    if (j & 1) v += span.col(0);
    if (j & 2) v += span.col(1);
    if (!(v.squaredNorm() < bound && (v + span.col(2)).squaredNorm() < bound)) return false;
  }
  return true;
}

bool environment_hit(fcl::CollisionObjectd &object, fcl::CollisionObjectd &obstacle, double margin,
                     GapWitness *prior = nullptr) {
  const auto &a = object.getAABB();
  const auto &b = obstacle.getAABB();
  if (a.overlap(b) && intersects(object, obstacle)) return true;
  if (margin == 0. || a.distance(b) > margin) return false;
  if (prior && prior->spare > 0.) {
    // ||(R2-R1)x + t2-t1|| <= ||R2-R1||_F * max||x|| + ||t2-t1||.
    // Use displacement from the last actual distance query, never a chain of estimates.
    const auto &geometry = *object.collisionGeometry();
    const double radius = geometry.aabb_center.norm() + geometry.aabb_radius;
    const auto &pose = object.getTransform();
    const double bound = (pose.translation() - prior->pose.translation()).norm() +
                         radius * (pose.linear() - prior->pose.linear()).norm();
    if (bound < prior->spare) return false;
  }
  fcl::DistanceResultd result;
  fcl::distance(&object, &obstacle, fcl::DistanceRequestd(), result);
  if (!std::isfinite(result.min_distance) || result.min_distance == std::numeric_limits<double>::max() ||
      result.min_distance <= margin) return true;
  if (prior) {
    prior->pose = object.getTransform();
    prior->spare = result.min_distance - margin - 1e-6;
  }
  return false;
}

bool intersects_manager(fcl::CollisionObjectd &object,
                        fcl::DynamicAABBTreeCollisionManagerd &manager, double margin) {
  if (margin > 0.) {
    // Keep the search bounded by the requested gap. No changes to voxel
    // occupancy, robot spheres, payload dimensions or self-collision masks.
    struct Query { double gap; bool hit; } query{margin, false};
    manager.distance(&object, &query, [](fcl::CollisionObjectd *a, fcl::CollisionObjectd *b,
                                         void *data, double &distance) {
      auto &q = *static_cast<Query *>(data);
      distance = q.gap;
      q.hit = environment_hit(*a, *b, q.gap);
      return q.hit;
    });
    return query.hit;
  }
  bool hit = false;
  manager.collide(&object, &hit,
                  [](fcl::CollisionObjectd *a, fcl::CollisionObjectd *b, void *data) -> bool {
                    fcl::CollisionResultd result;
                    if (fcl::collide(a, b, fcl::CollisionRequestd(), result) > 0) {
                      *static_cast<bool *>(data) = true;
                      return true;
                    }
                    return false;
                  });
  return hit;
}
bool inside_mesh(const Eigen::Vector3d &point, const MeshGeometry &mesh) {
  const Eigen::Vector3d direction =
      Eigen::Vector3d(1., .1732050807569, .2718281828459).normalized();
  std::vector<double> hits;
  for (const auto &face : mesh.faces) {
    const auto &a = mesh.vertices.at(face[0]);
    const auto edge1 = mesh.vertices.at(face[1]) - a;
    const auto edge2 = mesh.vertices.at(face[2]) - a;
    const Eigen::Vector3d h = direction.cross(edge2);
    const double determinant = edge1.dot(h);
    if (std::abs(determinant) < 1e-12) continue;
    const auto s = point - a;
    const double u = s.dot(h) / determinant;
    if (u < -1e-10 || u > 1. + 1e-10) continue;
    const Eigen::Vector3d q = s.cross(edge1);
    const double v = direction.dot(q) / determinant;
    if (v < -1e-10 || u + v > 1. + 1e-10) continue;
    const double t = edge2.dot(q) / determinant;
    if (t > 1e-10) hits.push_back(t);
  }
  std::sort(hits.begin(), hits.end());
  hits.erase(std::unique(hits.begin(), hits.end(),
                         [](double a, double b) { return std::abs(a - b) < 1e-8; }),
             hits.end());
  return hits.size() % 2 == 1;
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
std::string Collision::message() const { return kind + " " + first + " / " + second; }

void MeshCollisionObject::set_mesh_pose(const Transform &pose) {
  setTransform(pose);
  // FCL uses an enclosing sphere for rotated objects. Transform the local box
  // and pad it for collision tolerance before handing off to the same narrow phase.
  const auto &local = cgeom->aabb_local;
  const Eigen::Vector3d center = pose * local.center();
  const Eigen::Vector3d half_size =
      pose.linear().cwiseAbs() * ((local.max_ - local.min_) * .5);
  constexpr double padding = 5e-6;
  aabb.min_ = (center - half_size).array() - padding;
  aabb.max_ = (center + half_size).array() + padding;
}

struct RobotModel::BatchPool {
  explicit BatchPool(unsigned max_workers) {
    threads.reserve(max_workers > 1 ? max_workers - 1 : 0);
    for (unsigned id = 1; id < max_workers; ++id) {
      threads.emplace_back([this, id] {
        uint64_t seen = 0;
        while (true) {
          std::function<void(unsigned)> fn;
          {
            std::unique_lock<std::mutex> lock(mutex);
            start_cv.wait(lock, [&] { return stop || epoch != seen; });
            if (stop) return;
            seen = epoch;
            if (id < active_workers) fn = task;
          }
          if (fn) {
            fn(id);
            std::lock_guard<std::mutex> lock(mutex);
            if (--remaining == 0) done_cv.notify_one();
          }
        }
      });
    }
  }

  ~BatchPool() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      stop = true;
    }
    start_cv.notify_all();
    for (auto &thread : threads)
      if (thread.joinable()) thread.join();
  }

  void run(unsigned num_workers, const std::function<void(unsigned)> &fn) {
    if (num_workers <= 1) {
      fn(0);
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex);
      task = fn;
      active_workers = num_workers;
      remaining = num_workers - 1;
      ++epoch;
    }
    start_cv.notify_all();
    fn(0);
    std::unique_lock<std::mutex> lock(mutex);
    done_cv.wait(lock, [&] { return remaining == 0; });
    task = nullptr;
  }

  std::mutex mutex;
  std::condition_variable start_cv;
  std::condition_variable done_cv;
  std::function<void(unsigned)> task;
  uint64_t epoch = 0;
  unsigned active_workers = 0;
  unsigned remaining = 0;
  bool stop = false;
  std::vector<std::thread> threads;
};

RobotModel::~RobotModel() = default;

// 读 URDF、默认姿态和碰撞网格，并建好允许忽略的连杆对。
RobotModel::RobotModel(const std::string &urdf, const std::string &robot_yaml,
                       const std::string &profile_file, const std::string &config_directory,
                       const std::string &geometry_directory,
                       std::optional<double> self_filter_sphere_padding, double clearance)
    : profile(profile_file), environment_clearance_m(clearance) {
  if (!std::isfinite(clearance) || clearance < 0. || clearance > std::numeric_limits<float>::max())
    throw std::invalid_argument("environment_clearance_m must be finite and non-negative");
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
      mesh.model = make_model(mesh.vertices, mesh.faces);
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
  const unsigned max_workers = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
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
std::vector<std::string> RobotModel::active_chain(
    const std::string &link, const std::vector<std::string> &active) const {
  std::vector<std::string> chain;
  for (auto frame = urdf_.getLink(link); frame && frame->parent_joint; frame = frame->getParent()) {
    const auto &joint = frame->parent_joint->name;
    if (std::find(active.begin(), active.end(), joint) != active.end()) chain.push_back(joint);
  }
  std::reverse(chain.begin(), chain.end());
  return chain;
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
std::optional<double> RobotModel::reach_excess(
    const std::string &arm, const std::vector<std::string> &active,
    const std::map<std::string, Transform> &poses, const Transform &goal,
    double position_tol, double angle_tol) const {
  const auto chain = tool_chains_.find(arm);
  if (chain == tool_chains_.end()) return std::nullopt;
  std::vector<Eigen::Vector3d> points, axes;
  for (const auto &joint : chain->second) {
    if (joint->mimic) return std::nullopt;
    if (std::find(active.begin(), active.end(), joint->name) == active.end()) continue;
    if (joint->type != urdf::Joint::REVOLUTE && joint->type != urdf::Joint::CONTINUOUS)
      return std::nullopt;
    const auto &frame = poses.at(joint->child_link_name);
    const auto &axis = joint->axis;
    axes.push_back(frame.linear() * Eigen::Vector3d(axis.x, axis.y, axis.z).normalized());
    points.push_back(frame.translation());
  }
  if (points.size() < 2) return std::nullopt;
  // Any point on a revolute axis belongs to both adjacent links. The sum
  // of consecutive distances is always an upper bound, even before convergence.
  // Shorten the polygon along each axis, holding the last (wrist) point fixed.
  for (int sweep = 0; sweep < 4; ++sweep) {
    points[0] += axes[0] * axes[0].dot(points[1] - points[0]);
    for (size_t i = 1; i + 1 < points.size(); ++i) {
      const Eigen::Vector3d a = points[i-1] - points[i], b = points[i+1] - points[i];
      const double x = axes[i].cross(a).norm(), y = axes[i].cross(b).norm();
      if (x + y > 1e-12)
        points[i] += axes[i] * ((y * axes[i].dot(a) + x * axes[i].dot(b)) / (x + y));
    }
  }
  double radius = 0.;
  for (size_t i = 1; i < points.size(); ++i) radius += (points[i] - points[i-1]).norm();
  // Minimise the target wrist distance over the orientation cone. Grant
  // the full translational allowance along that best direction as well.
  const Eigen::Vector3d offset = poses.at(profile.tools.at(arm)).inverse() * points.back();
  const Eigen::Vector3d u = goal.linear() * offset, v = goal.translation() - points.front();
  const double gap = std::max(0., std::atan2(u.cross(v).norm(), -u.dot(v)) - angle_tol);
  const double lower = std::hypot(u.norm() - v.norm(),
                                  2 * std::sqrt(u.norm() * v.norm()) * std::sin(.5 * gap));
  return lower - radius - position_tol;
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
void RobotModel::ensure_environment_locked(bool environment) const {
  if (environment && pending_environment_) {
    const auto &mesh = *pending_environment_;
    if (!mesh.vertices.empty() && !mesh.faces.empty())
      environment_ = std::make_unique<fcl::CollisionObjectd>(make_model(mesh.vertices, mesh.faces));
    pending_environment_.reset();
  }
  if (environment && pending_voxels_) {
    const auto &voxels = *pending_voxels_;
    voxel_objects_.clear();
    voxel_manager_.reset();
    if (!voxels.centers.empty() && voxels.pitch > 0.) {
      auto box = std::make_shared<fcl::Boxd>(voxels.pitch, voxels.pitch, voxels.pitch);
      voxel_objects_.reserve(voxels.centers.size());
      std::vector<fcl::CollisionObjectd *> raw;
      raw.reserve(voxels.centers.size());
      for (const auto &center : voxels.centers) {
        fcl::Transform3d pose = fcl::Transform3d::Identity();
        pose.translation() = center;
        voxel_objects_.push_back(std::make_unique<fcl::CollisionObjectd>(box, pose));
        raw.push_back(voxel_objects_.back().get());
      }
      voxel_manager_ = std::make_unique<fcl::DynamicAABBTreeCollisionManagerd>();
      voxel_manager_->registerObjects(raw);
      voxel_manager_->setup();
    }
    pending_voxels_.reset();
  }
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
                                 std::vector<Transform> &poses, const std::vector<CompiledJoint> &joints) const {
  poses.resize(link_indices_.size());
  poses[0] = Transform::Identity();
  for (const auto &joint : joints) {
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

// 先摆好网格，再查自碰撞、环境和携物。
std::optional<Collision> RobotModel::check(const JointMap &state, const std::string &group,
                                           bool environment, bool contact,
                                           const Payloads &payloads, const Payloads &grasp_targets) const {
  std::lock_guard<std::mutex> guard(query_mutex_);
  const auto values = pack_joint_values(state);
  std::vector<Transform> poses;
  forward_indexed(values, poses, compiled_joints_);
  const auto &links = collision_groups_.at(group);
  const auto &moving = links.moving_links;
  for (size_t i = 0; i < meshes_.size(); ++i)
    meshes_[i].object->set_mesh_pose(poses[mesh_link_indices_[i]]);
  for (const auto &pair : links.self_pairs) {
    const auto &first = meshes_[pair.first];
    const auto &second = meshes_[pair.second];
    if (first.object->getAABB().overlap(second.object->getAABB()) &&
        intersects(*first.object, *second.object))
      return Collision{"self", first.link, second.link};
  }
  ensure_environment_locked(environment);
  if (environment && (environment_ || voxel_manager_))
    for (size_t index : links.moving_meshes) {
      const auto &mesh = meshes_[index];
      if (contact && links.contact_links.count(mesh.link)) continue;
      if (environment_ && environment_hit(*mesh.object, *environment_, environment_clearance_m))
        return Collision{"environment", mesh.link, "environment"};
      if (voxel_manager_ && intersects_manager(*mesh.object, *voxel_manager_, environment_clearance_m))
        return Collision{"environment", mesh.link, "environment"};
    }
  for (const auto &target : grasp_targets) {
    const auto jaws = profile.contact_links(target.group);
    auto shape = std::make_shared<fcl::Boxd>(target.size.x(), target.size.y(), target.size.z());
    fcl::CollisionObjectd object(shape, target.source_pose);
    for (const auto &mesh : meshes_)
      if (moving.count(mesh.link) && std::find(jaws.begin(), jaws.end(), mesh.link) == jaws.end() &&
          object.getAABB().overlap(mesh.object->getAABB()) && intersects(object, *mesh.object))
        return Collision{"grasp_target", mesh.link, target.group};
  }
  struct CarriedBox {
    std::string group;
    bool moves;
    std::unique_ptr<fcl::CollisionObjectd> object;
  };
  std::vector<CarriedBox> carried;
  for (const auto &payload : payloads) {
    const auto side = payload.group.substr(0, payload.group.find('_'));
    const auto &tool_name = profile.tools.at(payload.group);
    std::set<std::string> allowed{tool_name, substitute(profile.gripper_base_pattern, "{side}", side)};
    for (const auto &name : profile.contact_links(payload.group)) allowed.insert(name);
    auto geometry = std::make_shared<fcl::Boxd>(payload.size.x(), payload.size.y(), payload.size.z());
    auto object = std::make_unique<fcl::CollisionObjectd>(
        geometry, poses[link_indices_.at(tool_name)] * payload.in_tool);
    const bool payload_moves = moving.count(tool_name);
    for (const auto &mesh : meshes_)
      if (!allowed.count(mesh.link) && (payload_moves || moving.count(mesh.link)) &&
          object->getAABB().overlap(mesh.object->getAABB()) && intersects(*object, *mesh.object))
        return Collision{"payload_self", payload.group, mesh.link};
    if (payload_moves && environment &&
        ((environment_ && environment_hit(*object, *environment_, environment_clearance_m)) ||
         (voxel_manager_ && intersects_manager(*object, *voxel_manager_, environment_clearance_m))))
      return Collision{"payload_environment", payload.group, "environment"};
    for (const auto &other : carried)
      if ((payload_moves || other.moves) && object->getAABB().overlap(other.object->getAABB()) &&
          intersects(*object, *other.object))
        return Collision{"payload_payload", payload.group, other.group};
    carried.push_back({payload.group, payload_moves, std::move(object)});
  }
  return {};
}

std::optional<RobotModel::BatchCollision> RobotModel::check_batch(
    const JointMap &base_state, const std::vector<std::string> &active_joints,
    const std::vector<double> &samples, const std::string &group,
    bool environment, bool contact,
    const Payloads &payloads, const Payloads &grasp_targets, bool check_static_geometry,
    std::vector<std::optional<Collision>> *per_sample) const {
  if (per_sample) per_sample->clear();
  if (samples.empty()) return {};
  const size_t stride = active_joints.size();
  if (stride == 0 || samples.size() % stride != 0)
    throw std::invalid_argument("invalid batch FCL sample dimensions");
  const size_t count = samples.size() / stride;
  if (per_sample) per_sample->resize(count);
  const auto base_values = pack_joint_values(base_state);
  std::vector<size_t> active_indices(stride);
  for (size_t i = 0; i < stride; ++i) active_indices[i] = full_joint_indices_.at(active_joints[i]);

  // Propagate actual input columns through the URDF (including mimic joints).
  // Unchanged geometry still participates in every collision pair.
  std::vector<bool> active(base_values.size()), varies(link_indices_.size());
  for (size_t index : active_indices) active[index] = true;
  std::vector<CompiledJoint> dynamic_joints;
  for (const auto &joint : compiled_joints_) {
    varies[joint.child_idx] = varies[joint.parent_idx] ||
        (joint.source_joint_idx >= 0 && active[joint.source_joint_idx]);
    if (varies[joint.child_idx]) dynamic_joints.push_back(joint);
  }
  std::vector<size_t> dynamic_meshes;
  for (size_t m = 0; m < meshes_.size(); ++m)
    if (varies[mesh_link_indices_[m]]) dynamic_meshes.push_back(m);
  std::vector<Transform> fixed_poses;
  forward_indexed(base_values, fixed_poses, compiled_joints_);

  std::lock_guard<std::mutex> guard(query_mutex_);
  ensure_environment_locked(environment || check_static_geometry);
  const auto &links = collision_groups_.at(group);
  const auto &moving = links.moving_links;
  const bool check_env = (environment && voxel_manager_) ||
                         ((environment || check_static_geometry) && environment_);

  std::vector<size_t> env_meshes;
  if (check_env) {
    env_meshes.reserve(links.moving_meshes.size());
    for (size_t index : links.moving_meshes)
      if (!contact || !links.contact_links.count(meshes_[index].link))
        env_meshes.push_back(index);
  }

  struct PreparedGraspTarget {
    std::string group;
    Eigen::Vector3d size;
    Transform pose;
    std::vector<size_t> checked_meshes;
  };
  std::vector<PreparedGraspTarget> prepared_targets;
  prepared_targets.reserve(grasp_targets.size());
  for (const auto &target : grasp_targets) {
    PreparedGraspTarget item;
    item.group = target.group;
    item.size = target.size;
    item.pose = target.source_pose;
    const auto jaws = profile.contact_links(target.group);
    for (size_t m = 0; m < meshes_.size(); ++m)
      if (moving.count(meshes_[m].link) &&
          std::find(jaws.begin(), jaws.end(), meshes_[m].link) == jaws.end())
        item.checked_meshes.push_back(m);
    prepared_targets.push_back(std::move(item));
  }

  struct PreparedPayload {
    std::string group;
    size_t tool_link_idx = 0;
    Transform in_tool = Transform::Identity();
    bool moves = false;
    Eigen::Vector3d size;
    std::vector<size_t> checked_meshes;
  };
  std::vector<PreparedPayload> prepared_payloads;
  prepared_payloads.reserve(payloads.size());
  for (const auto &payload : payloads) {
    PreparedPayload item;
    item.group = payload.group;
    const auto side = payload.group.substr(0, payload.group.find('_'));
    const auto &tool_name = profile.tools.at(payload.group);
    item.tool_link_idx = link_indices_.at(tool_name);
    item.in_tool = payload.in_tool;
    item.moves = moving.count(tool_name) > 0;
    item.size = payload.size;
    std::set<std::string> allowed{tool_name, substitute(profile.gripper_base_pattern, "{side}", side)};
    for (const auto &name : profile.contact_links(payload.group)) allowed.insert(name);
    for (size_t m = 0; m < meshes_.size(); ++m)
      if (!allowed.count(meshes_[m].link) && (item.moves || moving.count(meshes_[m].link)))
        item.checked_meshes.push_back(m);
    prepared_payloads.push_back(std::move(item));
  }

  // A single static BVH may span several disconnected obstacles. Cache a
  // small conservative cover once for all samples, retaining the original
  // FCL narrow phase and distances for every potentially overlapping batch.
  std::vector<fcl::AABBd> cover;
  if (!per_sample && check_env && environment_ && count >= 16) {
    const auto &model = static_cast<const fcl::BVHModel<fcl::OBBRSSd>&>(
        *environment_->collisionGeometry());
    const int span = std::max(12, ((model.num_tris+191)/192)*12);
    for (int i=0; i<model.num_tris; i+=span) {
      fcl::AABBd box;
      for (int j=i; j<std::min(i+span, model.num_tris); ++j)
        for (int k=0; k<3; ++k) box += model.vertices[model.tri_indices[j][k]];
      box.expand(Eigen::Vector3d::Constant(environment_clearance_m + 5e-6));
      cover.push_back(box);
    }
  }
  constexpr size_t kChunk = 16;
  const size_t chunk = per_sample ? 1 : kChunk;
  const unsigned max_workers = static_cast<unsigned>(worker_meshes_.size());
  const unsigned num_workers =
      std::min<size_t>(max_workers, (count + chunk - 1) / chunk);

  std::atomic<size_t> next_index{0};
  std::atomic<size_t> earliest_hit{count};
  std::mutex result_mutex;
  std::optional<BatchCollision> best_hit;
  std::atomic_bool has_exception{false};
  std::exception_ptr worker_exception;

  auto run_worker = [&](unsigned worker_id) {
    try {
      auto &local_meshes = worker_meshes_[worker_id];
      auto &poses = worker_poses_[worker_id];
      auto &q = worker_q_[worker_id];
      q = base_values;
      poses = fixed_poses;
      for (size_t m = 0; m < local_meshes.size(); ++m)
        if (!varies[mesh_link_indices_[m]]) local_meshes[m].set_mesh_pose(poses[mesh_link_indices_[m]]);
      std::vector<fcl::CollisionObjectd> local_targets;
      local_targets.reserve(prepared_targets.size());
      // FCL constructs the local AABB by writing to the supplied geometry.
      for (const auto &target : prepared_targets)
        local_targets.emplace_back(std::make_shared<fcl::Boxd>(target.size), target.pose);
      std::vector<fcl::CollisionObjectd> local_payloads;
      local_payloads.reserve(prepared_payloads.size());
      for (const auto &payload : prepared_payloads)
        local_payloads.emplace_back(std::make_shared<fcl::Boxd>(payload.size));
      std::vector<GapWitness> gaps;
      if (!per_sample && environment_ && (environment_clearance_m > 0. || count >= kChunk))
        gaps.resize(local_meshes.size() + local_payloads.size());
      const auto hits_static = [&](fcl::CollisionObjectd &object, size_t index) {
        if (!cover.empty() && std::none_of(cover.begin(),cover.end(),[&](const auto &box) {
              return box.overlap(object.getAABB());
            })) return false;
        // Only reuse a separation proof inside this immutable batch, for
        // the same rigid robot link. Payload boxes and distance queries
        // still use their original narrow phase.
        if (!per_sample && environment_ && environment_clearance_m == 0. && count >= kChunk &&
            index < local_meshes.size()) {
          if (!object.getAABB().overlap(environment_->getAABB())) return false;
          const auto &mesh = meshes_[index];
          auto &gap = gaps[index];
          const auto &pose = object.getTransform();
          if (gap.spare > 0. && inside_gap(gap, pose, mesh)) return false;
          const auto &world = static_cast<const fcl::BVHModel<fcl::OBBRSSd>&>(
              *environment_->collisionGeometry());
          const double spare = .005 * mesh.model->aabb_radius;
          if (separated(world, 0, *mesh.model, 0, pose.linear(), pose.translation(), spare + 5e-6)) {
            gap.pose = pose;
            gap.spare = spare;
            return false;
          }
        }
        return environment_ && environment_hit(object, *environment_, environment_clearance_m,
                                               gaps.empty() ? nullptr : &gaps[index]);
      };

      std::vector<GapWitness> self_gaps(links.self_pairs.size());
      const double *last_clear = nullptr;
      auto evaluate = [&](size_t idx) -> std::optional<Collision> {
        const size_t offset = idx * stride;
        const auto *row = samples.data() + offset;
        if (last_clear && std::equal(row, row + stride, last_clear)) return {};
        for (size_t k = 0; k < stride; ++k) {
          const double value = samples[offset + k];
          if (!std::isfinite(value))
            throw std::runtime_error("nonfinite joint " + active_joints[k]);
          q[active_indices[k]] = value;
        }
        forward_indexed(q, poses, dynamic_joints);
        for (size_t m : dynamic_meshes)
          local_meshes[m].set_mesh_pose(poses[mesh_link_indices_[m]]);
        for (size_t p = 0; p < links.self_pairs.size(); ++p) {
          const auto &pair = links.self_pairs[p];
          auto &first = local_meshes[pair.first];
          auto &second = local_meshes[pair.second];
          if (!first.getAABB().overlap(second.getAABB())) continue;
          if (!per_sample && count >= kChunk) {
            auto &gap = self_gaps[p];
            const auto &model = *meshes_[pair.second].model;
            const double radius = model.aabb_center.norm() + model.aabb_radius;
            const Transform relative = first.getTransform().inverse() * second.getTransform();
            // Bound displacement of every point relative to the last proof,
            // never relative to the previous interpolated sample.
            if (gap.spare > 0. && inside_gap(gap, relative, meshes_[pair.second])) continue;
            const double padding = 0.005 * radius;
            if (separated(*meshes_[pair.first].model, 0, model, 0,
                          relative.linear(), relative.translation(), padding + 5e-6)) {
              gap.pose = relative;
              gap.spare = padding;
              continue;
            }
          }
          if (intersects(first, second))
            return Collision{"self", meshes_[pair.first].link, meshes_[pair.second].link};
        }
        if (check_env) {
          for (size_t m : env_meshes) {
            auto &mesh_obj = local_meshes[m];
            if (hits_static(mesh_obj, m))
              return Collision{"environment", meshes_[m].link, "environment"};
            if (environment && voxel_manager_ && intersects_manager(mesh_obj, *voxel_manager_, environment_clearance_m))
              return Collision{"environment", meshes_[m].link, "environment"};
          }
        }
        for (size_t t = 0; t < prepared_targets.size(); ++t) {
          auto &target_obj = local_targets[t];
          for (size_t m : prepared_targets[t].checked_meshes) {
            auto &mesh_obj = local_meshes[m];
            if (target_obj.getAABB().overlap(mesh_obj.getAABB()) &&
                intersects(target_obj, mesh_obj))
              return Collision{"grasp_target", meshes_[m].link, prepared_targets[t].group};
          }
        }
        for (size_t p = 0; p < prepared_payloads.size(); ++p) {
          const auto &spec = prepared_payloads[p];
          auto &payload_obj = local_payloads[p];
          payload_obj.setTransform(poses[spec.tool_link_idx] * spec.in_tool);
          payload_obj.computeAABB();
          for (size_t m : spec.checked_meshes) {
            auto &mesh_obj = local_meshes[m];
            if (payload_obj.getAABB().overlap(mesh_obj.getAABB()) &&
                intersects(payload_obj, mesh_obj))
              return Collision{"payload_self", spec.group, meshes_[m].link};
          }
          if (spec.moves && check_env &&
              (hits_static(payload_obj, local_meshes.size() + p) ||
               (environment && voxel_manager_ &&
                intersects_manager(payload_obj, *voxel_manager_, environment_clearance_m))))
            return Collision{"payload_environment", spec.group, "environment"};
          for (size_t other = 0; other < p; ++other) {
            if ((spec.moves || prepared_payloads[other].moves) &&
                payload_obj.getAABB().overlap(local_payloads[other].getAABB()) &&
                intersects(payload_obj, local_payloads[other]))
              return Collision{"payload_payload", spec.group, prepared_payloads[other].group};
          }
        }
        last_clear = row;
        return {};
      };

      while (!has_exception.load(std::memory_order_relaxed)) {
        const size_t begin = next_index.fetch_add(chunk, std::memory_order_relaxed);
        if (begin >= count || begin >= earliest_hit.load(std::memory_order_relaxed)) break;
        if (per_sample) {
          (*per_sample)[begin] = evaluate(begin);
          continue;
        }
        const size_t end = std::min(begin + chunk, count);
        for (size_t idx = begin; idx < end; ++idx) {
          if (idx >= earliest_hit.load(std::memory_order_relaxed) ||
              has_exception.load(std::memory_order_relaxed))
            break;
          if (auto hit = evaluate(idx)) {
            size_t current = earliest_hit.load(std::memory_order_relaxed);
            while (idx < current &&
                   !earliest_hit.compare_exchange_weak(current, idx, std::memory_order_relaxed)) {
            }
            std::lock_guard<std::mutex> lock(result_mutex);
            if (!best_hit || idx < best_hit->sample_index)
              best_hit = BatchCollision{idx, std::move(*hit)};
            break;
          }
        }
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(result_mutex);
      if (!worker_exception) worker_exception = std::current_exception();
      has_exception.store(true, std::memory_order_relaxed);
    }
  };

  batch_pool_->run(num_workers, run_worker);
  if (worker_exception) std::rethrow_exception(worker_exception);
  if (per_sample)
    for (size_t i = 0; i < count; ++i)
      if ((*per_sample)[i]) return BatchCollision{i, *(*per_sample)[i]};
  return best_hit;
}
// 判断点是否落在运动连杆里。预算用完就停，剩下的点不算本体。
std::vector<bool> RobotModel::self_mask(const std::vector<Point> &points, const JointMap &state,
                                        const std::string &group, double padding, double budget_ms,
                                        bool &timed_out) const {
  std::lock_guard<std::mutex> guard(query_mutex_);
  const auto started = Clock::now();
  const auto transforms = forward(state);
  const auto moving = moving_links(group);
  std::vector<bool> remove(points.size(), false);
  timed_out = false;
  struct Box {
    Eigen::Vector3d lower, upper;
    Transform inverse;
    const MeshGeometry *mesh;
  };
  std::vector<Box> boxes;
  for (const auto &mesh : meshes_) {
    if (!moving.count(mesh.link)) continue;
    const auto &pose = transforms.at(mesh.link);
    Eigen::Vector3d lower = Eigen::Vector3d::Constant(1e9);
    Eigen::Vector3d upper = Eigen::Vector3d::Constant(-1e9);
    for (int corner = 0; corner < 8; ++corner) {
      const Eigen::Vector3d local((corner & 1) ? mesh.upper.x() : mesh.lower.x(),
                                  (corner & 2) ? mesh.upper.y() : mesh.lower.y(),
                                  (corner & 4) ? mesh.upper.z() : mesh.lower.z());
      const Eigen::Vector3d world = pose * local;
      lower = lower.cwiseMin(world);
      upper = upper.cwiseMax(world);
    }
    lower.array() -= padding;
    upper.array() += padding;
    boxes.push_back({lower, upper, pose.inverse(), &mesh});
  }
  std::vector<fcl::CollisionObjectd> local_meshes;
  local_meshes.reserve(boxes.size());
  for (const auto &box : boxes) local_meshes.emplace_back(box.mesh->model);
  auto sphere = std::make_shared<fcl::Sphered>(std::max(padding, 1e-9));
  fcl::CollisionObjectd probe(sphere);
  for (size_t i = 0; i < points.size(); ++i) {
    if (budget_ms > 0. && elapsed_ms(started) > budget_ms) {
      timed_out = true;
      break;
    }
    const Eigen::Vector3d world = points[i].cast<double>();
    for (size_t box_index = 0; box_index < boxes.size(); ++box_index) {
      const auto &box = boxes[box_index];
      if ((world.array() < box.lower.array()).any() || (world.array() > box.upper.array()).any())
        continue;
      const Eigen::Vector3d point = box.inverse * world;
      const auto &mesh = *box.mesh;
      if ((point.array() < (mesh.lower.array() - padding)).any() ||
          (point.array() > (mesh.upper.array() + padding)).any())
        continue;
      Transform at = Transform::Identity();
      at.translation() = point;
      probe.setTransform(at);
      probe.computeAABB();
      if (intersects(probe, local_meshes[box_index]) ||
          (mesh.watertight && inside_mesh(point, mesh))) {
        remove[i] = true;
        break;
      }
    }
  }
  return remove;
}
std::vector<bool> RobotModel::self_sphere_mask(const std::vector<Point> &points,
                                               const JointMap &state,
                                               const std::string &group) const {
  const auto transforms = forward(state);
  struct LinkSpheres {
    Eigen::Vector3d lower = Eigen::Vector3d::Constant(1e9);
    Eigen::Vector3d upper = Eigen::Vector3d::Constant(-1e9);
    std::vector<Sphere> spheres;
  };
  std::vector<LinkSpheres> groups;
  Eigen::Vector3d all_lower = Eigen::Vector3d::Constant(1e9);
  Eigen::Vector3d all_upper = Eigen::Vector3d::Constant(-1e9);
  size_t total_spheres = 0;
  for (const auto &link : moving_links(group)) {
    const auto found = self_filter_spheres_.find(link);
    if (found == self_filter_spheres_.end() || found->second.empty()) continue;
    const auto &pose = transforms.at(link);
    LinkSpheres entry;
    entry.spheres.reserve(found->second.size());
    for (const auto &sphere : found->second) {
      const Eigen::Vector3d center = pose * sphere.center;
      const double radius = std::sqrt(sphere.radius_squared);
      const Eigen::Vector3d offset(radius, radius, radius);
      entry.lower = entry.lower.cwiseMin(center - offset);
      entry.upper = entry.upper.cwiseMax(center + offset);
      entry.spheres.push_back({center, sphere.radius_squared, sphere.physical_radius});
    }
    all_lower = all_lower.cwiseMin(entry.lower);
    all_upper = all_upper.cwiseMax(entry.upper);
    total_spheres += entry.spheres.size();
    groups.push_back(std::move(entry));
  }
  if (total_spheres == 0) throw std::runtime_error("no self-filter collision spheres for " + group);
  std::vector<bool> mask(points.size(), false);
  for (size_t i = 0; i < points.size(); ++i) {
    const Eigen::Vector3d point = points[i].cast<double>();
    if ((point.array() < all_lower.array()).any() || (point.array() > all_upper.array()).any())
      continue;
    for (const auto &entry : groups) {
      if ((point.array() < entry.lower.array()).any() || (point.array() > entry.upper.array()).any())
        continue;
      if (std::any_of(entry.spheres.begin(), entry.spheres.end(), [&](const Sphere &sphere) {
            return (point - sphere.center).squaredNorm() < sphere.radius_squared;
          })) {
        mask[i] = true;
        break;
      }
    }
  }
  return mask;
}
void RobotModel::set_environment(std::vector<Eigen::Vector3d> vertices,
                                 std::vector<fcl::Triangle> faces) {
  set_environment(std::move(vertices), std::move(faces), {}, 0.);
}
void RobotModel::set_environment(std::vector<Eigen::Vector3d> vertices,
                                 std::vector<fcl::Triangle> faces,
                                 std::vector<Eigen::Vector3d> voxel_centers, double voxel_pitch) {
  std::lock_guard<std::mutex> guard(query_mutex_);
  environment_.reset();
  voxel_manager_.reset();
  voxel_objects_.clear();
  if (!vertices.empty() && !faces.empty())
    pending_environment_ = EnvironmentMesh{std::move(vertices), std::move(faces)};
  else
    pending_environment_.reset();
  if (!voxel_centers.empty() && voxel_pitch > 0.)
    pending_voxels_ = EnvironmentVoxels{std::move(voxel_centers), voxel_pitch};
  else
    pending_voxels_.reset();
  // For a cloud-only world, finish the FCL index during scene preparation
  // so that the first IK query doesn't have to build it under the query lock.
  if (pending_voxels_ && !pending_environment_) ensure_environment_locked(true);
}
// 去掉环境障碍，自碰撞检查仍然保留。
void RobotModel::clear_environment() {
  std::lock_guard<std::mutex> guard(query_mutex_);
  environment_.reset();
  pending_environment_.reset();
  voxel_manager_.reset();
  voxel_objects_.clear();
  pending_voxels_.reset();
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
