// SPDX-License-Identifier: Apache-2.0
// CPU 侧场景管理，单姿态检查和多线程轨迹碰撞检查。
#include "collision_workers.hpp"
#include "mesh_queries.hpp"
#include <atomic>
#include <exception>
#include <queue>

namespace curobo_ros_cpp {

namespace {
bool intersects_manager(fcl::CollisionObjectd &object,
                        fcl::DynamicAABBTreeCollisionManagerd &manager) {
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
}  // namespace

using detail::intersects;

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

void RobotModel::ensure_environment_locked(bool environment) const {
  if (environment && pending_environment_) {
    const auto &mesh = *pending_environment_;
    if (!mesh.vertices.empty() && !mesh.faces.empty())
      environment_ = std::make_unique<fcl::CollisionObjectd>(detail::make_model(mesh.vertices, mesh.faces));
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

// 先摆好网格，再查自碰撞、环境和携物。
std::optional<Collision> RobotModel::check(const JointMap &state, const std::string &group,
                                           bool environment, bool contact,
                                           const Payloads &payloads, const Payloads &grasp_targets) const {
  std::lock_guard<std::mutex> guard(query_mutex_);
  const auto values = pack_joint_values(state);
  std::vector<Transform> poses;
  forward_indexed(values, poses);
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
      if (environment_ && mesh.object->getAABB().overlap(environment_->getAABB()) &&
          intersects(*mesh.object, *environment_))
        return Collision{"environment", mesh.link, "environment"};
      if (voxel_manager_ && intersects_manager(*mesh.object, *voxel_manager_))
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
    const auto &tool_name = profile.tools.at(payload.group);
    const auto allowed = detail::payload_contact_links(profile, payload.group);
    auto geometry = std::make_shared<fcl::Boxd>(payload.size.x(), payload.size.y(), payload.size.z());
    auto object = std::make_unique<fcl::CollisionObjectd>(
        geometry, poses[link_indices_.at(tool_name)] * payload.in_tool);
    const bool payload_moves = moving.count(tool_name);
    for (const auto &mesh : meshes_)
      if (!allowed.count(mesh.link) && (payload_moves || moving.count(mesh.link)) &&
          object->getAABB().overlap(mesh.object->getAABB()) && intersects(*object, *mesh.object))
        return Collision{"payload_self", payload.group, mesh.link};
    if (payload_moves && environment &&
        ((environment_ && intersects(*object, *environment_)) ||
         (voxel_manager_ && intersects_manager(*object, *voxel_manager_))))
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
    const Payloads &payloads, const Payloads &grasp_targets) const {
  if (samples.empty()) return {};
  const size_t stride = active_joints.size();
  if (stride == 0 || samples.size() % stride != 0)
    throw std::invalid_argument("invalid batch FCL sample dimensions");
  const size_t count = samples.size() / stride;
  const auto base_values = pack_joint_values(base_state);
  std::vector<size_t> active_indices(stride);
  for (size_t i = 0; i < stride; ++i) active_indices[i] = full_joint_indices_.at(active_joints[i]);

  std::lock_guard<std::mutex> guard(query_mutex_);
  ensure_environment_locked(environment);
  const auto &links = collision_groups_.at(group);
  const auto &moving = links.moving_links;
  const bool check_env = environment && (environment_ || voxel_manager_);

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
    const auto &tool_name = profile.tools.at(payload.group);
    item.tool_link_idx = link_indices_.at(tool_name);
    item.in_tool = payload.in_tool;
    item.moves = moving.count(tool_name) > 0;
    item.size = payload.size;
    const auto allowed = detail::payload_contact_links(profile, payload.group);
    for (size_t m = 0; m < meshes_.size(); ++m)
      if (!allowed.count(meshes_[m].link) && (item.moves || moving.count(meshes_[m].link)))
        item.checked_meshes.push_back(m);
    prepared_payloads.push_back(std::move(item));
  }

  constexpr size_t kChunk = 8;
  const unsigned max_workers = static_cast<unsigned>(worker_meshes_.size());
  const unsigned num_workers =
      count < 16 ? 1u : std::min<unsigned>(max_workers, static_cast<unsigned>((count + kChunk - 1) / kChunk));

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
      std::vector<fcl::CollisionObjectd> local_targets;
      local_targets.reserve(prepared_targets.size());
      // FCL constructs the local AABB by writing to the supplied geometry.
      for (const auto &target : prepared_targets)
        local_targets.emplace_back(std::make_shared<fcl::Boxd>(target.size), target.pose);
      std::vector<fcl::CollisionObjectd> local_payloads;
      local_payloads.reserve(prepared_payloads.size());
      for (const auto &payload : prepared_payloads)
        local_payloads.emplace_back(std::make_shared<fcl::Boxd>(payload.size));

      auto evaluate = [&](size_t idx) -> std::optional<Collision> {
        q = base_values;
        const size_t offset = idx * stride;
        for (size_t k = 0; k < stride; ++k) {
          const double value = samples[offset + k];
          if (!std::isfinite(value))
            throw std::runtime_error("nonfinite joint " + active_joints[k]);
          q[active_indices[k]] = value;
        }
        forward_indexed(q, poses);
        for (size_t m = 0; m < local_meshes.size(); ++m)
          local_meshes[m].set_mesh_pose(poses[mesh_link_indices_[m]]);
        for (const auto &pair : links.self_pairs) {
          auto &first = local_meshes[pair.first];
          auto &second = local_meshes[pair.second];
          if (first.getAABB().overlap(second.getAABB()) && intersects(first, second))
            return Collision{"self", meshes_[pair.first].link, meshes_[pair.second].link};
        }
        if (check_env) {
          for (size_t m : env_meshes) {
            auto &mesh_obj = local_meshes[m];
            if (environment_ && mesh_obj.getAABB().overlap(environment_->getAABB()) &&
                intersects(mesh_obj, *environment_))
              return Collision{"environment", meshes_[m].link, "environment"};
            if (voxel_manager_ && intersects_manager(mesh_obj, *voxel_manager_))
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
              ((environment_ && payload_obj.getAABB().overlap(environment_->getAABB()) &&
                intersects(payload_obj, *environment_)) ||
               (voxel_manager_ && intersects_manager(payload_obj, *voxel_manager_))))
            return Collision{"payload_environment", spec.group, "environment"};
          for (size_t other = 0; other < p; ++other) {
            if ((spec.moves || prepared_payloads[other].moves) &&
                payload_obj.getAABB().overlap(local_payloads[other].getAABB()) &&
                intersects(payload_obj, local_payloads[other]))
              return Collision{"payload_payload", spec.group, prepared_payloads[other].group};
          }
        }
        return {};
      };

      while (!has_exception.load(std::memory_order_relaxed)) {
        const size_t begin = next_index.fetch_add(kChunk, std::memory_order_relaxed);
        if (begin >= count || begin >= earliest_hit.load(std::memory_order_relaxed)) break;
        const size_t end = std::min(begin + kChunk, count);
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
  return best_hit;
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

}  // namespace curobo_ros_cpp
