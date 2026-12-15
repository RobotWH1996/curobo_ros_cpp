// SPDX-License-Identifier: Apache-2.0
// 按时间戳匹配点云和关节状态，预热并更新碰撞场景。
#include "curobo_ros_cpp/node.hpp"
#include <algorithm>
#include <cstring>
#include <sstream>
#include <tf2_eigen/tf2_eigen.hpp>

namespace curobo_ros_cpp {

// 通知后台点云预热线程有新状态变化（任务结束、持物释放或新点云）。
void PlanningNode::notify_prewarm() {
  {
    std::lock_guard<std::mutex> guard(input_mutex_);
    ++prewarm_epoch_;
  }
  cloud_ready_.notify_all();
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
    if (busy_.load() || service_busy_.load() || !held_payloads_.empty() ||
        !planner->payloads().empty())
      continue;
    try {
      const bool uses_mesh_filter = cloud_settings_.self_filter_mode != "off" &&
          (!cloud_settings_.self_filter_use_spheres || cloud_settings_.self_filter_sphere_compare);
      if (uses_mesh_filter) {
        // Mesh filtering shares the FCL query lock. Do not contend with an active request.
        prepare_world(cloud_prewarm_group_, candidate, /*silent=*/true);
      } else {
        const auto generation = planner->world_generation();
        const auto mode = cloud_mode_;
        op.unlock();
        auto prepared = prepare_world_cloud(cloud_prewarm_group_, candidate, {}, /*silent=*/true);
        if (!op.try_lock() || busy_.load() || service_busy_.load() ||
            !held_payloads_.empty() || !planner->payloads().empty() ||
            generation != planner->world_generation() || mode != cloud_mode_)
          continue;
        const double max_age_ms = parameter<double>("pick_place_cloud_max_age", 2.) * 1000.;
        {
          std::lock_guard<std::mutex> guard(input_mutex_);
          if (cloud_ != candidate || prewarm_epoch_ != epoch || !cloud_is_fresh(max_age_ms)) continue;
        }
        if (prepared)
          commit_world_cloud(cloud_prewarm_group_, candidate, std::move(*prepared), /*silent=*/true);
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
  return prepare_world(group, select_cloud(freshness, require_cloud));
}

sensor_msgs::msg::PointCloud2::ConstSharedPtr PlanningNode::select_cloud(
    CloudFreshness freshness, bool require_cloud) {
  if (pointcloud_mode_ == PointCloudMode::Off) return {};
  const bool wait_for_fresh = freshness != CloudFreshness::Latest;
  const double max_age_ms = parameter<double>("pick_place_cloud_max_age", 2.) * 1000.;
  sensor_msgs::msg::PointCloud2::SharedPtr cloud;
  if (wait_for_fresh) {
    const int wait_limit_ms = freshness == CloudFreshness::WaitForPickPlace ? 1000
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

const PreparedCloud &PlanningNode::prepare_world(
    const std::string &group, const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud,
    bool silent) {
  if (!cloud) return cached_cloud_;
  const bool same_cloud = cached_aligned_ && cached_message_ == cloud && cached_group_ == group &&
                          cached_mode_ == cloud_mode_ &&
                          cached_payload_ == !planner->payloads().empty() &&
                          cached_generation_ == planner->world_generation();
  if (same_cloud) {
    if (!silent)
      RCLCPP_INFO(get_logger(), "【场景】缓存命中 ｜ 保留 %zu ｜ 耗时 0.0 毫秒",
                  cached_cloud_.points.size());
    return cached_cloud_;
  }
  auto prepared = prepare_world_cloud(group, cloud, held_payloads_, silent);
  if (!prepared) return cached_cloud_;
  return commit_world_cloud(group, cloud, std::move(*prepared), silent);
}

std::optional<PlanningNode::CloudPreparation> PlanningNode::prepare_world_cloud(
    const std::string &group, const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud,
    const Payloads &held, bool silent) {
  const auto started = Clock::now();
  const auto capture = rclcpp::Time(cloud->header.stamp).nanoseconds();
  Transform at = Transform::Identity();
  const auto frame = cloud_frame_.empty() ? cloud->header.frame_id : cloud_frame_;
  if (frame != base)
    at = tf2::transformToEigen(
        tf_.lookupTransform(base, frame, tf2::TimePoint(std::chrono::nanoseconds(capture)),
                            tf2::durationFromSec(.025)));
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
  cached_cloud_ = std::move(prepared);
  cached_group_ = group;
  cached_mode_ = cloud_mode_;
  cached_message_ = cloud;
  cached_aligned_ = candidate.aligned;
  cached_payload_ = !planner->payloads().empty();
  cached_generation_ = planner->world_generation();
  return cached_cloud_;
}

}  // namespace curobo_ros_cpp
