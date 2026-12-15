// SPDX-License-Identifier: Apache-2.0
// 绑定求解器请求、读取轨迹、缩放动态限位并预热 CUDA Graph。
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include <algorithm>
#include <rclcpp/rclcpp.hpp>

namespace curobo_ros_cpp {

curobo::robot::MotionPlanningRequest NativePlanner::Group::motion_request() {
  curobo::robot::MotionPlanningRequest request;
  request.start_position = start.get();
  request.goal_position = goal.get();
  request.seed_goal_positions = seed_goals.get();
  request.seed_valid = seed_valid.get();
  request.optimized_knots = knots_buffer.get();
  request.trajectory_position = trajectory_position.get();
  request.trajectory_velocity = trajectory_velocity.get();
  request.trajectory_acceleration = trajectory_acceleration.get();
  request.trajectory_jerk = trajectory_jerk.get();
  request.success = success.get();
  request.used_rrt = used_rrt.get();
  request.rrt_iterations = rrt_iterations.get();
  request.cost = cost.get();
  request.collision_cost = collision.get();
  request.trajectory_dt = trajectory_dt.get();
  return request;
}

// 把产物里的原始上限乘上速度比例。速度、加速度、加加速度分别乘一次、两次、三次。
DynamicLimits NativePlanner::dynamic_limits(const std::string &group,
                                            std::optional<double> velocity_scale) {
  auto limits = get(group).limits;
  const double scale = velocity_scale.value_or(settings.velocity_scale);
  limits.velocity *= scale;
  limits.acceleration *= scale * scale;
  limits.jerk *= scale * scale * scale;
  return limits;
}
// 从 GPU 读回轨迹。需要降速时只拉长时间，不改路径形状。
Trajectory NativePlanner::output(Group &group, bool scaled) {
  const auto optimized = group.planner->timeopt_trajectory();
  int count = group.horizon;
  float dt = 0.;
  const float *p = group.trajectory_position.get(), *v = group.trajectory_velocity.get(),
              *a = group.trajectory_acceleration.get();
  if (optimized.sample_count) {
    check_cuda(cudaMemcpy(&count, optimized.sample_count, sizeof(count), cudaMemcpyDeviceToHost));
    check_cuda(cudaMemcpy(&dt, optimized.dt, sizeof(dt), cudaMemcpyDeviceToHost));
    p = optimized.position;
    v = optimized.velocity;
    a = optimized.acceleration;
  } else
    dt = group.trajectory_dt.host(1).front();
  if (count < 2 || count > group.capacity || !std::isfinite(dt) || dt <= 0)
    throw std::runtime_error("native solver returned invalid trajectory timing");
  std::vector<float> position(count * group.dof), velocity(position.size()),
      acceleration(position.size());
  check_cuda(
      cudaMemcpy(position.data(), p, position.size() * sizeof(float), cudaMemcpyDeviceToHost));
  check_cuda(
      cudaMemcpy(velocity.data(), v, velocity.size() * sizeof(float), cudaMemcpyDeviceToHost));
  check_cuda(cudaMemcpy(acceleration.data(), a, acceleration.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  const double scale = scaled ? settings.velocity_scale : 1.;
  Trajectory result;
  result.joint_names = group.names;
  for (int i = 0; i < count; ++i) {
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.time_from_start = duration(i * dt / scale);
    for (int j = 0; j < group.dof; ++j) {
      const auto at = i * group.dof + j;
      if (!std::isfinite(position[at]) || !std::isfinite(velocity[at]) ||
          !std::isfinite(acceleration[at]))
        throw std::runtime_error("native solver returned nonfinite trajectory");
      point.positions.push_back(position[at]);
      point.velocities.push_back(velocity[at] * scale);
      point.accelerations.push_back(acceleration[at] * scale * scale);
    }
    result.points.push_back(std::move(point));
  }
  return result;
}

// 重复一次小位移规划。第一次捕获 CUDA graph，之后只是重放。
void NativePlanner::warmup(const std::string &name, int iterations) {
  auto &group = get(name);
  JointMap state = robot_.defaults;
  synchronize(name, state);
  const auto start = positions(group, state);
  auto goal = start;
  goal[0] += .01F;
  std::vector<float> seeds;
  seeds.reserve(group.seeds * goal.size());
  for (int i = 0; i < group.seeds; ++i) seeds.insert(seeds.end(), goal.begin(), goal.end());
  group.start.upload(start);
  group.goal.upload(goal);
  group.seed_goals.upload(seeds);
  group.seed_valid.upload(std::vector<uint8_t>(group.seeds, 1));
  const auto logger = rclcpp::get_logger("curobo_motion_planning_node");
  for (int i = 0; i < iterations; ++i) {
    auto request = group.motion_request();
    request.allow_rrt = false;
    request.finetune_attempts = settings.finetune;
    request.outer_iterations = -1;
    group.planner->plan(request);
    const auto timing = group.planner->last_trajopt_graph_timing();
    if (timing.captures > 0)
      RCLCPP_INFO(logger, "【OPT · CUDA Graph 预热】group=%s ｜ 建图 %.1f 毫秒 ｜ 执行与同步 %.1f 毫秒",
                  name.c_str(), timing.capture_ms, timing.launch_and_wait_ms);
  }
}

}  // namespace curobo_ros_cpp
