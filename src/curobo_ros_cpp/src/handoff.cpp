#include <algorithm>
#include <cmath>
#include <yaml-cpp/yaml.h>

#include "curobo_ros_cpp/node.hpp"

namespace curobo_ros_cpp {
namespace {
bool valid_task_id(const std::string &id) {
  return id.size() == 32 && std::all_of(id.begin(), id.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
}  // namespace

void PlanningNode::observe_handoff_bridge(const std_msgs::msg::String &message) {
  if (message.data.size() > 8192) return;
  HandoffBridgeStatus status;
  try {
    const auto value = YAML::Load(message.data);
    if (!value.IsMap()) return;
    status.session = value["session"].as<std::string>();
    status.stamp_ns = value["stamp_ns"].as<int64_t>();
    if (status.session.empty() || status.stamp_ns <= 0) return;
    const auto phase = value["phase"].as<std::string>();
    if (phase == "completed" && !value["busy"].as<bool>()) {
      const auto task = value["task_id"].as<std::string>();
      const auto final = value["final_block"].as<uint32_t>();
      if (valid_task_id(task) && value["key"].as<std::string>() == "task:" + task &&
          final > 0 && value["completed_block"].as<uint32_t>() >= final)
        status.completed_task = task;
    }
  } catch (const YAML::Exception &) {
    return;
  }
  status.received = Clock::now();
  {
    std::lock_guard<std::mutex> lock(handoff_bridge_mutex_);
    handoff_bridge_ = std::move(status);
  }
  handoff_bridge_ready_.notify_all();
}

std::string PlanningNode::require_handoff_complete(const std::string &parent,
                                                  const std::function<bool()> &stopped,
                                                  const std::string &session) {
  using namespace std::chrono_literals;
  // Only the first COMMIT check may wait. The final dispatch gate must recheck immediately.
  const bool verify_only = !session.empty();
  const auto deadline = Clock::now() + 500ms;
  std::unique_lock<std::mutex> lock(handoff_bridge_mutex_);
  auto expected = verify_only ? session : handoff_bridge_.session;
  for (;;) {
    if (stopped()) throw std::runtime_error("handoff cancelled or timed out");
    if (expected.empty()) expected = handoff_bridge_.session;
    if (handoff_bridge_.session != expected)
      throw std::runtime_error("handoff bridge session changed");
    const auto age_ns = now().nanoseconds() - handoff_bridge_.stamp_ns;
    if (handoff_bridge_.completed_task == parent && elapsed_ms(handoff_bridge_.received) <= 500. &&
        age_ns >= 0 && age_ns <= 500000000 && (verify_only || handoff_bridge_.received <= deadline))
      return handoff_bridge_.session;
    if (verify_only || Clock::now() >= deadline)
      throw std::runtime_error("predecessor bridge has no fresh measured final confirmation");
    // Bridge updates wake the worker directly. Bound cancellation latency even if the bridge is silent.
    handoff_bridge_ready_.wait_until(lock, std::min(deadline, Clock::now() + 10ms));
  }
}

interfaces::action::Handoff::Result PlanningNode::run_handoff(
    const interfaces::action::Handoff::Goal &goal, const std::string &task_id, double timeout,
    Clock::time_point started, const std::function<bool()> &cancelled,
    const std::function<void(const std::string &, const std::string &)> &feedback) {
  using Goal = interfaces::action::Handoff::Goal;
  using Result = interfaces::action::Handoff::Result;
  Result result;
  const auto stopped = [&] { return cancelled() || elapsed_ms(started) >= timeout * 1000.; };
  const auto require_running = [&] {
    if (stopped()) throw std::runtime_error("handoff cancelled or timed out");
  };
  try {
    require_running();
    if (!valid_task_id(goal.plan_id) || !valid_task_id(goal.predecessor_task_id))
      throw std::invalid_argument("handoff requires valid plan and predecessor IDs");
    if (execution->enabled() || execution->active())
      throw std::runtime_error("handoff requires the external trajectory bridge");
    if (pointcloud_mode_ == PointCloudMode::Off)
      throw std::runtime_error("handoff requires pointcloud input");
    if (!handoff_parent_ || handoff_parent_->task_id != goal.predecessor_task_id)
      throw std::runtime_error("handoff predecessor is no longer current");

    if (!handoff_parent_->scene)
      throw std::runtime_error("handoff requires a frozen predecessor scene");
    if (goal.operation == Goal::COMMIT) {
      result.stage = "verify_handoff";
      if (goal.expected_endpoint.name != handoff_parent_->joints ||
          goal.expected_endpoint.position != handoff_parent_->positions)
        throw std::runtime_error("handoff endpoint changed");
      if (!prepared_handoff_ || prepared_handoff_->plan_id != goal.plan_id ||
          prepared_handoff_->predecessor_task_id != goal.predecessor_task_id)
        throw std::runtime_error("prepared handoff not found");
      auto prepared = std::move(*prepared_handoff_);
      prepared_handoff_.reset();
      handoff_parent_.reset();
      if (prepared.left) throw std::runtime_error("incomplete dual handoff");
      if (elapsed_ms(prepared.ready) > 120000.)
        throw std::runtime_error("prepared handoff expired");
      const auto &parent = prepared.predecessor_task_id;
      const auto session = require_handoff_complete(parent, stopped);
      const auto gate = [&, session] {
        require_running();
        // One subscription belongs to our own block cancellation listener.
        if (block_pub_->get_subscription_count() < 2)
          throw std::runtime_error("handoff requires an external block subscriber");
        {
          std::lock_guard<std::mutex> guard(block_cancel_mutex_);
          if (block_cancel_task_id_ == parent)
            throw std::runtime_error("handoff predecessor was cancelled");
        }
        {
          std::lock_guard<std::mutex> guard(input_mutex_);
          for (const auto &name : planning_joints_) {
            const double limit = robot->profile.gripper_controllers.count(name) ? .001 : .01;
            const auto v = joint_velocity_.find(name);
            if (v == joint_velocity_.end() || !std::isfinite(v->second) || std::abs(v->second) > limit)
              throw std::runtime_error("handoff requires stationary feedback: " + name);
          }
        }
        require_handoff_complete(parent, stopped, session);
      };

      if (!prepared.dual_path.points.empty()) {
        result.stage = "commit_dual";
        if (!held_payloads_.empty() ||
            (prepared.dual_payloads.empty() && released_objects_.size() != 2))
          throw std::runtime_error("dual handoff requires empty grippers and an execution bridge");
        interfaces::msg::TrajectoryBlock block;
        block.task_id = task_id;
        block.block_index = 1;
        block.final = true;
        block.trajectory = std::move(prepared.dual_path);
        auto dispatch = [&] {
          validate_start(prepared.start, block.trajectory, .0005);
          gate();
          block.trajectory.header.frame_id = base;
          block.trajectory.header.stamp = now();
          result.published = true;
          block_pub_->publish(block);
        };
        if (!prepared.dual_payloads.empty()) {
          RestoreWorld restore{planner.get(), get_logger(), {}, std::nullopt};
          restore.capture();
          restore.set_payloads(prepared.dual_payloads);
          record_held_payloads(std::move(prepared.dual_payloads), dispatch);
          restore.keep_payloads();
        } else {
          dispatch();
        }
        result.trajectory = std::move(block.trajectory);
        result.success = true;
        RCLCPP_INFO(get_logger(), "【双臂交接】实测确认后提交整轨 %.1f ms", elapsed_ms(started));
        return result;
      }
      TaskResult outcome;
      if (prepared.pick) {
        prepared.pick->before_dispatch = gate;
        outcome = manipulate(&prepared.pick_goal, nullptr, timeout, cancelled, feedback, started,
                             task_id, false, &*prepared.pick, true);
      } else {
        prepared.close_goal.publish_trajectory = true;
        outcome = move_lever(prepared.close_goal, task_id, stopped, feedback,
                             &prepared.start, &*prepared.close, prepared.scene.get(), gate);
      }
      result.success = outcome.success && outcome.trajectory_published;
      result.published = outcome.trajectory_published;
      result.stage = std::move(outcome.stage);
      result.message = std::move(outcome.message);
      result.trajectory = std::move(outcome.trajectory);
      return result;
    }

    result.stage = "prepare_handoff";
    if (goal.operation != handoff_parent_->next_operation)
      throw std::invalid_argument("handoff type does not follow the predecessor");
    const auto &endpoint = goal.expected_endpoint;
    if (endpoint.name != handoff_parent_->joints || endpoint.position != handoff_parent_->positions)
      throw std::runtime_error("predicted start differs from the predecessor terminal waypoint");
    if (endpoint.name.empty() || endpoint.name.size() != endpoint.position.size())
      throw std::invalid_argument("missing predicted terminal waypoint");

    PreparedHandoff prepared;
    prepared.plan_id = goal.plan_id;
    prepared.predecessor_task_id = goal.predecessor_task_id;
    prepared.start = state(true);
    prepared.scene = handoff_parent_->scene;
    for (size_t i = 0; i < endpoint.name.size(); ++i) {
      if (!std::isfinite(endpoint.position[i]) || !prepared.start.count(endpoint.name[i]))
        throw std::invalid_argument("invalid predicted joint " + endpoint.name[i]);
      prepared.start.at(endpoint.name[i]) = endpoint.position[i];
    }
    // Handoff carries one arm. Pair both requests by the same parent and plan ID.
    if (goal.operation == prepare_dual_pick || goal.operation == prepare_dual_close) {
      if (goal.pick.group_name == "left_arm") {
        prepared.left = goal;
        prepared.ready = Clock::now();
        prepared_handoff_ = std::move(prepared);
        result.stage = "await_right_arm";
        result.success = true;
        return result;
      }
      if (goal.pick.group_name != "right_arm" || !prepared_handoff_ || !prepared_handoff_->left ||
          prepared_handoff_->plan_id != goal.plan_id ||
          prepared_handoff_->predecessor_task_id != goal.predecessor_task_id ||
          elapsed_ms(prepared_handoff_->ready) > 5000.)
        throw std::runtime_error("dual handoff missing matching left arm");
      auto left = std::move(*prepared_handoff_->left);
      prepared_handoff_.reset();
      auto report = [&](const auto &stage, const auto &group, const auto &message) {
        feedback(stage, group + " " + message);
      };
      auto finish = [&](auto path) {
        result.stage = path.stage;
        result.message = path.message;
        result.success = path.success && !path.trajectory_published && !path.trajectory.points.empty();
        if (!result.success) return;
        if (path.trajectory.points.size() > 5000 ||
            seconds(path.trajectory.points.back().time_from_start) > 600.)
          throw std::runtime_error("dual handoff exceeds bridge capacity");
        require_running();
        prepared.dual_path = std::move(path.trajectory);
        prepared.ready = Clock::now();
        prepared_handoff_ = std::move(prepared);
        RCLCPP_INFO(get_logger(), "【双臂预规划】操作 %u 完成 %.1f ms，等待前段实测到位",
                    unsigned(goal.operation), elapsed_ms(started));
      };
      if (goal.operation == prepare_dual_pick) {
        if (left.pick.end_pose.type != "joint" || goal.pick.end_pose.type != "joint")
          throw std::invalid_argument("dual handoff requires a joint home for each arm");
        interfaces::action::DualPick::Goal request;
        request.left = left.pick;
        request.right = goal.pick;
        finish(dual_pick(request, {}, started, stopped, report, &prepared));
      } else {
        interfaces::action::DualLever::Goal request;
        JointMap home;
        auto fill = [&](const Goal &side, auto &lever) {
          const auto &names = robot->profile.groups.at(side.pick.group_name);
          const auto &end = side.pick.end_pose;
          if (!(side.sweep_rad > 0.) || end.type != "joint" || end.joint_positions.size() != names.size())
            throw std::invalid_argument("dual close requires a positive sweep and a joint home");
          for (size_t i = 0; i < names.size(); ++i) {
            const auto [lo, hi] = robot->limits.at(names[i]);
            const double q = end.joint_positions[i];
            if (!(q >= lo && q <= hi)) throw std::invalid_argument("invalid dual home joint");
            home.emplace(names[i], q);
          }
          lever.contact_start = side.contact_start;
          lever.pivot = side.pivot;
          lever.sweep_rad = side.sweep_rad;
          lever.contact_in_ee = side.contact_in_ee;
          lever.gripper_position = side.gripper_position;
        };
        fill(left, request.left);
        fill(goal, request.right);
        for (const auto &name : robot->profile.groups.at("both_arms"))
          prepared.home.push_back(home.at(name));
        finish(dual_lever(request, {}, stopped, report, &prepared));
      }
      return result;
    }
    prepared_handoff_.reset();
    TaskResult outcome;
    if (goal.operation == Goal::PREPARE_PICK) {
      prepared.pick_goal = goal.pick;
      prepared.pick.emplace();
      prepared.pick->start = prepared.start;
      prepared.pick->scene = prepared.scene;
      outcome = manipulate(&prepared.pick_goal, nullptr, timeout, cancelled, feedback, started,
                           {}, false, &*prepared.pick, false);
    } else if (goal.operation == Goal::PREPARE_CLOSE) {
      if (!(goal.sweep_rad > 0.)) throw std::invalid_argument("close-lever angle must be positive");
      prepared.close_goal.contact_start = goal.contact_start;
      prepared.close_goal.pivot = goal.pivot;
      prepared.close_goal.sweep_rad = goal.sweep_rad;
      prepared.close_goal.contact_in_ee = goal.contact_in_ee;
      prepared.close_goal.gripper_position = goal.gripper_position;
      prepared.close_goal.publish_trajectory = false;
      prepared.close_goal.timeout = timeout;
      outcome = move_lever(prepared.close_goal, {}, stopped, feedback, &prepared.start,
                           nullptr, prepared.scene.get());
      if (outcome.success && goal.pick.end_pose.type == "joint") {
        result.stage = "prepare_close_return";
        RestoreWorld restore{planner.get(), get_logger(), {}, std::nullopt};
        restore.capture();
        planner->restore_world(*prepared.scene);
        auto at = prepared.start;
        const auto &names = outcome.trajectory.joint_names;
        for (size_t i = 0; i < names.size(); ++i)
          at.at(names[i]) = outcome.trajectory.points.back().positions.at(i);
        const auto &home = goal.pick.end_pose.joint_positions;
        const auto &arm = robot->profile.groups.at("left_arm");
        if (home.size() != arm.size()) throw std::invalid_argument("invalid left home size");
        for (size_t i = 0; i < home.size(); ++i) {
          const auto [lo, hi] = robot->limits.at(arm[i]);
          if (!(home[i] >= lo && home[i] <= hi)) throw std::invalid_argument("invalid left home joint");
        }
        auto back = planner->plan_joint("left_arm", at, home, 3, true);
        if (!back.success) throw std::runtime_error(back.message);
        auto path = expand_trajectory(back.trajectory, names, at);
        retime_dynamics(path, arm, planner->dynamic_limits("left_arm"));
        planner->validate("left_arm", at, path, true, std::nullopt, true, {}, true);
        outcome.trajectory_stages.push_back("return_home");
        outcome.trajectories.push_back(std::move(path));
        outcome.trajectory = concatenate(outcome.trajectories);
        if (outcome.trajectory.points.size() > 5000 || seconds(outcome.trajectory.points.back().time_from_start) > 600.)
          throw std::runtime_error("close and home exceed bridge capacity");
        planner->validate("left_arm", prepared.start, outcome.trajectory, false);
        outcome.stage = "close_return_ready";
      }
      if (outcome.success) prepared.close = outcome;
    } else {
      throw std::invalid_argument("invalid handoff operation");
    }
    require_running();
    result.success = outcome.success && !outcome.trajectory_published;
    result.published = outcome.trajectory_published;
    result.stage = std::move(outcome.stage);
    result.message = std::move(outcome.message);
    result.trajectory = std::move(outcome.trajectory);
    if (result.success) {
      prepared.ready = Clock::now();
      prepared_handoff_ = std::move(prepared);
      RCLCPP_INFO(get_logger(), "【预规划】准备完成 ｜ 前段 %.8s ｜ 耗时 %.1f ms",
                  goal.predecessor_task_id.c_str(), elapsed_ms(started));
    }
    return result;
  } catch (const std::exception &error) {
    result.success = false;
    result.message = error.what();
    return result;
  }
}
}  // namespace curobo_ros_cpp
