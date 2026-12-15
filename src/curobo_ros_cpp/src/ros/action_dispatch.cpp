// SPDX-License-Identifier: Apache-2.0
// 注册 Action，管理目标接收、取消、任务分发和结果回传。
#include "curobo_ros_cpp/node.hpp"
#include <type_traits>
#include <utility>

namespace curobo_ros_cpp {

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
              if constexpr (std::is_same_v<Action, interfaces::action::FollowMpc>)
                result = follow_mpc(handle, started);
              else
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
// 分发各类动作，返回结果，由工作线程统一结束动作。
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
                     std::is_same_v<Action, interfaces::action::DualPlace>) {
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
        return dual_pick(*goal, task_id, stopped, report);
      else
        return dual_place(*goal, task_id, stopped, report);
    }();
    if (!rclcpp::ok()) return nullptr;
    return std::make_shared<typename Action::Result>(std::move(dual));
  }
  auto result = std::make_shared<typename Action::Result>();
  result->success = outcome.success;
  if constexpr (!std::is_same_v<Action, interfaces::action::DualPick> &&
                !std::is_same_v<Action, interfaces::action::DualPlace>) {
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

void PlanningNode::register_actions() {
  action_callbacks_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  action_completion_timer_ = create_wall_timer(
      std::chrono::milliseconds(5), [this] { publish_action_completion(); }, action_callbacks_);
  add_action<interfaces::action::Pick>("pick");
  add_action<interfaces::action::DualPick>("dual_pick");
  add_action<interfaces::action::DualPlace>("dual_place");
  add_action<interfaces::action::Place>("place");
  add_action<interfaces::action::CloseLever>("close_lever");
  add_action<interfaces::action::CloseLever>("open_lever");
  add_action<interfaces::action::FollowMpc>("follow_mpc");
}

}  // namespace curobo_ros_cpp
