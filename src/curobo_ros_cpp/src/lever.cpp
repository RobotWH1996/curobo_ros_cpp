// SPDX-License-Identifier: Apache-2.0
// 拨杆的工艺约束、构型选择和分段验收。
#include <limits>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include "curobo_ros_cpp/node.hpp"
#include "curobo_ros_cpp/wrist_coupling.hpp"
#include <Eigen/SVD>
namespace curobo_ros_cpp {
TaskResult PlanningNode::move_lever(
    const interfaces::action::CloseLever::Goal &goal, const std::string &task_id,
    const std::function<bool()> &stopped,
    const std::function<void(const std::string &, const std::string &)> &feedback,
    const JointMap *predicted_start, const TaskResult *prepared_path,
    const WorldState *handoff_scene, const std::function<void()> &before_dispatch) {
  return move_lever_for_group("left_arm", goal, task_id, stopped, feedback,
                              predicted_start, prepared_path, handoff_scene, before_dispatch);
}

TaskResult PlanningNode::move_lever_for_group(
    const std::string &group, const interfaces::action::CloseLever::Goal &goal,
    const std::string &task_id, const std::function<bool()> &stopped,
    const std::function<void(const std::string &, const std::string &)> &feedback,
    const JointMap *predicted_start, const TaskResult *prepared_path,
    const WorldState *handoff_scene, const std::function<void()> &before_dispatch,
    const JointMap *coordinated_start, std::optional<double> coordinated_partner_grip) {
  TaskResult result;
  const bool replay = prepared_path != nullptr;
  const bool predictive = predicted_start && !replay;
  RestoreWorld restore{planner.get(), get_logger(), {}, std::nullopt};
  const bool opening = goal.sweep_rad < 0.;
  const std::string action = opening ? "open_lever" : "close_lever";
  auto stage = [&](const std::string &name) {
    if (stopped()) throw std::runtime_error("lever motion cancelled or timed out");
    result.stage = name;
    feedback(name, "planning");
  };
  try {
    stage("prepare_" + action);
    const double hover = opening ? parameter<double>("open_lever_hover_height", .08)
                                 : parameter<double>("close_lever_hover_height", .09);
    const double lift_height = parameter<double>("lever_lift_height", .10);
    if (!std::isfinite(hover) || hover <= 0. || !std::isfinite(lift_height) || lift_height <= 0.)
      throw std::invalid_argument("lever hover and lift heights must be finite and positive");
    const char *sweep_speed_parameter =
        opening ? "open_lever_sweep_speed_scale" : "close_lever_sweep_speed_scale";
    const double sweep_speed_scale = parameter<double>(sweep_speed_parameter, 1.);
    if (!(sweep_speed_scale > 0. && sweep_speed_scale <= 1.))
      throw std::invalid_argument(std::string(sweep_speed_parameter) + " must be in (0, 1]");
    if ((predictive || replay) &&
        (opening || !predicted_start || goal.publish_trajectory != replay || execution->enabled() ||
         !handoff_scene))
      throw std::invalid_argument("prepared close lever requires an external bridge and pointcloud");
    if (execution->active() || (goal.publish_trajectory && execution->enabled()))
      throw std::invalid_argument("lever motion requires an idle SDK bridge");
    if (!held_payloads_.empty())
      throw std::invalid_argument("release and clear the attached payload before moving the lever");
    if (goal.contact_start.header.frame_id != base)
      throw std::invalid_argument("lever contact and pivot must use the planning base frame");
    const auto contact = in_base(goal.contact_start);
    const Eigen::Vector3d finger(goal.contact_in_ee.x, goal.contact_in_ee.y, goal.contact_in_ee.z);
    const Eigen::Vector2d pivot(goal.pivot.x, goal.pivot.y);
    const double radius = (contact.translation().head<2>() - pivot).norm();
    if (!pivot.allFinite() || !finger.allFinite() || !(radius >= .03 && radius <= .12) ||
        !(std::abs(goal.sweep_rad) <= std::acos(-1.)) ||
        !(goal.gripper_position >= -.042 && goal.gripper_position <= 0.))
      throw std::invalid_argument("invalid lever geometry or gripper position");

    if (predicted_start) {
      for (const auto &joint : planning_joints_) {
        const auto value = predicted_start->find(joint);
        if (value == predicted_start->end() || !std::isfinite(value->second))
          throw std::invalid_argument("missing or invalid predicted planning joint " + joint);
      }
    }
    if (coordinated_start) {
      // The dual task installed one scene and captured one measured start for both sides.
      if (!handoff_scene || predicted_start || goal.publish_trajectory)
        throw std::invalid_argument("coordinated lever planning requires a scene and a plan-only goal");
    } else if (handoff_scene) {
      restore.capture();
      planner->restore_world(*handoff_scene);
    } else {
      update_world(group, CloudFreshness::WaitForPickPlace, true);
    }
    const JointMap initial = coordinated_start ? *coordinated_start :
                             predictive ? *predicted_start : state(true);
    const auto gripper = robot->profile.grippers.at(group);
    const auto [closed, open] = robot->limits.at(gripper);
    std::string partner_gripper;
    if (coordinated_partner_grip) {
      if (!coordinated_start)
        throw std::invalid_argument("partner gripper requires coordinated lever planning");
      partner_gripper = robot->profile.grippers.at(group == "left_arm" ? "right_arm" : "left_arm");
      const auto [partner_closed, partner_open] = robot->limits.at(partner_gripper);
      if (!(*coordinated_partner_grip >= partner_closed && *coordinated_partner_grip <= partner_open))
        throw std::invalid_argument("invalid coordinated contact gripper position");
    }
    const auto set_contact_grippers = [&](JointMap &contact_state) {
      contact_state.at(gripper) = goal.gripper_position;
      // The synchronized approach closes both grippers before contact. Their measured
      // start positions still apply to approach planning and full compound validation.
      if (coordinated_partner_grip) contact_state.at(partner_gripper) = *coordinated_partner_grip;
    };
    const auto &arm_joints = robot->profile.groups.at(group);
    auto names = arm_joints;
    names.push_back(gripper);
    const auto stopped_point = [&](const auto &point) {
      return point.velocities.size() == names.size() &&
             point.accelerations.size() == names.size() &&
             std::all_of(point.velocities.begin(), point.velocities.end(),
                         [](double v) { return std::abs(v) <= 1e-5; }) &&
             std::all_of(point.accelerations.begin(), point.accelerations.end(),
                         [](double a) { return std::abs(a) <= 1e-4; });
    };
    const auto validate_stationary = [&]() {
      std::lock_guard<std::mutex> guard(input_mutex_);
      for (const auto &joint : planning_joints_) {
        const auto speed = joint_velocity_.find(joint);
        const double limit = robot->profile.gripper_controllers.count(joint) ? .001 : .01;
        if (speed == joint_velocity_.end() || !std::isfinite(speed->second) ||
            std::abs(speed->second) > limit)
          throw std::runtime_error("prepared close lever requires stationary joint feedback: " + joint);
      }
    };

    const auto mark_dispatch = [&]() {
      if (stopped()) throw std::runtime_error("lever motion cancelled or timed out");
      if (replay) {
        validate_start(*predicted_start, result.trajectory, .0005);
        validate_stationary();
        if (before_dispatch) before_dispatch();
      }
      result.trajectory_published = true;
    };
    const auto dispatch = [&]() {
      stage(action + "_ready");
      if (predictive || coordinated_start) return;
      publish(group, initial, result.trajectory, false);
      if (stopped()) throw std::runtime_error("lever motion cancelled or timed out");
      if (goal.publish_trajectory) {
        validate_start(replay ? *predicted_start : initial, result.trajectory, .0005);
        result.trajectory.header.frame_id = base;
        result.trajectory.header.stamp = now();
        interfaces::msg::TrajectoryBlock block;
        block.task_id = task_id;
        block.trajectory = result.trajectory;
        block.block_index = 1;
        block.final = true;
        if (replay && block_pub_->get_subscription_count() == 0)
          throw std::runtime_error("close-lever bridge subscription not available");
        mark_dispatch();
        block_pub_->publish(block);
      }
    };

    if (replay) {
      stage("validate_prepared_close_lever");
      const auto &path = *prepared_path;
      const std::vector<std::string> contact_stages{
          "descend_to_lever", "sweep_close_lever", "lift_after_lever"};
      const std::vector<std::string> all_stages{
          "approach_above_lever", "descend_to_lever", "sweep_close_lever", "lift_after_lever"};
      auto stages = path.trajectory_stages;
      if (!stages.empty() && stages.back() == "return_home") stages.pop_back();
      if (!path.success || path.trajectory_published || path.trajectory.joint_names != names ||
          path.trajectory.points.size() < 2 ||
          path.trajectories.size() != path.trajectory_stages.size() ||
          (stages != contact_stages && stages != all_stages))
        throw std::invalid_argument("invalid prepared close-lever trajectory");
      validate_start(*predicted_start, path.trajectory, .0005);
      validate_stationary();
      auto seed = initial;
      for (size_t i = 0; i < path.trajectories.size(); ++i) {
        if (stopped()) throw std::runtime_error("lever motion cancelled or timed out");
        const auto &segment = path.trajectories[i];
        if (segment.joint_names != names || segment.points.size() < 2 ||
            !stopped_point(segment.points.front()) || !stopped_point(segment.points.back()))
          throw std::runtime_error("invalid prepared close-lever segment boundary");
        for (const auto &point : segment.points) {
          if (point.positions.size() != names.size() || !std::isfinite(point.positions.back()) ||
              point.positions.back() < closed - 1e-6 || point.positions.back() > open + 1e-6)
            throw std::runtime_error("prepared close-lever gripper position outside limits");
        }
        const bool transit = path.trajectory_stages[i] == "approach_above_lever" ||
                             path.trajectory_stages[i] == "return_home";
        planner->validate(group, seed, segment, /*collision=*/true, std::nullopt,
                          /*mesh_along_path=*/true, {}, /*environment=*/transit);
        for (size_t joint = 0; joint < names.size(); ++joint)
          seed[names[joint]] = segment.points.back().positions[joint];
      }
      const auto merged = concatenate(path.trajectories);
      if (merged.points != path.trajectory.points)
        throw std::runtime_error("prepared close-lever trajectory differs from validated segments");
      planner->validate(group, initial, path.trajectory, /*collision=*/false);
      result = path;
      result.success = false;
      dispatch();
      result.success = true;
      result.message = "lever trajectory published";
      return result;
    }

    const double gripper_start = initial.at(gripper);
    const bool move_gripper = gripper_start != goal.gripper_position;
    const double gripper_time = robot->gripper_duration(gripper, open, closed);
    const auto limits = planner->dynamic_limits(group);
    const Eigen::Vector3d shift = contact.linear() * finger;
    Transform start = contact;
    start.translation() -= shift;
    Transform above = start;
    const Eigen::Vector2d tcp_pivot = pivot - shift.head<2>();
    const auto &tool = robot->profile.tools.at(group);

    struct LeverPath {
      explicit LeverPath(const JointMap &state, bool report = false)
          : current(state), report_stages(report) {}
      JointMap current;
      bool report_stages;
      TaskResult motion;
      std::vector<std::string> summary;
      std::vector<double> above_joints;
      double margin = std::numeric_limits<double>::infinity();
      std::string tight_joint;
      double wrist_margin = std::numeric_limits<double>::infinity();
      std::string wrist_stage;
      double wrist_time = 0.;
    };
    auto phase = [&](LeverPath &path, const std::string &name) {
      if (path.report_stages) stage(name);
      else if (stopped()) throw std::runtime_error("lever motion cancelled or timed out");
      path.motion.stage = name;
    };
    auto append = [&](LeverPath &path, PlanResult part, bool stop_at_ends = false,
                      double speed_scale = 1.) {
      if (!part.success) throw std::runtime_error(part.message);
      auto trajectory = expand_trajectory(part.trajectory, names, path.current);
      if (stop_at_ends) {
        for (auto *stop : {&trajectory.points.front(), &trajectory.points.back()}) {
          stop->velocities.assign(names.size(), 0.);
          stop->accelerations.assign(names.size(), 0.);
        }
      }
      const auto before = seconds(trajectory.points.back().time_from_start);
      const auto dynamics_scale = retime_dynamics(trajectory, arm_joints, limits);
      if (speed_scale < 1.) {
        const double slowed_duration = seconds(trajectory.points.back().time_from_start) / speed_scale;
        if (!(slowed_duration < std::numeric_limits<int32_t>::max()))
          throw std::invalid_argument("lever sweep duration exceeds ROS duration range");
        stretch_trajectory(trajectory, 1. / speed_scale);
      }
      const double final_s = seconds(trajectory.points.back().time_from_start);
      if (path.report_stages && (dynamics_scale > 1. || speed_scale < 1.))
        RCLCPP_INFO(get_logger(), "【拨杆 · 分段定时】%s %.3f s → %.3f s", path.motion.stage.c_str(),
                    before, final_s);
      std::ostringstream note;
      note << std::fixed << std::setprecision(3) << path.motion.stage << "=" << final_s << "s";
      const auto limit_pos = part.message.find("limit=");
      if (limit_pos != std::string::npos) note << '[' << part.message.substr(limit_pos) << ']';
      path.summary.push_back(note.str());
      const auto &endpoint = trajectory.points.back().positions;
      for (size_t i = 0; i < names.size(); ++i) path.current[names[i]] = endpoint[i];
      path.motion.trajectory_stages.push_back(path.motion.stage);
      path.motion.trajectories.push_back(std::move(trajectory));
    };
    auto approach_above = [&](LeverPath &path, const std::vector<double> *candidate) {
      phase(path, "approach_above_lever");
      const auto current_tool = robot->tool(initial, group);
      if (candidate || (current_tool.translation() - above.translation()).norm() > .001 ||
          Eigen::Quaterniond(current_tool.linear()).angularDistance(Eigen::Quaterniond(above.linear())) > .01) {
        auto approach_plan = candidate
            ? planner->plan_joint(group, initial, *candidate, 3, /*mesh_along_path=*/true)
            : planner->plan_pose(group, initial, {{tool, above}});
        append(path, std::move(approach_plan), true);
        if (candidate) {
          const auto achieved = robot->tool(path.current, group);
          if ((achieved.translation() - above.translation()).norm() > planner->settings.position_tolerance ||
              Eigen::Quaterniond(achieved.linear()).angularDistance(Eigen::Quaterniond(above.linear())) >
                  planner->settings.orientation_tolerance)
            throw std::runtime_error(action + " approach missed the precontact pose");
        }
        auto &approach = path.motion.trajectories.back();
        if (move_gripper) {
          const double scale = std::max(1., gripper_time / seconds(approach.points.back().time_from_start));
          if (scale > 1.) stretch_trajectory(approach, scale);
          // Close at the stationary approach endpoint, where the bridge waits for feedback.
          overlay_gripper(approach, gripper, gripper_start, goal.gripper_position,
                          seconds(approach.points.back().time_from_start));
        }
      } else if (move_gripper) {
        path.motion.trajectory_stages.push_back(path.motion.stage);
        path.motion.trajectories.push_back(
            gripper_trajectory(names, initial, gripper, goal.gripper_position, gripper_time,
                               planner->settings.dt));
      }
      if (!path.motion.trajectories.empty())
        planner->validate(group, initial, path.motion.trajectories.back(), /*collision=*/true,
                          std::nullopt, /*mesh_along_path=*/true);
      set_contact_grippers(path.current);
    };
    auto descend_and_sweep = [&](LeverPath &path, bool batch_only = false) {
      phase(path, "descend_to_lever");
      append(path, planner->interpolate(group, path.current, above, start));
      phase(path, "sweep_" + action);
      append(path, planner->interpolate_arc(group, path.current, start, tcp_pivot, goal.sweep_rad, batch_only),
             false, sweep_speed_scale);
    };
    constexpr double rad_to_deg = 180. / 3.14159265358979323846;
    constexpr double preferred_margin = 2. / rad_to_deg;
    auto lift_after = [&](LeverPath &path) {
      phase(path, "lift_after_lever");
      const auto lift_start = robot->tool(path.current, group);
      auto lift_end = lift_start;
      lift_end.translation().z() += lift_height;
      append(path, planner->interpolate(group, path.current, lift_start, lift_end,
                                        preferred_margin));
    };
    auto validate_path = [&](LeverPath &path) {
      phase(path, "validate_lever_trajectory");
      path.motion.trajectory = concatenate(path.motion.trajectories);
      planner->validate(group, initial, path.motion.trajectory, /*collision=*/false);
    };

    std::vector<std::pair<double, double>> bounds;
    for (const auto &joint : arm_joints) bounds.push_back(robot->limits.at(joint));
    auto validate_contacts = [&](LeverPath &path, JointMap seed, size_t first) {
      for (size_t i = first; i < path.motion.trajectories.size(); ++i) {
        if (stopped()) throw std::runtime_error("lever motion cancelled or timed out");
        const auto &trajectory = path.motion.trajectories[i];
        try {
          // 下探、扫弧、抬升只检查本体、腕部耦合和动力学。
          planner->validate(group, seed, trajectory, /*collision=*/true, std::nullopt,
                            /*mesh_along_path=*/true, {}, /*environment=*/false);
        } catch (const std::exception &error) {
          const auto &contact_stage = path.motion.trajectory_stages.at(i);
          if (path.report_stages) result.stage = contact_stage;
          throw std::runtime_error(contact_stage + ": " + error.what());
        }
        const double duration_s = seconds(trajectory.points.back().time_from_start);
        const int count = std::max(1, static_cast<int>(std::ceil(duration_s / .002)));
        TrajectorySampler sampler(trajectory);
        for (int k = 0; k <= count; ++k) {
          const double time = duration_s * k / count;
          const auto &q = sampler.sample(time).position;
          const double margin = wrist_coupling_margin(group, q[5], q[6]);
          if (margin < path.wrist_margin) {
            path.wrist_margin = margin;
            path.wrist_stage = path.motion.trajectory_stages.at(i);
            path.wrist_time = time;
          }
          for (size_t j = 0; j < arm_joints.size(); ++j) {
            const auto [lo, hi] = bounds[j];
            const double distance = std::min(q[j] - lo, hi - q[j]);
            if (distance < path.margin) {
              path.margin = distance;
              path.tight_joint = arm_joints[j];
            }
          }
        }
        for (size_t j = 0; j < names.size(); ++j)
          seed[names[j]] = trajectory.points.back().positions[j];
      }
    };

    const auto plan_full_path = [&](bool batch_only) {
      LeverPath path{initial, true};
      approach_above(path, nullptr);
      const auto contact_seed = path.current;
      for (const auto &joint : arm_joints) path.above_joints.push_back(contact_seed.at(joint));
      const auto first_contact = path.motion.trajectories.size();
      descend_and_sweep(path, batch_only);
      lift_after(path);
      validate_contacts(path, contact_seed, first_contact);
      validate_path(path);
      return path;
    };
    const auto visited_posture = [](const std::vector<std::vector<double>> &visited,
                                    const std::vector<double> &candidate) {
      return std::any_of(visited.begin(), visited.end(), [&](const auto &previous) {
        return std::equal(candidate.begin(), candidate.end(), previous.begin(),
                          [](double a, double b) { return std::abs(a - b) <= 1e-3; });
      });
    };

    constexpr double margin_tie = 0.05 / rad_to_deg;
    const auto contact_margin = [](const LeverPath &path) {
      return std::min(path.margin, path.wrist_margin);
    };
    std::string failure;
    auto choose_posture = [&](double hover_height) -> std::optional<LeverPath> {
      above.translation().z() = start.translation().z() + hover_height;
      std::string original_failure, alternative_failure;
      std::optional<LeverPath> selected;
      // For opening, test the stroke before paying for an approach that can
      // be invalidated by a wrist limit or a self collision during the sweep.
      bool deferred_original = opening;
      if (!opening) {
        try {
          selected = plan_full_path(true);
        } catch (const NativePlanner::NeedsContinuation &error) {
          deferred_original = true;
          original_failure = error.what();
        } catch (const std::exception &error) {
          if (stopped()) throw;
          original_failure = error.what();
        }
      }
      double best_margin = selected ? contact_margin(*selected) : -std::numeric_limits<double>::infinity();
      if (best_margin >= preferred_margin) return selected;
      const auto original_margin = selected ? std::to_string(best_margin * rad_to_deg) + "°" :
                                   deferred_original ? "延后" : "未通过";
      if (!selected && !deferred_original)
        RCLCPP_INFO(get_logger(), "【%s · %s】原构型阶段 %s 拒绝，搜索备选：%s",
                    action.c_str(), group.c_str(), result.stage.c_str(), original_failure.c_str());
      stage("select_" + action + "_posture");
      auto seed = initial;
      set_contact_grippers(seed);
      std::vector<std::vector<double>> candidates;
      std::string ik_message;
      try {
        ik_message = planner->inverse_kinematics(group, seed, {{tool, above}}, true, true, &candidates).message;
      } catch (const std::exception &error) {
        if (stopped()) throw;
        ik_message = error.what();
      }
      std::vector<std::vector<double>> visited;
      if (selected) visited.push_back(selected->above_joints);
      size_t checked = 0;
      const auto improves = [&](const LeverPath &trial) {
        const double margin = contact_margin(trial);
        return !selected || margin > best_margin + margin_tie ||
            (std::abs(margin - best_margin) <= margin_tie &&
             trial.wrist_margin > selected->wrist_margin + margin_tie);
      };
      std::vector<std::vector<double>> deferred;
      auto try_candidate = [&](const std::vector<double> &candidate, bool batch_only = false,
                               bool retry = false) {
        if (!retry) {
          if (visited_posture(visited, candidate)) return;
          visited.push_back(candidate);
          ++checked;
        }
        try {
          LeverPath probe{seed};
          for (size_t j = 0; j < arm_joints.size(); ++j) probe.current[arm_joints[j]] = candidate[j];
          set_contact_grippers(probe.current);
          const auto entry = probe.current;
          descend_and_sweep(probe, batch_only);
          if (batch_only) {
            // Early rejection only. The full 2 ms check still gates every
            // accepted contact motion, including both arms after synchronization.
            const auto &sweep = probe.motion.trajectories.back();
            auto sample = probe.current;
            for (int k = 1; k <= 8; ++k) {
              const auto &p = sweep.points[(sweep.points.size() - 1) * k / 8];
              for (size_t j = 0; j < names.size(); ++j) sample[names[j]] = p.positions[j];
              if (robot->check(sample, group, false, false)) return;
            }
          }
          lift_after(probe);
          validate_contacts(probe, entry, 0);
          if (!improves(probe)) return;
          // Defer the expensive approach solve while stronger sweeps remain.
          if (batch_only && contact_margin(probe) < preferred_margin) {
            deferred.push_back(candidate);
            return;
          }
          LeverPath alternative{initial};
          approach_above(alternative, &candidate);
          const auto contact_seed = alternative.current;
          const auto first = alternative.motion.trajectories.size();
          if (entry == contact_seed) {
            // Reuse only an identical contact start, including both grippers.
            for (size_t i = 0; i < probe.motion.trajectories.size(); ++i) {
              alternative.motion.trajectories.push_back(std::move(probe.motion.trajectories[i]));
              alternative.motion.trajectory_stages.push_back(probe.motion.trajectory_stages[i]);
              alternative.summary.push_back(probe.summary[i]);
            }
            alternative.margin = probe.margin;
            alternative.tight_joint = probe.tight_joint;
            alternative.wrist_margin = probe.wrist_margin;
            alternative.wrist_stage = probe.wrist_stage;
            alternative.wrist_time = probe.wrist_time;
          } else {
            descend_and_sweep(alternative);
            lift_after(alternative);
            validate_contacts(alternative, contact_seed, first);
          }
          alternative.above_joints = candidate;
          validate_path(alternative);
          if (improves(alternative)) {
            best_margin = contact_margin(alternative);
            selected = std::move(alternative);
          }
        } catch (const NativePlanner::NeedsContinuation &) {
          deferred.push_back(candidate);
        } catch (const std::exception &error) {
          if (stopped()) throw;
          alternative_failure = error.what();
          RCLCPP_DEBUG(get_logger(), "Lever candidate %zu rejected: %s", checked, error.what());
        }
      };
      // 先覆盖不同肘姿，避免把筛选次数都用在同一个靠近限位的分支。
      const auto spread = [](auto &rows) {
        for (size_t i = 1; i < rows.size(); ++i) {
          const auto separation = [&](const auto &q) {
            double nearest = std::numeric_limits<double>::infinity();
            for (size_t k = 0; k < i; ++k) {
              double d = 0.;
              for (size_t j = 0; j < q.size(); ++j) d += std::pow(q[j] - rows[k][j], 2);
              nearest = std::min(nearest, d);
            }
            return nearest;
          };
          auto best = std::max_element(rows.begin() + i, rows.end(), [&](const auto &a, const auto &b) {
            return separation(a) < separation(b);
          });
          std::iter_swap(rows.begin() + i, best);
        }
      };
      // A poor wrist margin at entry often requires slow continuation during the sweep.
      const auto entry_cost = [&](const auto &q) {
        double peak = 0., travel = 0.;
        for (size_t j = 0; j < arm_joints.size(); ++j) {
          const double d = std::abs(q[j] - initial.at(arm_joints[j]));
          peak = std::max(peak, d / limits.velocity[j]);
          travel += d / limits.velocity[j];
        }
        const auto margin = wrist_coupling_margin(group, q[5], q[6]);
        double clearance = margin;
        if (opening) {
          for (size_t j = 0; j < arm_joints.size(); ++j) {
            const auto [lo, hi] = bounds[j];
            clearance = std::min({clearance, q[j] - lo, hi - q[j]});
          }
        }
        const double distance = peak + travel / q.size();
        const double available = std::max(preferred_margin, clearance);
        if (!opening) return distance / std::sqrt(available);
        // Penalize near-limit entries without reordering well-separated sweeps.
        const double risk = preferred_margin / available;
        return distance * (1. + risk * risk) /
               (available * std::sqrt(std::max(preferred_margin, margin)));
      };
      std::stable_sort(candidates.begin(), candidates.end(),
                       [&](const auto &a, const auto &b) { return entry_cost(a) < entry_cost(b); });
      if (candidates.size() > 16 && !opening) spread(candidates);
      if (opening && candidates.size() > 1) {
        const auto &first = candidates.front();
        std::stable_partition(candidates.begin() + 1, candidates.end(), [&](const auto &q) {
          for (size_t j = 0; j < arm_joints.size(); ++j)
            if (std::abs(q[j] - first[j]) > .5) return true;
          return false;
        });
      }
      for (const auto &candidate : candidates) {
        if (stopped()) throw std::runtime_error("lever motion cancelled or timed out");
        if (checked == 16 || best_margin >= preferred_margin) break;
        try_candidate(candidate, true);
      }
      if (deferred_original && best_margin < preferred_margin) {
        try {
          auto path = plan_full_path(false);
          if (improves(path)) {
            best_margin = contact_margin(path);
            selected = std::move(path);
          }
        } catch (const std::exception &error) {
          if (stopped()) throw;
          original_failure = error.what();
        }
      }
      for (const auto &candidate : deferred) {
        if (best_margin >= preferred_margin) break;
        try_candidate(candidate, false, true);
      }
      if (best_margin < preferred_margin) {
        auto exit = above;
        exit.translation().head<2>() = tcp_pivot + Eigen::Rotation2Dd(goal.sweep_rad) *
            (start.translation().head<2>() - tcp_pivot);
        exit.translation().z() = start.translation().z() + lift_height;
        std::vector<std::vector<double>> exits;
        planner->inverse_kinematics(group, seed, {{tool, exit}}, true, true, &exits);
        spread(exits);
        for (const auto &q : exits) {
          if (best_margin >= preferred_margin || checked >= 28) break;
          if (stopped()) throw std::runtime_error("lever motion cancelled or timed out");
          auto nearby = seed;
          for (size_t j = 0; j < arm_joints.size(); ++j) nearby[arm_joints[j]] = q[j];
          auto ik = planner->inverse_kinematics(group, nearby, {{tool, above}}, false);
          if (ik.success) try_candidate(ik.trajectory.points.back().positions);
        }
      }
      if (selected && best_margin < preferred_margin) {
        // 在已可达的上方位姿沿冗余方向换肘姿，重新求解同一个 TCP 目标。
        auto origin = seed;
        for (size_t j = 0; j < arm_joints.size(); ++j)
          origin[arm_joints[j]] = selected->above_joints[j];
        const auto jac = planner->jacobian(group, origin, {tool});
        const Eigen::JacobiSVD<Eigen::MatrixXd> svd(jac, Eigen::ComputeFullV);
        const Eigen::VectorXd tangent = svd.matrixV().col(arm_joints.size() - 1);
        for (double offset : {.04, -.04, .08, -.08, .12, -.12, .28, -.28, .50, -.50}) {
          if (stopped()) throw std::runtime_error("lever motion cancelled or timed out");
          auto nearby = origin;
          for (size_t j = 0; j < arm_joints.size(); ++j) {
            const auto [lo, hi] = robot->limits.at(arm_joints[j]);
            nearby[arm_joints[j]] = std::clamp(origin.at(arm_joints[j]) + offset * tangent[j], lo, hi);
          }
          auto ik = planner->inverse_kinematics(group, nearby, {{tool, above}}, false);
          if (!ik.success) continue;
          try_candidate(ik.trajectory.points.back().positions);
          if (best_margin >= preferred_margin) break;
        }
      }
      if (!selected) {
        failure = "检查 " + std::to_string(checked) + " 个上方构型 ｜ 原构型：" + original_failure +
                  " ｜ 备选：" + (alternative_failure.empty() ? ik_message : alternative_failure);
      } else {
        RCLCPP_INFO(get_logger(), "【%s · %s】备选尝试 %zu ｜ 接触全程最小余量 %s → %.2f°",
                    action.c_str(), group.c_str(), checked, original_margin.c_str(), best_margin * rad_to_deg);
      }
      return selected;
    };

    auto selected = choose_posture(hover);
    if (!selected) throw std::runtime_error("no valid " + action + " posture: " + failure);
    RCLCPP_INFO(get_logger(), "【%s · %s】J6/J7 最小余量 %.2f° ｜ %s %.3f s ｜ %s 单轴最小余量 %.2f°",
                  action.c_str(), group.c_str(), selected->wrist_margin * rad_to_deg, selected->wrist_stage.c_str(),
                  selected->wrist_time, selected->tight_joint.c_str(), selected->margin * rad_to_deg);

    result = std::move(selected->motion);
    if (group == "left_arm" && opening && goal.publish_trajectory && pointcloud_mode_ != PointCloudMode::Off)
      result.handoff_scene = std::make_shared<const WorldState>(planner->world_state());
    const auto &stage_summary = selected->summary;
    {
      std::string joined;
      for (size_t i = 0; i < stage_summary.size(); ++i) {
        if (i) joined += " | ";
        joined += stage_summary[i];
      }
      RCLCPP_INFO(get_logger(), "【%s拨杆 · 分段】%s ｜ 总时长 %.3f s",
                  opening ? "开" : "关", joined.c_str(),
                  seconds(result.trajectory.points.back().time_from_start));
    }

    dispatch();
    result.success = true;
    result.message = predictive ? "close-lever plan prepared" :
                     goal.publish_trajectory ? "lever trajectory published" : "lever plan ready";
  } catch (const std::exception &error) {
    result.message = error.what();
    RCLCPP_ERROR(get_logger(), "【%s拨杆】失败 ｜ %s ｜ %s", opening ? "开" : "关",
                 result.stage.c_str(), error.what());
  }
  return result;
}
}  // namespace curobo_ros_cpp
