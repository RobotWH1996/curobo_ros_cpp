// SPDX-License-Identifier: Apache-2.0
// 求解和验收接近、抬升、撤退等接触段的笛卡尔直线插补。
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include "curobo_ros_cpp/wrist_coupling.hpp"
#include <Eigen/Cholesky>
#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <exception>
#include <rclcpp/rclcpp.hpp>

namespace curobo_ros_cpp {
namespace {
// Damped least squares in each arm's own joint space. Only propose rows;
// the regular contact spline, joint, self-collision and dispatch checks still apply.
bool track_tool(const RobotModel &robot, JointMap &state, const std::string &arm,
                const Transform &goal, double position_tol, double angle_tol) {
  const auto &names = robot.profile.groups.at(arm);
  // Convert angular residuals to metres, favouring position during contact.
  const double weight = .8 * position_tol / angle_tol;
  const auto residual = [&]() {
    const auto pose = robot.tool(state, arm);
    Eigen::Matrix<double, 6, 1> e;
    e.head<3>() = goal.translation() - pose.translation();
    const Eigen::AngleAxisd dr(goal.linear() * pose.linear().transpose());
    e.tail<3>() = weight * dr.angle() * dr.axis();
    return e;
  };
  Eigen::MatrixXd jac(6, names.size());
  constexpr double delta = 1e-6, damping = .1;
  for (int it = 0; it < 8; ++it) {
    const auto e = residual();
    if (!e.allFinite()) return false;
    if (e.norm() < .02 * position_tol) break;
    for (size_t j = 0; j < names.size(); ++j) {
      auto &q = state.at(names[j]);
      const double original = q;
      q += delta;
      jac.col(j) = (e - residual()) / delta;
      q = original;
    }
    Eigen::MatrixXd h = jac * jac.transpose();
    h.diagonal().array() += damping * damping;
    const Eigen::VectorXd step = jac.transpose() * h.ldlt().solve(e);
    if (!step.allFinite()) return false;
    for (size_t j = 0; j < names.size(); ++j) state.at(names[j]) += step[j];
  }
  const auto e = residual();
  return e.head<3>().norm() < position_tol && e.tail<3>().norm() < weight * angle_tol;
}
}  // namespace
// 每种批次数跑一次接触逆解，把对应的图先捕获好。
void NativePlanner::warmup_interpolation(const std::string &name, const std::vector<int> &samples) {
  auto &group = get(name);
  const auto state = robot_.defaults;
  synchronize(name, state);
  std::map<std::string, Transform> targets;
  const auto transforms = robot_.forward(state);
  for (const auto &tool : group.tool_names) targets[tool] = transforms.at(tool);
  auto endpoint = inverse_kinematics(name, state, targets, false);
  if (!endpoint.success) throw std::runtime_error("contact IK prewarm failed");
  const auto first = positions(group, state);
  for (int count : samples) {
    if (count < 1 || count > Group::kIkBatchCapacity)
      throw std::invalid_argument("invalid interpolation prewarm count");
    std::vector<float> p, q, seeds;
    for (int i = 0; i < count; ++i) {
      for (const auto &tool : group.tool_names) {
        const auto &at = transforms.at(tool);
        Eigen::Quaterniond rotation(at.linear());
        for (int axis = 0; axis < 3; ++axis) p.push_back(at.translation()[axis]);
        q.insert(q.end(), {static_cast<float>(rotation.w()), static_cast<float>(rotation.x()),
                           static_cast<float>(rotation.y()), static_cast<float>(rotation.z())});
      }
      seeds.insert(seeds.end(), first.begin(), first.end());
    }
    group.ik_goals.upload(p);
    group.ik_quaternions.upload(q);
    group.ik_seeds_buffer.upload(seeds);
    curobo::robot::IkSolveRequest request;
    request.goal_positions = group.ik_goals.get();
    request.goal_quaternions = group.ik_quaternions.get();
    request.seed_positions = group.ik_seeds_buffer.get();
    request.solution = group.ik_solution.get();
    request.success = group.ik_success.get();
    request.position_error = group.ik_position_error.get();
    request.orientation_error = group.ik_orientation_error.get();
    request.collision_cost = group.ik_collision.get();
    request.batch_size = count;
    group.batch_ik->solve(request);
    const auto flags = group.ik_success.host(count);
    if (std::any_of(flags.begin(), flags.end(), [](auto flag) { return flag == 0; }))
      throw std::runtime_error("batch contact IK prewarm failed");
  }
}
// 沿工具直线采样逆解。这一段不查环境碰撞。
NativePlanner::ContactPath NativePlanner::linear_contact(const std::string &tool,
    const Transform &start, const Transform &end) const {
  const Eigen::Vector3d delta = end.translation() - start.translation();
  const double length = delta.norm();
  const Eigen::Quaterniond qa(start.linear()), qb(end.linear());
  const int required = std::max({3, static_cast<int>(std::ceil(length / .005)) + 1,
                                 static_cast<int>(std::ceil(qa.angularDistance(qb) / .03)) + 1});
  const auto pose_at = [start, delta, qa, qb](double alpha) {
    Transform pose = Transform::Identity();
    pose.translation() = start.translation() + alpha * delta;
    pose.linear() = qa.slerp(alpha, qb).toRotationMatrix();
    return pose;
  };
  const auto progress = [start, delta, length](const Transform &pose) {
    return (pose.translation() - start.translation()).dot(delta) / length;
  };
  const double tolerance =
      settings.path_tolerance > 0. ? settings.path_tolerance : settings.position_tolerance;
  return {tool, length, tolerance, required, pose_at, progress};
}

PlanResult NativePlanner::interpolate(const std::string &name, const JointMap &state,
                                      const Transform &start, const Transform &end,
                                      double preferred_end_wrist_margin) {
  const auto &tool = robot_.profile.tools.at(name);
  const std::vector<ContactPath> paths{linear_contact(tool, start, end)};
  if (preferred_end_wrist_margin <= 0.) return interpolate_path(name, state, paths);

  auto &group = get(name);
  const auto wrists = wrist_coupling_columns(group.names, robot_.profile.groups);
  if (group.dof != 7 || wrists.size() != 1) return interpolate_path(name, state, paths);
  const auto &wrist = wrists.front();
  const auto margin = [&](const auto &joints) {
    return wrist_coupling_margin(wrist.arm, joints[wrist.j6], joints[wrist.j7]);
  };

  const auto search_started = Clock::now();
  PlanResult original;
  std::exception_ptr original_error;
  try {
    original = interpolate_path(name, state, paths);
  } catch (const ContactPathFailure &) {
    original_error = std::current_exception();
  }
  double best_margin = original.success ? margin(original.trajectory.points.back().positions)
                                        : -std::numeric_limits<double>::infinity();
  if (best_margin >= preferred_end_wrist_margin) return original;

  JointMap origin = state;
  if (original.success)
    for (int j = 0; j < group.dof; ++j)
      origin[group.names[j]] = original.trajectory.points.back().positions[j];
  const auto jac = jacobian(name, origin, {tool});
  std::optional<PlanResult> improved;
  if (jac.allFinite()) {
    // The right singular vector with the smallest singular value is the
    // one-dimensional redundancy direction of this six-axis tool pose.
    const Eigen::JacobiSVD<Eigen::MatrixXd> decomposition(jac, Eigen::ComputeFullV);
    const Eigen::VectorXd tangent = decomposition.matrixV().col(group.dof - 1);
    const auto seed_at = [&](double offset) {
      JointMap seed = origin;
      for (int j = 0; j < group.dof; ++j)
        seed[group.names[j]] = std::clamp(origin.at(group.names[j]) + offset * tangent[j],
                                          double(group.lower[j]), double(group.upper[j]));
      return seed;
    };
    const auto seed_wrist_margin = [&](double offset) {
      const auto seed = seed_at(offset);
      return wrist_coupling_margin(wrist.arm, seed.at(group.names[wrist.j6]),
                                   seed.at(group.names[wrist.j7]));
    };
    const double direction = seed_wrist_margin(.005) >= seed_wrist_margin(-.005) ? 1. : -1.;
    for (const double distance : {.005, .010, .020, .04, .08, .16, .30, .45}) {
      for (const double sign : {direction, -direction}) {
        const auto seed = seed_at(sign * distance);
        const auto solution = inverse_kinematics(name, seed, {{tool, end}}, false);
        if (!solution.success) continue;
        const auto &endpoint = solution.trajectory.points.back().positions;
        const double endpoint_margin = margin(endpoint);
        if (endpoint_margin <= best_margin + 1e-5) continue;
        try {
          auto candidate = interpolate_path(name, state, paths, &endpoint);
          if (!candidate.success) continue;
          // Only replace the incumbent with a full continuous, self-collision-
          // free lift. Contact motion intentionally skips environment geometry.
          retime_dynamics(candidate.trajectory, robot_.profile.groups.at(name), dynamic_limits(name));
          validate(name, state, candidate.trajectory, true, std::nullopt, true, {}, false);
          best_margin = margin(candidate.trajectory.points.back().positions);
          improved = std::move(candidate);
        } catch (const ContactPathFailure &) {
          continue;
        } catch (const TrajectoryCandidateRejected &) {
          continue;
        }
        if (best_margin >= preferred_end_wrist_margin) break;
      }
      if (best_margin >= preferred_end_wrist_margin) break;
    }
  }
  if (improved) {
    improved->timing.ik_ms = elapsed_ms(search_started);
    return std::move(*improved);
  }
  if (original_error) std::rethrow_exception(original_error);
  original.timing.ik_ms = elapsed_ms(search_started);
  return original;
}

PlanResult NativePlanner::interpolate_both(const JointMap &state,
                                           const std::map<std::string, Transform> &targets) {
  const auto transforms = robot_.forward(state);
  std::vector<ContactPath> paths;
  for (const auto &side : {"left_arm", "right_arm"}) {
    const auto &tool = robot_.profile.tools.at(side);
    paths.push_back(linear_contact(tool, transforms.at(tool), targets.at(tool)));
  }
  return interpolate_path("both_arms", state, paths);
}

PlanResult NativePlanner::interpolate_arc(const std::string &name, const JointMap &state,
                                           const Transform &start, const Eigen::Vector2d &center,
                                           double sweep, bool batch_only) {
  const Eigen::Vector2d radial = start.translation().head<2>() - center;
  const double radius = radial.norm(), length = radius * std::abs(sweep);
  const auto pose_at = [&](double alpha) {
    Transform pose = start;
    pose.translation().head<2>() = center + Eigen::Rotation2Dd(alpha * sweep) * radial;
    return pose;
  };
  const Eigen::Vector2d middle = Eigen::Rotation2Dd(sweep / 2.) * radial;
  const auto progress = [&](const Transform &pose) {
    const Eigen::Vector2d at = pose.translation().head<2>() - center;
    const double angle = std::atan2(middle.x() * at.y() - middle.y() * at.x(), middle.dot(at));
    return (sweep / 2. + angle) * std::copysign(radius, sweep);
  };
  const int required = std::max(3, static_cast<int>(std::ceil(length / .005)) + 1);
  return interpolate_path(name, state, {{robot_.profile.tools.at(name), length, .003, required,
                                         pose_at, progress}}, nullptr, batch_only);
}

PlanResult NativePlanner::interpolate_path(
    const std::string &name, const JointMap &state, const std::vector<ContactPath> &paths,
    const std::vector<double> *pinned_endpoint, bool batch_only, bool *retry_on_rejection) {
  const auto before = Clock::now();
  synchronize(name, state);
  auto &group = get(name);
  const auto wrists = wrist_coupling_columns(group.names, robot_.profile.groups);
  const auto wrist_violation = [&](const auto &values, size_t offset) {
    return std::find_if(wrists.begin(), wrists.end(), [&](const auto &wrist) {
      return wrist_coupling_margin(wrist.arm, values[offset + wrist.j6], values[offset + wrist.j7]) <
             -wrist_coupling_tolerance;
    });
  };
  int required = 0;
  for (const auto &path : paths) {
    required = std::max(required, path.samples);
    if (path.length < 1e-6) throw std::invalid_argument("contact distance outside interpolation capacity");
  }
  if (required > Group::kIkBatchCapacity)
    throw std::invalid_argument("contact distance outside interpolation capacity");
  auto targets_at = [&](double progress) {
    std::map<std::string, Transform> targets;
    for (const auto &path : paths) targets.emplace(path.tool, path.pose_at(progress));
    return targets;
  };
  int count = 33;
  while (count < required) count = 2 * count - 1;
  PlanResult endpoint;
  if (!pinned_endpoint) endpoint = inverse_kinematics(name, state, targets_at(1.), false);
  const auto first = positions(group, state);
  if (const auto hit = wrist_violation(first, 0); hit != wrists.end())
    throw ContactPathFailure("contact start violates J6/J7 coupled soft limit: " + std::string(hit->arm));
  std::vector<float> rows;
  bool batch_valid = false;
  if (pinned_endpoint || endpoint.success) {
    const auto &last = pinned_endpoint ? *pinned_endpoint : endpoint.trajectory.points.back().positions;
    const auto fixed = robot_.forward(state);
    std::vector<float> p, q, seeds;
    for (int i = 0; i < count; ++i) {
      const double alpha = static_cast<double>(i) / (count - 1);
      const auto desired = targets_at(alpha);
      for (const auto &frame : group.tool_names) {
        const auto found = desired.find(frame);
        const auto &at = found == desired.end() ? fixed.at(frame) : found->second;
        Eigen::Quaterniond rotation(at.linear());
        for (int axis = 0; axis < 3; ++axis) p.push_back(at.translation()[axis]);
        q.insert(q.end(), {static_cast<float>(rotation.w()), static_cast<float>(rotation.x()),
                           static_cast<float>(rotation.y()), static_cast<float>(rotation.z())});
      }
      for (int j = 0; j < group.dof; ++j) seeds.push_back(first[j] + alpha * (last[j] - first[j]));
    }
    group.ik_goals.upload(p);
    group.ik_quaternions.upload(q);
    group.ik_seeds_buffer.upload(seeds);
    curobo::robot::IkSolveRequest request;
    request.goal_positions = group.ik_goals.get();
    request.goal_quaternions = group.ik_quaternions.get();
    request.seed_positions = group.ik_seeds_buffer.get();
    request.solution = group.ik_solution.get();
    request.success = group.ik_success.get();
    request.position_error = group.ik_position_error.get();
    request.orientation_error = group.ik_orientation_error.get();
    request.collision_cost = group.ik_collision.get();
    request.batch_size = count;
    group.batch_ik->solve(request);
    const auto flags = group.ik_success.host(count);
    rows = group.ik_solution.host(count * group.dof);
    for (int j = 0; j < group.dof; ++j) rows[j] = first[j];
    if (pinned_endpoint)
      std::copy(last.begin(), last.end(), rows.end() - group.dof);
    batch_valid = std::all_of(flags.begin() + (pinned_endpoint ? 1 : 0),
                              flags.end() - (pinned_endpoint ? 1 : 0),
                              [](auto value) { return value != 0; });
    for (int i = 1; i < count && batch_valid; ++i) {
      batch_valid = wrist_violation(rows, i * group.dof) == wrists.end();
      for (int j = 0; j < group.dof; ++j)
        batch_valid =
            batch_valid && std::abs(rows[i * group.dof + j] - rows[(i - 1) * group.dof + j]) <= .15;
    }
  }
  if (!batch_valid && !endpoint.success && retry_on_rejection && name == "both_arms") {
    // A local path that fails retiming or validation must remain eligible for
    // the original parallel continuation search.
    *retry_on_rejection = true;
    const auto start = Clock::now();
    JointMap current = state;
    rows = first;
    count = required;
    for (int k = 1; k < count; ++k) {
      const auto goals = targets_at(double(k) / (count - 1));
      const auto advance = [&](const std::string &arm) {
        return track_tool(robot_, current, arm, goals.at(robot_.profile.tools.at(arm)),
                          settings.position_tolerance, settings.orientation_tolerance);
      };
      if (!advance("left_arm") || !advance("right_arm")) break;
      const auto q = positions(group, current);
      bool valid = wrist_violation(q, 0) == wrists.end();
      for (int j = 0; j < group.dof; ++j)
        valid = valid && q[j] >= group.lower[j] && q[j] <= group.upper[j] &&
                std::abs(q[j] - rows[rows.size() - group.dof + j]) <= .15;
      if (!valid) break;
      rows.insert(rows.end(), q.begin(), q.end());
    }
    batch_valid = rows.size() == size_t(count * group.dof);
    RCLCPP_INFO(rclcpp::get_logger("curobo_motion_planning_node"),
                "【下探 · 雅可比跟踪】%zu/%d ｜ %.2f ms", rows.size() / group.dof, count, elapsed_ms(start));
  }
  if (!batch_valid) {
    if (batch_only) throw NeedsContinuation("contact path needs sequential IK");
    if (pinned_endpoint) throw ContactPathFailure("preferred wrist endpoint has no continuous batch IK path");
    // A distant endpoint IK miss can still be reached by seeding short Cartesian intervals.
    JointMap previous = state;
    std::vector<float> continuation = first;
    std::deque<double> pending;
    for (int i = 1; i < required; ++i) pending.push_back(static_cast<double>(i) / (required - 1));
    double previous_alpha = 0.;
    int calls = 0;
    while (!pending.empty()) {
      const double alpha = pending.front();
      pending.pop_front();
      auto step = inverse_kinematics(name, previous, targets_at(alpha), false);
      ++calls;
      bool valid = step.success;
      if (valid)
        for (int j = 0; j < group.dof; ++j)
          valid = valid && std::abs(step.trajectory.points.back().positions[j] -
                                    previous.at(group.names[j])) <= .15;
      if (!valid) {
        if (alpha - previous_alpha <= 1e-4 || calls >= 2000) {
          if (!endpoint.success) {
            endpoint.message += " | contact IK continuation failed or discontinuous";
            endpoint.timing.ik_ms = elapsed_ms(before);
            return endpoint;
          }
          throw ContactPathFailure("contact IK continuation failed or discontinuous" +
                                   (step.success ? std::string{} : ": " + step.message));
        }
        pending.push_front(alpha);
        pending.push_front(.5 * (alpha + previous_alpha));
        continue;
      }
      for (int j = 0; j < group.dof; ++j) {
        const auto value = step.trajectory.points.back().positions[j];
        continuation.push_back(value);
        previous[group.names[j]] = value;
      }
      previous_alpha = alpha;
    }
    rows = std::move(continuation);
    count = rows.size() / group.dof;
  }

  PlanResult result;
  result.trajectory.joint_names = group.names;
  const int input_count = count;
  const double dt = settings.dt;
  const double speed = settings.velocity_scale;
  std::vector<Eigen::VectorXd> original(input_count, Eigen::VectorXd(group.dof));
  for (int i = 0; i < input_count; ++i)
    for (int j = 0; j < group.dof; ++j) original[i][j] = rows[i * group.dof + j];

  const auto tool = robot_.profile.tools.find(name);
  const bool single_tool = paths.size() == 1 && tool != robot_.profile.tools.end() &&
                           paths.front().tool == tool->second;
  // Smooth high-frequency independent batch-IK jitter while pinning endpoints and
  // verifying every interior point stays well within half the Cartesian path tolerance.
  if (input_count >= 5) {
    auto smoothed = original;
    for (int pass = 0; pass < 2; ++pass) {
      auto next = smoothed;
      for (int i = 1; i + 1 < input_count; ++i)
        next[i] = 0.25 * smoothed[i - 1] + 0.5 * smoothed[i] + 0.25 * smoothed[i + 1];
      smoothed = std::move(next);
    }
    bool smooth_ok = true;
    JointMap check_state = state;
    for (int i = 1; i + 1 < input_count && smooth_ok; ++i) {
      for (int j = 0; j < group.dof; ++j) {
        const double qj = smoothed[i][j];
        if (qj < group.lower[j] || qj > group.upper[j]) {
          smooth_ok = false;
          break;
        }
        check_state[group.names[j]] = qj;
      }
      if (!smooth_ok) break;
      const auto actual = single_tool ? std::map<std::string, Transform>{} : robot_.forward(check_state);
      for (const auto &path : paths) {
        const auto pose = single_tool ? robot_.tool(check_state, name) : actual.at(path.tool);
        const double along = path.progress(pose), alpha = along / path.length;
        const auto projected = path.pose_at(alpha);
        const Eigen::Quaterniond expected(path.pose_at(std::clamp(alpha, 0., 1.)).linear());
        if ((pose.translation() - projected.translation()).norm() > 0.5 * path.tolerance ||
            along < -.0025 || along > path.length + .0025 ||
            Eigen::Quaterniond(pose.linear()).angularDistance(expected) >
                0.5 * settings.orientation_tolerance + .0025) {
          smooth_ok = false;
          break;
        }
      }
    }
    if (smooth_ok) original = std::move(smoothed);
  }

  auto gradient = [](const std::vector<Eigen::VectorXd> &values, double step) {
    const size_t n = values.size();
    std::vector<Eigen::VectorXd> out(n);
    out.front() = (-3 * values[0] + 4 * values[1] - values[2]) / (2 * step);
    out.back() = (3 * values[n - 1] - 4 * values[n - 2] + values[n - 3]) / (2 * step);
    for (size_t i = 1; i + 1 < n; ++i) out[i] = (values[i + 1] - values[i - 1]) / (2 * step);
    return out;
  };
  auto input_tangent = gradient(original, 1.);

  // Initialize unscaled duration from actual joint travel & dynamic limits rather than
  // tying it to the spatial batch-IK sample bucket (33/65/...).
  double base_duration = 0.04;
  for (int j = 0; j < group.dof; ++j) {
    double travel = 0.;
    for (int i = 1; i < input_count; ++i)
      travel += std::abs(original[i][j] - original[i - 1][j]);
    if (travel <= 1e-9) continue;
    base_duration = std::max({
        base_duration,
        1.875 * travel / group.limits.velocity[j],
        std::sqrt(5.7735026919 * travel / group.limits.acceleration[j]),
        std::cbrt(60. * travel / group.limits.jerk[j]),
    });
  }

  std::vector<Eigen::VectorXd> positions, velocities, accelerations;
  double sample_dt = dt;
  bool retimed = false;
  std::string bottleneck = "none";
  int bottleneck_joint = -1;
  for (int iteration = 0; iteration < 10; ++iteration) {
    count = std::max(17, static_cast<int>(std::ceil(base_duration / dt)) + 1);
    if (count > 10000) throw ContactPathFailure("contact retiming capacity exceeded");
    sample_dt = base_duration / (count - 1);
    positions.clear();
    positions.reserve(count);
    for (int i = 0; i < count; ++i) {
      const double u = static_cast<double>(i) / (count - 1),
                   warp = 10 * u * u * u - 15 * std::pow(u, 4) + 6 * std::pow(u, 5);
      const double index = warp * (input_count - 1);
      const int left = std::clamp(static_cast<int>(std::floor(index)), 0, input_count - 2);
      const double v = index - left;
      positions.push_back((2 * v * v * v - 3 * v * v + 1) * original[left] +
                          (v * v * v - 2 * v * v + v) * input_tangent[left] +
                          (-2 * v * v * v + 3 * v * v) * original[left + 1] +
                          (v * v * v - v * v) * input_tangent[left + 1]);
    }
    velocities = gradient(positions, sample_dt);
    velocities.front().setZero();
    velocities.back().setZero();
    accelerations = gradient(velocities, sample_dt);
    accelerations.front().setZero();
    accelerations.back().setZero();
    const auto jerk = gradient(accelerations, sample_dt);
    double peak = 0.;
    bottleneck = "none";
    bottleneck_joint = -1;
    for (int i = 0; i < count; ++i)
      for (int j = 0; j < group.dof; ++j) {
        const double v_ratio = std::abs(velocities[i][j]) / group.limits.velocity[j];
        const double a_ratio =
            std::sqrt(std::abs(accelerations[i][j]) / group.limits.acceleration[j]);
        const double j_ratio = std::cbrt(std::abs(jerk[i][j]) / group.limits.jerk[j]);
        if (v_ratio > peak) {
          peak = v_ratio;
          bottleneck = "vel";
          bottleneck_joint = j;
        }
        if (a_ratio > peak) {
          peak = a_ratio;
          bottleneck = "acc";
          bottleneck_joint = j;
        }
        if (j_ratio > peak) {
          peak = j_ratio;
          bottleneck = "jerk";
          bottleneck_joint = j;
        }
      }
    if (peak <= 1.001) {
      if (iteration == 0 && peak > 1e-4 && peak < 0.97 && base_duration * peak > 0.04) {
        base_duration = std::max(0.04, base_duration * peak * 1.02);
        continue;
      }
      retimed = true;
      break;
    }
    base_duration = base_duration * peak * 1.015;
  }
  if (!retimed) throw ContactPathFailure("contact retiming failed dynamic limits");
  for (int i = 0; i < count; ++i) {
    if (const auto hit = wrist_violation(positions[i], 0); hit != wrists.end())
      throw ContactPathFailure("contact retiming violates J6/J7 coupled soft limit: " + std::string(hit->arm));
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.time_from_start = duration(i * sample_dt / speed);
    for (int j = 0; j < group.dof; ++j) {
      point.positions.push_back(static_cast<float>(positions[i][j]));
      point.velocities.push_back(static_cast<float>(velocities[i][j]) * speed);
      point.accelerations.push_back(static_cast<float>(accelerations[i][j]) * speed * speed);
    }
    result.trajectory.points.push_back(std::move(point));
  }
  std::vector<double> previous_along(paths.size(), -1.);
  const double total = seconds(result.trajectory.points.back().time_from_start);
  const int samples = static_cast<int>(std::ceil(total / .02));
  TrajectorySampler sampler(result.trajectory);
  JointMap full = state;
  for (int i = 0; i <= samples; ++i) {
    const double time = total * i / samples;
    const auto &at = sampler.sample(time);
    if (const auto hit = wrist_violation(at.position, 0); hit != wrists.end())
      throw ContactPathFailure("contact spline violates J6/J7 coupled soft limit: " +
                               std::string(hit->arm) + " | time=" + std::to_string(time) + " s");
    for (int j = 0; j < group.dof; ++j) {
      full[group.names[j]] = at.position[j];
      const float lower = group.lower[j];
      const float upper = group.upper[j];
      if (at.position[j] < lower || at.position[j] > upper)
        throw ContactPathFailure("contact joint limit violation");
    }
    const auto actual = single_tool ? std::map<std::string, Transform>{} : robot_.forward(full);
    for (size_t j = 0; j < paths.size(); ++j) {
      const auto &path = paths[j];
      const auto pose = single_tool ? robot_.tool(full, name) : actual.at(path.tool);
      const double along = path.progress(pose), alpha = along / path.length;
      const auto projected = path.pose_at(alpha);
      const Eigen::Quaterniond expected(path.pose_at(std::clamp(alpha, 0., 1.)).linear());
      if ((pose.translation() - projected.translation()).norm() > path.tolerance || along < -.005 ||
          along > path.length + .005 || along < previous_along[j] - .005 ||
          Eigen::Quaterniond(pose.linear()).angularDistance(expected) > settings.orientation_tolerance + .005)
        throw ContactPathFailure("contact interpolated spline deviates from Cartesian path: " + path.tool);
      previous_along[j] = along;
    }
  }
  result.success = true;
  result.message = "contact IK interpolation";
  if (bottleneck_joint >= 0 && bottleneck_joint < static_cast<int>(group.names.size()))
    result.message += " | limit=" + bottleneck + "(" + group.names[bottleneck_joint] + ")";
  result.timing.ik_ms = elapsed_ms(before);
  return result;
}
}  // namespace curobo_ros_cpp
