// SPDX-License-Identifier: Apache-2.0
// Empty-handed joint goals. All control points below are internal
// trajectory guesses. Only the final, densely checked motion may be used.
#include "curobo_ros_cpp/detail/ik_branch.hpp"
#include "curobo_ros_cpp/detail/cloud_passage.hpp"
#include "curobo_ros_cpp/detail/collision_descent.hpp"
#include "curobo_ros_cpp/detail/native_planner_group.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <rclcpp/rclcpp.hpp>
#include <tuple>

namespace curobo_ros_cpp {
namespace {
using Joints = std::vector<float>;

// If two pairs of opposing faces surround the tool, the remaining axis
// defines a passage. Use its near edge, in the direction of the other endpoint.
Eigen::Vector3d passage_exit(const Eigen::Vector3d &p, const Eigen::Vector3d &toward,
                             const std::vector<curobo::robot::Cuboid> &boxes, double padding) {
  using Vec = Eigen::Vector3d;
  if (boxes.size() < 4) return Vec::Zero();
  // Group parallel faces by orientation, independent of scene object order.
  std::vector<Eigen::Matrix3d> frames;
  for (const auto &box : boxes) {
    const auto &q = box.pose.quaternion;
    const auto axes = Eigen::Quaterniond(q[0], q[1], q[2], q[3]).toRotationMatrix();
    if (std::none_of(frames.begin(), frames.end(), [&](const auto &r) { return r.isApprox(axes, 1e-5); }))
      frames.push_back(axes);
  }
  Vec best = Vec::Zero();
  for (const auto &axes : frames) {
    const Vec move = axes.transpose() * (toward - p);
    for (int axis = 0; axis < 3; ++axis) {
      const int u = (axis + 1) % 3, v = (axis + 2) % 3;
      if (std::abs(move[axis]) <= padding) continue;
      const Vec direction = std::copysign(1., move[axis]) * axes.col(axis);
      std::array<double, 4> extent{};
      for (const auto &box : boxes) {
        const auto &q = box.pose.quaternion;
        const auto &c = box.pose.position;
        const auto &d = box.dimensions;
        const auto rotation = Eigen::Quaterniond(q[0], q[1], q[2], q[3]).toRotationMatrix();
        if (!rotation.isApprox(axes, 1e-5)) continue;
        const Vec center = Vec(c[0], c[1], c[2]) - p;
        const Vec delta = axes.transpose() * center;
        const Vec half = Vec(d[0], d[1], d[2]) / 2.;
        if (std::abs(delta[axis]) >= half[axis]) continue;
        for (int k : {u, v}) {
          const int other = k == u ? v : u;
          if (std::abs(delta[k]) <= half[k] || std::abs(delta[other]) > half[other]) continue;
          const int face = 2 * int(k == v) + int(delta[k] > 0.);
          extent[face] = std::max(extent[face], center.dot(direction) + half[axis]);
        }
      }
      if (*std::min_element(extent.begin(), extent.end()) <= 0.) continue;
      const double reach = *std::max_element(extent.begin(), extent.end()) + padding;
      if (reach < std::abs(move[axis]) && (best.isZero() || reach < best.norm())) best = reach * direction;
    }
  }
  return best;
}

struct Arc {
  Joints controls;  // One or two intermediate configurations in group order.
  int blocked = 0;
  std::array<int, 3> hits{};
  float travel = 0;
};

std::vector<float> bent_seed(const Joints &start, const Joints &via, const Joints &goal,
                             int seeds, int horizon) {
  const float a = joint_distance(start, via), b = joint_distance(via, goal);
  if (std::min(a, b) < 1e-5F) return {};
  Joints path;
  path.reserve(seeds * horizon * start.size());
  for (int slot = 0; slot < seeds; ++slot) {
    const float phase = slot % 2 ? .5F : a / (a + b);
    for (int i = 0; i < horizon; ++i) {
      const float u = float(i) / (horizon - 1);
      for (size_t j = 0; j < start.size(); ++j) {
        path.push_back(u <= phase ? start[j] + (via[j] - start[j]) * (u / phase)
                                  : goal[j] + (via[j] - goal[j]) * ((1 - u) / (1 - phase)));
      }
    }
  }
  return path;
}

// Use the entire route as an initial guess, without imposing intermediate
// stops. Alternate uniform arc length and eased interpolation in the batch.
Joints route_seed(const Joints &start, const std::vector<Joints> &route, int seeds, int horizon) {
  Joints lengths{0.F};
  for (size_t k = 0; k < route.size(); ++k)
    lengths.push_back(lengths.back() + joint_distance(k ? route[k - 1] : start, route[k]));
  Joints seed;
  seed.reserve(seeds * horizon * start.size());
  for (int slot = 0; slot < seeds; ++slot) {
    seed.insert(seed.end(), start.begin(), start.end());
    for (int k = 1; k < horizon - 1; ++k) {
      const float v = float(k) / (horizon - 1) * lengths.back();
      const auto next = std::upper_bound(lengths.begin(), lengths.end(), v);
      const auto seg = std::min(route.size() - 1, size_t(next - lengths.begin() - 1));
      const float u = (v - lengths[seg]) / std::max(1e-7F, lengths[seg + 1] - lengths[seg]);
      const auto &p = seg ? route[seg - 1] : start;
      const float f = slot % 2 ? u * u * (3 - 2 * u) : u;
      for (size_t j = 0; j < start.size(); ++j)
        seed.push_back((1 - f) * p[j] + f * route[seg][j]);
    }
    seed.insert(seed.end(), route.back().begin(), route.back().end());
  }
  return seed;
}
}  // namespace

// Per-request scratch only. In particular no solution is cached across
// snapshots, changes of gripper opening or different measured start states.
struct NativePlanner::ReturnSearch {
  Group &group;
  const RobotModel &robot;
  JointMap scratch;
  const std::vector<WristCouplingColumns> wrists;
  const int n;
  const int arm_dof;
  Timing &timing;

  bool acceptable(const float *q) {
    for (int j = 0; j < n; ++j) scratch[group.names[j]] = q[j];
    return !robot.check(scratch, group.name, true, false, {});
  }

  // Evaluate whole polylines together on the existing GPU buffers. Prioritize
  // feasible internal endpoints, then fewer blocked samples, then less travel.
  void rank(std::vector<Arc> &batch, const Joints &a, const Joints &b, int steps,
            bool keep_probe_order = false) {
    if (batch.empty()) return;
    const int legs = 1 + int(batch.front().controls.size()) / n;
    const int samples = steps * legs - 1;
    const int capacity = group.capacity / samples;
    if (!capacity) {
      batch.clear();
      return;
    }
    Joints rows;
    for (int begin = 0; begin < int(batch.size()); begin += capacity) {
      const int count = std::min(int(batch.size()) - begin, capacity);
      rows.resize(count * samples * n);
      for (int i = 0; i < count; ++i) {
        auto &arc = batch[begin + i];
        arc.blocked = 0;
        arc.hits = {};
        arc.travel = 0;
        const float *points[4] = {a.data(), arc.controls.data(), nullptr, nullptr};
        if (legs == 3) points[2] = arc.controls.data() + n;
        points[legs] = b.data();
        if (legs == 2) {
          arc.travel = joint_distance(arc.controls, a) + joint_distance(arc.controls, b);
        } else {
          for (int leg = 0; leg < legs; ++leg) {
            float peak = 0;
            for (int j = 0; j < n; ++j) {
              const float dq = std::abs(points[leg + 1][j] - points[leg][j]);
              arc.travel += .05F * dq;
              peak = std::max(peak, dq);
            }
            arc.travel += peak;
          }
        }
        for (int k = 1; k <= samples; ++k) {
          const int leg = k / steps;
          const float u = float(k % steps) / steps;
          for (int j = 0; j < n; ++j)
            rows[(i * samples + k - 1) * n + j] = (1 - u) * points[leg][j] + u * points[leg + 1][j];
        }
      }
      group.validate_position.upload(rows);
      group.planner->validate_configurations(group.validate_position.get(), count * samples,
                                              group.configuration_feasible.get());
      const auto bad = group.configuration_feasible.host(count * samples);
      for (int i = 0; i < count; ++i) {
        auto &arc = batch[begin + i];
        for (int k = 1; k <= samples; ++k) {
          if (!bad[i * samples + k - 1]) continue;
          ++arc.hits[k / steps];
          arc.blocked += k % steps == 0 ? samples : 1;
        }
      }
    }
    if (keep_probe_order) return;
    std::stable_sort(batch.begin(), batch.end(), [](const Arc &x, const Arc &y) {
      return std::tie(x.blocked, x.travel) < std::tie(y.blocked, y.travel);
    });
  }

  // Corresponding arm joints can have opposite signs. Advance or retard
  // them together in their own direction of motion, without assuming symmetry.
  void vary(std::vector<Arc> &batch, const Arc &base, const Joints &a, const Joints &b,
            const std::array<float, 6> &offsets) const {
    for (int j = 0; j < arm_dof; ++j) {
      for (int index = 0; index < int(base.controls.size()); index += n) {
        for (float delta : offsets) {
          auto trial = base;
          for (int col = j; col < n; col += arm_dof)
            trial.controls[index + col] += std::copysign(1.F, b[col] - a[col]) * delta;
          if (wrist_coupling_failure(wrists, trial.controls.data() + index).empty())
            batch.push_back(std::move(trial));
        }
      }
    }
  }

  std::vector<Arc> shortlist(std::vector<Arc> &ranked, size_t limit, double separation) {
    std::vector<Arc> next;
    for (auto &candidate : ranked) {
      if (std::any_of(next.begin(), next.end(), [&](const Arc &prior) {
            return joint_distance(candidate.controls, prior.controls) < separation;
          })) continue;
      if (!acceptable(candidate.controls.data())) continue;
      if (int(candidate.controls.size()) > n && !acceptable(candidate.controls.data() + n)) continue;
      next.push_back(std::move(candidate));
      if (next.size() == limit) break;
    }
    return next;
  }

  std::vector<Arc> propose(const Joints &start, const Joints &goal) {
    const auto before = Clock::now();
    const auto from = robot.forward(scratch);
    for (int j = 0; j < n; ++j) scratch[group.names[j]] = goal[j];
    const auto to = robot.forward(scratch);
    Joints positions, rotations, seeds;
    // One IK batch. Inactive tools keep their measured transforms.
    for (double fraction : {.45, .6, .75, .9, 1.}) {
      for (double rise : {0., .1, .2}) {
        for (double lateral : {0., -.2, .2, .4}) {
          for (double turn : {0., .33, .66, 1.}) {
            for (const auto &tool : group.tool_names) {
              const auto &a = from.at(tool);
              const auto &b = to.at(tool);
              const Eigen::Vector3d delta = b.translation() - a.translation();
              Eigen::Vector3d p = a.translation() + fraction * delta;
              p.z() = std::max(a.translation().z(), b.translation().z()) + rise * delta.head<2>().norm();
              Eigen::Vector2d normal(-delta.y(), delta.x());
              if (normal.dot(a.translation().head<2>()) < 0.) normal *= -1.;
              p.head<2>() += lateral * normal;
              const auto q = Eigen::Quaterniond(a.linear()).slerp(turn * fraction, Eigen::Quaterniond(b.linear()));
              positions.insert(positions.end(), {float(p.x()), float(p.y()), float(p.z())});
              rotations.insert(rotations.end(), {float(q.w()), float(q.x()), float(q.y()), float(q.z())});
            }
            for (int j = 0; j < n; ++j) seeds.push_back(start[j] + fraction * (goal[j] - start[j]));
          }
        }
      }
    }
    const int count = seeds.size() / n;
    group.ik_goals.upload(positions);
    group.ik_quaternions.upload(rotations);
    group.ik_seeds_buffer.upload(seeds);
    curobo::robot::IkSolveRequest ik;
    ik.goal_positions = group.ik_goals.get();
    ik.goal_quaternions = group.ik_quaternions.get();
    ik.seed_positions = group.ik_seeds_buffer.get();
    ik.solution = group.ik_solution.get();
    ik.success = group.ik_success.get();
    ik.position_error = group.ik_position_error.get();
    ik.orientation_error = group.ik_orientation_error.get();
    ik.collision_cost = group.ik_collision.get();
    ik.batch_size = count;
    group.batch_ik->solve(ik);
    const auto valid = group.ik_success.host(count);
    const auto solutions = group.ik_solution.host(count * n);
    timing.ik_ms += elapsed_ms(before);
    const auto check = Clock::now();
    std::vector<Arc> best;
    for (int i = 0; i < count; ++i) {
      const auto *mid = solutions.data() + i * n;
      if (!valid[i] || !std::all_of(mid, mid + n, [](float x) { return std::isfinite(x); }) ||
          !wrist_coupling_failure(wrists, mid).empty()) continue;
      for (float t : {.25F, .5F, .75F}) {
        auto &pair = best.emplace_back().controls;
        pair.assign(mid, mid + n);
        for (int j = 0; j < n; ++j) pair.push_back((1 - t) * mid[j] + t * goal[j]);
      }
    }
    for (int pass = 0; pass < 7 && !best.empty(); ++pass) {
      auto trials = best;
      if (pass > 0)
        for (const auto &base : best)
          vary(trials, base, start, goal, {-.72F, -.36F, -.16F, .16F, .36F, .72F});
      rank(trials, start, goal, pass < 5 ? 10 : 16);
      best = shortlist(trials, 4, .35);
      if (best.empty() || !best.back().blocked) break;
    }
    rank(best, start, goal, 32);
    timing.check_ms += elapsed_ms(check);
    return best;
  }

  // Differentiate the weighted count of invalid samples. Probe each
  // arm independently: equal joint numbers need not move in the same direction.
  void descend(std::vector<Arc> &trials, const std::vector<Arc> &bases, const Joints &a,
               const Joints &b, float step) {
    std::vector<Arc> probes;
    probes.reserve(bases.size() * n * 2);
    for (const auto &base : bases)
      for (int j = 0; j < n; ++j)
        for (float s : {-step, step}) probes.emplace_back(base).controls[j] += s;
    rank(probes, a, b, 16, /*keep_probe_order=*/true);
    size_t pos = 0;
    for (const auto &base : bases) {
      Eigen::VectorXd g(n);
      for (int j = 0; j < n; ++j, pos += 2)
        g[j] = probes[pos].blocked - probes[pos + 1].blocked;
      detail::collision_directions(std::move(g), [&](const Eigen::VectorXd &direction) {
        auto q = base.controls;
        for (int j = 0; j < n; ++j)
          q[j] = std::clamp(float(q[j] + step * direction[j]), group.lower[j], group.upper[j]);
        if (wrist_coupling_failure(wrists, q).empty()) trials.push_back({std::move(q)});
      });
    }
  }

  // Refine only the blocked leg. Never replace the measured start or the final goal.
  Joints refine(const Joints &a, const Joints &b, bool guided = false) {
    std::vector<Arc> best;
    for (int i = 1; i < 8; ++i) {
      auto &q = best.emplace_back().controls;
      for (int j = 0; j < n; ++j) q.push_back(a[j] + (b[j] - a[j]) * (i / 8.F));
    }
    for (int pass = 0; pass < 4; ++pass) {
      auto trials = best;
      for (const auto &base : best)
        vary(trials, base, a, b, {-.9F, -.45F, -.18F, .18F, .45F, .9F});
      if (guided) descend(trials, best, a, b, .45F / (1 + pass));
      const int steps = guided ? 12 : std::min(9, (group.capacity / int(trials.size()) + 1) / 2);
      if (steps < 3) break;
      rank(trials, a, b, steps);
      best = shortlist(trials, 8, .2);
      if (best.empty()) break;
      if (!best.front().blocked) {
        auto fine = best;
        rank(fine, a, b, 32);
        if (!fine.empty() && !fine.front().blocked) return fine.front().controls;
      }
    }
    return {};
  }
};

Eigen::Vector3d NativePlanner::cloud_exit(const Group &group, const JointMap &state,
                                         const Transform &inside, const Transform &outside) const {
  using Vec = Eigen::Vector3d;
  const double padding = settings.position_tolerance + robot_.environment_clearance_m;
  const Vec delta = detail::cloud_passage_exit(inside.translation(), outside.translation(), probe_voxels_,
                                                world_pitch_, padding);
  // Empty hands use the rim as an initial waypoint. Forcing a complete
  // gripper-length withdrawal here can make a reachable wrist pose infeasible.
  // Both cases still require full path validation.
  if (delta.isZero() || payloads_.empty()) return delta;
  const Vec axis = delta.normalized();
  const auto frames = robot_.forward(state);
  const auto &tool = robot_.profile.tools.at(group.name);
  const Transform shift = inside * frames.at(tool).inverse();
  // Clear the trailing edge before turning, even when the TCP is offset
  // from the fingertips or a grasped part is rotated relative to the tool.
  double tail = 0.;
  for (const auto &link : group.probes) {
    if (!link.fixed_to_tool || link.tool != tool) continue;
    const Transform frame = shift * frames.at(link.name);
    for (const auto &s : link.spheres) {
      const Vec offset = frame * s.head<3>() - inside.translation();
      tail = std::max(tail, s.w() - offset.dot(axis));
    }
  }
  for (const auto &part : payloads_) {
    if (part.group != group.name) continue;
    const Transform box = inside * part.in_tool;
    const double half = .5 * (box.linear().transpose() * axis).cwiseAbs().dot(part.size);
    tail = std::max(tail, half - (box.translation() - inside.translation()).dot(axis));
  }
  const double reach = delta.norm() + tail;
  if (reach >= (outside.translation() - inside.translation()).dot(axis)) return Vec::Zero();
  RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"),
               "【点云通道】方向 (%.3f, %.3f, %.3f) ｜ 入口 %.3f m ｜ 末端外伸 %.3f m",
               axis.x(), axis.y(), axis.z(), delta.norm(), tail);
  return reach * axis;
}

// For a free IK endpoint, solve outside the constrained section first. The
// entry is an internal candidate and never changes the requested TCP pose.
PlanResult NativePlanner::plan_passage_entry(Group &group, const JointMap &state,
                                              const Transform &target, bool prefer_tool_upright) {
  PlanResult result;
  const auto &name = group.name;
  const auto from = robot_.tool(state, name);
  const double padding = settings.position_tolerance + robot_.environment_clearance_m;
  auto delta = passage_exit(target.translation(), from.translation(), static_boxes_, padding);
  if (delta.isZero()) delta = cloud_exit(group, state, target, from);
  if (delta.isZero()) return result;
  const auto started = Clock::now();
  auto entry = target;
  entry.translation() += delta;
  const auto &tool = robot_.profile.tools.at(name);
  const auto mode = prefer_tool_upright ? UprightMode::Preferred : UprightMode::Automatic;
  const bool upright = fill_targets(group, state, {{tool, entry}}, mode);
  auto transit = solve(group, state, {}, 1, true, false, false,
                       CandidateValidation::ReturnSegment, upright);
  result.timing = transit.timing;
  if (!transit.success) return result;
  auto at = state;
  for (int j = 0; j < group.dof; ++j)
    at[group.names[j]] = transit.trajectory.points.back().positions[j];
  try {
    auto slide = interpolate(name, at, robot_.tool(at, name), target);
    result.timing += slide.timing;
    if (slide.success) {
      auto path = blend_trajectories({transit.trajectory, slide.trajectory}, group.names,
                                      dynamic_limits(name), {false, false}).trajectory;
      validate(name, state, path, true, std::nullopt, true);
      for (int j = 0; j < group.dof; ++j) at[group.names[j]] = path.points.back().positions[j];
      const auto actual = robot_.tool(at, name);
      if ((actual.translation() - target.translation()).norm() <= settings.position_tolerance &&
          Eigen::Quaterniond(actual.linear()).angularDistance(Eigen::Quaterniond(target.linear())) <=
              settings.orientation_tolerance) {
        result.success = true;
        result.message = "planning success";
        result.trajectory = std::move(path);
      }
    }
  } catch (const ContactPathFailure &error) {
    result.message = error.what();
  } catch (const TrajectoryCandidateRejected &error) {
    result.message = error.what();
  }
  result.timing.check_ms =
      std::max(0., elapsed_ms(started) - result.timing.ik_ms - result.timing.trajopt_ms);
  return result;
}

PlanResult NativePlanner::plan_joint_return(Group &group, const JointMap &state,
                                           const Joints &start, const Joints &goal) {
  PlanResult result;
  const int n = group.dof;
  const auto &arms = robot_.profile.groups;
  const bool paired = group.name == "both_arms";
  const int arm_dof = paired ? int(arms.at("left_arm").size()) : n;
  if (paired && (arm_dof * 2 != n || int(arms.at("right_arm").size()) != arm_dof)) return result;
  if (group.capacity < 95 || !gpu_valid(group, {start, goal})) return result;
  const auto began = Clock::now();
  if (!paired && payloads_.empty() && (static_boxes_.size() >= 4 || !probe_voxels_.empty())) {
    auto end = state;
    for (int i = 0; i < n; ++i) end[group.names[i]] = goal[i];
    const auto from = robot_.tool(state, group.name), to = robot_.tool(end, group.name);
    for (bool entering : {false, true}) {
      const auto &inside = entering ? to : from;
      const auto &outside = entering ? from : to;
      const double padding = settings.position_tolerance + robot_.environment_clearance_m;
      auto delta = passage_exit(inside.translation(), outside.translation(), static_boxes_, padding);
      if (delta.isZero()) delta = cloud_exit(group, state, inside, outside);
      if (delta.isZero()) continue;
      const auto &anchor = entering ? end : state;
      auto via = inside;
      via.translation() += delta;
      try {
        auto slide = interpolate(group.name, anchor, inside, via);
        result.timing += slide.timing;
        if (!slide.success) continue;

        // A Cartesian IK interpolation can pass self checks but run into the
        // environment. Remove the blocked direction from the desired travel
        // and recompute the opening along the remaining tangent.
        const auto clear = [&](const Trajectory &path) {
          std::vector<Joints> samples;
          for (const auto &point : path.points) {
            samples.emplace_back(point.positions.begin(), point.positions.end());
            if (samples.size() == static_cast<size_t>(group.capacity)) {
              if (!gpu_valid(group, samples)) return false;
              samples.clear();
            }
          }
          return samples.empty() || gpu_valid(group, samples);
        };
        const bool redirected = !clear(slide.trajectory);
        if (redirected) {
          auto steer = outside;
          const Eigen::Vector3d normal = delta.normalized();
          steer.translation() -= normal.dot(outside.translation() - inside.translation()) * normal;
          delta = passage_exit(inside.translation(), steer.translation(), static_boxes_, padding);
          if (delta.isZero()) delta = cloud_exit(group, state, inside, steer);
          if (delta.isZero()) continue;
          via.translation() = inside.translation() + delta;
          slide = interpolate(group.name, anchor, inside, via);
          result.timing += slide.timing;
          if (!slide.success || !clear(slide.trajectory)) continue;
        }
        // The seam is an internal seed. Try the preceding knot only when
        // the nominal connection or its blended spline fails validation.
        for (int seam = 0; seam < 2; ++seam) {
          auto segment = slide.trajectory;
          if (seam) {
            if (segment.points.size() <= 3) break;
            segment.points.pop_back();
            auto &last = segment.points.back();
            last.velocities.assign(n, 0.);
            last.accelerations.assign(n, 0.);
            retime_dynamics(segment, group.names, dynamic_limits(group.name));
          }
          const auto &endpoint = segment.points.back().positions;
          auto source = state;
          if (!entering)
            for (int j = 0; j < n; ++j) source[group.names[j]] = endpoint[j];
          const auto target = entering ? Joints(endpoint.begin(), endpoint.end()) : goal;
          const auto leg = [&](const JointMap &at, const Joints &q) {
            auto part = solve(group, at, {q}, 1, false, false, false,
                              CandidateValidation::ReturnSegment, false);
            result.timing += part.timing;
            return part;
          };
          auto transit = leg(source, target);
          if (!transit.success) {
            if (!redirected || !seam) continue;
            // A redirected endpoint can be close to a joint limit. Keep
            // the proven prefix and generate a fresh IK branch for the rest.
            ReturnSearch local{group, robot_, source, wrist_coupling_columns(group.names, arms),
                               n, arm_dof, result.timing};
            const auto variants = local.propose(positions(group, source), target);
            if (variants.empty()) continue;
            const auto &controls = variants.front().controls;
            auto first = leg(source, Joints(controls.begin(), controls.begin() + n));
            if (!first.success) continue;
            auto at = source;
            for (int j = 0; j < n; ++j) at[group.names[j]] = first.trajectory.points.back().positions[j];
            auto last = leg(at, target);
            if (!last.success) continue;
            transit.trajectory = blend_trajectories({first.trajectory, last.trajectory}, group.names,
                                                    dynamic_limits(group.name), {false, false}).trajectory;
          }
          if (entering) {
            const double total = seconds(segment.points.back().time_from_start);
            std::reverse(segment.points.begin(), segment.points.end());
            for (auto &point : segment.points) {
              point.time_from_start = duration(total - seconds(point.time_from_start));
              for (auto &v : point.velocities) v = -v;
            }
            std::swap(segment, transit.trajectory);
          }
          auto path = blend_trajectories({segment, transit.trajectory}, group.names,
                                         dynamic_limits(group.name), {false, false})
                          .trajectory;
          try {
            validate(group.name, state, path, true, std::nullopt, true);
          } catch (const TrajectoryCandidateRejected &e) {
            RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"), "%s", e.what());
            continue;
          }
          result.success = true;
          result.message = "planning success";
          result.trajectory = std::move(path);
          result.timing.check_ms =
              std::max(0., elapsed_ms(began) - result.timing.ik_ms - result.timing.trajopt_ms);
          RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"), "OPT passage travel %.3f m",
                       delta.norm());
          return result;
        }
      } catch (const ContactPathFailure &e) {
        RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"), "%s", e.what());
      } catch (const TrajectoryCandidateRejected &e) {
        RCLCPP_DEBUG(rclcpp::get_logger("curobo_motion_planning_node"), "%s", e.what());
      }
    }
  }
  const bool preserve_departure = near_obstacle(group, state);
  ReturnSearch search{group, robot_, state, wrist_coupling_columns(group.names, arms), n, arm_dof,
                      result.timing};
  const auto arcs = search.propose(start, goal);
  const auto logger = rclcpp::get_logger("curobo_motion_planning_node");
  // When every paired seed is blocked on departure, try independent
  // arm motions before refining the same obstruction repeatedly. The
  // synchronized trajectory still has to pass the full two-arm checks.
  const bool can_split = paired && groups_.count("left_arm") && groups_.count("right_arm");
  const bool blocked_departure = std::all_of(arcs.begin(), arcs.end(),
      [](const Arc &arc) { return arc.hits.front() > 0; });
  const bool split_first = can_split && !preserve_departure && blocked_departure;
  const auto split = [&] {
    try_paired_opt(state, std::vector<double>(goal.begin(), goal.end()), {}, true, result, true);
  };
  if (split_first) split();
  const size_t limit = std::min<size_t>(3, arcs.size());
  // If every branch collides on departure, change the initial direction
  // before optimizing the long leg. Otherwise keep the cheaper probes first.
  for (size_t trial = 0; !result.success && limit && trial <= limit; ++trial) {
    const bool revisit = trial == limit;
    const auto &arc = arcs[revisit ? 0 : trial];
    if (revisit && !arc.blocked) break;
    const auto &q = arc.controls;
    const std::array<Joints, 4> points{start, Joints(q.begin(), q.begin() + n),
                                       Joints(q.begin() + n, q.end()), goal};
    std::vector<Joints> route;
    for (int i = 0; i < 3; ++i) {
      if (arc.hits[i]) {
        const bool steer_first = i == 0 && blocked_departure;
        auto detour = search.refine(points[i], points[i + 1], revisit ? !steer_first : steer_first);
        if (!detour.empty()) route.push_back(std::move(detour));
        else if (revisit || (trial + 1 < limit && arc.hits[i] > 2)) break;
      }
      route.push_back(points[i + 1]);
    }
    if (route.empty() || route.back() != goal) continue;
    if (!preserve_departure && (trial == 0 || revisit) && route.size() >= 3) {
      const auto seed = route_seed(start, route, group.seeds, group.horizon);
      auto path = solve(group, state, {goal}, 1, false, false, false,
                        CandidateValidation::MeshAlongPath, false, &seed);
      result.timing += path.timing;
      if (path.success) {
        path.timing = result.timing;
        result = std::move(path);
        break;
      }
    }
    JointMap at = state;
    std::vector<Trajectory> legs;
    const auto append = [&](const Joints &target, const Joints *guide = nullptr) {
      auto part = solve(group, at, {target}, 1, false, false, false,
                        CandidateValidation::ReturnSegment, false, guide);
      result.timing += part.timing;
      if (!part.success) return false;
      for (int j = 0; j < n; ++j) at[group.names[j]] = part.trajectory.points.back().positions[j];
      legs.push_back(std::move(part.trajectory));
      return true;
    };
    bool complete = true;
    for (size_t i = 0; i < route.size(); ++i) {
      const auto current = positions(group, at);
      // First remove redundant anchors. When the chord is obstructed, use
      // the next anchor as a spline seed so the optimizer can pass through.
      const bool can_merge = !preserve_departure || i > 0;
      for (size_t k = route.size() - 1; can_merge && k > i; --k) {
        std::vector<Joints> samples;
        for (int s = 1; s < 32; ++s) {
          auto &row = samples.emplace_back();
          for (int j = 0; j < n; ++j) row.push_back(current[j] + (route[k][j] - current[j]) * s / 32.F);
        }
        if (gpu_valid(group, samples)) { i = k; break; }
      }
      if (can_merge && i + 1 < route.size()) {
        auto seed = bent_seed(current, route[i], route[i + 1], group.seeds, group.horizon);
        if (!seed.empty() && append(route[i + 1], &seed)) { ++i; continue; }
      }
      if (append(route[i])) continue;
      const auto extra = search.refine(current, route[i]);
      if (extra.empty() || !append(extra) || !append(route[i])) { complete = false; break; }
    }
    if (!complete) continue;
    try {
      auto path = blend_trajectories(legs, group.names, dynamic_limits(group.name),
                                     std::vector<bool>(legs.size(), false)).trajectory;
      validate(group.name, state, path, true, std::nullopt, true);
      result.trajectory = std::move(path);
      result.success = true;
      result.message = "planning success";
      break;
    } catch (const TrajectoryCandidateRejected &error) {
      RCLCPP_DEBUG(logger, "Joint return rejected after blending: %s", error.what());
    }
  }
  if (!result.success && can_split && !split_first) split();
  const double ms = elapsed_ms(began);
  result.timing.check_ms = std::max(0., ms - result.timing.ik_ms - result.timing.trajopt_ms);
  RCLCPP_INFO(logger, "【OPT · 关节回程】%s ｜ 候选 %zu ｜ 子段求解 %d ｜ 通过 %d ｜ %.1f ms",
              group.name.c_str(), arcs.size(), result.timing.attempts, int(result.success), ms);
  return result;
}
}  // namespace curobo_ros_cpp
