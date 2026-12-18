// SPDX-License-Identifier: Apache-2.0
#include "curobo_ros_cpp/detail/ik_branch.hpp"
#include "curobo_ros_cpp/trajectory.hpp"
#include "curobo_ros_cpp/wrist_coupling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace curobo_ros_cpp;

namespace {
constexpr double radians_per_degree = 0.0174532925199432957692;
using WristColumns = std::array<size_t, 2>;

struct ReplayResult {
  double minimum = std::numeric_limits<double>::infinity();
  size_t outside = 0;
  double first_outside_time = 0.;
  double worst_time = 0.;

  void record(double margin, double time) {
    if (margin < minimum) {
      minimum = margin;
      worst_time = time;
    }
    if (margin < -wrist_coupling_tolerance) {
      if (outside == 0) first_outside_time = time;
      ++outside;
    }
  }
};

WristColumns wrist_columns(const Trajectory &trajectory, std::string_view side) {
  const std::string prefix = side == "left_arm" ? "AR5-5_08L-W4C1C5-ZY2_joint_"
                                                : "AR5-5_08R-W4C1C5-ZY2_joint_";
  WristColumns result{};
  for (size_t i = 0; i < result.size(); ++i) {
    const auto found = std::find(trajectory.joint_names.begin(), trajectory.joint_names.end(),
                                 prefix + std::to_string(6 + i));
    if (found == trajectory.joint_names.end()) throw std::runtime_error("archive missing wrist axis");
    result[i] = found - trajectory.joint_names.begin();
  }
  return result;
}

ReplayResult check_knots(const Trajectory &trajectory, std::string_view side,
                         const WristColumns &columns) {
  ReplayResult result;
  for (const auto &point : trajectory.points)
    result.record(wrist_coupling_margin(side, point.positions.at(columns[0]),
                                         point.positions.at(columns[1])),
                  seconds(point.time_from_start));
  return result;
}

ReplayResult check_interpolation(const Trajectory &trajectory, std::string_view side,
                                 const WristColumns &columns) {
  ReplayResult result;
  TrajectorySampler sampler(trajectory);
  const double end = seconds(trajectory.points.back().time_from_start);
  const int count = std::max(2, static_cast<int>(std::ceil(end / .005)) + 1);
  for (int i = 0; i < count; ++i) {
    const double time = end * i / (count - 1);
    const auto &position = sampler.sample(time).position;
    result.record(wrist_coupling_margin(side, position[columns[0]], position[columns[1]]), time);
  }
  return result;
}

Trajectory load_archive(const std::string &path) {
  // The bridge writes JSON, which is also accepted by the existing yaml-cpp parser.
  const auto archive = YAML::LoadFile(path);
  Trajectory result;
  result.joint_names = archive["joint_names"].as<std::vector<std::string>>();
  for (const auto &source : archive["points"]) {
    auto &point = result.points.emplace_back();
    point.positions = source["positions"].as<std::vector<double>>();
    point.velocities = source["velocities"].as<std::vector<double>>();
    point.accelerations = source["accelerations"].as<std::vector<double>>();
    point.time_from_start = duration(source["t_s"].as<double>());
    if (point.positions.size() != result.joint_names.size())
      throw std::runtime_error("archive position width does not match joint names");
  }
  if (result.points.size() < 2) throw std::runtime_error("archive requires at least two points");
  return result;
}

void describe(std::string_view name, const ReplayResult &result) {
  std::cout << ' ' << name << " margin_deg=" << result.minimum / radians_per_degree
            << " worst_time_s=" << result.worst_time << " outside=" << result.outside;
  if (result.outside) std::cout << " first_outside_s=" << result.first_outside_time;
}

bool replay(const std::string &path) {
  const auto trajectory = load_archive(path);
  bool accepted = true;
  std::cout << std::fixed << std::setprecision(6) << path << " knots=" << trajectory.points.size() << '\n';
  for (const auto side : {"left_arm", "right_arm"}) {
    const auto columns = wrist_columns(trajectory, side);
    const auto knots = check_knots(trajectory, side, columns);
    const auto sampled = check_interpolation(trajectory, side, columns);
    std::cout << side;
    describe("knots", knots);
    describe("dense", sampled);
    std::cout << '\n';
    accepted = accepted && knots.outside == 0 && sampled.outside == 0;
  }
  return accepted;
}

void check_regressions() {
  const double j6 = -20. * radians_per_degree;
  const double low_j7 = -89. * radians_per_degree;
  if (wrist_coupling_margin("left_arm", j6, low_j7) >= -wrist_coupling_tolerance ||
      wrist_coupling_margin("right_arm", j6, low_j7) <= 0. ||
      wrist_coupling_margin("left_arm", j6, -low_j7) <= 0. ||
      wrist_coupling_margin("right_arm", j6, -low_j7) >= -wrist_coupling_tolerance)
    throw std::runtime_error("left/right wrist polygons must preserve their different corners");

  Trajectory overshoot;
  overshoot.joint_names = {"j6", "j7"};
  overshoot.points.resize(2);
  for (auto &point : overshoot.points) {
    point.positions = {-22. * radians_per_degree, low_j7};
    point.accelerations = {0., 0.};
  }
  overshoot.points.front().velocities = {-12. * radians_per_degree, 0.};
  overshoot.points.back().velocities = {12. * radians_per_degree, 0.};
  overshoot.points.back().time_from_start = duration(1.);
  if (check_knots(overshoot, "right_arm", {0, 1}).outside ||
      !check_interpolation(overshoot, "right_arm", {0, 1}).outside)
    throw std::runtime_error("coupling violation between valid knots must reject trajectory");

  const std::vector<std::string> joints{"j7", "j2", "j1", "j6", "j3", "j4", "j5"};
  const IkBranchMetric metric(joints, {{"left_arm", {"j1", "j2", "j3", "j4", "j5", "j6", "j7"}}});
  const std::vector<float> start(joints.size(), 0.F);
  auto bend_shoulder = start, bend_wrist = start;
  bend_shoulder[2] = .6F;  // J1.
  bend_wrist[0] = 1.F;     // J7.
  if (metric.score(start, bend_shoulder) <= metric.score(start, bend_wrist) ||
      metric.proximal_span(start, bend_shoulder) < .59 ||
      metric.proximal_span(start, bend_wrist) != 0.)
    throw std::runtime_error("IK rank must resolve shoulder and elbow axes by name");

  auto near_edge = start;
  near_edge[0] = static_cast<float>(89. * radians_per_degree);
  if (metric.score(near_edge, start) >= metric.score(near_edge, near_edge) +
           .5 * std::pow(near_edge[0], 2))
    throw std::runtime_error("IK rank must penalize the near-edge wrist margin");

  const std::vector<float> lower(joints.size(), -.07F), upper(joints.size(), .1F);
  const auto seeds = make_local_ik_seeds(start, lower, upper, 32);
  if (seeds.size() != start.size() * 32 ||
      !std::equal(start.begin(), start.end(), seeds.begin()) ||
      std::any_of(seeds.begin(), seeds.end(), [](float v) { return v < -.07F || v > .1F; }))
    throw std::runtime_error("local IK seeds must anchor the current joints and obey position limits");
}
}  // namespace

int main(int argc, char **argv) {
  try {
    check_regressions();
    if (argc == 3 && std::string_view(argv[1]) == "--inspect") return replay(argv[2]) ? 0 : 1;
    if (argc == 3) {
      if (replay(argv[1])) throw std::runtime_error("11:15 archive must be rejected");
      if (!replay(argv[2])) throw std::runtime_error("11:26 archive must be within the hardware boundary");
    } else if (argc != 1) {
      throw std::invalid_argument("usage: validate_wrist_coupling [rejected_archive accepted_archive | --inspect trajectory]");
    }
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
