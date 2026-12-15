// SPDX-License-Identifier: Apache-2.0
#include "../src/planning/prm/roadmap.hpp"
#include "../src/planning/prm/gripper_clearance.hpp"
#include <random>
#include <stdexcept>

using namespace curobo_ros_cpp;

int main() {
  PlannerSettings s;
  if (s.graph != "biprm") throw std::runtime_error("expected direct bidirectional PRM");
  if (!s.prm.refine || s.prm.trajopt_first || s.prm.rrt_rescue)
    throw std::runtime_error("expected C2, seeded refinement and no RRT");
  s.validate_graph();
  auto invalid = [](PlannerSettings bad) {
    try { bad.validate_graph(); } catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("accepted invalid graph settings");
  };
  auto bad = s;
  bad.prm.rrt_rescue = true;
  invalid(bad);
  bad = s;
  bad.graph = "opt_bi_prm";
  invalid(bad);
  bad = s;
  bad.prm.stages.clear();
  invalid(bad);
  bad = s;
  bad.prm.weights.resize(4);
  invalid(bad);
  s.iterations = 75;
  s.initial_check_interval = 25;
  for (int steps : {1, 25, 26, 50, 75, 100}) {
    s.prm.refine_iters = steps;
    if (s.refinement_rounds() != std::min(3, (steps + 24) / 25))
      throw std::runtime_error("incorrect refinement budget");
  }
  s.initial_check_interval = 0;
  if (s.refinement_rounds() != 1) throw std::runtime_error("zero check interval");

  const std::vector<std::vector<float>> path{{0,0}, {.05f,.02f}, {.2f,.3f}, {.5f,.2f}, {.7f,.1f}};
  const std::vector<std::string> names{"a", "b"};
  DynamicLimits limits{Eigen::Vector2d(2,2), Eigen::Vector2d(6,6), Eigen::Vector2d(50,50)};
  for (size_t n : {2,3,4,5}) {
    const auto out = curobo_ros_cpp::detail::blend_prm_path(
        {path.begin(), path.begin() + n}, names, limits, .04, 100.);
    if (out.points.empty()) throw std::runtime_error("missing C2 trajectory");
    validate_dynamics(out, names, limits);
    if (n == 2) {
      double last = 0.;
      for (const auto &p : out.points) {
        const double progress = p.positions[0] / path[1][0];
        if (progress < last - 1.e-8 || progress > 1.000001 ||
            std::abs(p.positions[1] - progress * path[1][1]) > 1.e-7)
          throw std::runtime_error("direct edge deviates from joint chord");
        last = progress;
      }
    }
    for (size_t j = 0; j < names.size(); ++j)
      if (std::abs(out.points.front().positions[j]) > 1e-8 ||
          std::abs(out.points.back().positions[j] - path[n-1][j]) > 1e-8 ||
          std::abs(out.points.back().velocities[j]) > 1e-8 ||
          std::abs(out.points.back().accelerations[j]) > 1e-8)
        throw std::runtime_error("C2 endpoints");
  }
  std::mt19937 rng(137);
  std::uniform_real_distribution<double> u(-1., 1.);
  std::vector<Point> cloud;
  for (int i = 0; i < 4096; ++i) cloud.emplace_back(u(rng), u(rng), u(rng));
  for (double pitch : {.01, .02, .04}) {
    const curobo_ros_cpp::detail::GripperClearance index(cloud, pitch);
    for (int i = 0; i < 256; ++i) {
      Eigen::Vector4d sphere(u(rng), u(rng), u(rng), .03 + u(rng)*.02);
      double best = .06;
      for (const auto &p : cloud) {
        const auto d = (sphere.head<3>() - p.cast<double>()).cwiseAbs().eval();
        best = std::min(best, (d.array() - pitch*.5).max(0.).matrix().norm() - sphere.w());
      }
      if (std::abs(index.gap(sphere, .06) - std::max(0., best)) > 1e-12)
        throw std::runtime_error("gripper clearance differs from exhaustive query");
    }
  }
}
