// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "curobo_ros_cpp/detail/payload_spheres.hpp"
#include "curobo_ros_cpp/detail/contact_axis.hpp"
#include "curobo_ros_cpp/native_planner.hpp"

namespace {
class Fixture {
 public:
  Fixture() {
    std::string pattern = (std::filesystem::temp_directory_path() / "curobo-world-XXXXXX").string();
    const auto directory = ::mkdtemp(pattern.data());
    if (!directory) throw std::runtime_error("cannot create temporary world fixture");
    directory_ = directory;
  }
  ~Fixture() {
    std::error_code ignored;
    std::filesystem::remove_all(directory_, ignored);
  }
  std::string write(const std::string &name, const char *text) const {
    const auto path = directory_ / name;
    std::ofstream stream(path);
    stream << text;
    stream.close();
    if (!stream) throw std::runtime_error("cannot write world fixture");
    return path.string();
  }
  std::string directory() const { return directory_.string(); }

 private:
  std::filesystem::path directory_;
};

template <typename Operation>
void expect_failure(Operation operation, const std::string &reason) {
  try {
    operation();
  } catch (const std::exception &error) {
    if (std::string(error.what()).find(reason) != std::string::npos) return;
    throw;
  }
  throw std::runtime_error("expected world validation failure: " + reason);
}

void validate_payload_sphere_cover() {
  const Eigen::Vector3d size(.205217, .222, .0581);
  for (const int capacity : {1, 4, 27}) {
    const auto spheres = curobo_ros_cpp::detail::cover_payload_box(size, capacity);
    if (spheres.empty() || spheres.size() > static_cast<size_t>(capacity))
      throw std::runtime_error("payload sphere cover exceeds its slot count");
    if (capacity == 27) {
      if (spheres.size() != 25)
        throw std::runtime_error("v2 plate should use a 5x5x1 payload sphere layout");
      for (const auto &sphere : spheres)
        if (sphere.center[2] != 0.F || sphere.radius > .043)
          throw std::runtime_error("v2 plate payload sphere cover exceeds its thickness budget");
    }
    for (int x = 0; x <= 10; ++x)
      for (int y = 0; y <= 10; ++y)
        for (const double z : {-.5, 0., .5}) {
          const Eigen::Vector3d point((x / 10. - .5) * size.x(), (y / 10. - .5) * size.y(),
                                      z * size.z());
          const auto covers_point = [&](const auto &sphere) {
            const Eigen::Vector3d center(sphere.center[0], sphere.center[1], sphere.center[2]);
            return (point - center).norm() + .001 <= sphere.radius + 1e-9;
          };
          if (std::none_of(spheres.begin(), spheres.end(), covers_point))
            throw std::runtime_error("payload sphere cover lost a box surface or padding");
        }
  }
  expect_failure([&] { curobo_ros_cpp::detail::cover_payload_box(size, 0); }, "no attachment sphere slots");
}
}  // namespace

int main() {
  using namespace curobo_ros_cpp;
  try {
    validate_payload_sphere_cover();
    const ToolPoses at{{"a", Transform::Identity()}, {"b", Transform::Identity()}};
    auto target = at;
    target.at("a").translation().x() = .12;
    target.at("a").linear() = Eigen::AngleAxisd(.4, Eigen::Vector3d::UnitY()).toRotationMatrix();
    target.at("b").translation().z() = .08;
    const auto shortened = contact_axis_target(at, target, .65);
    for (size_t i = 0; i < release_scales.size(); ++i) {
      if ((i && release_scales[i] >= release_scales[i-1]) ||
          (i%2 == 0 && release_scales[i] != contact_scales[i/2]))
        throw std::runtime_error("release search changed original order or exceeded requested stroke");
    }
    const auto intermediate = contact_axis_target(at, target, release_scales.at(1));
    if (std::abs(intermediate.at("a").translation().x() - .108) > 1e-9 ||
        std::abs(intermediate.at("b").translation().z() - .072) > 1e-9)
      throw std::runtime_error("both arms must use the same intermediate fraction");
    if (!shortened.at("a").translation().isApprox(Eigen::Vector3d(.078, 0., 0.)) ||
        !shortened.at("b").translation().isApprox(Eigen::Vector3d(0., 0., .052)) ||
        !shortened.at("a").linear().isApprox(Eigen::AngleAxisd(.26, Eigen::Vector3d::UnitY()).toRotationMatrix()) ||
        !contact_axis_target(at, target, .50).empty())
      throw std::runtime_error("contact strokes must scale together and respect minimum separation");
    target.at("a").translation().x() = .02;
    if (!contact_axis_target(at, target, 1.).at("a").matrix().isApprox(target.at("a").matrix()))
      throw std::runtime_error("the requested stroke must remain unchanged");
    const std::vector<Point> single_voxel{Point(.25f, .25f, .25f)};
    const auto mesh = voxel_mesh(single_voxel, .25);
    const auto voxel_center = voxel_centers(single_voxel, .25).front();
    if (mesh.vertices.size() != 8 || mesh.triangles.size() != 12)
      throw std::runtime_error("one occupied voxel must have a closed box surface");
    const auto vertex = [&](int index) {
      const auto &p = mesh.vertices.at(index);
      return Eigen::Vector3d(p[0], p[1], p[2]);
    };
    for (const auto &triangle : mesh.triangles) {
      const auto a = vertex(triangle[0]);
      const auto b = vertex(triangle[1]);
      const auto c = vertex(triangle[2]);
      if ((b - a).cross(c - a).dot(a - voxel_center) <= 0.)
        throw std::runtime_error("voxel mesh triangle normals must point outward");
    }

    const Fixture fixture;
    const auto urdf = fixture.write("robot.urdf", "<robot name='fixture'><link name='base'/></robot>");
    const auto robot = fixture.write("robot.yml",
        "robot_cfg: {kinematics: {base_link: base, cspace: {joint_names: [], "
        "default_joint_position: []}, lock_joints: {}}}\n");
    const auto profile = fixture.write("profile.yml",
        "robot_id: fixture\nleft_joints: []\nright_joints: []\nee_links: {}\n"
        "gripper_joints: {}\ngripper_controllers: {}\ncamera_optical_frame: base\n"
        "camera_parent_frame: base\nfcl_self_collision: policy.yml\npayload_link: unused\n"
        "jaw_links: []\ngripper_base_link: unused\n");
    fixture.write("policy.yml", "self_collision_ignore: {}\n");
    fixture.write("geometry.yaml", "meshes: []\n");
    RobotModel model(urdf, robot, profile, fixture.directory(), fixture.directory());
    PlannerSettings invalid;
    invalid.graph = "unknown";
    expect_failure([&] { NativePlanner rejected(model, fixture.directory(), invalid); },
                   "trajopt_graph_planner");
    NativePlanner planner(model, fixture.directory(), {});
    const std::vector<Point> points{Point(.2f, .1f, .3f)};
    const Eigen::Vector3d center = Eigen::Vector3d::Zero();
    const Eigen::Vector3d dimensions = Eigen::Vector3d::Constant(2.);
    planner.set_world(points, .1, "voxel", center, dimensions);
    const auto valid_generation = planner.world_generation();
    for (int i = 0; i < 2; ++i)
      expect_failure([&] { planner.set_world(points, .01, "voxel", center, dimensions); },
                     "exceeds voxel capacity");
    if (planner.world_state().pitch != .1 || planner.world_generation() != valid_generation + 2)
      throw std::runtime_error("failed world replaced committed input or did not invalidate cache");
    expect_failure([&] { planner.synchronize("left_arm", {}); }, "requires successful rebuild");
    planner.set_world(points, .1, "voxel", center, dimensions);
    if (planner.world_generation() != valid_generation + 3)
      throw std::runtime_error("identical valid input did not rebuild an invalid scene");

    const auto bad_scene = fixture.write("bad_scene.yml",
        "cuboid: {invalid: {dims: [-1, 1, 1], pose: [0, 0, 0, 1, 0, 0, 0]}}\n");
    expect_failure([&] { planner.load_static_scene(bad_scene); }, "cuboid dimensions");
    expect_failure([&] { planner.synchronize("left_arm", {}); }, "requires successful rebuild");
    // A failed GPU update must also roll back the candidate static metadata.
    planner.set_world(points, .1, "voxel", center, dimensions);
    const std::vector<Point> mesh_points{Point(.25f, .25f, .25f), Point(.55f, .55f, .55f)};
    planner.set_world(mesh_points, .25, "mesh", center, dimensions);
    const auto mesh_generation = planner.world_generation();
    const std::vector<Point> same_mesh{Point(.56f, .56f, .56f), mesh_points.front()};
    planner.set_world(same_mesh, .25, "mesh", center, dimensions);
    if (planner.world_generation() != mesh_generation ||
        planner.world_state().points.front() != same_mesh.front())
      throw std::runtime_error("unchanged mesh occupancy rebuilt or failed to retain the latest points");
    planner.set_world({same_mesh.front(), Point(.26f, .25f, .25f)}, .25, "mesh", center, dimensions);
    if (planner.world_generation() != mesh_generation + 1)
      throw std::runtime_error("moving mesh origin did not rebuild the scene");

    const auto pair_urdf = fixture.write("pair.urdf",
        "<robot name='pair'><link name='base'/><link name='left'/><link name='right'/>"
        "<joint name='slide' type='prismatic'><parent link='base'/><child link='left'/>"
        "<axis xyz='1 0 0'/><limit lower='-2' upper='2' effort='1' velocity='1'/>"
        "</joint><joint name='fixed' type='fixed'><parent link='base'/><child link='right'/>"
        "</joint></robot>");
    const auto pair_profile = fixture.write("pair.yml",
        "robot_id: pair\nleft_joints: [slide]\nright_joints: []\n"
        "ee_links: {left_arm: left, right_arm: right}\n"
        "gripper_joints: {}\ngripper_controllers: {}\ncamera_optical_frame: base\n"
        "camera_parent_frame: base\nfcl_self_collision: policy.yml\npayload_link: unused\n"
        "jaw_links: []\ngripper_base_link: unused\n");
    RobotModel pair(pair_urdf, robot, pair_profile, fixture.directory(), fixture.directory());
    const Payloads boxes{{"left_arm", Eigen::Vector3d::Constant(.1)},
                         {"right_arm", Eigen::Vector3d::Constant(.1)}};
    std::vector<double> samples(64, .5);
    if (pair.check_batch({}, {"slide"}, samples, "both_arms", false, false, boxes))
      throw std::runtime_error("batch FCL rejected separated payloads");
    std::fill(samples.begin() + 17, samples.end(), .05);
    const auto sequential = pair.check({{"slide", .05}}, "both_arms", false, false, boxes);
    const auto parallel = pair.check_batch({}, {"slide"}, samples, "both_arms", false, false, boxes);
    if (!sequential || !parallel || parallel->sample_index != 17 ||
        sequential->message() != parallel->collision.message())
      throw std::runtime_error("parallel FCL differed from serial payload validation");
    // A lever contact can ignore the sensed object but must not pass through the frame.
    pair.set_environment({{.5, -.10, -.10}, {.5, .10, -.10}, {.5, 0., .10}},
                         {fcl::Triangle(0, 1, 2)}, {{.8, 0., 0.}}, .02);
    const auto fixed = pair.check_batch({}, {"slide"}, {.8, .5}, "both_arms", false, false,
                                        boxes, {}, true);
    const auto all = pair.check_batch({}, {"slide"}, {.8, .5}, "both_arms", true, false, boxes);
    if (!fixed || fixed->sample_index != 1 || !all || all->sample_index != 0 ||
        pair.check_batch({}, {"slide"}, {.8, .5}, "both_arms", false, false, boxes))
      throw std::runtime_error("static-only contact check confused fixed geometry and pointcloud");
    // 5 mm is a test value only. A 3 mm external gap must fail while
    // identical clearance between the payloads remains acceptable.
    RobotModel padded(pair_urdf, robot, pair_profile, fixture.directory(), fixture.directory(),
                      std::nullopt, .005);
    expect_failure([&] {
      RobotModel invalid(pair_urdf, robot, pair_profile, fixture.directory(), fixture.directory(),
                         std::nullopt, -.001);
    }, "environment_clearance_m");
    if (padded.check({{"slide", .103}}, "both_arms", true, false, boxes))
      throw std::runtime_error("environment clearance leaked into self collision");
    for (bool pointcloud : {false, true}) {
      for (RobotModel *model : {&pair, &padded}) {
        if (pointcloud)
          model->set_environment({}, {}, {{.51, 0., 0.}}, .02);
        else
          model->set_environment({{.5, -.10, -.10}, {.5, .10, -.10}, {.5, 0., .10}},
                                 {fcl::Triangle(0, 1, 2)});
        const auto serial = model->check({{"slide", .447}}, "both_arms", true, false, boxes);
        const auto batch = model->check_batch({}, {"slide"}, {.44, .447, .448}, "both_arms", true, false, boxes);
        const bool reject = model == &padded;
        if (bool(serial) != reject || bool(batch) != reject || (batch && batch->sample_index != 1) ||
            model->check({{"slide", .447}}, "both_arms", false, false, boxes))
          throw std::runtime_error("mesh or voxel environment clearance is inconsistent");
        std::vector<double> sweep;
        for (int i = 0; i < 96; ++i) sweep.push_back(.44 + i * .00009);
        const auto first = model->check_batch({}, {"slide"}, sweep, "both_arms", true, false, boxes);
        if (bool(first) != reject || (first && first->sample_index != 56))
          throw std::runtime_error("batch clearance failed to preserve the first rejected sample");
        std::vector<std::optional<Collision>> hits;
        const std::vector<double> independent{.44, .447, .448, .44, .447, .44};
        const auto hit = model->check_batch({}, {"slide"}, independent, "both_arms",
                                            true, false, boxes, {}, false, &hits);
        if (hits.size() != independent.size() || bool(hit) != reject || (hit && hit->sample_index != 1))
          throw std::runtime_error("independent screening changed first rejection");
        for (size_t i = 0; i < hits.size(); ++i) {
          const auto ref = model->check({{"slide", independent[i]}}, "both_arms", true, false, boxes);
          if (bool(hits[i]) != bool(ref) || (ref && hits[i]->message() != ref->message()))
            throw std::runtime_error("independent screening differs from serial FCL");
        }
      }
    }
    std::cout << "World rebuild failure, recovery and occupancy reuse validation passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
