// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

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
}  // namespace

int main() {
  using namespace curobo_ros_cpp;
  try {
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
    // 同槽先遇到本体、再遇到环境，应保留第一个环境点；保护标签与普通点独立。
    const double vertices[] = {.25, -1., 0., .25, 1., 0., .25, 0., 2.};
    const int32_t faces[] = {0, 1, 2};
    std::ofstream(fixture.directory() + "/vertices", std::ios::binary)
        .write(reinterpret_cast<const char *>(vertices), sizeof(vertices));
    std::ofstream(fixture.directory() + "/faces", std::ios::binary)
        .write(reinterpret_cast<const char *>(faces), sizeof(faces));
    fixture.write("geometry.yaml",
                  "meshes: [{link: left, watertight: false, vertices: vertices, faces: faces, "
                  "vertex_count: 3, face_count: 1}]\n");
    RobotModel surface(pair_urdf, robot, pair_profile, fixture.directory(), fixture.directory());
    sensor_msgs::msg::PointCloud2 cloud;
    using Field = sensor_msgs::msg::PointField;
    for (const std::string name : {"x", "y", "z", "label"}) {
      Field field;
      field.name = name;
      field.datatype = name == "label" ? Field::UINT8 : Field::FLOAT32;
      field.count = 1;
      field.offset = 4 * cloud.fields.size();
      cloud.fields.push_back(field);
    }
    cloud.height = 1;
    cloud.width = 6;
    cloud.point_step = 16;
    cloud.row_step = cloud.width * cloud.point_step;
    cloud.data.resize(cloud.row_step);
    const Point first(.25f, 0, .5f), env(.45f, 0, .5f), other(.6f, 0, .5f), self(.25f, -.1f, .5f);
    const std::vector<Point> raw{first, env, other, first, self, self};
    for (size_t i = 0; i < raw.size(); ++i)
      std::memcpy(cloud.data.data() + 16 * i, raw[i].data(), 3 * sizeof(float));
    cloud.data[3 * 16 + 12] = 1;
    PointCloudSettings settings;
    settings.pitch = 1.;
    const auto filtered = prepare_cloud(cloud, Transform::Identity(), settings, surface,
                                        {{"slide", 0.}}, "left_arm");
    if (filtered.mesh_filter_timed_out || filtered.points != std::vector<Point>{env, first} ||
        filtered.removed != std::vector<Point>{self})
      throw std::runtime_error("incorrect environment, protected or self-only voxel representative");
    settings.max_points = 2;
    const auto limited = prepare_cloud(cloud, Transform::Identity(), settings, surface,
                                       {{"slide", 0.}}, "left_arm");
    if (limited.points != filtered.points || limited.removed != filtered.removed)
      throw std::runtime_error("self-only voxel consumed environment quota");
    std::vector<Eigen::Vector3d> centers;
    voxel_mesh(raw, .02, &centers);
    if (centers != voxel_centers(raw, .02)) throw std::runtime_error("voxel centers differ");
    voxel_mesh({}, .02, &centers);
    if (!centers.empty()) throw std::runtime_error("stale voxel centers");
    // 三个共线的网格顶点不能构成表面，不能把附近的环境点滤掉。
    const double line[] = {.25, 0., .5, .25, .01, .5, .25, .02, .5};
    std::ofstream(fixture.directory() + "/vertices", std::ios::binary)
        .write(reinterpret_cast<const char *>(line), sizeof(line));
    RobotModel degenerate(pair_urdf, robot, pair_profile, fixture.directory(), fixture.directory());
    bool timeout = false;
    if (degenerate.self_mask({first}, {{"slide", 0.}}, "left_arm", .05, 0., timeout).at(0))
      throw std::runtime_error("zero area face erased environment point");
    std::cout << "World rebuild failure, recovery and occupancy reuse validation passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
