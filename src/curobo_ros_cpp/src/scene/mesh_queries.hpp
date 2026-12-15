// SPDX-License-Identifier: Apache-2.0
// 构造 FCL 三角网格和查询物体相交。
#pragma once
#include "curobo_ros_cpp/robot_model.hpp"

namespace curobo_ros_cpp {

namespace detail {
// 单点和批量检查对携物使用相同的接触连杆集合。
std::set<std::string> payload_contact_links(const RobotProfile &profile, const std::string &group);

inline std::shared_ptr<fcl::BVHModel<fcl::OBBRSSd>> make_model(
    const std::vector<Eigen::Vector3d> &vertices, const std::vector<fcl::Triangle> &faces) {
  if (vertices.empty() || faces.empty()) throw std::invalid_argument("empty collision mesh");
  auto model = std::make_shared<fcl::BVHModel<fcl::OBBRSSd>>();
  model->beginModel(static_cast<int>(faces.size()), static_cast<int>(vertices.size()));
  model->addSubModel(vertices, faces);
  model->endModel();
  return model;
}

inline bool intersects(fcl::CollisionObjectd &first, fcl::CollisionObjectd &second) {
  fcl::CollisionResultd result;
  return fcl::collide(&first, &second, fcl::CollisionRequestd(), result) > 0;
}
}  // namespace detail

}  // namespace curobo_ros_cpp
