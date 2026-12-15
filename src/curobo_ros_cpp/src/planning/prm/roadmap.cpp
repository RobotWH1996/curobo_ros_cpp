// SPDX-License-Identifier: Apache-2.0
// 图搜索调度。默认模式只执行双向搜索和候选验收。
#include "roadmap.hpp"
#include <algorithm>
#include <cmath>

namespace curobo_ros_cpp {

PlanResult NativePlanner::plan_prm(
    Group &group, const JointMap &state, const std::vector<float> &goal, bool mesh_along_path,
    const std::vector<std::vector<std::vector<float>>> &salvaged_rrt_paths) {
  Roadmap search(*this, group, state, goal, mesh_along_path);
  return search.run(salvaged_rrt_paths);
}

NativePlanner::Roadmap::Roadmap(NativePlanner &planner, Group &group, const JointMap &state,
                                 const Row &goal, bool mesh_along_path)
    : planner(planner), group(group), state(state), goal(goal), mesh_along_path(mesh_along_path),
      staged(planner.settings.graph == "biprm" || planner.settings.graph == "opt_biprm"),
      start(planner.positions(group, state)),
      plan_start(start), plan_start_state(state) {}

PlanResult NativePlanner::Roadmap::run(const std::vector<Path> &salvaged_rrt_paths) {
  if (!prepare_endpoints()) return std::move(result);
  limits = planner.dynamic_limits(group.name);
  auto effective_rrt_paths = salvaged_rrt_paths;
  if (used_start_escape && !staged && try_escape_optimization(effective_rrt_paths))
    return std::move(result);

  JointMap goal_state = state;
  for (int j = 0; j < group.dof; ++j) goal_state[group.names[j]] = goal[j];
  const bool direct = planner.settings.graph == "biprm";
  const auto fk_start = direct ? Poses{} : planner.robot_.forward(plan_start_state);
  const auto fk_goal = planner.robot_.forward(goal_state);
  if (!direct && try_cartesian_corridor(fk_start, fk_goal)) return std::move(result);

  const bool dual = group.dof == 14 && group.tools == 2 && (!used_start_escape || staged);
  // 单臂导出也可能带两个工具系，活动关节仍只有 7 个。
  const bool single = staged && group.dof == 7 &&
      (group.tools == 1 || (group.tools == 2 &&
       (group.name == "left_arm" || group.name == "right_arm")));
  if ((dual || single) && try_bidirectional(fk_goal)) return std::move(result);

  if (staged) {
    result.message = direct ? "双向 PRM 未找到通过验收的路径" : "直线走廊与双向 PRM 未找到可执行路径";
    result.timing.graph_ms = elapsed_ms(roadmap_started);
  } else {
    legacy_search(fk_start, fk_goal, effective_rrt_paths);
  }
  return std::move(result);
}

}  // namespace curobo_ros_cpp
