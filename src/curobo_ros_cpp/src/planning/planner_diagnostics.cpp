// SPDX-License-Identifier: Apache-2.0
// 格式化 TimeOpt 容量、候选轨迹和 RRT 搜索失败信息。
#include "planner_diagnostics.hpp"
#include <iomanip>
#include <sstream>

namespace curobo_ros_cpp {

std::string timeopt_capacity_note(const curobo::robot::TimeOptCapacityDiagnostics &diagnostics) {
  if (diagnostics.overflow_seeds == 0) return {};
  std::ostringstream note;
  note << " 附加诊断：TimeOpt 有 " << diagnostics.overflow_seeds
       << " 个候选超过稠密缓冲容量（容量 " << diagnostics.capacity
       << " 点，最多需要 " << diagnostics.max_required_samples
       << " 点，最长内部时长 " << std::fixed << std::setprecision(2)
       << diagnostics.max_duration_sec << " s）。";
  return note.str();
}

std::string timeopt_candidate_note(
    const std::vector<curobo::robot::TimeOptCandidateDiagnostics> &candidates) {
  using namespace curobo::robot;
  const std::array<std::pair<uint32_t, const char *>, 10> reasons{{
      {TIMEOPT_DENSE_WORLD, "环境碰撞"}, {TIMEOPT_DENSE_SELF, "自碰撞"},
      {TIMEOPT_DENSE_POSITION, "关节位置越限"}, {TIMEOPT_DENSE_VELOCITY, "关节速度越限"},
      {TIMEOPT_DENSE_ACCELERATION, "关节加速度越限"}, {TIMEOPT_DENSE_JERK, "关节加加速度越限"},
      {TIMEOPT_DENSE_EFFORT, "关节力矩越限"}, {TIMEOPT_DENSE_TOOL_PATH, "工具路径偏差越限"},
      {TIMEOPT_DENSE_NONFINITE, "数值非有限"}, {TIMEOPT_DENSE_COLLISION_LIMIT, "碰撞代价总和越限"},
  }};
  std::ostringstream note;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const auto &candidate = candidates[i];
    if (!candidate.active) continue;
    note << " ｜ 候选 " << i + 1 << " 位姿=" << (candidate.pose_valid ? "通过" : "拒绝")
         << " TimeOpt=" << (candidate.timeopt_valid ? "通过" : "拒绝")
         << " 采样点=" << candidate.samples << " 时长=" << candidate.duration_sec << " s";
    if (candidate.samples <= 0) {
      note << " 稠密验收=无有效采样";
      continue;
    }
    if (candidate.dense_reasons == 0) {
      note << " 稠密验收=通过";
      continue;
    }
    note << " 稠密验收=拒绝";
    for (const auto &[flag, label] : reasons)
      if (candidate.dense_reasons & flag) note << ' ' << label;
  }
  return note.str();
}

std::string rrt_failure(const curobo::robot::RrtDiagnostics &stats) {
  if (stats.requested_pairs == 0) return "RRT 没有可检查的起点和目标，未开始搜索。";
  if (stats.valid_pairs == 0) {
    const bool start_rejected = stats.invalid_starts == stats.requested_pairs;
    const bool goal_rejected = stats.invalid_goals == stats.requested_pairs;
    if (start_rejected && goal_rejected)
      return "RRT 起点和目标检查均失败，未开始搜索。";
    if (start_rejected) return "RRT 起点检查失败，未开始搜索。";
    if (goal_rejected) return "RRT 目标检查失败，未开始搜索。";
    return "RRT 没有找到一组同时通过检查的起点和目标，未开始搜索。";
  }
  if (stats.paths_found > 0) return "RRT 找到了路径，但后续优化未能生成可执行轨迹。";
  const auto iterations = "RRT 搜索了 " + std::to_string(stats.iterations) + " 轮";
  return iterations + (stats.trees_connected ? "，找到了连接，但路径未通过检查。"
                                             : "，没能找到从起点到目标的路径。");
}

}  // namespace curobo_ros_cpp
