# C++ 源码导航

从 [main.cpp](main.cpp) 启动 ROS 节点。对外接口声明在 [node.hpp](../include/curobo_ros_cpp/node.hpp)，规划库声明在 [native_planner.hpp](../include/curobo_ros_cpp/native_planner.hpp)。调试参数见 [debug.yaml](../config/debug.yaml)，部署参数见 [deploy.yaml](../config/deploy.yaml)。

## 常改的地方

| 想做什么 | 先看哪里 |
|---|---|
| 单臂抓取 `/pick`，含 `stop_at_pick` | [single_pick.cpp](tasks/single_pick.cpp) |
| 双臂同步抓取 `/dual_pick` | [dual_pick.cpp](tasks/dual_pick.cpp) |
| 单臂放置 `/place` | [single_place.cpp](tasks/single_place.cpp) |
| 双臂同步放置 `/dual_place` | [dual_place.cpp](tasks/dual_place.cpp) |
| 单臂请求校验、点云准备、提交和持物登记 | [single_arm_task.cpp](tasks/single_arm_task.cpp) 的 `manipulate` |
| 单臂接近、插补、夹爪时序与轨迹验收 | [single_arm_motion.cpp](tasks/single_arm_motion.cpp) |
| 定位开关扳手、圆弧插补 | [lever_motion.cpp](tasks/lever_motion.cpp) → [cartesian_interpolation.cpp](planning/cartesian_interpolation.cpp) |
| 调整 TrajOpt、双向 PRM、RRT 的调用顺序 | [trajopt_pipeline.cpp](planning/trajopt_pipeline.cpp) 的 `solve` |
| 改窄通道直线走廊、双向扩展或平滑 | [roadmap.cpp](planning/prm/roadmap.cpp) 的 `Roadmap::run` |
| 排查点云等待、过期、TF 和关节时间对齐 | [pointcloud_updates.cpp](ros/pointcloud_updates.cpp) |
| 排查本体过滤、点云网格和 GPU 场景 | [pointcloud_filter.cpp](scene/pointcloud_filter.cpp) → [robot_self_filter.cpp](scene/robot_self_filter.cpp) → [voxel_geometry.cpp](scene/voxel_geometry.cpp) → [gpu_collision_world.cpp](scene/gpu_collision_world.cpp) |
| 核对 GPU 碰撞拒绝与 FCL 结果 | [trajectory_validation.cpp](planning/trajectory_validation.cpp) 和 [fcl_collision.cpp](scene/fcl_collision.cpp) |
| 查 RViz 有轨迹、控制器没动作 | [trajectory_visualization.cpp](ros/trajectory_visualization.cpp)、[pick_place_support.hpp](tasks/pick_place_support.hpp) 和 [trajectory_executor.cpp](execution/trajectory_executor.cpp) |
| 改 MPC 跟随周期、绕障与预测 | [target_tracking.cpp](mpc/target_tracking.cpp) → [tracking_guidance.cpp](mpc/tracking_guidance.cpp)、[obstacle_detour.cpp](mpc/obstacle_detour.cpp)、[prediction_solver.cpp](mpc/prediction_solver.cpp) |

## 从双臂抓取看调用关系

1. [planning_node.cpp](ros/planning_node.cpp) 读取参数并初始化。[topics.cpp](ros/topics.cpp) 注册订阅与发布器，[robot_feedback.cpp](ros/robot_feedback.cpp) 读取关节反馈并转换目标位姿。
2. [action_dispatch.cpp](ros/action_dispatch.cpp) 接收 `/dual_pick`，调度 [dual_pick.cpp](tasks/dual_pick.cpp)。若从关节、位姿或 IK 服务进入，入口在 [planning_services.cpp](ros/planning_services.cpp)。
3. [motion_requests.cpp](planning/motion_requests.cpp) 转换目标，[kinematics.cpp](planning/kinematics.cpp) 提供 FK、雅可比和 IK，[trajopt_pipeline.cpp](planning/trajopt_pipeline.cpp) 组织候选目标、优化尝试和回退。接近与接触段见 [contact_approach.cpp](planning/contact_approach.cpp) 和 [cartesian_interpolation.cpp](planning/cartesian_interpolation.cpp)。
4. [sampling_and_assembly.cpp](trajectory/sampling_and_assembly.cpp) 采样、拼接并叠加夹爪动作，[dynamics_and_blending.cpp](trajectory/dynamics_and_blending.cpp) 检查动态限位、缩放时间并平滑路段。任务按各阶段规则调用 [trajectory_validation.cpp](planning/trajectory_validation.cpp) 验收。
5. 任务根据请求和运行参数返回轨迹、发布轨迹块或下发控制器。[held_payload_storage.cpp](tasks/held_payload_storage.cpp) 保存和恢复持物数据。

## 图搜索与求解器

默认 `biprm` 拿到合格关节目标后直接进入 [roadmap.cpp](planning/prm/roadmap.cpp)。每次请求独立创建 [Roadmap](planning/prm/roadmap.hpp)，本次搜索结束即释放临时采样和路径。

- [start_escape.cpp](planning/prm/start_escape.cpp) 检查起终点和起点脱困条件。
- [cartesian_corridor.cpp](planning/prm/cartesian_corridor.cpp) 仅供旧模式尝试直线走廊和批量 IK。
- [bidirectional_search.cpp](planning/prm/bidirectional_search.cpp) 先检查关节空间直连边，需要采样时先筛掉中间采样点已碰撞的根节点连边，再按代价从低到高分批粗筛连接边。首批最多检查候选目标数的 4 倍，后续逐批翻倍，单批不超过 prm_batch。日志 screened 显示每轮实际粗筛边数与该轮可用边数。[edge_checks.cpp](planning/prm/edge_checks.cpp) 做批量构型检查、稠密边验证与路径缩短。[path_smoothing.cpp](planning/prm/path_smoothing.cpp) 生成和验收平滑轨迹。
- 默认模式只使用双向 PRM 和已找到的候选精修，验收失败时直接返回本轮错误。[legacy_search.cpp](planning/prm/legacy_search.cpp) 仅保留旧配置需要的搜索路径。
- [solver_runtime.cpp](planning/solver_runtime.cpp) 加载求解器和规划组，[solver_buffers.cpp](planning/solver_buffers.cpp) 绑定缓冲、预热并读回轨迹，[planner_diagnostics.cpp](planning/planner_diagnostics.cpp) 整理失败原因。[robot_model.cpp](scene/robot_model.cpp) 加载 URDF、连杆网格和 CPU 运动学。

## 构建边界

[包内 CMakeLists.txt](../CMakeLists.txt) 显式列出源码。`curobo_planning` 包含规划、场景、轨迹和 MPC 预测求解器。`curobo_ros_node` 包含 ROS 接口、任务、执行器和 MPC 跟随控制。新增实现文件时按目标登记。这里的局部头文件只供实现使用。
