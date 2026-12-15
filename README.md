# curobo_ros_cpp

ROS 2 Humble 的 C++ 规划节点。运行时只加载已经导出的 CUDA 内核和几何，用 cuRobo C++/CUDA runtime 做逆解、轨迹优化和 MPC。Python、cuRobo 源码和虚拟环境留在导出机上，目标机携带 `install` 和 `artifacts` 即可。

导出的 CUDA 内核必须和目标 GPU 架构一致，运行时需要 CUDA 12。换 GPU 架构、机器人、控制点数或内部插值后要重新导出。

## 目录

```text
curobo_ros_cpp/
├── src/curobo_ros_interfaces/          # 与 Python 工程共用的消息、服务、Action
│   ├── srv/  PlanJointGoal PlanPoseGoal ComputeIK
│   ├── action/  Pick Place DualPick DualPlace PickPlace CloseLever FollowMpc
│   └── msg/  PickTask PlaceTask MotionWaypoint MpcTarget MpcPlan
├── src/curobo_ros_cpp/
│   ├── include/curobo_ros_cpp/          # 安装给调用方的声明
│   │   └── detail/                     # 包内实现头文件，不随安装分发
│   ├── src/                            # 实现，详见 src/README.md
│   │   ├── main.cpp                    # 进程入口
│   │   ├── ros/                        # 参数、话题、服务、Action 和 RViz
│   │   ├── tasks/                      # 抓取、放置、扳手动作和持物状态
│   │   ├── planning/                   # IK、TrajOpt 调度、接触插补和验收
│   │   │   └── prm/                    # 直线走廊、双向搜索、平滑和兼容分支
│   │   ├── scene/                      # 机器人模型、点云、GPU 场景和 FCL
│   │   ├── trajectory/                 # 采样、拼接、动态限位和时间缩放
│   │   ├── execution/                  # 控制器下发、续接和取消
│   │   └── mpc/                        # 跟随、引导、绕行和预测求解
│   ├── config/
│   │   ├── debug.yaml                  # execute_trajectory: true，可视化开
│   │   ├── deploy.yaml                 # execute_trajectory: false，只发话题
│   │   ├── robots/<robot>.yaml         # 关节、末端、夹爪、控制器名
│   │   └── <robot>_fcl_collision.yaml  # 允许碰撞的连杆对
│   ├── launch/curobo_motion_planning.launch.xml
│   ├── tests/                         # 离线回放、假控制器验证和调用脚本
│   └── scripts/
│       ├── build.sh                    # 编 native runtime，再 colcon
│       ├── export_artifacts.py         # 离线导出 OPT / MPC 内核
│       ├── export_robot_config.py      # 共用机器人配置、载荷和运动连杆
│       ├── export_geometry.py          # 离线导出 FCL 几何
│       └── export_scene.py             # 把静态网格烘焙进 YAML
└── artifacts/                          # 离线导出的运行时产物，不参与编译
    ├── geometry/<robot>/               # URDF、碰撞网格
    ├── <group>/opt/<knots>/            # 轨迹优化内核，现为 16 控制点
    ├── <group>/mpc/<knots>/            # MPC 内核，现为 6 控制点、内部插值 4
    └── scenes/                         # 与 scene_model 同名的烘焙场景
```

`<group>` 是 `left_arm`、`right_arm`、`both_arms`。旧布局 `<group>/<knots>` 仍能读；新导出写到 `opt` 和 `mpc` 子目录。

[源码导航与双臂抓取调用关系](src/curobo_ros_cpp/src/README.md)

规划入口集中在 `include/curobo_ros_cpp/native_planner.hpp`。`detail/native_planner_group.hpp` 保存各规划实现共享的求解器实例与显存布局。轨迹工具、点云处理、CPU 碰撞模型和控制器执行各有对应头文件。头文件注释描述输入、单位、输出和状态约定，每个实现文件开头概述其职责。

## 两个仓库部署

在同一个父目录中检出两个配套分支。C++ 节点依赖 `MotionPlanner::plan_seeded`，已验证的 curobo 提交是 `056432b877466f3e2c9a0121f98aaf387980976e`。

```bash
git clone --branch biprm-rack-20261215 https://github.com/RobotWH1996/curobo.git
git clone --branch biprm-rack-20261215 https://github.com/RobotWH1996/curobo_ros_cpp.git
cd curobo_ros_cpp
export CUROBO_SOURCE_DIR="$(cd ../curobo && pwd)"
```

首次部署按顺序准备 curobo 虚拟环境、[离线导出](#离线导出)、[构建](#构建)和[回归验证](#回归验证)。`artifacts/` 不在 Git 中。C++ 仓库内的两个导出脚本直接使用本包的 `config/robots/<robot>.yaml` 和 curobo 的机器人模型，无需另外检出 ROS Python 工程。导出机使用 Python，规划节点运行时加载 `libcurobo_robot_runtime.so` 和产物。

```text
<curobo>/                                  # CUROBO_SOURCE_DIR
├── cpp_runtime/robot                      # C++17 / CUDA 运行时，build.sh 编这一层
│   ├── Kinematics                         # 正运动学和雅可比
│   ├── InverseKinematics                  # 多种子、批量逆解
│   ├── MotionPlanner                      # 关节 / 位姿轨迹优化、PRM 路径精修
│   ├── MpcController                      # 笛卡尔 MPC
│   ├── Scene                              # 固定容量的立方体、网格、体素
│   └── 本工程依赖的 fast 接口
│       ├── update_fixed_transforms        # 躯干、头、被锁的另一只臂随反馈更新，不重建求解器
│       ├── set_tool_upright               # keep_tool_z_vertical：运动中的持物工具 Z 轴偏好竖直
│       └── set_joint_tracking             # MPC 在末端零空间里跟踪构型，l 或 zero
├── .venv/.../warp                         # mesh 碰撞后端；头文件给编译，warp.so 打进运行库
└── cpp_runtime/robot/tools/export_robot_aot.py
                                           # export_artifacts.py 调用它，按目标 GPU 出内核
```

`update_fixed_transforms` 会写进运动学、逆解、轨迹优化和 MPC，夹爪与被锁关节变了以后，下一次求解用的是新几何。`keep_tool_z_vertical` 控制 TrajOpt 的工具 Z 轴竖直偏好，仅对本次运动且已附着工件的工具启用。单臂抓取闭合后附着工件，放置释放后解除。`set_joint_tracking` 用末端雅可比的零空间把关节往 `mpc_posture` 收，不把末端从目标上拉开。

这些接口必须在这份 fast 源码里。换提交、机器人模型、控制点数、内部插值或 `CUROBO_CUDA_ARCH` 之后，要重新导出 `artifacts`，并重新跑 `build.sh`。`CUROBO_CUDA_ARCH` 未设置时脚本使用 87。

配置阶段会同时检查 fast 头文件和 `libcurobo_robot_runtime.so` 是否提供
`plan_seeded`、`plan_optimized`、`validate_configurations`、`diagnose_rrt_state`、`last_trajopt_graph_timing`、
`last_timeopt_capacity_diagnostics`、`last_timeopt_candidate_diagnostics` 和 `update_joint_goal`。
失败日志会输出 RRT／PRM 起终点拒绝项，以及 TrajOpt 候选的位姿、定时和稠密验收结果。
发布时使用同一修订的 fast 头文件和原生运行库。

## 构建

编译机需要 ROS 2 Humble、Eigen、yaml-cpp、FCL、CUDA 12，以及上面的 cuRobo fast 源码和 Warp。

```bash
cd <curobo_ros_cpp>
bash src/curobo_ros_cpp/scripts/build.sh
source install/setup.bash
```

`build.sh` 用 `CUROBO_SOURCE_DIR` 找 fast 源码，用 `CUROBO_CUDA_ARCH` 编译 `libcurobo_robot_runtime.so`，再 colcon 安装本包。安装时把 runtime、`warp.so` 和 `artifacts` 拷进 `install`。

目标机运行时还要有 ROS 2 Humble、`libyaml-cpp`、`libfcl`、`libcudart.so.12` 和匹配的 NVIDIA 驱动。不需要 cuRobo 源码，也不需要 Python 虚拟环境。

## 启动

```bash
source <curobo_ros_cpp>/install/setup.bash
export ROS_DOMAIN_ID=<与机器人网络一致>
ros2 launch curobo_ros_cpp curobo_motion_planning_deploy.launch.py mode:=deploy
```

`mode` 选择 `share/curobo_ros_cpp/config/<mode>.yaml`，默认 `debug`。产物默认从已安装包的 `share/curobo_ros_cpp/artifacts` 加载。也可在启动时用 `artifacts:=<目录>` 指定其他产物。
部署 launch 默认同时启动 `robot_state_publisher`，使用导出的 `robot.urdf` 和配置中的
`joint_states_topic` 发布机器人 TF。相机驱动已发布光学系静态外参时保持默认
`publish_camera_tf:=false`；仅在没有外部发布者时才设置 `publish_camera_tf:=true`，
并核对 `camera_xyz`、`camera_rpy`。只测试 TF 时可设置 `start_planner:=false`。

```text
启动
├── 读 debug.yaml 或 deploy.yaml
├── FCL
│   └── 为导出的碰撞网格建 BVH          # 网格多时占启动的大头
├── OPT
│   ├── 只构造 trajopt_prewarm_groups   # 默认 left_arm；右臂和双臂第一次请求才加载
│   └── 空场景上跑 warmup_iterations 次  # 捕获 CUDA graph
├── 接触 IK
│   └── 预热 pick_place_ik_prewarm_samples  # 默认 33 点一批
└── MPC                                  # mpc_prewarm 默认 false，跟随时才建
```

日志出现「可以接收任务」时，节点已完成初始化。

`debug.yaml` 把 `execute_trajectory` 设为 true，规划后通过 `FollowJointTrajectory` 向控制器提交，预览使用独立的可视化话题。`deploy.yaml` 设为 false，使用轨迹话题交给外部控制层。

## 一次抓取怎么规划

两个启动配置均使用 `trajopt_graph_planner: biprm` 和 `prm_rrt_rescue: false`。四个取放接口的预抓取、预放置阶段都直接使用双向 PRM。

1. 位姿目标先做 IK 和终点检查。没有合格候选时，按请求预算重试 IK。
2. 使用首个合格目标，先检查双向 PRM 起终点之间的关节空间边。边通过稠密碰撞检查后生成单边 C2 轨迹，并做完整验收。受阻或未通过时再分轮采样、筛查连接边和候选路径。单臂导出可包含两个工具坐标系，只有活动臂的七个关节参与搜索。
3. 优先验收 C2 轨迹。若未通过，用 PRM 路径作为 TrajOpt 精修种子，仍未通过则逐段停稳并验收原折线。每条候选都要通过动力学、GPU 和 FCL 验收。
4. 候选全部失败时返回该轮错误。接触规划仍可按原策略调整预接近距离。默认模式不调用独立 TrajOpt、通用直线走廊、RRT 或传统单向路网。

抓取下探、抬升、放置下探和撤退保留各自的直线约束。单臂跨段拼接按关节位置余量限制过渡速度，受限侧保留原窗口时长。若拼接无法通过整轨验收，则逐段停稳后重新验收。叠加夹爪动作时，按实际 ROS 纳秒时间采样，避免在臂轨迹节点旁切出极短插值段。夹爪到位时刻最多顺延 0.4 毫秒，手臂原节点和总时长保持不变。

日志的 `PRM-edge-C2` 表示根节点直连，`PRM-C2` 表示经中间节点平滑。`BiPRM PASS` 表示路网候选已验收，完整任务还需通过拼接和接触段检查。启动预热不计入规划请求。旧策略只在显式选择时使用。

单臂抓取或放置通常分成两块。后续块会续接已提交的轨迹。启用执行时，抓放 Action 等控制器结果后结束，整任务超时包括排队、规划和执行等待。任务失败、超时或取消时，节点会请求取消仍在执行的控制器目标。同步 GPU 求解返回后才能响应中断。

```text
/pick
├── 点云冻结一帧                           # 之后结束段只在这帧上抠盒子，不重新读传感器
├── 块 1
│   ├── prepick    OPT，夹爪按张开几何规划
│   ├── pick       直线插补，无碰撞查询
│   ├── close      夹爪行程按 URDF 速度限位计时，再停 gripper_wait_time
│   └── 提交                               # 张开运动叠加在手臂轨迹上
└── 块 2
    ├── 挂上携物                           # 27 个球盖住包围盒，FCL 用包围盒
    ├── lift       直线插补
    ├── end        OPT；点云扣掉携物盒子
    └── 提交
```

`/place` 的接近和放置用 OPT 与接触插补，携物参与非接触段的碰撞检查。释放后把工件留在场景里，撤退沿用接触段规则。`gripper_duration` 仍留在消息里，节点不使用它。

`pointcloud_mode` 是启动参数，修改后重启节点。代码、debug 和 deploy 默认都用 `optional`。

- `off` 不订阅点云，保留静态场景和机器人自碰撞检测。
- `optional` 下，位姿规划和 IK 在尚未收到点云时可使用静态场景。已有点云过期或无法对齐 TF 时，返回场景错误并保留上一份碰撞世界。
- `required` 要求所有场景更新都有可用点云。

点云启用时，`pick_place_cloud_max_age`（默认 2 秒）同时限制采集和接收年龄。
关节规划已有有效帧时立即使用，缺帧时最多等待 `joint_plan_cloud_wait_ms`（默认 5000 ms）。
抓放直接使用最新已收到且满足上述年龄上限的点云。缓存为空或过期时最多等待 1 秒，
收到有效帧就继续规划，超时则返回场景错误。
MPC 从第一条预测起要求点云持续更新，点云过期后退出跟随。
`pointcloud_mode` 优先于旧的 `use_pointcloud` 和 `require_pointcloud`。仅提供旧参数时，节点会转换到对应模式并提示迁移。

点云过滤由 `self_filter_mode` 控制。`off` 跳过本体判断，`observe` 生成过滤诊断，`apply` 将过滤结果用于规划。单臂组只判断运动臂的本体点。同一体素包含本体点和环境点时，优先保留环境点作为代表。
抓放内部继续使用全模型固定关节；发往执行桥接的轨迹不携带四个轮关节。桥接不控制轮子，
因此不再要求外部轮编码器状态，也不会用零值代替真实反馈。

## 分开执行抓取、搬运和放置

### 双臂同时抓取

`/dual_pick` 使用 `curobo_ros_interfaces/action/DualPick`。Goal 中的 `left` 和 `right`
都是 `PickTask`，`group_name` 分别为 `left_arm` 和 `right_arm`。每侧提供独立工件位姿、
正尺寸、预抓取／抓取／抬升偏移和开闭目标。`waypoints` 与 `end_pose` 留空。

`publish_trajectory: false` 返回可检查的完整轨迹。`publish_trajectory: true` 在部署模式下
按同一 UUID 提交轨迹。首块在下探结束时停稳，最终块追加闭爪与抬升。Action 返回规划及提交结果，
实测完成从同 UUID 的 `/inex/execution_status` 确认。两侧夹爪在前往预抓取位时张开，
桥接在预抓取位停稳并确认两侧张开到位后才开始下探。两臂在抓取位停稳后一起闭爪，
桥接等两侧新鲜夹爪反馈均到位后才执行抬升。

预抓取段检查环境碰撞，FCL 按轨迹采样两侧的夹爪开度。直线下探、闭爪和直线抬升跳过环境碰撞，继续检查自碰撞、工件及关节限位。下探和闭爪只允许指定指尖接触同侧工件。

```bash
ros2 action send_goal /dual_pick curobo_ros_interfaces/action/DualPick "$(cat dual_pick_goal.yaml)" --feedback
```

完整轨迹通过验收后，规划节点在发布最终轨迹块前登记两侧工件。仅预览时，持物登记保持原样。
`/confirm_held_object_left` 和 `/confirm_held_object_right` 可分别清除本侧登记。

### 双臂同时放置

`/dual_place` 使用 `curobo_ros_interfaces/action/DualPlace`，两侧各传一个 `PlaceTask`，
分别指定 `left_arm` 和 `right_arm`，`waypoints` 与 `end_pose` 留空。
规划节点使用两侧已经登记的工件几何。两臂一起到预放置位，直线下放，
在放置位停稳后同时释放，桥接确认夹爪到位后执行撤退。

`publish_trajectory: false` 返回预览轨迹，保留两侧持物登记。
`publish_trajectory: true` 时首块在下探结束时停稳，最终块追加释放和撤退。
完整轨迹通过验收后解除两侧持物登记，再发布最终轨迹块。

### 单独抓取

部署模式下，`/pick` 完成规划后、发布最终轨迹块前登记该侧工件，无需等待桥接或夹爪反馈。
`stop_at_pick: true` 只规划到接触位，持物登记保持原样。
后续可提交 `/plan_joint_goal`、`/plan_pose_goal`、`/follow_mpc` 或同侧 `/place`。
点云模式启用时，登记后需收到新一帧点云，并用与该帧对齐的关节反馈计算工件位置。
规划器从环境点云中扣除持物滤除盒内的点。`held_object_filter_padding` 设置每个面的外扩量，
`held_object_filter_tool_z_offset` 设置盒中心沿夹爪局部 Z 轴的偏移，单位均为米，参数默认值为 `0`。
部署配置为每面外扩 `0.030 m`，中心沿夹爪局部 Z 轴偏移 `-0.020 m`。碰撞验收使用登记的工件尺寸和位姿。

`/place` 完成规划验收后，在发布最终轨迹块前自动清除放置侧的持物登记，保留另一侧的登记。
若需手动清除，例如确认空抓，可以调用对应侧的服务：

```bash
ros2 service call /confirm_held_object_left std_srvs/srv/SetBool '{data: false}'
```

右臂使用 `/confirm_held_object_right`。服务的 `true` 只检查该侧是否已有登记。
单臂抓取和放置分别调用 `/pick` 和 `/place`。保留 `PickPlace` 消息类型，节点不提供 `/pick_place` Action。

### 持物登记保存

部署配置的 `held_state_file` 默认为 `~/lycus_v2/state/held_payloads.yaml`。
独立抓取、双臂放置和持物清除会原子更新文件，规划节点启动时从文件恢复两侧持物登记和碰撞模型。
文件顶部的 `holding.left_arm` 和 `holding.right_arm` 各取 `0`（未持物）或 `1`（持物）。
下方 `payloads` 保留两侧最后记录的负载几何，清除或放置只清零对应开关。手动切换时编辑开关，
保留下面的负载条目，然后重启规划节点。设为 `1` 的手臂须已有负载条目。
旧文件没有 `holding` 时，仍按已有负载条目恢复，下次保存会写入开关。
首次运行时，从空的持物登记开始。文件内容无效时，规划节点会报错并停止启动。
设置空字符串关闭保存和恢复。离线回放和独立工作区请设独立的状态文件路径或关闭保存。

## 旧任务客户端与实机部署

`deploy` 抓放按 Action UUID 向 `/curobo/planned_trajectory/blocks` 发布不可变累积前缀，
每个消息带递增 `block_index`，最后单独发布 `final=true`；失败或取消发送取消标记。
同一任务不再向普通轨迹话题重复发送执行指令。普通关节规划仍输出请求组的关节。
`Pick.stop_at_pick=true` 仅执行 prepick → pick，保持当前夹爪开度；放置点调试也可映射到这个入口。
运行旧 `lycus_task_flow` 时先 source 旧任务工作区，再 source 本包安装目录，让更新后的消息接口优先。

实机 deploy 保留 `self_filter_mode=apply`、`gripper_wait_time=0` 和 `[33,65]` IK 预热。
机器人模型和导出 AOT 必须一起更新；不要仅替换几何目录的 URDF。

## 接口

名字和关节顺序来自 `config/robots/<robot>.yaml`。夹爪命令用 URDF 关节单位，手臂和夹爪各走自己的 `FollowJointTrajectory`。

```text
输入
├── /joint_states                          # joint_states_topic
├── <pointcloud_topic>                     # 默认 /all_points；TF 到 base_frame
├── /plan_joint_goal  /plan_pose_goal      # 服务
├── /compute_ik
├── /pick  /dual_pick  /place  /dual_place  # 取放 Action
├── /open_lever  /close_lever  /follow_mpc # 其他 Action
└── /curobo/target                         # MpcTarget，MPC 期间

输出
├── /curobo/planned_trajectory             # 规划出的关节轨迹
├── /display_planned_path                  # debug 下的 MoveIt 预览
├── /curobo/goal_waypoints
├── /curobo/collision_world
└── /curobo/mpc_plan                       # FollowMpc 的周期结果
```

跟随期间持续发送 `MpcTarget` 与规划及碰撞模型需要的关节反馈。`mpc_target_max_age` 和 `mpc_joint_state_max_age` 默认都是 1 秒，以本机单调接收时间判断。目标或关节反馈过期时，Action 中止并停止相应执行后端。话题执行模式的 `/curobo/mpc_plan` 成功结果携带交接起点，轨迹点的 `time_from_start` 相对该起点计时。直接控制器模式通过 Action 反馈结果。

普通 MPC 可用 `./src/curobo_ros_cpp/tests/call_follow_mpc.sh` 测试三个循环路点。调试配置启用 `mpc_follow_joint_goal`，用碰撞检查通过的 IK 解确定关节终点，再由 MPC 滚动求解。debug 和 deploy 默认都启用 `mpc_follow_joint_goal`，跟随速度倍率均为 `0.425`（再乘以 `mpc_velocity_scale`）。路点停留时间由 `tests/follow_mpc_waypoints.yaml` 配置。

启动时传入 `log_level:=debug` 可查看普通 MPC 逐拍的场景、求解和控制器交接耗时。

实时感知抓取客户端额外需要提供 `perception_msgs` 的环境。默认读取相邻的 `perception_fp/install/local_setup.bash`，也可设置 `CUROBO_PERCEPTION_SETUP`。使用 `--no-perception` 可从 YAML 读目标。货架回放脚本还需相应的外部场景文件。这些依赖仅用于相应的客户端。

抓取客户端用法如下。

```bash
./src/curobo_ros_cpp/tests/call_pick_place.sh pick --label <id>
```

脚本只发 Action。下不下控制器由节点的 `execute_trajectory` 决定。

## 回归验证

完成常规构建后，可打开现有的离线与假控制器验证程序。以下命令从工作区根目录运行。

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
colcon build --packages-select curobo_ros_cpp --cmake-args -DBUILD_TARGETED_VALIDATION=ON
source install/setup.bash
export ROS_LOCALHOST_ONLY=1
ctest --test-dir build/curobo_ros_cpp --output-on-failure
export CUROBO_SNAPSHOT_DIR=/path/to/recorded_case
ROS_DOMAIN_ID=176 build/curobo_ros_cpp/validate_snapshot \
  --ros-args --params-file "$CUROBO_SNAPSHOT_DIR/parameters.yaml" \
  -p execute_trajectory:=false
```

`validate_executor` 自行启动假控制器，验证分块续接、取消和确认超时。`validate_snapshot` 使用已录制的关节、TF 和点云，覆盖碰撞、抓放、规划服务和 MPC，持物登记写入每次回放自身的临时文件。使用隔离的 ROS 域，回放目录应包含 `case.yaml`、`cloud.bin` 和对应的参数文件，规划产物从节点配置的 `artifacts_directory` 读取。

## 离线导出

从 `curobo_ros_cpp` 仓库根目录运行，确保 curobo 虚拟环境中的 PyTorch 可见目标架构的 GPU，并已安装匹配版本的 Warp、NumPy、PyYAML、trimesh 和 SciPy。导出几何无需 Python 的 python-fcl，C++ 编译和运行仍需要系统 FCL。导出使用 PyTorch 当前 GPU。原生编译用的 `CUROBO_CUDA_ARCH` 需与之对应。下面以本机导出和编译为例。

```bash
export CUROBO_SOURCE_DIR="$(cd ../curobo && pwd)"
PY="$CUROBO_SOURCE_DIR/.venv/bin/python"
S=src/curobo_ros_cpp/scripts
CUROBO_CUDA_ARCH="$("$PY" -c 'import torch; print("%d%d" % torch.cuda.get_device_capability())')"
export CUROBO_CUDA_ARCH
"$PY" src/curobo_ros_cpp/tests/test_export.py
"$PY" "$S/export_artifacts.py" --curobo "$CUROBO_SOURCE_DIR" --output artifacts --robot lycus.yml
"$PY" "$S/export_geometry.py" --curobo "$CUROBO_SOURCE_DIR" --output artifacts/geometry/lycus --robot lycus.yml
```

机器人名称取配置文件名去掉扩展名的部分。更改本包机器人配置、碰撞设置、URDF 或网格后重新运行两条导出命令并安装更新。导出指纹包含机器人配置和共用导出模块。再次导出时会校验各组产物，匹配且完整时输出 `REUSE`。

`<robot>.yml` 是 cuRobo 的机器人配置，`<robot>` 与 `config/robots/<robot>.yaml` 对应。脚本默认 OPT 为 16 个控制点、内部插值 2 步，MPC 为 6 个控制点、内部插值 4 步，并为 `left_arm`、`right_arm`、`both_arms` 各导一份。不同机器人使用各自的 `artifacts` 目录。

静态场景里如果有文件网格或其他非盒子几何，先烘焙再放到 `artifacts/scenes`，文件名与 `scene_model` 相同：

```bash
python src/curobo_ros_cpp/scripts/export_scene.py <scene>.yaml artifacts/scenes/<scene>.yaml
```
