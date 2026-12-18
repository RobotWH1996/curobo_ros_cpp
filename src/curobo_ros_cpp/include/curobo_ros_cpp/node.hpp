// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <curobo_ros_interfaces/action/close_lever.hpp>
#include <curobo_ros_interfaces/action/dual_lever.hpp>
#include <curobo_ros_interfaces/action/dual_pick.hpp>
#include <curobo_ros_interfaces/action/dual_place.hpp>
#include <curobo_ros_interfaces/action/follow_mpc.hpp>
#include <curobo_ros_interfaces/action/handoff.hpp>
#include <curobo_ros_interfaces/action/pick.hpp>
#include <curobo_ros_interfaces/action/pick_place.hpp>
#include <curobo_ros_interfaces/action/place.hpp>
#include <curobo_ros_interfaces/msg/mpc_plan.hpp>
#include <curobo_ros_interfaces/msg/trajectory_block.hpp>
#include <curobo_ros_interfaces/msg/mpc_target.hpp>
#include <curobo_ros_interfaces/srv/compute_ik.hpp>
#include <curobo_ros_interfaces/srv/plan_joint_goal.hpp>
#include <curobo_ros_interfaces/srv/plan_pose_goal.hpp>
#include <moveit_msgs/msg/display_trajectory.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <visualization_msgs/msg/marker_array.hpp>
#include "curobo_ros_cpp/executor.hpp"
#include "curobo_ros_cpp/joint_history.hpp"
#include "curobo_ros_cpp/native_planner.hpp"

// ROS 接口层。服务和动作在这里排队，真正的求解交给 NativePlanner。
namespace curobo_ros_cpp {
namespace interfaces = curobo_ros_interfaces;

// 规划组的中文名，只用于日志。未知名字原样返回。
inline std::string arm_text(const std::string &group) {
  if (group == "left_arm") return "左臂";
  if (group == "right_arm") return "右臂";
  if (group == "both_arms") return "双臂";
  return group;
}
// 抓放阶段的中文名。pick_via_N 和 place_via_N 显示为“途经 N”。
inline std::string stage_text(const std::string &stage) {
  if (stage == "prepick") return "预抓取";
  if (stage == "pick") return "抓取";
  if (stage == "lift") return "抬升";
  if (stage == "end") return "终点";
  if (stage == "close") return "闭合";
  if (stage == "preplace") return "预放置";
  if (stage == "place") return "放置";
  if (stage == "release") return "释放";
  if (stage == "retreat") return "撤退";
  if (stage.compare(0, 9, "pick_via_") == 0) return "途经 " + stage.substr(9);
  if (stage.compare(0, 10, "place_via_") == 0) return "途经 " + stage.substr(10);
  return stage.empty() ? "准备" : stage;
}

// 一次抓取、放置或抓放的结果，字段与对应 Action 的 Result 对齐。
struct TaskResult {
  bool success = false;               // 规划完成，且启用执行时控制器也成功完成
  bool execution_requested = false;   // 本模式是否会把轨迹交给控制器
  bool execution_completed = false;   // 手臂及夹爪目标全部执行成功后置真
  bool trajectory_published = false;  // 已开始向执行桥接发布，失败后不能自动重试
  std::shared_ptr<const WorldState> handoff_scene;  // 前段实际规划用过的碰撞场景
  std::string message;                // 成功或失败原因
  std::string stage;                  // 失败时所在阶段；成功时是最后阶段
  Trajectory trajectory;              // 时间对齐的全身轨迹，含夹爪
  std::vector<Trajectory> trajectories;          // 按阶段拆开的轨迹，时间从各段起点算
  std::vector<std::string> trajectory_stages;    // 与 trajectories 一一对应的阶段名
};

// 规划期临时场景可包含已放置物和携物。异常及正常结束都恢复到本次调用前的状态。
struct RestoreWorld {
  NativePlanner *planner;
  rclcpp::Logger logger;
  Payloads payloads;
  std::optional<WorldState> world;
  uint64_t generation = 0;
  bool payloads_changed = false;

  void capture() {
    payloads = planner->payloads();
    world = planner->world_state();
    generation = planner->world_generation();
  }

  void set_payloads(const Payloads &value) {
    payloads_changed = true;
    planner->set_payloads(value);
  }

  void keep_payloads() { payloads_changed = false; }

  double finish() noexcept {
    if (!world) return 0.;
    auto previous = std::move(world);
    world.reset();
    const bool world_changed = planner->world_generation() != generation;
    if (!payloads_changed && !world_changed) return 0.;
    const auto started = Clock::now();
    try {
      if (payloads_changed) planner->set_payloads(payloads);
      if (world_changed) planner->restore_world(*previous);
    } catch (const std::exception &error) {
      RCLCPP_ERROR(logger, "Failed to restore planning scene: %s", error.what());
    } catch (...) {
      RCLCPP_ERROR(logger, "Unknown error restoring planning scene");
    }
    return elapsed_ms(started);
  }

  ~RestoreWorld() { finish(); }
};

// ROS 规划节点。订阅关节、点云和跟随目标，对外提供 IK、规划服务及抓放和 MPC Action。
// operation 串行化求解器访问，订阅回调可并发更新输入。Action 工作线程处理整任务生命周期。
class PlanningNode : public rclcpp::Node {
 public:
  // 读取参数，装载机器人与求解器，注册 ROS 接口并按配置预热。
  explicit PlanningNode(const rclcpp::NodeOptions &options = rclcpp::NodeOptions());
  // 通知工作线程停止，取消当前控制器目标，然后等待线程退出。
  ~PlanningNode();
  // 执行器开始运转后调用。debug 下先切单臂控制器并连上轨迹服务，再写「初始化已完成」。
  // 必须与 spin 并行，服务回复才能回来。deploy 不下发时只补上完成日志。
  void prewarm_execution();
  // 读取 ROS 参数。声明加了锁，工作线程里重复调用不会互相抢声明。
  // YAML 里写成整数的浮点参数会转成 double，避免类型不匹配直接抛异常。
  template <class Value>
  Value parameter(const std::string &name, const Value &fallback) {
    std::lock_guard<std::mutex> guard(parameter_mutex_);
    if (!has_parameter(name)) declare_parameter<Value>(name, fallback);
    const auto value = get_parameter(name);
    if constexpr (std::is_same_v<Value, double>) {
      if (value.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER)
        return static_cast<double>(value.as_int());
    }
    return value.get_value<Value>();
  }
  // 返回基于默认状态和最新关节反馈合并的全身快照。
  // fresh 逐项检查运动或碰撞相关关节的反馈接收年龄及数值。
  JointMap state(bool fresh = false);
  // 下发首块前检查碰撞场景的参考关节状态及轨迹首帧。
  void validate_start(const JointMap &expected, const Trajectory &trajectory,
                      double gripper_tolerance = .002);
  // 将带坐标系的位姿转换到规划基座系。空 frame_id 按基座系解释。
  // 对其他帧按位姿时间戳查询 TF，零时间戳使用最新值。
  Transform in_base(const geometry_msgs::msg::PoseStamped &pose);
  // 由持有 input_mutex_ 的调用方检查最新点云。
  bool cloud_is_fresh(double max_age_ms) const;
  int64_t observe_input_clock();  // 调用方持有 input_mutex_
  enum class CloudFreshness { Latest, WaitForJointPlan, WaitForPickPlace };
  // 用采集时刻的 TF 和关节位置更新场景。等待模式优先使用已有有效点云。
  const PreparedCloud &update_world(const std::string &group,
                                    CloudFreshness freshness = CloudFreshness::Latest,
                                    bool require_cloud = false);
  // 把本阶段的工具目标画到 /curobo/goal_waypoints。
  void publish_goals(const std::string &stage, const std::map<std::string, Transform> &goals);
  // 发布规划轨迹，按配置生成 RViz 显示路径和末端折线。start 提供未规划关节的起始值。
  void publish(const std::string &group, const JointMap &start, const Trajectory &trajectory,
               bool command = true);
  // 把本拍 MPC 预测末端画到同一条 Marker 话题，命名空间 curobo_mpc。
  // 左臂绿色，右臂品红。时间戳为 0，RViz 用最新 TF。
  void publish_mpc_preview(const std::string &group, const JointMap &start,
                           const Trajectory &trajectory,
                           const std::map<std::string, Transform> &targets);
  // 删除左右臂和 curobo_mpc 上一次留下的末端线。
  void clear_path_markers();
  // 执行抓取、放置或组合任务。至少提供 pick 或 place 其中一个。
  // timeout 是整任务预算，单位秒。started 使用单调时钟，并可包含进入求解器前的排队时间。
  // cancelled 查询取消状态，feedback 接收阶段与状态信息。启用执行时等待控制器结果。
  struct PickHandoff {
    JointMap start;
    std::map<std::string, PlanResult> segments;
    std::optional<Transform> prepick;  // 预规划采用的预抓取位姿
    std::shared_ptr<const WorldState> scene;
    std::function<void()> before_dispatch;
  };
  TaskResult manipulate(
      const interfaces::msg::PickTask *pick, const interfaces::msg::PlaceTask *place,
      double timeout, const std::function<bool()> &cancelled,
      const std::function<void(const std::string &, const std::string &)> &feedback,
      Clock::time_point started = Clock::now(), const std::string &task_id = {},
      bool stop_at_pick = false, PickHandoff *handoff = nullptr, bool replay = false);

  std::unique_ptr<RobotModel> robot;       // 名义模型和 FCL
  std::unique_ptr<NativePlanner> planner;  // GPU 求解器
  std::unique_ptr<Executor> execution;     // 控制器下发。deploy 模式下不真正执行
  std::string base;                        // 规划基座坐标系
  std::string robot_model_id_;             // RViz 模型名。空则用机器人配置里的短名
  std::mutex operation;                    // 保证规划、抓放和 MPC 不同时改求解器
  std::mutex parameter_mutex_;             // 保护参数的延迟声明

 private:
  TaskResult move_lever(
      const interfaces::action::CloseLever::Goal &goal, const std::string &task_id,
      const std::function<bool()> &stopped,
      const std::function<void(const std::string &, const std::string &)> &feedback,
      const JointMap *predicted_start = nullptr, const TaskResult *prepared_path = nullptr,
      const WorldState *handoff_scene = nullptr,
      const std::function<void()> &before_dispatch = {});
  TaskResult move_lever_for_group(
      const std::string &group, const interfaces::action::CloseLever::Goal &goal,
      const std::string &task_id, const std::function<bool()> &stopped,
      const std::function<void(const std::string &, const std::string &)> &feedback,
      const JointMap *predicted_start = nullptr, const TaskResult *prepared_path = nullptr,
      const WorldState *handoff_scene = nullptr,
      const std::function<void()> &before_dispatch = {},
      const JointMap *coordinated_start = nullptr,
      std::optional<double> coordinated_partner_grip = std::nullopt);
  struct PreparedHandoff;
  interfaces::action::DualLever::Result dual_lever(
      const interfaces::action::DualLever::Goal &goal, const std::string &task_id,
      const std::function<bool()> &stopped,
      const std::function<void(const std::string &, const std::string &, const std::string &)> &feedback,
      const PreparedHandoff *prepared = nullptr);
  interfaces::action::Handoff::Result run_handoff(
      const interfaces::action::Handoff::Goal &goal, const std::string &task_id, double timeout,
      Clock::time_point started, const std::function<bool()> &cancelled,
      const std::function<void(const std::string &, const std::string &)> &feedback);
  void observe_handoff_bridge(const std_msgs::msg::String &message);
  std::string require_handoff_complete(const std::string &parent, const std::function<bool()> &stopped,
                                       const std::string &session = {});
  interfaces::action::DualPick::Result dual_pick(
      const interfaces::action::DualPick::Goal &goal, const std::string &task_id,
      Clock::time_point started, const std::function<bool()> &stopped,
      const std::function<void(const std::string &, const std::string &, const std::string &)> &feedback,
      PreparedHandoff *prepared = nullptr);
  interfaces::action::DualPlace::Result dual_place(
      const interfaces::action::DualPlace::Goal &goal, const std::string &task_id,
      Clock::time_point started, const std::function<bool()> &stopped,
      const std::function<void(const std::string &, const std::string &, const std::string &)> &feedback);
  sensor_msgs::msg::PointCloud2::ConstSharedPtr select_cloud(
      CloudFreshness freshness, bool require_cloud);
  sensor_msgs::msg::PointCloud2::ConstSharedPtr select_scene_cloud(
      const builtin_interfaces::msg::Time &stamp);
  const PreparedCloud &prepare_world(const std::string &group,
                                     const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud,
                                     CloudFreshness freshness, bool silent = false);
  struct CloudPreparation {
    PreparedCloud cloud;
    Clock::time_point started;
    double tf_ms;
    bool aligned;
    bool filter_enabled;
  };
  std::optional<CloudPreparation> prepare_world_cloud(
      const std::string &group, const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud,
      const Payloads &held, bool silent, CloudFreshness freshness = CloudFreshness::Latest);
  const PreparedCloud &commit_world_cloud(
      const std::string &group, const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud,
      CloudPreparation candidate, bool silent);
  enum class PointCloudMode { Off, Optional, Required };
  // 处理关节路点规划服务。根据执行配置发布或提交验收后的轨迹。
  void plan_joint(const std::shared_ptr<interfaces::srv::PlanJointGoal::Request> request,
                  std::shared_ptr<interfaces::srv::PlanJointGoal::Response> response);
  // 处理工具位姿路点规划服务，将目标转换到基座系并按请求规划。
  void plan_pose(const std::shared_ptr<interfaces::srv::PlanPoseGoal::Request> request,
                 std::shared_ptr<interfaces::srv::PlanPoseGoal::Response> response);
  // 处理逆解服务，返回满足目标的关节解。
  void compute_ik(const std::shared_ptr<interfaces::srv::ComputeIK::Request> request,
                  std::shared_ptr<interfaces::srv::ComputeIK::Response> response);
  // 注册 Action server。接受目标后由 worker_ 按整任务预算执行并统一捕获异常。
  template <class Action>
  void add_action(const std::string &name);
  // 运行抓取、放置或组合任务，返回结果。调用方在放开规划锁之后再结束 Action。
  template <class Action>
  std::shared_ptr<typename Action::Result> run_action(
      std::shared_ptr<rclcpp_action::ServerGoalHandle<Action>> handle, double timeout,
      Clock::time_point started);
  // 推进跟随循环，校验输入年龄、求解并交接轨迹。返回结果，不在这里结束 Action。
  std::shared_ptr<interfaces::action::FollowMpc::Result> follow_mpc(
      std::shared_ptr<rclcpp_action::ServerGoalHandle<interfaces::action::FollowMpc>> handle,
      Clock::time_point started);
  // 把 Action 终态交给执行器线程发布，避免工作线程占用动作服务器锁。
  template <class Action>
  void complete_action(const std::shared_ptr<rclcpp_action::ServerGoalHandle<Action>> &handle,
                       const std::shared_ptr<typename Action::Result> &result);

  struct ServiceLock {
    PlanningNode *node = nullptr;
    std::unique_lock<std::mutex> lock;
    ServiceLock() = default;
    ServiceLock(const ServiceLock &) = delete;
    ServiceLock &operator=(const ServiceLock &) = delete;
    ServiceLock(ServiceLock &&other) noexcept
        : node(std::exchange(other.node, nullptr)), lock(std::move(other.lock)) {}
    ServiceLock &operator=(ServiceLock &&other) noexcept {
      if (this != &other) {
        release();
        node = std::exchange(other.node, nullptr);
        lock = std::move(other.lock);
      }
      return *this;
    }
    ~ServiceLock() { release(); }
    explicit operator bool() const { return node != nullptr; }
    void release() {
      if (!node) return;
      if (lock.owns_lock()) lock.unlock();
      node->service_busy_.store(false);
      node->notify_prewarm();
      node = nullptr;
    }
  };
  ServiceLock try_lock_service();
  void record_held_payloads(Payloads payloads, const std::function<void()> &publish_block = {});
  void include_recent_placement(const JointMap &start, RestoreWorld &restore);
  std::string held_payload_status() const;
  void notify_prewarm();
  void clear_busy();

  void run_action_worker();
  void run_cloud_prewarm();
  void publish_action_completion();

  tf2_ros::Buffer tf_;  // 点云与工具目标的 TF 查询缓存
  tf2_ros::TransformListener listener_;  // 接收动态和静态 TF，填充 tf_
  std::mutex input_mutex_;                 // 保护关节、点云、MPC 目标及其接收时间
  std::condition_variable cloud_ready_;
  JointMap joints_;                        // 最新关节位置
  JointMap joint_velocity_;                // 最新或差分得到的关节速度
  JointHistory joint_history_;
  std::map<std::string, std::set<std::string>> self_filter_joints_;
  std::map<std::string, Clock::time_point> joint_received_;  // 每个关节的反馈接收时间
  std::map<std::string, int64_t> joint_capture_;  // 每个关节最近接受的采集时间（ROS 纳秒）
  std::set<std::string> planning_joints_;  // 需要实测的规划关节和碰撞连杆的关节依赖
  sensor_msgs::msg::PointCloud2::SharedPtr cloud_;  // 最新点云，可为空
  Clock::time_point cloud_time_;           // 收到点云的本机时间
  std::map<int64_t, sensor_msgs::msg::PointCloud2::ConstSharedPtr> scene_cloud_history_;
  size_t scene_cloud_history_bytes_ = 0;  // 仅在 input_mutex_ 下访问
  interfaces::msg::MpcTarget::SharedPtr target_;    // 最新 MPC 目标
  Clock::time_point target_time_;          // 收到 MPC 目标的本机时间
  // 本体过滤的输入、被删点和环境点，仅在观察或启用过滤时创建。
  std::map<std::string, rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr>
      self_filter_pubs_;
  PointCloudMode pointcloud_mode_ = PointCloudMode::Optional;  // 启动时确定订阅和失败策略
  PointCloudSettings cloud_settings_;    // 裁剪范围、过滤模式、采样密度及点数上限
  PreparedCloud cached_cloud_;             // 上一帧已经写进求解器的点云
  std::filesystem::path held_state_file_;
  Payloads held_payloads_;
  JointMap release_endpoint_;
  Payloads released_objects_;
  std::optional<int64_t> payload_change_stamp_;
  std::map<std::string, std::set<std::string>> payload_pose_joints_;
  std::string cached_group_;               // 生成 cached_cloud_ 时的规划组
  std::optional<CloudPreparation> paired_cloud_;  // Same capture and cache generation, both-arm self mask.
  std::string cached_mode_;                // 生成 GPU 场景时的碰撞表示
  sensor_msgs::msg::PointCloud2::ConstSharedPtr cached_message_;
  bool cached_aligned_ = false;            // 临时保留的未过滤点云等待历史状态后重新处理
  bool cached_payload_ = false;            // 缓存时手上是否有工件
  uint64_t cached_generation_ = 0;         // 写入缓存时的场景代数
  std::string cloud_mode_;                 // mesh 或 voxel
  std::string cloud_frame_;                // 点云坐标系。auto 时用机器人配置里的相机帧
  Eigen::Vector3d voxel_center_;           // 距离场栅格中心
  Eigen::Vector3d voxel_dimensions_;       // 距离场栅格尺寸
  std::vector<rclcpp::ServiceBase::SharedPtr> services_;  // 持有各 ROS 服务实例
  std::vector<std::shared_ptr<void>> actions_;  // 类型擦除后的动作服务器
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;  // 关节反馈
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;  // 场景点云
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr static_cloud_sub_;
  rclcpp::Subscription<interfaces::msg::MpcTarget>::SharedPtr target_sub_;  // 跟随目标
  rclcpp::Publisher<interfaces::msg::TrajectoryBlock>::SharedPtr block_pub_;
  rclcpp::Subscription<interfaces::msg::TrajectoryBlock>::SharedPtr block_cancel_sub_;
  std::mutex block_cancel_mutex_;
  std::string block_cancel_task_id_;
  static constexpr uint8_t prepare_dual_pick = 4, prepare_dual_close = 5;
  struct HandoffParent {
    std::string task_id;
    uint8_t next_operation;
    std::vector<std::string> joints;
    std::vector<double> positions;
    std::shared_ptr<const WorldState> scene;
  };
  struct PreparedHandoff {
    std::optional<interfaces::action::Handoff::Goal> left;
    Trajectory dual_path;
    Payloads dual_payloads;
    std::vector<double> home;
    std::string plan_id;
    std::string predecessor_task_id;
    Clock::time_point ready;
    interfaces::msg::PickTask pick_goal;
    std::optional<PickHandoff> pick;
    interfaces::action::CloseLever::Goal close_goal;
    std::optional<TaskResult> close;
    JointMap start;
    std::shared_ptr<const WorldState> scene;
  };
  // Accessed under operation; a subsequent normal Action invalidates the reservation.
  std::optional<HandoffParent> handoff_parent_;
  std::optional<PreparedHandoff> prepared_handoff_;
  struct HandoffBridgeStatus {
    std::string session;
    std::string completed_task;
    int64_t stamp_ns = 0;
    Clock::time_point received{};
  };
  std::mutex handoff_bridge_mutex_;
  std::condition_variable handoff_bridge_ready_;
  HandoffBridgeStatus handoff_bridge_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr handoff_bridge_sub_;
  rclcpp::Publisher<Trajectory>::SharedPtr trajectory_pub_;  // 规划出的关节轨迹
  rclcpp::Publisher<moveit_msgs::msg::DisplayTrajectory>::SharedPtr display_pub_;  // RViz 轨迹预览
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;  // 末端折线
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr world_pub_;   // 碰撞世界
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr goal_pub_;    // 目标路点
  rclcpp::Publisher<interfaces::msg::MpcPlan>::SharedPtr mpc_pub_;
  rclcpp::CallbackGroup::SharedPtr callbacks_;  // 可重入，让反馈订阅不被规划堵住
  std::atomic_bool busy_{false};                // 已有动作在执行
  std::atomic_bool service_busy_{false};        // 已有同步服务在执行
  std::atomic_bool shutdown_{false};            // 析构开始，工作线程应当退出
  uint64_t prewarm_epoch_{0};                   // 触发点云后台预热的状态代次（受 input_mutex_ 保护）
  uint64_t joint_epoch_{0};                     // 关节状态更新代次（受 input_mutex_ 保护）
  rclcpp::CallbackGroup::SharedPtr action_callbacks_;
  rclcpp::TimerBase::SharedPtr action_completion_timer_;
  std::mutex workers_mutex_;                    // 保护待执行任务和待发布结果
  std::condition_variable worker_ready_;
  std::function<void()> pending_action_;
  std::function<void()> pending_completion_;
  std::thread worker_;                          // 常驻动作工作线程
  std::string cloud_prewarm_group_;             // 点云空闲后台预热规划组
  std::thread cloud_prewarm_thread_;            // 点云空闲后台预热线程
  Clock::time_point startup_time_{Clock::now()};  // 构造开始，完成日志含控制器预热
};
}  // namespace curobo_ros_cpp
