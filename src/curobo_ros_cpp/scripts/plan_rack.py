#!/usr/bin/python3
"""Preview /dual_pick or /dual_place from publish_rack.py. cycle uses isolated snapshots."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.serialization import serialize_message
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import PointCloud2, JointState
from perception_msgs.msg import Pose6DArray
from curobo_ros_interfaces.action import DualPick, DualPlace
from publish_rack import ROOT, Replay, pose, quaternion

WS = Path(__file__).resolve().parents[3]
ARMS = ('left_arm', 'right_arm')
KEYS = ('workpiece', 'pre', 'ee', 'post')


def matrix(msg):
    p, q = msg.pose.position, msg.pose.orientation
    x, y, z, w = q.x, q.y, q.z, q.w
    if msg.header.frame_id != 'base_link' or not math.isclose(x*x+y*y+z*z+w*w, 1., abs_tol=1e-5):
        raise ValueError('Expected base_link and a unit quaternion')
    skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    T = np.eye(4)
    T[:3,:3] += 2*(w*skew + skew@skew)
    T[:3,3] = p.x, p.y, p.z
    if not np.isfinite(T).all():
        raise ValueError('Nonfinite pose')
    return T


def receive(node, mode):
    frames = {}
    def receive_part(key, msg):
        stamp = msg.header.stamp
        frame = frames.setdefault((stamp.sec, stamp.nanosec), {})
        frame[key] = len(msg.poses) if key == 'boxes' else msg.width if key == 'cloud' else msg
        if len(frames) > 20:
            frames.pop(next(iter(frames)))

    subs = []
    def listen(topic, cls, key):
        subs.append(node.create_subscription(cls, topic, lambda msg: receive_part(key, msg), 3))
    for arm in ARMS:
        for key in KEYS:
            listen(f'/rack/{arm}/{key}', PoseStamped, (arm, key))
    listen('/all_points', PointCloud2, 'cloud')
    listen('/obj_poses', Pose6DArray, 'boxes')
    try:
        end = time.monotonic()+6
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.2)
            for f in frames.values():
                if len(f) != 10:
                    continue
                if f['boxes'] != (4 if mode == 'pick' else 2) or not f['cloud']:
                    raise RuntimeError(f"快照不匹配，当前有 {f['boxes']} 个工件，请切换 publish_rack.py {mode}")
                print(f"{mode}: {f['cloud']} points, {f['boxes']} boxes", flush=True)
                return f
        raise RuntimeError('未收到同一时间戳的点云、工件列表及双臂位姿，请检查回放和 ROS_DOMAIN_ID')
    finally:
        for sub in subs:
            node.destroy_subscription(sub)


def geometry(T):
    return dict(xyz=T[:3,3].tolist(), quaternion_xyzw=quaternion(T))


def request(frame, mode, args):
    pick = mode == 'pick'
    action = DualPick if pick else DualPlace
    goal = action.Goal(timeout=args.timeout, publish_trajectory=False)
    held = dict(robot_id='lycus', payloads=[])
    scene = json.loads((args.root/mode/'scene.json').read_text())
    size = scene['object_size_m']
    for arm, task in zip(ARMS, (goal.left, goal.right)):
        ref, pre, ee, post = (matrix(frame[arm,k]) for k in KEYS)
        # Ground truth CAD origin to box centre. No +4mm perception bias in replay.
        ref[2,3] -= .024
        if args.pre_height is not None:
            pre[2,3] = ee[2,3] + args.pre_height
        if args.post_height is not None:
            post[2,3] = ee[2,3] + args.post_height
        inv = np.linalg.inv(ref)
        task.group_name = arm
        task.tool_pose = pose(ref, 'base_link')
        task.tool_pose.header = frame[arm,'workpiece'].header
        task.in_base_frame = False
        task.object_size.x, task.object_size.y, task.object_size.z = size
        task.open_position, task.gripper_duration = 0., .8
        path = [pose(inv@T, 'base_link').pose for T in (pre,ee,post)]
        if pick:
            task.close_position = -.042
            task.prepick_in_target, task.pick_pose, task.lift_in_target = path
            held['payloads'].append(dict(group=arm, tool_link=arm+'_ee_link', size=size,
                source_pose=geometry(ref), in_tool=geometry(np.linalg.inv(ee)@ref)))
        else:
            task.preplace_in_target, task.place_pose, task.retreat_in_target = path
        print(arm, 'pre / ee / post (m):', *(T[:3,3].round(5).tolist() for T in (pre,ee,post)), flush=True)
    serialize_message(goal)
    return action, goal, held


def preview(node, mode, args):
    action, goal, held = request(receive(node, mode), mode, args)
    if args.dry_run:
        print('dry-run: 请求已校验，未发送')
        return None, held
    client = ActionClient(node, action, '/dual_'+mode)
    if not client.wait_for_server(timeout_sec=30.):
        raise RuntimeError('/dual_'+mode+' 不可用，请检查 cuRobo 日志')
    # Allow fresh samples after planner startup.
    until = time.monotonic()+.4
    while time.monotonic()<until:
        rclpy.spin_once(node, timeout_sec=.05)
    def wait(future, timeout):
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
        if not future.done():
            raise TimeoutError('等待 Action 超时')
        return future.result()
    if node.count_publishers('/dual_'+mode+'/_action/status') > 1:
        raise RuntimeError('存在多个 /dual_'+mode+' 服务端，请只保留一个规划节点')
    start = time.monotonic()
    handle = wait(client.send_goal_async(goal, feedback_callback=lambda f:
        print(f.feedback.stage, f.feedback.group_name, flush=True)), 10.)
    if not handle.accepted:
        raise RuntimeError('规划节点拒绝请求')
    try:
        result = wait(handle.get_result_async(), args.timeout+10).result
    except (TimeoutError, KeyboardInterrupt):
        wait(handle.cancel_goal_async(), 3.)
        raise
    traj = result.trajectory
    report = dict(mode=mode, success=result.success, stage=result.stage, group=result.failed_group,
                  message=result.message, elapsed_s=round(time.monotonic()-start,4),
                  points=len(traj.points), stages=list(result.trajectory_stages),
                  published=result.trajectory_published)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out/(mode+'.json')).write_text(json.dumps(report, ensure_ascii=False, indent=2))
        (args.out/(mode+'.cdr')).write_bytes(serialize_message(result))
    if not result.success or result.trajectory_published or not traj.points:
        raise RuntimeError('预览未通过，请检查上方失败阶段和规划器日志')
    return dict(zip(traj.joint_names, traj.points[-1].positions)), held


def held_checkpoint(args, state):
    """Use the original MuJoCo arm joints after lift, facing forward in replay."""
    q = json.loads((ROOT/'outputs/run_cabinet_v189/sim_checkpoint.json').read_text())['qpos']
    endpoint = {}
    for side, start in [('left',18), ('right',9)]:
        for i in range(7):
            endpoint[f'AR5-5_08{side[0].upper()}-W4C1C5-ZY2_joint_{i+1}'] = q[start+i]
        endpoint[side+'_gripper'] = q[start+7]
        endpoint[side+'_gripper_mimic'] = q[start+8]
    # Geometry from the same nominal rack grasp, not a perception result.
    snapshot = Replay(SimpleNamespace(mode='pick', root=args.root, joints=False, rear=False,
                                      no_camera_tf=True, hz=10.))
    try:
        f = {tuple(pub.topic_name.split('/')[-2:]):msg for pub,msg in snapshot.streams
             if isinstance(msg, PoseStamped)}
        _, _, held = request(f, 'pick', args)
        state.write_text(json.dumps(held))
    finally:
        snapshot.destroy_node()
    return endpoint


def cycle(args):
    # Separate DDS domain, no controllers. Restore only the preview endpoint and box geometry.
    probe = rclpy.create_node('rack_isolation_check')
    time.sleep(.8)
    if any(name != probe.get_name() for name in probe.get_node_names()):
        raise RuntimeError('测试域已有节点，请用 --domain 指定空闲域')
    probe.destroy_node()
    prefix = WS/'install/curobo_ros_cpp'
    share = prefix/'share/curobo_ros_cpp'
    endpoint = None
    with tempfile.TemporaryDirectory(prefix='rack_cycle_') as tmp:
        state = Path(tmp)/'held.json'
        modes = ('pick','place')
        if args.mode == 'place-test':
            endpoint = held_checkpoint(args, state)
            modes = ('place',)
        for mode in modes:
            node = Replay(SimpleNamespace(mode=mode, root=args.root, joints=True, rear=False,
                                          no_camera_tf=False, hz=20.))
            if endpoint:
                js = next(msg for _,msg in node.streams if isinstance(msg, JointState))
                for side in ('left', 'right'):
                    grip = side+'_gripper'
                    if grip in endpoint:
                        endpoint[grip+'_mimic'] = -endpoint[grip]
                js.position = [endpoint.get(k,v) for k,v in zip(js.name,js.position)]
            proc = None
            try:
                if not args.dry_run:
                    proc = subprocess.Popen([str(prefix/'lib/curobo_ros_cpp/curobo_motion_planning_node'),
                        '--ros-args','--params-file',str(share/'config/debug.yaml'),
                        '-p','artifacts_directory:='+str(share/'artifacts'),
                        '-p','execute_trajectory:=false','-p','pointcloud_mode:=required',
                        '-p','held_state_file:='+str(state)])
                endpoint, held = preview(node, mode, args)
                if mode == 'pick':
                    state.write_text(json.dumps(held))
            finally:
                if proc and proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                node.destroy_node()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['pick','place','cycle','place-test'], nargs='?', default='pick')
    parser.add_argument('--root', type=Path, default=ROOT/'outputs/rack_planning_1214')
    parser.add_argument('--dry-run', action='store_true', help='Check messages without contacting planner')
    parser.add_argument('--pre-height', type=float, help='预抓取或预放置相对于末端目标的高度 (m)')
    parser.add_argument('--post-height', type=float, help='抬升或撤离相对于末端目标的高度 (m)')
    parser.add_argument('--timeout', type=float, default=60.)
    parser.add_argument('--out', type=Path, help='Write JSON metrics and serialized action result')
    parser.add_argument('--domain', type=int, default=181, help='Private cycle domain only')
    args = parser.parse_args()
    for height in (args.pre_height, args.post_height):
        if height is not None and not .001 <= height <= .5:
            parser.error('高度范围 0.001 到 0.5 m')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('timeout 必须为正数')
    if args.mode in ('cycle','place-test'):
        if not 0 <= args.domain <= 232 or args.domain == int(os.getenv('ROS_DOMAIN_ID','0')):
            parser.error('请指定不同于当前域的空闲 ROS 域')
        os.environ.update(ROS_DOMAIN_ID=str(args.domain), ROS_LOCALHOST_ONLY='1')
    rclpy.init()
    try:
        if args.mode in ('cycle','place-test'):
            cycle(args)
        else:
            node = rclpy.create_node('rack_dual_preview')
            try:
                preview(node, args.mode, args)
            finally:
                node.destroy_node()
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, TimeoutError, OSError, ValueError) as exc:
        sys.exit(str(exc))
