#!/usr/bin/python3
"""Replay frozen rack data only. No recognition, planning clients or hardware commands.
source /opt/ros/humble/setup.bash
source ~/wh/perception_fp/install/local_setup.bash
/usr/bin/python3 publish_rack.py pick
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from geometry_msgs.msg import PoseStamped, TransformStamped
from sensor_msgs.msg import JointState, PointCloud2, PointField
from tf2_ros import StaticTransformBroadcaster
from perception_msgs.msg import Pose6D, Pose6DArray

ROOT = Path(__file__).resolve().parents[4] / "my_robotics_demo"


def quaternion(T):
    # Principal eigenvector of 4*q*q.T - I, stable even at 180 degrees.
    (a,b,c), (d,e,f), (g,h,i) = T[:3, :3]
    M = [[a-e-i,b+d,c+g,h-f], [b+d,e-a-i,f+h,c-g],
         [c+g,f+h,i-a-e,d-b], [h-f,c-g,d-b,a+e+i]]
    q = np.linalg.eigh(M)[1][:, -1]
    return (q if q[3] >= 0 else -q).tolist()


def pose(T, frame):
    p = PoseStamped()
    p.header.frame_id = frame
    v, q = p.pose.position, p.pose.orientation
    v.x, v.y, v.z = T[:3, 3].tolist()
    q.x, q.y, q.z, q.w = quaternion(T)
    return p


class Replay(Node):
    def __init__(self, args):
        super().__init__('rack_snapshot_replay')
        folder = args.root / args.mode
        s = json.loads((folder / 'scene.json').read_text())
        if s['mode'] != args.mode or s['frame'] != 'base_link':
            raise ValueError('Unexpected mode or base frame')
        frame = s['frame']
        # Camera-local XYZ stays unchanged. Rotate its TF and every base-frame pose together.
        if not args.rear:
            turn = np.diag([-1., -1., 1., 1.])
            for record in [s, *s['slots'].values(), *s['goals'].values()]:
                for key, value in record.items():
                    if key.startswith('T_base_'):
                        record[key] = turn @ np.asarray(value)
            if args.joints:
                s['joints']['Chest_joint'] = math.remainder(s['joints']['Chest_joint'] + math.pi, 2 * math.pi)
        self.streams = []

        def add(topic, msg):
            self.streams.append((self.create_publisher(type(msg), topic, 2), msg))

        if args.joints:
            js = JointState()
            joints = s['joints'].copy()
            for k in range(1, 5):
                joints.setdefault(f'Wheel{k}_joint', 0.)
            js.name = list(joints)
            js.position = list(joints.values())
            js.velocity = [0.] * len(joints)
            add('/joint_states', js)

        data = (folder / 'cloud.bin').read_bytes()
        if not data or len(data) != s['points'] * 16:
            raise ValueError('Invalid XYZRGB buffer')
        cloud = PointCloud2(height=1, width=s['points'], point_step=16,
                            row_step=len(data), is_dense=True, is_bigendian=False)
        cloud.header.frame_id = s['camera']
        cloud.fields = [PointField(name=name, offset=4*k, datatype=PointField.FLOAT32, count=1)
                        for k, name in enumerate(('x','y','z','rgb'))]
        cloud.data = data
        add('/all_points', cloud)

        # Match perception_fp CAD origins. Empty destinations are never reported as boxes.
        cfg = yaml.safe_load((ROOT/'config/reference_poses.yaml').read_text())
        offset = cfg['perception']['box_to_workpiece']
        if not np.allclose(offset['quaternion_xyzw'], [0,0,0,1]):
            raise ValueError('Expected translation-only box calibration')
        wp_to_box = np.eye(4)
        wp_to_box[:3, 3] = -np.array(offset['position'])
        objects = Pose6DArray()
        objects.header.frame_id = frame
        for slot in s['slots'].values():
            if slot['occupied']:
                T = np.array(slot['T_base_actual']) @ wp_to_box
                x,y,z = T[:3, 3].tolist()
                qx,qy,qz,qw = quaternion(T)
                objects.poses.append(Pose6D(valid=1, label=5, score=1., track_id=0,
                                            x=x,y=y,z=z,qx=qx,qy=qy,qz=qz,qw=qw))
        add('/obj_poses', objects)
        for arm, goal in s['goals'].items():
            for key in ('pre','ee','post'):
                add(f'/rack/{arm}/{key}', pose(np.array(goal['T_base_'+key]), frame))
            slot = s['slots'][goal['pad']]
            add(f'/rack/{arm}/workpiece', pose(np.array(slot['T_base_seated']), frame))

        if not args.no_camera_tf:
            T = np.array(s['T_base_camera'])
            tf = TransformStamped(child_frame_id=s['camera'])
            tf.header.frame_id = frame
            tf.header.stamp = self.get_clock().now().to_msg()
            v, q = tf.transform.translation, tf.transform.rotation
            v.x, v.y, v.z = T[:3, 3].tolist()
            q.x, q.y, q.z, q.w = quaternion(T)
            self.tf_pub = StaticTransformBroadcaster(self)
            self.tf_pub.sendTransform(tf)
        self.create_timer(1. / args.hz, self.tick)
        self.get_logger().info(f'{folder}: {cloud.width} points, {len(objects.poses)} boxes, '
                               f'{args.hz} Hz, joints={args.joints}, camera_tf={not args.no_camera_tf}')

    def tick(self):
        now = self.get_clock().now()
        if now.nanoseconds <= 0:
            return
        stamp = now.to_msg()
        for pub, msg in self.streams:
            msg.header.stamp = stamp
            pub.publish(msg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['pick','place'], nargs='?', default='pick')
    parser.add_argument('--rear', action='store_true', help='Keep original rear rack instead of front')
    parser.add_argument('--root', type=Path, default=ROOT/'outputs/rack_planning_1214')
    parser.add_argument('--hz', type=float, default=10.)
    parser.add_argument('--joints', action='store_true', help='Also publish frozen /joint_states')
    parser.add_argument('--no-camera-tf', action='store_true', help='Use existing camera TF')
    args = parser.parse_args(remove_ros_args()[1:])
    if not math.isfinite(args.hz) or not 0 < args.hz <= 100:
        parser.error('Use 0 < hz <= 100')
    rclpy.init()
    node = Replay(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
