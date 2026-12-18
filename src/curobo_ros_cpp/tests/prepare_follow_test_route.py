import sys
import time
from pathlib import Path

import rclpy
import yaml
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener


def waypoint(translation, rotation, delta):
    return {
        "duration_s": 5.0,
        "left": {
            "position": {"x": float(translation.x) + delta,
                         "y": float(translation.y), "z": float(translation.z)},
            "orientation": {axis: float(getattr(rotation, axis)) for axis in "xyzw"},
        },
    }


path = Path(sys.argv[1])
assert not path.exists(), path
rclpy.init()
node = rclpy.create_node("prepare_left_arm_follow_route")
buffer = Buffer()
listener = TransformListener(buffer, node)
try:
    deadline = time.monotonic() + 5.
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.1)
        try:
            stamp = buffer.lookup_transform("base_link", "left_arm_ee_link", Time())
        except TransformException:
            continue
        age = (node.get_clock().now() - Time.from_msg(stamp.header.stamp)).nanoseconds
        if not 0 <= age < 500_000_000:
            continue
        first = waypoint(stamp.transform.translation, stamp.transform.rotation, 0.)
        target = waypoint(stamp.transform.translation, stamp.transform.rotation, -.02)
        document = {"frame_id": "base_link", "publish_hz": 10., "timeout": 0.,
                    "position_tolerance": 0., "orientation_tolerance": 0.,
                    "waypoints": [first, target]}
        with path.open("x") as output:
            yaml.safe_dump(document, output, sort_keys=False)
        print(f"Route: {path}")
        print(f"Recorded position: {first['left']['position']}")
        print(f"Offset position: {target['left']['position']}")
        break
    else:
        raise RuntimeError("No fresh base_link to left_arm_ee_link transform")
finally:
    node.destroy_node()
    rclpy.shutdown()
