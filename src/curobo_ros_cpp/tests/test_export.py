"""Offline exporter checks. Run with the cuRobo export environment."""
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from export_geometry import collision_meshes
from export_robot_config import configure_group, joint_groups, load_profile, profile_path


class ExportTest(unittest.TestCase):
    def test_profile_and_groups(self):
        profile = load_profile(profile_path('lycus.yml'))
        groups = joint_groups(profile)
        self.assertEqual(groups['both_arms'], groups['left_arm'] + groups['right_arm'])
        self.assertEqual(len(groups['both_arms']), 14)
        with self.assertRaises(ValueError):
            joint_groups(dict(profile, right_joints=groups['left_arm']))

    def test_moving_descendants_and_payloads(self):
        profile = dict(load_profile(profile_path('lycus.yml')), left_joints=['l'], right_joints=['r'])
        joints = ET.fromstring("""
            <robot>
              <joint name="l"><parent link="base"/><child link="elbow"/></joint>
              <joint name="fixed"><parent link="elbow"/><child link="left_arm_ee_link"/></joint>
              <joint name="r"><parent link="base"/><child link="right_arm_ee_link"/></joint>
            </robot>""").findall('joint')
        kin = dict(tool_frames=list(profile['ee_links'].values()),
                   collision_link_names=['base', 'elbow', 'left_gripper_base', 'right_gripper_base'],
                   self_collision_ignore={'base': ['prior']})
        moving = configure_group(kin, profile, joints, 'left_arm')
        self.assertEqual(kin['lock_joints'], {'r': 0.0})
        payload = 'pick_place_left_arm_payload'
        self.assertEqual(moving, {'elbow', 'left_arm_ee_link', payload})
        self.assertEqual(kin['extra_collision_spheres'][payload], 27)
        ignored = kin['self_collision_ignore']
        self.assertIn('prior', ignored['base'])
        self.assertIn('right_gripper_base', ignored['base'])
        self.assertNotIn('elbow', ignored['base'])
        self.assertNotIn('elbow', ignored[payload])
        self.assertIn('left_gripper_left_jaw', ignored[payload])
        self.assertIn(payload, ignored['left_gripper_left_jaw'])
        with self.assertRaises(ValueError):
            configure_group(kin, profile, joints[:1], 'both_arms')

    def test_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'robot.urdf'
            path.write_text("""
                <robot>
                  <link name="base"/>
                  <link name="tool">
                    <collision><origin xyz="2 0 0"/><geometry><box size="2 2 2"/></geometry></collision>
                    <collision><geometry><sphere radius="0.5"/></geometry></collision>
                  </link>
                  <joint name="j"><parent link="base"/><child link="tool"/></joint>
                  <link name="other"><collision><geometry><cylinder radius="1" length="2"/></geometry></collision></link>
                </robot>""")
            kin = dict(base_link='base', collision_link_names=['base', 'tool'])
            [(name, mesh)] = collision_meshes(path, kin)
            self.assertEqual(name, 'tool')
            np.testing.assert_allclose(mesh.bounds, [[-.5, -1., -1.], [3., 1., 1.]])
            for link in ['missing', 'other']:
                with self.assertRaises(ValueError):
                    list(collision_meshes(path, dict(kin, collision_link_names=[link])))


if __name__ == '__main__':
    unittest.main()
