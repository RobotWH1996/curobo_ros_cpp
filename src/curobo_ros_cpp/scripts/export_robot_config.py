"""Robot configuration shared by the offline CUDA and geometry exporters."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml


def profile_path(robot: str) -> Path:
    """Find the same robot profile that the ROS node loads, without importing ROS."""
    script = Path(__file__).resolve()
    config = script.parents[1] / 'config'
    if not (config / 'robots').is_dir():
        config = script.parents[2] / 'share' / 'curobo_ros_cpp' / 'config'
    path = config / 'robots' / (Path(robot).stem.lower() + '.yaml')
    if not path.is_file():
        raise FileNotFoundError(f'Missing robot profile for {robot}: {path}')
    return path


def load_profile(path: Path) -> dict:
    profile = yaml.safe_load(path.read_text())
    if profile['robot_id'] != path.stem:
        raise ValueError(f'robot_id does not match profile: {path}')
    return profile


def joint_groups(profile: dict) -> dict[str, list[str]]:
    left, right = profile['left_joints'], profile['right_joints']
    if not all(isinstance(arm, list) and arm for arm in (left, right)):
        raise ValueError('Both arms require a joint list')
    both = left + right
    if not all(isinstance(name, str) and name for name in both) or len(set(both)) != len(both):
        raise ValueError('Invalid or duplicate arm joint names')
    return {'left_arm': left, 'right_arm': right, 'both_arms': both}


def descendants(joints: list[ET.Element], roots: set[str], extra_links=()) -> set[str]:
    children = defaultdict(list)
    for joint in joints:
        children[joint.find('parent').attrib['link']].append(joint.find('child').attrib['link'])
    for link in extra_links:
        children[link['parent_link_name']].append(link['link_name'])
    pending = list(roots)
    result = set()
    while pending:
        name = pending.pop()
        if name not in result:
            result.add(name)
            pending.extend(children[name])
    return result


def add_payload_links(kin: dict, profile: dict) -> None:
    """Reserve the same inactive payload slots and allowed tool contacts as the runtime."""
    jaws = profile.get('jaw_links')
    if not jaws:
        return
    bases = {s: profile['gripper_base_link'].format(side=s) for s in ('left', 'right')}
    if not set(bases.values()).issubset(kin['collision_link_names']):
        return
    links = kin.setdefault('extra_links', {})
    spheres = kin.setdefault('extra_collision_spheres', {})
    ignored = kin.setdefault('self_collision_ignore', {})
    for side, base in bases.items():
        group = side + '_arm'
        tool = profile['ee_links'][group]
        if tool not in kin.get('tool_frames', []):
            continue
        name = profile['payload_link'].format(group=group)
        links[name] = dict(link_name=name, parent_link_name=tool, joint_name=name + '_joint',
                           joint_type='FIXED', fixed_transform=[0, 0, 0, 1, 0, 0, 0])
        spheres[name] = 27
        if name not in kin['collision_link_names']:
            kin['collision_link_names'].append(name)
        contacts = [tool, base, *(jaw.format(side=side) for jaw in jaws)]
        ignored[name] = list(dict.fromkeys(contacts))
        for link in contacts:
            if name not in ignored.setdefault(link, []):
                ignored[link].append(name)


def configure_group(kin: dict, profile: dict, joints: list[ET.Element], group: str) -> set[str]:
    """Lock the other arm and exclude only additional static/static collision pairs."""
    groups = joint_groups(profile)
    active = set(groups[group])
    child = {joint.attrib['name']: joint.find('child').attrib['link'] for joint in joints}
    unknown = set(groups['both_arms']) - child.keys()
    if unknown:
        raise ValueError(f'Unknown motion joints: {sorted(unknown)}')
    add_payload_links(kin, profile)
    for joint in groups['both_arms']:
        if joint not in active:
            kin.setdefault('lock_joints', {})[joint] = 0.0
    moving = descendants(joints, {child[name] for name in active}, kin.get('extra_links', {}).values())
    static = set(kin['collision_link_names']) - moving
    ignored = kin.setdefault('self_collision_ignore', {})
    for link in sorted(static):
        ignored[link] = sorted(set(ignored.get(link, ())) | (static - {link}))
    return moving
