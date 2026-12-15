#!/usr/bin/env python3
"""Export link-local collision meshes for the native FCL runtime."""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import yaml

from export_robot_config import descendants, load_profile, profile_path


def collision_part(collision: ET.Element, directory: Path) -> trimesh.Trimesh:
    geometry = collision.find('geometry')
    if geometry is None:
        raise ValueError('Missing collision geometry')
    mesh = geometry.find('mesh')
    if mesh is not None:
        filename = mesh.attrib['filename']
        if '://' in filename:
            raise ValueError(f'Unresolved mesh URI: {filename}')
        part = trimesh.load(directory / filename, force='mesh')
        part.apply_scale(np.fromstring(mesh.get('scale', '1 1 1'), sep=' '))
    elif (box := geometry.find('box')) is not None:
        part = trimesh.creation.box(np.fromstring(box.attrib['size'], sep=' '))
    elif (sphere := geometry.find('sphere')) is not None:
        part = trimesh.creation.icosphere(radius=float(sphere.attrib['radius']))
    elif (cylinder := geometry.find('cylinder')) is not None:
        part = trimesh.creation.cylinder(radius=float(cylinder.attrib['radius']),
                                         height=float(cylinder.attrib['length']))
    else:
        raise ValueError(f'Unsupported collision geometry: {ET.tostring(geometry, encoding="unicode")}')
    origin = collision.find('origin')
    if origin is not None:
        transform = trimesh.transformations.euler_matrix(*np.fromstring(origin.get('rpy', '0 0 0'), sep=' '))
        transform[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        part.apply_transform(transform)
    return part


def collision_meshes(urdf: Path, kin: dict) -> Iterator[tuple[str, trimesh.Trimesh]]:
    root = ET.parse(urdf).getroot()
    links = {link.attrib['name']: link for link in root.findall('link')}
    reachable = descendants(root.findall('joint'), {kin['base_link']})
    for name in kin['collision_link_names']:
        if name not in links:
            raise ValueError(f'URDF missing configured collision link: {name}')
        parts = [collision_part(item, urdf.parent) for item in links[name].findall('collision')]
        if not parts:
            continue
        if name not in reachable:
            raise ValueError(f'Disconnected collision link: {name}')
        yield name, trimesh.util.concatenate(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--curobo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--robot', default='lycus.yml')
    args = parser.parse_args()
    sys.path.insert(0, str(args.curobo.resolve()))
    from curobo.config_io import load_yaml
    from curobo.content import get_assets_path, get_robot_configs_path

    profile = profile_path(args.robot)
    policy = load_profile(profile).get('fcl_self_collision')
    if policy:
        path = profile.parents[1] / policy
        ignored = yaml.safe_load(path.read_text())['self_collision_ignore']
        if not isinstance(ignored, dict) or not all(isinstance(v, list) for v in ignored.values()):
            raise ValueError(f'Invalid FCL exclusion policy: {path}')
    robot = Path(get_robot_configs_path()) / args.robot
    kin = load_yaml(str(robot))['robot_cfg']['kinematics']
    urdf = Path(kin.get('external_asset_path') or get_assets_path()) / kin['urdf_path']
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (name, mesh) in enumerate(collision_meshes(urdf, kin)):
        vertices = np.ascontiguousarray(mesh.vertices, dtype='<f8')
        faces = np.ascontiguousarray(mesh.faces, dtype='<i4')
        vertex_file, face_file = f'mesh_{index}.f64', f'mesh_{index}.i32'
        vertices.tofile(output / vertex_file)
        faces.tofile(output / face_file)
        rows.append(dict(link=name, vertices=vertex_file, faces=face_file, vertex_count=len(vertices),
                         face_count=len(faces), watertight=bool(mesh.is_watertight)))
    if not rows:
        raise ValueError('No robot collision geometry')
    shutil.copy2(robot, output / 'robot.yml')
    shutil.copy2(urdf, output / 'robot.urdf')
    (output / 'geometry.yaml').write_text(yaml.safe_dump(dict(meshes=rows), sort_keys=False))
    print('EXPORTED_GEOMETRY', len(rows), flush=True)


if __name__ == '__main__':
    main()
