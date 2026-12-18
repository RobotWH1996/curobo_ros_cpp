#!/usr/bin/env python3
"""Fit collision spheres to FCL triangles in link coordinates, in metres.

Uses only the geometry cache and the robot's existing sphere list. An envelope
sets the fitting resolution, never the planner's collision or pose tolerances.
"""
import argparse
import fnmatch
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
import yaml


def uncovered(triangles: np.ndarray, balls: np.ndarray, edge: float,
              proof: list | None = None, required: np.ndarray | None = None) -> np.ndarray:
    """Certify triangles by convexity, bisecting only undecided longest edges."""
    small = []
    pending = triangles
    while len(pending):
        if len(balls):
            def missing(block):
                d = cdist(block.reshape(-1, 3), balls[:, :3], 'sqeuclidean')
                farthest = d.reshape(len(block), 3, -1).max(axis=1)
                covered = farthest <= balls[:, 3] ** 2
                if proof is not None:
                    proof.append(np.packbits(covered, axis=1))
                if required is not None:
                    rows = np.flatnonzero(covered.any(axis=1))
                    choice = (farthest[rows] / balls[:, 3] ** 2).argmin(axis=1)
                    np.maximum.at(required, choice, farthest[rows, choice])
                return ~covered.any(axis=1)
            mask = np.concatenate([missing(pending[i:i+4096]) for i in range(0, len(pending), 4096)])
            pending = pending[mask]
            if not len(pending):
                break
        lengths = ((pending - np.roll(pending, -1, axis=1)) ** 2).sum(axis=2)
        split = lengths.max(axis=1) > edge ** 2
        if not split.all():
            small.append(pending[~split])
        order = (lengths[split].argmax(axis=1)[:, None] + np.arange(3)) % 3
        a, b, c = pending[split][np.arange(len(order))[:, None], order].transpose(1, 0, 2)
        mid = (a + b) * .5
        pending = np.concatenate([np.stack((a, mid, c), 1), np.stack((b, mid, c), 1)])
    return np.concatenate(small) if small else np.empty((0, 3, 3))


def candidates(triangles: np.ndarray, slack: float) -> tuple[np.ndarray, np.ndarray]:
    # The distance transform finds large inscribed balls in a dilated surface.
    # Flood filling after dilation also works with unstitched CAD seams.
    step = slack / 8.
    vertices = triangles.reshape(-1, 3)
    if np.prod(np.ceil(np.ptp(vertices, axis=0) / step) + 21) > 20_000_000:
        raise ValueError('Grid too large for offline fit. Increase the envelope.')
    samples = uncovered(triangles, np.empty((0, 4)), 1.5 * step).reshape(-1, 3)
    lo = vertices.min(axis=0) - 10 * step
    cells = np.rint((samples - lo) / step).astype(int)
    shape = cells.max(axis=0) + 11
    outside = np.ones(shape, dtype=bool)
    outside[tuple(cells.T)] = False
    cloud = np.argwhere(~outside)
    occupied = ndimage.binary_fill_holes(ndimage.distance_transform_edt(outside) <= 7.)
    distance = ndimage.distance_transform_edt(occupied)
    # Reserve a half voxel diagonal between each sphere and unoccupied cells.
    cells = np.argwhere((distance > 3.) & (distance >= ndimage.maximum_filter(distance, 5) - 2.))
    radii = (distance[tuple(cells.T)] - np.sqrt(3.) / 2.) * step
    balls = np.column_stack((lo + cells * step, radii))
    return balls, lo + cloud * step


def fit(triangles: np.ndarray, slack: float) -> np.ndarray:
    if not np.isfinite(slack) or slack <= 0. or not len(triangles) or not np.isfinite(triangles).all():
        raise ValueError('Expected finite triangles and a positive envelope')
    choices, samples = candidates(triangles, slack)
    # Keep the largest ball per region, then the largest covering each site.
    order = np.argsort(-choices[:, 3], kind='stable')
    choices = choices[order]
    step = slack / 8.
    _, regions = np.unique(np.floor(choices[:, :3] / (2 * step)), axis=0, return_index=True)
    choices = choices[regions]
    _, ids = np.unique(np.floor(samples / (2 * step)), axis=0, return_index=True)
    sites = samples[ids]
    selected = []
    for i in range(0, len(sites), 512):
        d = cdist(sites[i:i+512], choices[:, :3])
        eligible = d + step <= choices[:, 3]
        scores = np.where(eligible, choices[:, 3], -np.inf)
        selected.extend(scores.argmax(axis=1)[eligible.any(axis=1)])
    pool = choices[np.unique(np.asarray(selected, dtype=int))]
    picked = []
    for _ in range(len(pool)):
        if not len(sites):
            break
        d = cdist(sites, pool[:, :3])
        cover = d <= pool[:, 3] - step
        counts = cover.sum(axis=0)
        best = counts.argmax()
        if counts[best] == 0:
            break
        picked.append(pool[best])
        sites = sites[~cover[:, best]]
    # Close residual seams using actual triangles, not voxel centres.
    pending = uncovered(triangles, np.asarray(picked), step)
    while len(pending):
        point = pending[0].mean(axis=0)
        idx = np.flatnonzero(np.linalg.norm(choices[:, :3] - point, axis=1) + step <= choices[:, 3])
        if len(idx):
            ball = choices[idx[choices[idx, 3].argmax()]]
        else:
            ball = np.r_[point, slack / 2.]
        picked.append(ball)
        pending = uncovered(pending, ball[None, :], step)
    balls = np.round(picked, 7)
    balls[:, 3] += 1e-6
    proof = []
    if len(uncovered(triangles, balls, step / 8., proof)):
        raise ValueError('Uncertified mesh surface after rounding')
    # Each distinct row names all spheres that individually enclose a face
    # or a certified subface. Drop small redundant balls without any gaps.
    constraints = np.unpackbits(np.unique(np.vstack(proof), axis=0), axis=1, count=len(balls))
    constraints = constraints[constraints.any(axis=1)]
    counts = constraints.sum(axis=1)
    keep = np.ones(len(balls), dtype=bool)
    for i in np.argsort(balls[:, 3], kind='stable'):
        if not np.any((counts == 1) & (constraints[:, i] != 0)):
            counts -= constraints[:, i]
            keep[i] = False
    balls = balls[keep]
    # Fit each radius to its assigned subfaces. Keep the robot's own buffer
    # separate; it is added exactly once at export time.
    required = np.zeros(len(balls))
    if len(uncovered(triangles, balls, step / 8., required=required)):
        raise ValueError('Lost coverage during pruning')
    balls[:, 3] = np.ceil(np.sqrt(required) * 1e6) * 1e-6 + 1e-6
    balls = balls[required > 0.]
    if len(uncovered(triangles, balls, step / 8.)):
        raise ValueError('Lost coverage during radius minimization')
    return balls


def bisect_faces(faces: np.ndarray) -> np.ndarray:
    edges = np.linalg.norm(faces - np.roll(faces, -1, axis=1), axis=2)
    order = (edges.argmax(axis=1)[:, None] + np.arange(3)) % 3
    a, b, c = faces[np.arange(len(faces))[:, None], order].transpose(1, 0, 2)
    mid = (a + b) / 2
    return np.concatenate([np.stack([a, mid, c], 1), np.stack([b, mid, c], 1)])


def refine_centers(triangles: np.ndarray, original: np.ndarray) -> np.ndarray:
    """Minimize the radius of each assigned patch, penalizing new overhang."""
    faces = triangles
    for _ in range(25):
        edges = np.linalg.norm(faces - np.roll(faces, -1, axis=1), axis=2)
        large = edges.max(axis=1) > .005
        if not large.any():
            break
        faces = np.concatenate([faces[~large], bisect_faces(faces[large])])
    balls = original.copy()
    for _ in range(4):
        patches = [[] for _ in balls]
        pending = faces
        for _ in range(24):
            if not len(pending):
                break
            unresolved = []
            for begin in range(0, len(pending), 2048):
                block = pending[begin:begin+2048]
                dist = cdist(block.reshape(-1, 3), balls[:, :3])
                score = dist.reshape(len(block), 3, -1).max(1) - balls[:, 3]
                best = score.argmin(1)
                inside = score.min(1) <= 1e-9
                for k in np.unique(best[inside]):
                    patches[k].append(block[inside & (best == k)].reshape(-1, 3))
                unresolved.append(block[~inside])
            pending = bisect_faces(np.concatenate(unresolved))
        if len(pending):
            raise ValueError('Cannot assign full mesh to covered patches')
        for k, patch in enumerate(patches):
            if not patch:
                continue
            vertices = np.unique(np.vstack(patch), axis=0)
            if len(vertices) > 4 and np.linalg.matrix_rank(vertices - vertices[0]) == 3:
                vertices = vertices[ConvexHull(vertices).vertices]
            center, radius = original[k, :3], original[k, 3]

            def cost(x):
                needed = np.linalg.norm(vertices - x, axis=1).max()
                overhang = max(0., needed + np.linalg.norm(x - center) - radius)
                return needed + .65 * overhang

            proposal = minimize(cost, balls[k, :3], method='Nelder-Mead',
                                options=dict(xatol=1e-6, fatol=1e-6)).x
            if cost(proposal) < cost(balls[k, :3]):
                balls[k, :3] = proposal
            balls[k, 3] = np.linalg.norm(vertices - balls[k, :3], axis=1).max() + 2e-6
    if len(uncovered(triangles, balls, .0001)):
        raise ValueError('Center refinement lost mesh coverage')
    return balls


def extend_coverage(triangles: np.ndarray, original: np.ndarray, fitted: np.ndarray) -> np.ndarray:
    """Preserve the original envelope and add only necessary new spheres."""
    balls = np.vstack((original, fitted))
    proof = []
    if len(uncovered(triangles, balls, .0001, proof)):
        raise ValueError('Incomplete mesh coverage')
    # Ignore subdivided parents. Every certified leaf must retain one enclosing ball.
    covers = np.unpackbits(np.unique(np.vstack(proof), axis=0), axis=1, count=len(balls))
    counts = covers.sum(axis=1)
    keep = np.ones(len(balls), dtype=bool)
    for i in len(original) + np.argsort(fitted[:, 3], kind='stable'):
        if not np.any((counts == 1) & (covers[:, i] != 0)):
            counts -= covers[:, i]
            keep[i] = False
    result = balls[keep]
    if len(uncovered(triangles, result, .0001)):
        raise ValueError('Coverage lost while removing redundant additions')
    return result


def replace_links(text: str, changes: dict[str, np.ndarray]) -> str:
    node = yaml.compose(text)
    for key in ('robot_cfg', 'kinematics', 'collision_spheres'):
        node = next(value for name, value in node.value if name.value == key)
    lines = text.splitlines(keepends=True)
    for key, values in reversed(node.value):
        if key.value not in changes:
            continue
        start = key.start_mark.line + 1
        stop = values.end_mark.line
        indent = ' ' * key.start_mark.column
        if not isinstance(values, yaml.SequenceNode) or values.flow_style:
            raise ValueError('Expected an indented sphere list')
        while stop > start and (not lines[stop-1].strip() or lines[stop-1].lstrip().startswith('#')):
            stop -= 1
        lines[start:stop] = [f'{indent}- center: [{x}, {y}, {z}]\n{indent}  radius: {r}\n'
                             for x, y, z, r in changes[key.value].tolist()]
    return ''.join(lines)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('geometry', type=Path)
    cli.add_argument('robot', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--links', nargs='+', required=True, help='Link name patterns')
    cli.add_argument('--refine-centers', action='store_true',
                     help='Refine centers on certified mesh patches after fitting')
    cli.add_argument('--preserve-existing', action='store_true',
                     help='Keep the original spheres unchanged and cover gaps with additional spheres')
    cli.add_argument('--convex', action='store_true',
                     help='Also cover each mesh convex hull for convex-mesh simulators')
    cli.add_argument('--envelope-mm', type=float, default=16.,
                     help='Offline surface fitting scale in millimetres, independent of collision padding')
    args = cli.parse_args()
    root = args.geometry
    text = args.robot.read_text()
    model = yaml.safe_load(text)
    original = model['robot_cfg']['kinematics']['collision_spheres']
    for pattern in args.links:
        if not any(fnmatch.fnmatchcase(name, pattern) for name in original):
            cli.error(f'No collision link matches {pattern!r}')
    meshes = yaml.safe_load((root / 'geometry.yaml').read_text())['meshes']
    changes = {}
    for link in original:
        if not any(fnmatch.fnmatchcase(link, pat) for pat in args.links):
            continue
        parts, hulls = [], []
        for mesh in meshes:
            if mesh['link'] != link:
                continue
            vertices = np.fromfile(root / mesh['vertices'], dtype='<f8').reshape(-1, 3)
            faces = np.fromfile(root / mesh['faces'], dtype='<i4').reshape(-1, 3)
            if faces.min() < 0 or faces.max() >= len(vertices):
                raise ValueError(f'Invalid indices in {link}')
            parts.append(vertices[faces])
            if args.convex and np.linalg.matrix_rank(vertices - vertices[0]) == 3:
                hulls.append(vertices[ConvexHull(vertices).simplices])
        if not parts:
            raise ValueError(f'No FCL mesh for {link}')
        triangles = np.concatenate(parts + hulls)
        balls = fit(triangles, args.envelope_mm / 1000.)
        if args.refine_centers:
            balls = refine_centers(triangles, balls)
        if args.preserve_existing:
            prior = np.array([[*s['center'], s['radius']] for s in original[link]]).reshape(-1, 4)
            if np.any(prior[:, 3] <= 0):
                raise ValueError(f'Cannot extend placeholder sphere slots in {link}')
            balls = extend_coverage(triangles, prior, balls)
        changes[link] = balls
        print(f'{link} {len(original[link])} -> {len(balls)}, {len(triangles)} faces certified', flush=True)
    if not changes or args.output.resolve() == args.robot.resolve():
        raise ValueError('Need matching links and a separate output file')
    out = replace_links(text, changes)
    for link, balls in changes.items():
        original[link] = [dict(center=row[:3], radius=row[3]) for row in balls.tolist()]
    if yaml.safe_load(out) != model:
        raise ValueError('Updated YAML differs outside selected sphere lists')
    args.output.write_text(out)


if __name__ == '__main__':
    main()
