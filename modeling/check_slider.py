"""blender -b assets/hamburger/hamburger.blend -P modeling/check_slider.py -- 0.07,0.14,0.27 Lettuce_1 Lettuce_2

Poses the burger as the viewer's slider does and prints how deep each named piece overlaps the others.
"""
import re
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).parent))

VIEWER = (Path(__file__).parent.parent / "viewer" / "hamburger.js").read_text()
GAPS = [(name, {k: float(v) for k, v in re.findall(r"(\w+): ([\d.]+)", body)})
        for name, body in re.findall(r"^  (\w+): \{ (open: .*?) \},", VIEWER, re.M)]
MELTED_BY = float(re.search(r"MELTED_BY = ([\d.]+)", VIEWER)[1])
CRUSHED_BY = float(re.search(r"CRUSHED_BY = ([\d.]+)", VIEWER)[1])
PEELS_FROM = float(re.search(r"PEELS_FROM = ([\d.]+)", VIEWER)[1])
PEELS_FOR = float(re.search(r"PEELS_FOR = ([\d.]+)", VIEWER)[1])
UP, ASKEW = Vector((0.013, 0.021, 1)), Vector((0.017, -0.011, -1))


def journey(opening, layer):
    delay = (1 - PEELS_FROM - PEELS_FOR) / (len(GAPS) - 1)
    x = min(max((opening - PEELS_FROM - delay * (len(GAPS) - 1 - layer)) / PEELS_FOR, 0), 1)
    return x ** 3 * (x * (6 * x - 15) + 10)


def pose(opening):
    crumple = min(max((opening - MELTED_BY) / (CRUSHED_BY - MELTED_BY), 0), 1)
    t = min(opening / MELTED_BY, 1)
    unmelted = t * t * (3 - 2 * t)
    height, lifts = 0, {}
    for layer, (name, gap) in enumerate(GAPS):
        closed = gap.get("crumpled", 0) * crumple + gap.get("unsquished", 0) * unmelted
        height += closed + (gap["open"] - closed) * journey(opening, layer)
        lifts[name] = height
    points, trees = {}, {}
    for obj in bpy.data.objects:
        layer = next((name for name in lifts if obj.name.startswith(name)), None)
        if obj.type != "MESH" or layer is None:
            continue
        co = np.empty(len(obj.data.vertices) * 3)
        obj.data.vertices.foreach_get("co", co)
        keys = obj.data.shape_keys
        if keys:
            base, moment = co.copy(), (1 - t) * 4
            weights = {"Relaxed": crumple if layer.startswith("Lettuce") else unmelted}
            if layer == "Sauce":
                weights = {f"Flow_{i}": max(0, 1 - abs(moment - i)) * (1 - crumple) for i in range(4)} | {"Relaxed": crumple}
            for name, weight in weights.items():
                shape = np.empty_like(co)
                keys.key_blocks[name].data.foreach_get("co", shape)
                co += (shape - base) * weight
        world = co.reshape(-1, 3) @ np.array(obj.matrix_world)[:3, :3].T + np.array(obj.matrix_world)[:3, 3]
        world[:, 2] += lifts[layer]
        points[obj.name] = [Vector(p) for p in world * 100]
        trees[obj.name] = BVHTree.FromPolygons(points[obj.name], [p.vertices[:] for p in obj.data.polygons])
    return points, trees


def encloses(tree, point):
    for direction in (UP, ASKEW):
        crossings, origin = 0, point
        while (hit := tree.ray_cast(origin, direction)[0]) is not None:
            crossings += 1
            origin = hit + direction * 1e-4
        if crossings % 2 == 0:
            return False
    return True


args = sys.argv[sys.argv.index("--") + 1:]
for opening in map(float, args[0].split(",")):
    points, trees = pose(opening)
    for a in args[1:]:
        for b in trees:
            if a == b:
                continue
            crossing = len({i for i, _ in trees[a].overlap(trees[b])})
            if not crossing:
                continue
            depth = max((trees[y].find_nearest(p)[3] for x, y in ((a, b), (b, a)) for p in points[x] if encloses(trees[y], p)), default=0)
            print(f"CLIP slider {opening:.2f}: {a} x {b}: {crossing} faces, {depth:.2f} cm")
