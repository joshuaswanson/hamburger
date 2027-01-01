"""blender -b assets/hamburger/hamburger.blend -P modeling/check_clipping.py -- Cheese Onion_1 Onion_2"""
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

CM = 100


def encloses(tree, point):
    """True when rays both up and down cross the surface an odd number of times."""
    for direction in (Vector((0.013, 0.021, 1)), Vector((0.017, -0.011, -1))):
        crossings, origin = 0, point
        while (hit := tree.ray_cast(origin, direction)[0]) is not None:
            crossings += 1
            origin = hit + direction * 1e-6
        if crossings % 2 == 0:
            return False
    return True


points, trees = {}, {}
for obj in bpy.data.objects:
    if obj.type == "MESH" and obj.name not in ("Sesame_Seeds", "Backdrop"):
        points[obj.name] = [obj.matrix_world @ v.co for v in obj.data.vertices]
        trees[obj.name] = BVHTree.FromPolygons(points[obj.name], [p.vertices[:] for p in obj.data.polygons])

for subject in sys.argv[sys.argv.index("--") + 1:]:
    for other, tree in trees.items():
        if other == subject:
            continue
        depths = [tree.find_nearest(p)[3] * CM for p in points[subject] if encloses(tree, p)]
        if depths:
            print(f"CLIP {subject} in {other}: {len(depths)} points, deepest {max(depths):.3f} cm")
