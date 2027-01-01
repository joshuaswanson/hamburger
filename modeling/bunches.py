"""Parts made of many pieces that share one mesh and one texture, for build_taco.py."""

import bpy
import numpy as np
from mathutils import Matrix, Vector

import build_hamburger as studio
from surfaces import Surface


def spun(points, yaw=0.0, pitch=0.0, roll=0.0):
    turn = np.array(Matrix.Rotation(yaw, 3, "Z") @ Matrix.Rotation(pitch, 3, "Y") @ Matrix.Rotation(roll, 3, "X"))
    return points @ turn.T


def moved(surface, points):
    return Surface(points, surface.color, surface.roughness, surface.uv_radius, surface.seam_row, surface.ring, surface.strip)


def detail(high, low):
    share = 0.8 if studio.SHARD else 0.42
    return tuple(int(n * share) for n in high), low


def turn_between(rest, placed):
    """The rotation that takes a cluster of balls to where it lies, and its middle there."""
    u, _, vt = np.linalg.svd((placed - placed.mean(0)).T @ (rest - rest.mean(0)))
    u[:, 2] *= np.sign(np.linalg.det(u @ vt))
    return u @ vt, placed.mean(0)


def lumps(make, seeds, packed, loose, sizes, balls_of):
    """Rigid pieces at rest in the shell and laid out loose, each a high and low list."""
    lying, freed = ([[], []] for _ in range(2))
    for seed, here, there in zip(seeds, packed, loose):
        rest = balls_of(seed)
        turn, middle = turn_between(rest, here)
        for k, (size, fine) in enumerate(zip(sizes, (1.0, 0.0))):
            piece = make(*size, fine, seed, turn)
            points = (piece.points - rest.mean(0)) @ turn.T
            lying[k].append(moved(piece, points + middle))
            freed[k].append(moved(piece, points + there.mean(0)))
    return lying, freed


class Filling:
    """Where pile.py left the pieces of every layer."""

    def __init__(self, path):
        saved = np.load(path)
        self.saved = {name: saved[name] for name in saved.files}

    def __getitem__(self, layer):
        cuts = np.cumsum(self.saved[f"{layer}_counts"])[:-1]
        return self.saved[f"{layer}_seeds"].tolist(), *(np.split(self.saved[f"{layer}_{state}"], cuts) for state in ("packed", "loose"))


def middle_of(pieces):
    points = np.concatenate([p.points.reshape(-1, 3) for p in pieces])
    return 0.5 * (points.min(0) + points.max(0))


def about_its_place(lying, freed):
    """The loose layer centred on where the packed one lies, so that only its lift moves it."""
    shift = middle_of(lying[0]) - middle_of(freed[0])
    return [[moved(p, p.points + shift) for p in pile] for pile in freed]


def lift_straight(lamps_rise):
    """An `arrange` that lifts each layer straight up, the lamps rising with it."""
    homes = {}

    def arrange(objects, pose):
        lamps = [o for o in bpy.data.objects if o.type == "LIGHT"]
        for obj in (*lamps, *objects):
            home = homes.setdefault(obj.name, obj.location.copy())
            if obj.type == "LIGHT":
                lift = lamps_rise if pose == "open" else 0
            else:
                lift = studio.lift_of(obj.name, studio.POSES[pose]) if studio.POSES[pose] else 0
                if obj.data.shape_keys and "Relaxed" in obj.data.shape_keys.key_blocks:
                    obj.data.shape_keys.key_blocks["Relaxed"].value = float(studio.is_relaxed(obj, pose))
            obj.location = home + Vector((0, 0, lift))

    return arrange


class Assembly:
    """Places parts, each a bunch of pieces, turned about the vertical to face the camera."""

    def __init__(self, title, materials, yaw):
        self.materials, self.yaw = materials, yaw
        self.high, self.game = (bpy.data.collections.new(n) for n in (title, f"{title}_Game"))
        for collection in (self.high, self.game):
            bpy.context.scene.collection.children.link(collection)
        self.parts = []

    def facing_camera(self, surface):
        return moved(surface, spun(surface.points, self.yaw))

    def add(self, name, material, texture, high, low, relaxed=None, sheets=(1, 1)):
        """`high`, `low` and `relaxed` (a high and low pair) are lists of surfaces, one per piece."""
        high, low, *relaxed = ([self.facing_camera(s) for s in side] for side in (high, low, *(relaxed or ())))
        item = studio.Ingredient(name, material, None, None, None, texture)
        wanted = studio.SHARD and studio.in_shard(len(self.parts), name)
        item.in_shard = bool(wanted)
        everything = np.concatenate([s.points.reshape(-1, 3) for s in high])
        center = 0.5 * (everything.min(0) + everything.max(0))
        objects = []
        for suffix, pieces, loose, collection in (("", high, relaxed[0] if relaxed else None, self.high), ("_game", low, relaxed[1] if relaxed else None, self.game)):
            bunch = self.bunch(pieces, sheets, center)
            mesh = studio.mesh_from_arrays(name + suffix, *bunch)
            obj = studio.new_object(name + suffix, mesh, collection, self.materials[material], center)
            if loose:
                studio.add_shape(obj, np.concatenate([studio.grid_vertices(s) for s in loose]) - center, "Relaxed")
            objects.append(obj)
        self.parts.append((item, *objects))
        print("built", name, len(objects[0].data.vertices), len(objects[1].data.polygons), "z", round(everything[:, 2].min(), 2), round(everything[:, 2].max(), 2), flush=True)

    @staticmethod
    def bunch(pieces, sheets, center):
        columns, rows = sheets
        parts, start = [], 0
        for index, piece in enumerate(pieces):
            verts, loops, counts, uvs, color, rough = studio.grid_mesh(piece)
            cell = np.array([index % columns, index // columns])
            parts.append((verts - center, loops + start, counts, (uvs + cell) / [columns, rows], color, rough))
            start += len(verts)
        return [np.concatenate(column) for column in zip(*parts)]
