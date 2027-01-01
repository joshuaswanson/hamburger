"""blender -b -P modeling/build_hamburger.py -- [--preview] [--assembled] [--exploded] [--bake=SHARD/COUNT | --bake=Tomato_1,Patty] [--export] [--light=Cheese,Patty [--pose=open]] [--surroundings]

Every bake shard must finish before --export, which packs the maps they leave in baked_maps/.
"""
import math
import sys
from dataclasses import replace
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent))
import ingredients as food
from surfaces import HeightField, grid_normals

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PREVIEW = "--preview" in ARGS
EXPORT = "--export" in ARGS
SHARD = next((a.split("=")[1] for a in ARGS if a.startswith("--bake=")), None)
ONLY_POSE = next((a.split("=")[1] for a in ARGS if a.startswith("--pose=")), None)
LIT = next((a.split("=")[1].split(",") for a in ARGS if a.startswith("--light=")), None)
MAPS = Path(__file__).parent / "baked_maps"
PREVIEW_DENSITY, FULL_DENSITY = 0.45, 0.75
OUT = Path(__file__).parent.parent / "assets" / "hamburger"
CM = 0.01
BUN_SINK, PATTY_SINK = 1.05, 0.30
TOMATOES = ((-1.15, -1.65, 3.40), (3.85, 0.60, 1.90), (-0.70, 3.80, 1.90))


def grid_mesh(surface):
    """Vertices, vertex index per corner, corners per face, UV per corner, colour and roughness of a surface grid."""
    P = surface.points
    rows, cols = P.shape[:2]
    grid = np.arange(rows * cols).reshape(rows, cols)
    nxt = np.roll(grid, -1, 1)
    j = np.arange(cols)
    if surface.ring:
        below, below_nxt = np.roll(grid, -1, 0), np.roll(nxt, -1, 0)
        faces = np.stack([grid, below, below_nxt, nxt], -1).reshape(-1, 4)
        u0, u1 = np.broadcast_to(j / cols, grid.shape), np.broadcast_to((j + 1) / cols, grid.shape)
        v0 = np.broadcast_to((np.arange(rows) / rows)[:, None], grid.shape)
        v1 = v0 + 1 / rows
        uvs = np.stack([np.stack([u0, v0], -1), np.stack([u0, v1], -1),
                        np.stack([u1, v1], -1), np.stack([u1, v0], -1)], 2).reshape(-1, 2)
        verts, color, rough = P.reshape(-1, 3), surface.color.reshape(-1, 3), surface.roughness.reshape(-1)
        counts = np.full(len(faces), 4)
        loops = faces.reshape(-1)
    else:
        flat = np.clip(grid - (cols - 1), 0, (rows - 2) * cols + 1)
        flat[0], flat[-1] = 0, (rows - 2) * cols + 1
        nxt = np.roll(flat, -1, 1)
        pick = np.r_[0, np.arange(cols, (rows - 1) * cols), (rows - 1) * cols]
        verts = P.reshape(-1, 3)[pick]
        color, rough = surface.color.reshape(-1, 3)[pick], surface.roughness.reshape(-1)[pick]

        def disc(row, col, bottom):
            if surface.strip is not None:
                return np.stack([0.01 + 0.98 * surface.strip[row], 0.02 + 0.96 * col / cols], -1)
            angle = 2 * np.pi * col / cols
            radius = 0.49 * surface.uv_radius[row]
            flip = np.where(bottom, -1, 1)
            return np.stack([0.25 + 0.5 * bottom + 0.5 * flip * radius * np.cos(angle), 0.5 + radius * np.sin(angle)], -1)

        i, jj = np.meshgrid(np.arange(rows - 1), j, indexing="ij")
        bottom = i >= surface.seam_row
        corners = [(flat[:-1], i, jj), (flat[1:], i + 1, jj), (nxt[1:], i + 1, jj + 1), (nxt[:-1], i, jj + 1)]
        quad = np.stack([c[0] for c in corners], -1)
        uv = np.stack([disc(c[1], c[2], bottom) for c in corners], 2)
        keep = np.ones(quad.shape, bool)
        keep[0, :, 3] = False
        keep[-1, :, 2] = False
        counts = keep.sum(-1).reshape(-1)
        loops, uvs = quad[keep], uv[keep]

    return verts, loops, counts, uvs, color, rough


def mesh_from_surface(name, surface):
    return mesh_from_arrays(name, *grid_mesh(surface))


def mesh_from_arrays(name, verts, loops, counts, uvs, color, rough):
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    mesh.loops.add(len(loops))
    mesh.loops.foreach_set("vertex_index", loops.astype(np.int32))
    mesh.polygons.add(len(counts))
    mesh.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(counts)[:-1]].astype(np.int32))
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uvs.astype(np.float32).ravel())
    rgba = np.c_[np.clip(color, 0, 1), np.ones(len(color))]
    mesh.attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set("color", rgba.astype(np.float32).ravel())
    mesh.attributes.new("gloss", "FLOAT", "POINT").data.foreach_set("value", np.asarray(rough, np.float32))
    mesh.update(calc_edges=True)
    mesh.validate()
    mesh.shade_smooth()
    return mesh


def grid_vertices(surface):
    P = surface.points
    return P.reshape(-1, 3) if surface.ring else np.concatenate([P[:1, 0], P[1:-1].reshape(-1, 3), P[-1:, 0]])


def add_relaxed_shape(obj, surface, center, name="Relaxed"):
    add_shape(obj, grid_vertices(surface) - center, name)


def add_shape(obj, verts, name):
    if not obj.data.shape_keys:
        obj.shape_key_add(name="Basis")
    relaxed = obj.shape_key_add(name=name)
    relaxed.data.foreach_set("co", verts.astype(np.float32).ravel())
    relaxed.value = 0


def food_material(name, sss=0.0, sss_radius=(1, 0.4, 0.2), sss_scale=0.1, grain_scale=30.0, grain_bump=0.004,
                  grain_tint=0.12, translucency=0.0, coat=0.0, ior=1.45):
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    tint, gloss = nodes.new("ShaderNodeAttribute"), nodes.new("ShaderNodeAttribute")
    tint.attribute_name, gloss.attribute_name = "tint", "gloss"
    coords, grain = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = grain_scale
    grain.inputs["Detail"].default_value = 5
    links.new(coords.outputs["Object"], grain.inputs["Vector"])
    shade = nodes.new("ShaderNodeMapRange")
    shade.inputs["From Min"].default_value, shade.inputs["From Max"].default_value = 0.3, 0.7
    shade.inputs["To Min"].default_value, shade.inputs["To Max"].default_value = 1 - grain_tint, 1 + grain_tint
    links.new(grain.outputs["Fac"], shade.inputs["Value"])
    color = nodes.new("ShaderNodeVectorMath")
    color.operation, color.name = "SCALE", "BakeColor"
    links.new(tint.outputs["Color"], color.inputs[0])
    links.new(shade.outputs["Result"], color.inputs["Scale"])
    rough = nodes.new("ShaderNodeMath")
    rough.operation, rough.name = "MULTIPLY", "BakeRough"
    links.new(gloss.outputs["Fac"], rough.inputs[0])
    links.new(shade.outputs["Result"], rough.inputs[1])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = grain_bump
    links.new(grain.outputs["Fac"], bump.inputs["Height"])
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(color.outputs[0], bsdf.inputs["Base Color"])
    links.new(rough.outputs[0], bsdf.inputs["Roughness"])
    links.new(bump.outputs[0], bsdf.inputs["Normal"])
    bsdf.inputs["Subsurface Weight"].default_value = sss
    bsdf.inputs["Subsurface Radius"].default_value = sss_radius
    bsdf.inputs["Subsurface Scale"].default_value = sss_scale
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = 0.08
    bsdf.inputs["IOR"].default_value = ior
    shader = bsdf.outputs[0]
    if translucency:
        glow, blend = nodes.new("ShaderNodeBsdfTranslucent"), nodes.new("ShaderNodeMixShader")
        bright = nodes.new("ShaderNodeVectorMath")
        bright.operation = "MULTIPLY"
        bright.inputs[1].default_value = (1.5, 1.5, 0.8)
        links.new(color.outputs[0], bright.inputs[0])
        links.new(bright.outputs[0], glow.inputs["Color"])
        blend.inputs[0].default_value = translucency
        links.new(shader, blend.inputs[1])
        links.new(glow.outputs[0], blend.inputs[2])
        shader = blend.outputs[0]
    output = nodes.new("ShaderNodeOutputMaterial")
    output.name = "Output"
    links.new(shader, output.inputs["Surface"])
    return mat


def make_materials():
    m = food_material
    return {
        "bun": m("Bun", sss=0.12, sss_scale=0.12, grain_scale=26, grain_bump=0.004, grain_tint=0.10, coat=0.45),
        "sesame": m("Sesame", sss=0.35, sss_scale=0.05, grain_scale=22, grain_bump=0.004, grain_tint=0.08),
        "patty": m("Patty", sss=0.10, sss_radius=(1, 0.35, 0.2), sss_scale=0.08, grain_scale=22, grain_bump=0.004, grain_tint=0.14, coat=0.6),
        "cheese": m("Cheese", sss=0.45, sss_radius=(1, 0.55, 0.12), sss_scale=0.16, grain_scale=40, grain_bump=0.0015, grain_tint=0.04, coat=0.7),
        "sauce": m("Sauce", sss=0.25, sss_radius=(1, 0.4, 0.15), sss_scale=0.12, grain_scale=14, grain_bump=0.002, grain_tint=0.05),
        "lettuce": m("Lettuce", translucency=0.55, grain_scale=16, grain_bump=0.004, grain_tint=0.12),
        "tomato": m("Tomato", sss=0.45, sss_radius=(1, 0.18, 0.07), sss_scale=0.22, grain_scale=30, grain_bump=0.0025, grain_tint=0.06, coat=0.4),
        "pickle": m("Pickle", sss=0.35, sss_radius=(0.8, 1, 0.2), sss_scale=0.14, grain_scale=24, grain_bump=0.003, grain_tint=0.10, coat=0.4),
        "onion": m("Onion", sss=0.45, sss_radius=(1, 0.7, 0.8), sss_scale=0.18, grain_scale=20, grain_bump=0.002, grain_tint=0.05, coat=0.5),
    }


class Ingredient:
    def __init__(self, name, material, make, high, low, texture, contact=0.985, at=(0, 0), tilt=(0, 0)):
        self.name, self.material, self.make = name, material, make
        self.high, self.low, self.texture = high, low, texture
        self.contact, self.at, self.tilt = contact, at, tilt

    @property
    def is_soft(self):
        return self.material in ("cheese", "sauce", "lettuce", "onion", "pickle", "tomato", "patty")

    def build(self, detail, fine, **shape):
        surface = self.make(*detail, fine, **shape)
        rot = np.array(Matrix.Rotation(self.tilt[0], 3, "X") @ Matrix.Rotation(self.tilt[1], 3, "Y"))
        surface.points = surface.points @ rot.T
        return surface


def new_object(name, mesh, collection, material, location):
    obj = bpy.data.objects.new(name, mesh)
    mesh.materials.append(material)
    obj.location = location
    collection.objects.link(obj)
    return obj


def sesame_mesh(name, bun, detail):
    unit = food.sesame_seed(*detail)
    P, N = bun.points, grid_normals(bun.points)
    crust, normals = P[:bun.seam_row].reshape(-1, 3), N[:bun.seam_row].reshape(-1, 3)
    direction = crust - np.array([0, 0, P[..., 2].min() + 0.6])
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    verts, colors, faces, uvs = [], [], [], []
    rows, cols = unit.shape[:2]
    for index, (d, spin, dice) in enumerate(food.sesame_spots()):
        nearest = np.argmax(direction @ d)
        up = normals[nearest] + 0.10 * (dice[:3] - 0.5)
        up /= np.linalg.norm(up)
        side = np.cross(up, [np.cos(spin), np.sin(spin), 0.1])
        side /= np.linalg.norm(side)
        basis = np.stack([np.cross(side, up), side, up], -1)
        size = 0.200 + 0.040 * dice[3]
        points = (unit * size) @ basis.T + crust[nearest] + up * 0.022
        base = index * rows * cols
        verts.append(points.reshape(-1, 3))
        tone = np.array([0.93, 0.68, 0.49]) * (0.86 + 0.24 * dice[0]) * np.array([1, 0.95 + 0.06 * dice[1], 0.85 + 0.25 * dice[2]])
        tip = np.clip(unit[..., :1], 0, 1) ** 3
        colors.append((tone * (1 - 0.35 * tip)).reshape(-1, 3))
        ids = base + np.arange(rows * cols).reshape(rows, cols)
        nxt = np.roll(ids, -1, 1)
        faces.append(np.stack([ids[:-1], ids[1:], nxt[1:], nxt[:-1]], -1).reshape(-1, 4))
        cell = np.array([index % 14, index // 14]) / 14
        uvs.append(cell + (unit[..., :2].reshape(-1, 2) * 0.45 + 0.5) / 14)
    return scatter_mesh(name, verts, colors, faces, uvs, 0.42)


def crumbs_mesh(name, detail):
    verts, colors, faces, uvs = [], [], [], []
    seed_shape = food.sesame_seed(*detail)
    rows, cols = seed_shape.shape[:2]
    for index, (x, y, size, spin) in enumerate(food.table_crumbs()):
        is_seed = index % 9 == 4
        shape = seed_shape * 0.23 if is_seed else food.crumb_shape(*detail, index) * size
        turn = np.array(Matrix.Rotation(spin, 3, "Z"))
        points = shape @ turn.T + [x, y, 0]
        points[..., 2] -= points[..., 2].min()
        verts.append(points.reshape(-1, 3))
        tone = np.array([0.84, 0.67, 0.42] if is_seed else [0.68, 0.42, 0.19]) * (0.75 + 0.4 * (index * 0.37 % 1))
        colors.append(np.broadcast_to(tone, (rows * cols, 3)))
        ids = index * rows * cols + np.arange(rows * cols).reshape(rows, cols)
        nxt = np.roll(ids, -1, 1)
        faces.append(np.stack([ids[:-1], ids[1:], nxt[1:], nxt[:-1]], -1).reshape(-1, 4))
        cell = np.array([index % 14, index // 14]) / 14
        uvs.append(cell + (np.clip(shape[..., :2].reshape(-1, 2) / 0.23, -1, 1) * 0.45 + 0.5) / 14)
    return scatter_mesh(name, verts, colors, faces, uvs, 0.75)


def scatter_mesh(name, verts, colors, faces, uvs, roughness):
    verts, faces = np.concatenate(verts), np.concatenate(faces)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", np.concatenate(uvs)[faces.ravel()].astype(np.float32).ravel())
    rgba = np.c_[np.concatenate(colors), np.ones(len(verts))]
    mesh.attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set("color", rgba.astype(np.float32).ravel())
    mesh.attributes.new("gloss", "FLOAT", "POINT").data.foreach_set("value", np.full(len(verts), roughness, np.float32))
    mesh.shade_smooth()
    return mesh


def ingredient_stack(pickle_bed=None):
    n = lambda theta, rows: (theta, rows)
    I = Ingredient
    stack = [
        I("Bun_Bottom", "bun", food.bun_bottom, n(1400, 900), (128, 48), (4096, 2048)),
        I("Sauce", "sauce", food.sauce, n(1400, 380), (480, 48), (2048, 1024), contact=0.5),
    ]
    for i, (at, turn) in enumerate((((0.0, -1.2), 0.5), ((0.0, 1.2), 2.6))):
        stack.append(I(f"Lettuce_{i + 1}", "lettuce", lambda t, r, f, s=1 + 22 * i, at=at, turn=turn, **shape:
                       food.lettuce(t, r, f, seed=s, turn=turn, at=at, circles=TOMATOES, **shape),
                       n(2400, 420), (512, 52), (4096, 2048), contact=0.90, at=at))
    for i, (x, y, radius) in enumerate(TOMATOES):
        stack.append(I(f"Tomato_{i + 1}", "tomato", lambda t, r, f, s=i + 2, size=radius, **shape: food.tomato(t, r, f, seed=s, radius=size, **shape),
                       n(1000, 460), (112, 28), (2048, 1024), 0.97, (x, y), (0.02 * (i - 1), 0.025 * (1 - i))))
    stack += [
        I("Patty", "patty", food.patty, n(1500, 1000), (288, 132), (4096, 2048), 0.98),
        I("Cheese", "cheese", food.cheese, n(1100, 380), (192, 36), (2048, 1024)),
    ]
    for i, (x, y, radius, turn) in enumerate(((-3.15, -2.20, 2.15, 0.55), (2.70, -2.70, 2.15, -0.45), (2.00, 2.85, 1.90, 0.2),
                                              (-2.05, 2.85, 1.90, -0.7))):
        stack.append(I(f"Pickle_{i + 1}", "pickle", lambda t, r, f, s=i + 1, size=radius, turn=turn, at=(x, y), **shape:
                       food.pickle(t, r, f, pickle_bed(), seed=s, radius=size, turn=turn, at=at, **shape), n(800, 340), (80, 24), (2048, 1024),
                       0.93, (x, y)))
    for i, (center, radius) in enumerate((((-1.00, -2.15), 2.75), ((-0.97, -2.10), 1.99), ((-1.01, -2.05), 1.24),
                                            ((2.05, -0.10), 2.60), ((2.03, -0.06), 1.86), ((2.07, -0.02), 1.12))):
        ring = I(f"Onion_{i + 1}", "onion", None, n(1600, 200), (128, 24), (2048, 256), at=center)
        ring.radius, ring.seed = radius, i + 1
        stack.append(ring)
    stack.append(I("Bun_Top", "bun", food.bun_top, n(1400, 1100), (144, 72), (4096, 2048), 0.995, (0.05, 0.0), (-0.030, -0.010)))
    return stack


def in_shard(index, name):
    if "/" not in SHARD:
        return name in SHARD.split(",")
    shard, count = map(int, SHARD.split("/"))
    return index % count == shard


def assemble(materials):
    high = bpy.data.collections.new("Hamburger")
    game = bpy.data.collections.new("Hamburger_Game")
    for c in (high, game):
        bpy.context.scene.collection.children.link(c)
    field = HeightField()
    beds = {}
    onion_bed = None
    parts = []
    for index, item in enumerate(ingredient_stack(lambda: beds["pickle"])):
        coarse = (PREVIEW and item.material != "patty") or EXPORT or LIT or (SHARD and not in_shard(index, item.name))
        item.high = tuple(int(n * (PREVIEW_DENSITY if coarse else FULL_DENSITY)) for n in item.high)
        item.in_shard = not coarse
        offset = np.array([*item.at, 0.0])
        if item.name == "Pickle_1":
            beds["pickle"] = food.drape_support(field, reach=3, softness=2)
        if item.material == "onion":
            if item.name in ("Onion_1", "Onion_4"):
                onion_bed = food.drape_support(field, reach=7, softness=3)
            item.make = lambda t, r, f, s=onion_bed, it=item, **shape: food.onion_ring(
                t, r, f, s, np.array(it.at), it.radius, it.seed, (it.seed > 3) * 1.9, spring=0.25 * (it.seed > 3), **shape)
        surface = item.build(item.high, 1.0)
        if item.name == "Cheese":
            offset = patty_location.copy()
        elif item.name == "Sauce" or item.material in ("onion", "pickle"):
            offset[2] = 0
        elif parts:
            offset[2] = field.rest_height(surface.points + offset, item.contact)
        press = lambda points: points
        unpressed = surface.points
        if item.name == "Bun_Top":
            offset[2] -= BUN_SINK
            below = food.drape_support(field, reach=3, softness=1)
            raised = food.rim_overlap(surface.points, offset[2], below, offset[:2])
            offset[2] += raised
            press = lambda points: food.press_bun(points, offset[2], below, offset[:2])
        if item.name == "Patty":
            offset[2] -= PATTY_SINK
            below = food.drape_support(field, reach=14, softness=4)
            press = lambda points: food.press_patty(points, offset[2], below, offset[:2])
            patty_location = offset
        if item.material == "lettuce":
            below = food.drape_support(field, reach=3, softness=1)
            press = lambda points: food.rest_leaf(points, offset[2], below, offset[:2])
        surface.points = press(surface.points)
        field.add(surface.points + offset)

        low = item.build(item.low, 0.0)
        low_unpressed = low.points
        low.points = press(low.points)
        center = 0.5 * (surface.points.reshape(-1, 3).min(0) + surface.points.reshape(-1, 3).max(0))
        surface.points = surface.points - center
        low.points = low.points - center
        location = offset + center
        material = materials[item.material]
        obj = new_object(item.name, mesh_from_surface(item.name, surface), high, material, location)
        low_obj = new_object(item.name + "_game", mesh_from_surface(item.name + "_game", low), game, material, location)
        if item.is_soft:
            add_relaxed_shape(obj, item.build(item.high, 1.0, relaxed=True), center)
            add_relaxed_shape(low_obj, item.build(item.low, 0.0, relaxed=True), center)
        if item.name == "Sauce":
            for moment in range(4):
                add_relaxed_shape(obj, item.build(item.high, 1.0, moment=moment), center, f"Flow_{moment}")
                add_relaxed_shape(low_obj, item.build(item.low, 0.0, moment=moment), center, f"Flow_{moment}")
        if item.name == "Bun_Top":
            add_relaxed_shape(obj, replace(surface, points=unpressed), center)
            add_relaxed_shape(low_obj, replace(low, points=low_unpressed), center)
        parts.append((item, obj, low_obj))
        print("built", item.name, len(obj.data.vertices), "z", round(float(location[2]), 2), flush=True)
        if item.name == "Bun_Top":
            seeds = new_object("Sesame_Seeds", sesame_mesh("Sesame_Seeds", surface, (72, 44)), high, materials["sesame"], (0, 0, 0))
            low_seeds = new_object("Sesame_Seeds_game", sesame_mesh("Sesame_Seeds_game", surface, (32, 20)), game, materials["sesame"], (0, 0, 0))
            seeds.parent, low_seeds.parent = obj, low_obj
            sesame = Ingredient("Sesame_Seeds", "sesame", None, None, None, (1024, 1024))
            sesame.in_shard = item.in_shard
            parts.append((sesame, seeds, low_seeds))
    crumbs = Ingredient("Crumbs", "sesame", None, None, None, (512, 512))
    crumbs.in_shard = not PREVIEW and not EXPORT and (not SHARD or in_shard(0, "Crumbs"))
    parts.append((crumbs, new_object("Crumbs", crumbs_mesh("Crumbs", (48, 32)), high, materials["sesame"], (0, 0, 0)),
                  new_object("Crumbs_game", crumbs_mesh("Crumbs_game", (24, 16)), game, materials["sesame"], (0, 0, 0))))
    game.hide_render = True
    return parts, high, game


def area_light(name, location, target, size, power, color):
    data = bpy.data.lights.new(name, "AREA")
    data.shape, data.size, data.energy, data.color = "DISK", size, power, color
    data.spread = math.radians(115)
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    obj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(obj)


def setup_studio():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    scene.cycles.device = "GPU"
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "Khronos PBR Neutral"
    world = bpy.data.worlds.new("Studio")
    if not world.node_tree:
        world.use_nodes = True
    background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    room = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
    room.image = bpy.data.images.load(str(Path(__file__).parent.parent / "viewer" / "interior.exr"))
    room.image.scale(24, 12)
    glow = np.array(room.image.pixels[:]).reshape(-1, 4)
    glow[:, :3] = glow[:, :3].mean(1, keepdims=True) * [1.04, 1.0, 0.94]
    room.image.pixels[:] = glow.ravel()
    world.node_tree.links.new(room.outputs[0], background.inputs[0])
    background.inputs[1].default_value = 0.09
    scene.world = world
    area_light("Key", (-22, -26, 17), (0, 0, 4), 13, 4300, (1.0, 0.95, 0.88))
    area_light("Window", (-10, -30, 28), (0, 0, 4), 17, 3600, (0.96, 0.97, 1.0))
    area_light("Rim", (18, 24, 18), (0, 0, 5), 20, 2600, (1.0, 0.95, 0.88))
    area_light("Fill", (24, -22, 8), (0, 0, 4), 26, 260, (1.0, 0.98, 0.96))

    P = np.array([[-120, -60, 0], [120, -60, 0], [120, 12, 0], [-120, 12, 0]], float)
    bend = [(12 + 75 * math.sin(a), 75 * (1 - math.cos(a))) for a in np.linspace(0, math.pi / 2, 24)[1:]] + [(87, 160)]
    verts = P.tolist() + [v for y, z in bend for v in ([120, y, z], [-120, y, z])]
    faces, last = [(0, 1, 2, 3)], (3, 2)
    for i in range(len(bend)):
        right, left = 4 + 2 * i, 5 + 2 * i
        faces.append((last[0], last[1], right, left))
        last = (left, right)
    mesh = bpy.data.meshes.new("Backdrop")
    mesh.from_pydata(verts, [], faces)
    mesh.shade_smooth()
    mat = bpy.data.materials.new("Backdrop")
    if not mat.node_tree:
        mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.36, 0.32, 0.27, 1)
    bsdf.inputs["Roughness"].default_value = 0.8
    bsdf.inputs["Emission Color"].default_value = (0.88, 0.79, 0.70, 1)
    bsdf.inputs["Emission Strength"].default_value = 0.78
    mesh.materials.append(mat)
    wall = bpy.data.objects.new("Backdrop", mesh)
    wall.visible_camera = False
    scene.collection.objects.link(wall)
    table = bpy.data.meshes.new("Table")
    table.from_pydata([(-90, -60, 0.002), (90, -60, 0.002), (90, 90, 0.002), (-90, 90, 0.002)], [], [(0, 1, 2, 3)])
    table.materials.append(mat)
    catcher = bpy.data.objects.new("Table", table)
    catcher.is_shadow_catcher = True
    scene.collection.objects.link(catcher)
    scene.render.film_transparent = True
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    cam.data.clip_end = 1000
    scene.collection.objects.link(cam)
    scene.camera = cam


def photo_backdrop(width, height):
    """The reference photo's cream wall, window glow and pale table, as display colours."""
    x, y = np.meshgrid(np.linspace(0, 1, width), np.linspace(1, 0, height))
    aspect = width / height / 1.5
    glow = np.exp(-(((x - 0.06) * aspect / 0.085) ** 2 + ((y - 0.08) / 0.17) ** 2) * 0.5)
    lit = np.clip(1 - x / 0.75, 0, 1)[..., None]
    wall = np.array([230, 214, 200]) + lit * [6, 7, 9] + glow[..., None] * [14, 19, 23]
    table = np.array([222, 202, 186]) + np.clip(1 - x / 0.95, 0, 1)[..., None] * [18, 24, 30]
    return food.mix(wall, table, food.smoothstep(0.60, 0.80, y)) / 255 + np.random.default_rng(1).uniform(-0.004, 0.004, (height, width, 1))


WARM_SHADOW = np.array([0.8, 1.05, 1.35])


def lay_over_backdrop(path):
    image = bpy.data.images.load(str(path), check_existing=False)
    pixels = pixels_of(image)
    alpha = pixels[..., 3:]
    pixels[..., :3] = pixels[..., :3] * alpha + photo_backdrop(*image.size).reshape(-1, 3) * (1 - alpha) ** food.mix(WARM_SHADOW, np.ones(3), food.smoothstep(0.4, 0.8, alpha[..., 0]))
    pixels[..., 3] = 1
    image.pixels.foreach_set(pixels.astype(np.float32).ravel())
    image.save()
    bpy.data.images.remove(image)


def shoot(path, eye, target, lens, size, samples, fstop=None):
    scene = bpy.context.scene
    cam = scene.camera
    cam.location = eye
    cam.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    cam.data.dof.use_dof = fstop is not None
    if fstop:
        cam.data.dof.focus_distance = (Vector(target) - Vector(eye)).length - 5.0
        cam.data.dof.aperture_fstop = fstop
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.cycles.samples = samples
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    lay_over_backdrop(path)


LIFTS = {"Bun_Bottom": 0, "Crumbs": 0, "Sauce": 2.3, "Lettuce_1": 5.0, "Lettuce_2": 8.6, "Tomato": 12.4, "Patty": 14.8,
         "Cheese": 17.0, "Pickle": 19.0, "Onion": 21.2, "Bun_Top": 23.6}


HOMES = {}
LAMPS_RISE = 16


def raise_lamps(pose):
    """Keeps the lamps above the stack when it is drawn apart."""
    for lamp in (o for o in bpy.data.objects if o.type == "LIGHT"):
        home = HOMES.setdefault(lamp.name, lamp.location.z)
        lamp.location.z = home + (LAMPS_RISE if pose == "open" else 0)


def arrange(objects, pose):
    """Moves every food to where it is in one of the POSES."""
    lifts = POSES[pose]
    raise_lamps(pose)
    for obj in objects:
        if obj.parent is None:
            home = HOMES.setdefault(obj.name, obj.location.z)
            obj.location.z = home + (lift_of(obj.name, lifts) if lifts else 0)
        if obj.data.shape_keys:
            obj.data.shape_keys.key_blocks["Relaxed"].value = float(is_relaxed(obj, pose))


def is_relaxed(obj, pose):
    return pose == "open" or (pose == "loose" and not obj.name.startswith(PRESSED_WHILE_LOOSE))


HERO = (0, -52, 9.7), (0.1, 0, 5.22)


def render_all(objects, tag, quality):
    small = PREVIEW
    size = (960, 800) if small else (1500, 1250)
    if "--assembled" in ARGS:
        shoot(OUT / f"{tag}_assembled.png", (7, -45, 8.5), (0, 0, 4.7), 85, size, quality, 0.12)
    if "--reference" in ARGS:
        wide = (960, 640) if small else (1536, 1024)
        shoot(OUT / f"{tag}_reference.png", *HERO, 98, wide, max(quality, 64), 0.16)
    if "--closeup" in ARGS:
        shoot(OUT / f"{tag}_closeup.png", (-9, -30, 7.5), (-1.2, -4, 4.6), 110, size, max(quality, 128), 0.5)
    if "--exploded" in ARGS:
        arrange(objects, "open")
        shoot(OUT / f"{tag}_exploded.png", (12, -92, 44), (0, 0, 16.5), 85, (800, 1200) if small else (1200, 1800), quality)
        arrange(objects, "closed")


def new_image(name, size, is_color=False, is_float=False):
    image = bpy.data.images.new(name, *size, alpha=False, float_buffer=is_float)
    image.colorspace_settings.name = "sRGB" if is_color else "Non-Color"
    return image


def pixels_of(image):
    buffer = np.empty(image.size[0] * image.size[1] * 4, np.float32)
    image.pixels.foreach_get(buffer)
    return buffer.reshape(-1, 4)


def save_map(item, channel, rgb, is_color=False):
    image = new_image(f"{item.name}_{channel}", item.texture, is_color)
    image.pixels.foreach_set(np.c_[rgb, np.ones(len(rgb))].astype(np.float32).ravel())
    image.filepath_raw, image.file_format = str(MAPS / f"{item.name}_{channel}.png"), "PNG"
    image.save()


class Baker:
    """Bakes any shader socket of an object into its own UV layout."""

    def __init__(self, obj, size):
        self.obj, self.size = obj, size
        tree = obj.data.materials[0].node_tree
        self.nodes, self.links = tree.nodes, tree.links
        self.output = self.nodes["Output"].inputs["Surface"]
        self.surface = self.output.links[0].from_socket
        self.target = self.nodes.new("ShaderNodeTexImage")
        self.emission = self.nodes.new("ShaderNodeEmission")
        self.encode = self.nodes.new("ShaderNodeVectorMath")
        self.encode.operation = "MULTIPLY_ADD"
        self.encode.inputs[1].default_value = self.encode.inputs[2].default_value = (0.5, 0.5, 0.5)
        self.nodes.active = self.target
        bpy.ops.object.select_all(action="DESELECT")
        obj.hide_render = False
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

    def bake(self, kind, size, samples, is_color=False):
        bpy.context.scene.cycles.samples = samples
        self.target.image = new_image("bake", size, is_color, is_float=True)
        bpy.ops.object.bake(type=kind, margin=16, use_selected_to_active=False)
        return self.target.image

    def socket(self, socket, is_color=False):
        self.links.new(socket, self.emission.inputs[0])
        self.links.new(self.emission.outputs[0], self.output)
        return pixels_of(self.bake("EMIT", self.size, 4, is_color))[:, :3]

    def direction(self, socket):
        self.links.new(socket, self.encode.inputs[0])
        v = self.socket(self.encode.outputs[0]) * 2 - 1
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)

    def occlusion(self):
        self.links.new(self.surface, self.output)
        image = self.bake("AO", (self.size[0] // 2, self.size[1] // 2), 32)
        image.scale(*self.size)
        return pixels_of(image)[:, 0]

    def close(self):
        self.links.new(self.surface, self.output)
        for node in (self.target, self.emission, self.encode):
            self.nodes.remove(node)
        self.obj.hide_render = True


RING_MATERIALS = ("onion",)
FINELY_LIT = ("onion",)


def bake_part(item, high, low):
    has_overlapping_uvs = item.material == "sesame"
    baker = Baker(high, item.texture)
    color = baker.socket(baker.nodes["BakeColor"].outputs[0], True)
    rough = baker.socket(baker.nodes["BakeRough"].outputs[0])[:, 0]
    bump = next(n for n in baker.nodes if n.type == "BUMP")
    detail = baker.direction(bump.outputs[0])
    occlusion = np.ones_like(rough) if has_overlapping_uvs else baker.occlusion()
    baker.close()
    save_map(item, "color", color, True)
    save_map(item, "orm", np.stack([occlusion, rough, np.zeros_like(rough)], -1))
    if not has_overlapping_uvs:
        baker = Baker(low, item.texture)
        geometry, tangent = baker.nodes.new("ShaderNodeNewGeometry"), baker.nodes.new("ShaderNodeTangent")
        tangent.direction_type = "UV_MAP"
        normal, along_u = baker.direction(geometry.outputs["Normal"]), baker.direction(tangent.outputs[0])
        baker.close()
        along_v = np.cross(normal, along_u) * (-1 if item.material in RING_MATERIALS else 1)
        local = np.stack([(detail * axis).sum(1) for axis in (along_u, along_v, normal)], -1)
        local[:, 2] = np.maximum(local[:, 2], 0.05)
        local /= np.linalg.norm(local, axis=1, keepdims=True)
        save_map(item, "normal", local * 0.5 + 0.5)
    for image in list(bpy.data.images):
        bpy.data.images.remove(image)
    print("baked", item.name, flush=True)


def bake_shard(parts, game):
    MAPS.mkdir(parents=True, exist_ok=True)
    game.hide_render = False
    for o in bpy.context.scene.objects:
        o.hide_render = True
    for item, hi, lo in parts:
        if item.in_shard:
            bake_part(item, hi, lo)


LOOSENED = {"Bun_Bottom": 0, "Crumbs": 0, "Sauce": 0, "Lettuce_1": 1.04, "Lettuce_2": 3.14, "Tomato": 5.44, "Patty": 6.02,
            "Cheese": 6.18, "Pickle": 6.43, "Onion": 6.43, "Bun_Top": 7.83}
POSES = {"closed": None, "loose": LOOSENED, "open": LIFTS}
BRIGHTEST = 4.0
BASE = "Bun_Bottom"
PRESSED_WHILE_LOOSE = ()


def lift_of(name, lifts):
    return next(lift for prefix, lift in lifts.items() if name.startswith(prefix))


def rest_on_floor(base):
    """Lumps of the bread's underside that dip through the glowing floor would bake black."""
    lowest = min(v.co.z for v in base.data.vertices)
    for name in ("Table", "Backdrop"):
        bpy.data.objects[name].location.z = base.location.z + lowest - 0.02


def bake_light(parts, high, game):
    """Saves the light each food diffuses, shadows, bounces and glow included, as sqrt(light / BRIGHTEST) per pose."""
    (OUT / "light").mkdir(exist_ok=True)
    high.hide_render, game.hide_render = True, False
    lows = [low for _, _, low in parts]
    rest_on_floor(next(low for item, _, low in parts if item.name == BASE))
    for pose in [ONLY_POSE] if ONLY_POSE else POSES:
        arrange(lows, pose)
        for item, _, low in parts:
            if item.name not in LIT:
                continue
            size = [side // 2 if item.material in FINELY_LIT else side // 4 for side in item.texture]
            baker = Baker(low, size)
            bpy.context.scene.cycles.samples = 160
            baker.target.image = new_image("light", size, is_float=True)
            bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT", "INDIRECT"}, margin=16)
            light = pixels_of(baker.target.image)
            smooth = np.stack([food.blur(light[:, i].reshape(size[1], size[0]), 1) for i in range(3)], -1)
            light[:, :3] = np.sqrt(np.clip(smooth / BRIGHTEST, 0, 1)).reshape(-1, 3)
            light[:, 3] = 1
            saved = new_image(f"{item.name}_{pose}", size)
            saved.pixels.foreach_set(light.ravel())
            saved.filepath_raw, saved.file_format = str(OUT / "light" / f"{item.name}_{pose}.webp"), "WEBP"
            saved.save(quality=92)
            baker.close()
            low.hide_render = False
            print("lit", item.name, pose, flush=True)


def save_surroundings(high):
    """Panorama of the studio as the burger sees it, without the lamps."""
    scene = bpy.context.scene
    high.hide_render = True
    for obj in scene.objects:
        if obj.type == "LIGHT":
            obj.hide_render = True
    bpy.data.objects["Backdrop"].visible_camera = True
    bpy.data.objects["Table"].hide_render = True
    scene.render.film_transparent = False
    cam = scene.camera
    cam.data.type, cam.data.panorama_type = "PANO", "EQUIRECTANGULAR"
    cam.location, cam.rotation_euler = (0, 0, 5), (math.pi / 2, 0, -math.pi / 2)
    scene.render.resolution_x, scene.render.resolution_y = 512, 256
    scene.cycles.samples = 256
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.filepath = str(OUT.parent / "surroundings.exr")
    bpy.ops.render.render(write_still=True)


GAME_COAT = {"bun": 0.45, "patty": 0.6, "cheese": 0.7, "sauce": 0.5, "tomato": 0.5, "pickle": 0.4, "onion": 0.5}


def game_material(item):
    mat = bpy.data.materials.new(f"{item.name}_mat")
    if not mat.node_tree:
        mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")

    bsdf.inputs["Coat Weight"].default_value = GAME_COAT.get(item.material, 0)
    bsdf.inputs["Coat Roughness"].default_value = 0.05 if item.material == "patty" else 0.12
    if item.material == "lettuce":
        bsdf.inputs["Transmission Weight"].default_value = 0.22

    def texture(channel, is_color=False):
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(MAPS / f"{item.name}_{channel}.png"))
        node.image.colorspace_settings.name = "sRGB" if is_color else "Non-Color"
        node.image.pack()
        return node.outputs[0]

    links.new(texture("color", True), bsdf.inputs["Base Color"])
    split = nodes.new("ShaderNodeSeparateColor")
    links.new(texture("orm"), split.inputs[0])
    links.new(split.outputs[1], bsdf.inputs["Roughness"])
    links.new(split.outputs[2], bsdf.inputs["Metallic"])
    if item.material != "sesame":
        normal_map = nodes.new("ShaderNodeNormalMap")
        links.new(texture("normal"), normal_map.inputs["Color"])
        links.new(normal_map.outputs[0], bsdf.inputs["Normal"])
        if item.material == "patty":
            links.new(normal_map.outputs[0], bsdf.inputs["Coat Normal"])
    group = bpy.data.node_groups.get("glTF Material Output")
    if group is None:
        group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        group.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    occlusion = nodes.new("ShaderNodeGroup")
    occlusion.node_tree = group
    links.new(split.outputs[0], occlusion.inputs["Occlusion"])
    return mat


def export_glb(parts):
    root = bpy.data.objects.new("Dish_Root", None)
    bpy.context.scene.collection.objects.link(root)
    bpy.ops.object.select_all(action="DESELECT")
    for item, hi, lo in parts:
        for attribute in ("tint", "gloss"):
            lo.data.attributes.remove(lo.data.attributes[attribute])
        bpy.data.objects.remove(hi)
        lo.data.materials.clear()
        lo.data.materials.append(game_material(item))
        lo.name = item.name
        lo.data.transform(Matrix.Scale(CM, 4), shape_keys=True)
        lo.location *= CM
        if lo.parent is None:
            lo.parent = root
        lo.select_set(True)
    root.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(OUT / f"{OUT.name}.glb"), use_selection=True, export_format="GLB",
                              export_image_format="JPEG", export_image_quality=88, export_morph=True, export_morph_normal=True, export_yup=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_studio()
    parts, high, game = assemble(make_materials())
    render_all([hi for _, hi, _ in parts], "preview" if PREVIEW else "render", 24 if PREVIEW else 96)
    if SHARD:
        bake_shard(parts, game)
    if LIT:
        bake_light(parts, high, game)
    if "--surroundings" in ARGS:
        save_surroundings(high)
    if EXPORT:
        export_glb(parts)
        game.hide_render = False
        bpy.data.collections.remove(high)
        bpy.data.orphans_purge(do_recursive=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT / f"{OUT.name}.blend"), compress=True)


if __name__ == "__main__":
    main()
