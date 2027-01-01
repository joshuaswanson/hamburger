"""blender -b -P modeling/build_taco.py -- takes the arguments of build_hamburger.py and shares its studio.

Needs baked_maps/taco/filling.npz from taco_fill.py.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import build_hamburger as studio
import ingredients as food
import taco
from bunches import Assembly, Filling, about_its_place, detail, lift_straight, lumps, moved, spun
from surfaces import HeightField

HERE = Path(__file__).parent
YAW = np.radians(38)
LAMPS_RISE = 15

studio.OUT = HERE.parent / "assets" / "taco"
studio.MAPS = HERE / "baked_maps" / "taco"
studio.HERO = (0, -48, 23), (0, 0, 3.8)
studio.LIFTS = {"Shell": 0, "Crumbs": 0, "Beef": 7.9, "Lettuce": 11.3, "Tomato": 13.6, "Cheese": 16.7, "Cream": 18.3}
studio.POSES = {"closed": None, "loose": dict.fromkeys(studio.LIFTS, 0), "open": studio.LIFTS}
studio.BASE = "Shell"
studio.PRESSED_WHILE_LOOSE = ("Beef", "Lettuce", "Tomato", "Cheese", "Cream")
studio.RING_MATERIALS = ()
studio.FINELY_LIT = ("lettuce", "cheddar")
studio.GAME_COAT |= {"beef": 0.6, "dice": 0.6, "cheddar": 0.25, "cream": 0.45}


def evened(values, times):
    """Takes the kinks out of a path without moving its ends."""
    for _ in range(times):
        values = np.concatenate([values[:1], 0.25 * values[:-2] + 0.5 * values[1:-1] + 0.25 * values[2:], values[-1:]])
    return values


def lump_of_beef(n_theta, n_rows, fine, seed, _):
    return taco.crumble(n_theta, n_rows, fine, seed)


def chunk_of_tomato(n_theta, n_rows, fine, seed, turn):
    """A chunk standing in its cube whichever way shows the camera its skin or its seeds."""
    rng = np.random.default_rng(8000 + seed)
    toward_eye = turn.T @ spun(np.subtract(*studio.HERO), -YAW)
    facing = np.argmax(np.abs(toward_eye))
    shown = 0 if rng.random() < 0.25 else 2
    others = rng.permutation([axis for axis in range(3) if axis != facing])
    quarter = np.zeros((3, 3))
    quarter[facing, shown] = np.sign(toward_eye[facing])
    for axis, own in zip(others, [axis for axis in range(3) if axis != shown]):
        quarter[axis, own] = rng.choice([-1, 1])
    quarter[others[1]] *= np.linalg.det(quarter)
    piece = taco.tomato_dice(n_theta, n_rows, fine, seed, np.abs(quarter.T) @ (0.5 * taco.dice_size(seed)))
    return moved(piece, piece.points @ quarter.T)


def ribbon(balls):
    left, right = np.split(balls, 2)
    return evened(0.5 * (left + right), 4), evened(right - left, 6)


def bar(balls):
    balls = evened(balls, 2)
    lengthwise = balls[-1] - balls[0]
    level = np.cross([0, 0, 1.0], lengthwise)
    return balls, taco.carried_along(balls, level / np.linalg.norm(level))


def shreds(make, spine, seeds, packed, loose, sizes):
    """Bent pieces at rest in the shell and, sprung back to their own shape, laid out loose."""
    lying, freed = ([[], []] for _ in range(2))
    for seed, here, there in zip(seeds, packed, loose):
        for balls, piles in ((here, lying), (there, freed)):
            for k, (size, fine) in enumerate(zip(sizes, (1.0, 0.0))):
                piles[k].append(make(*size, fine, seed, *spine(balls)))
    return lying, freed


def add_cream(stack, bed):
    sizes = detail((1100, 520), (128, 60))
    flat = lambda xy: np.full(xy.shape[:-1], float(bed(np.zeros((1, 2)))[0]))
    pair = lambda *shape: [[taco.dollop(*size, fine, *shape)] for size, fine in zip(sizes, (1.0, 0.0))]
    stack.add("Cream", "cream", (2048, 1024), *pair(bed), pair(flat))
    for obj, (sagging,) in zip(stack.parts[-1][1:], pair(flat, 1.0)):
        studio.add_relaxed_shape(obj, stack.facing_camera(sagging), np.array(obj.location), "Sagging")


def assemble(materials):
    stack, filling, field = Assembly("Taco", materials, YAW), Filling(studio.MAPS / "filling.npz"), HeightField()
    stack.add("Shell", "corn", (4096, 2048), *([taco.tortilla(*size, fine)] for size, fine in zip(detail((2600, 1000), (240, 100)), (1.0, 0.0))))
    if "--shell" in sys.argv:
        stack.game.hide_render = True
        return stack.parts, stack.high, stack.game

    def add(name, material, texture, sheets, piles):
        lying, freed = piles
        for piece in lying[0]:
            field.add(piece.points)
        stack.add(name, material, texture, *lying, about_its_place(lying, freed), sheets)

    add("Beef", "beef", (4096, 4096), (20, 17), lumps(lump_of_beef, *filling["Beef"], detail((230, 90), (18, 6)), lambda s: taco.crumble_balls(s)[0]))
    add("Lettuce", "lettuce", (4096, 2048), (11, 15), shreds(taco.iceberg, ribbon, *filling["Lettuce"], detail((420, 80), (40, 7))))
    add("Tomato", "dice", (4096, 2048), (9, 5), lumps(chunk_of_tomato, *filling["Tomato"], detail((420, 160), (40, 15)), lambda s: CORNERS * taco.dice_size(s)))
    add("Cheese", "cheddar", (4096, 2048), (8, 10), shreds(taco.cheddar, bar, *filling["Cheese"], detail((80, 200), (16, 22))))
    add_cream(stack, food.drape_support(field, 3, 5))
    stack.game.hide_render = True
    return stack.parts, stack.high, stack.game


CORNERS = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), -1).reshape(-1, 3)

def make_materials():
    m = studio.food_material
    return {
        "corn": m("Corn", sss=0.14, sss_radius=(1, 0.5, 0.12), sss_scale=0.10, grain_scale=22, grain_bump=0.005, grain_tint=0.12, coat=0.12),
        "beef": m("Beef", sss=0.10, sss_radius=(1, 0.35, 0.2), sss_scale=0.08, grain_scale=22, grain_bump=0.004, grain_tint=0.16, coat=0.38),
        "lettuce": m("Lettuce", translucency=0.5, grain_scale=16, grain_bump=0.003, grain_tint=0.10, coat=0.25),
        "dice": m("Dice", sss=0.5, sss_radius=(1, 0.20, 0.08), sss_scale=0.24, grain_scale=26, grain_bump=0.003, grain_tint=0.06, coat=0.55),
        "cheddar": m("Cheddar", sss=0.4, sss_radius=(1, 0.5, 0.10), sss_scale=0.14, grain_scale=26, grain_bump=0.0006, grain_tint=0.04, coat=0.15),
        "cream": m("Cream", sss=0.45, sss_radius=(1, 0.9, 0.7), sss_scale=0.16, grain_scale=14, grain_bump=0.001, grain_tint=0.015, coat=0.35),
    }


studio.make_materials = make_materials
studio.assemble = assemble
studio.arrange = lift_straight(LAMPS_RISE)

if __name__ == "__main__":
    studio.OUT.mkdir(parents=True, exist_ok=True)
    studio.main()
