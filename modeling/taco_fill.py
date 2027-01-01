"""Drops the taco's filling into its shell and saves where every piece comes to rest, as baked_maps/taco/filling.npz.

uv run --no-project --with numpy,scipy python modeling/taco_fill.py
"""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import taco
from pile import curled, fill

MAPS = Path(__file__).parent / "baked_maps" / "taco"


def beef(seed):
    middles, radii = taco.crumble_balls(seed)
    return middles, radii + 0.03, None


def tomato(seed):
    half = 0.5 * taco.dice_size(seed)
    r = 0.36 * half.min()
    lattice = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), -1).reshape(-1, 3)
    return lattice * (half - r), np.full(27, r), None


def lettuce(seed):
    rng = np.random.default_rng(6000 + seed)
    length, width = taco.lettuce_size(seed)
    line = curled(length, 0.19, rng, 0.55)
    twist = rng.uniform(0, 6.3) + rng.uniform(-1.6, 1.6) * np.linspace(0, 1, len(line))
    side = np.stack([0 * twist, np.cos(twist), np.sin(twist)], -1)
    _, side, _ = taco.frames(line, side)
    r = 0.105
    return np.concatenate([line - side * (width / 2 - r), line + side * (width / 2 - r)]), np.full(2 * len(line), r), len(line)


def cheese(seed):
    rng = np.random.default_rng(7000 + seed)
    length, width, _ = taco.cheese_size(seed)
    line = curled(length, 0.18, rng, 0.10)
    return line, np.full(len(line), 0.42 * width), len(line)


LAYERS = {
    "Beef": dict(make=beef, count=330, reach=6.7, wide=1.4, beyond=-0.30, stiff=1.0, settle=0.9),
    "Lettuce": dict(make=lettuce, count=155, reach=6.6, wide=1.9, beyond=0.90, stiff=0.10, settle=0.6),
    "Tomato": dict(make=tomato, count=36, reach=4.6, wide=1.9, beyond=-0.75, stiff=1.0, settle=0.6),
    "Cheese": dict(make=cheese, count=66, reach=4.0, wide=2.0, beyond=-1.0, stiff=0.90, springy=2.5, any_heading=True, settle=0.8),
}

SECTION = np.concatenate([taco.folded(0 * taco.ARC, -taco.ARC)[::-1], taco.folded(0 * taco.ARC, taco.ARC)[1:]])[:, 1:]
ALONG = np.gradient(SECTION, axis=0)
INWARD = np.stack([-ALONG[:, 1], ALONG[:, 0]], -1) / np.linalg.norm(ALONG, axis=1, keepdims=True)
NEAREST = cKDTree(SECTION)


def in_shell(x, before, r, beyond):
    """Keeps balls off the inside of the shell and, by as much as each is allowed to stick out, within its two open ends."""
    x = x.copy()
    _, at = NEAREST.query(x[:, 1:])
    depth = ((x[:, 1:] - SECTION[at]) * INWARD[at]).sum(1) - 0.5 * taco.THICKNESS - 0.05 - r
    hit = depth < 0
    x[hit, 1:] -= depth[hit, None] * INWARD[at[hit]]
    x[hit] -= 0.5 * (x[hit] - before[hit]) * np.minimum(1, -depth[hit] * 8)[:, None]
    arc = np.sign(x[:, 1]) * taco.arc_at(x[:, 2]) - taco.OFF_CENTRE
    reach = np.sqrt(np.maximum(taco.RADIUS ** 2 - np.minimum(np.abs(arc), 6.0) ** 2, 0)) + beyond - r
    x[:, 0] -= 0.5 * np.sign(x[:, 0]) * np.maximum(np.abs(x[:, 0]) - reach, 0)
    return x


ROOMS = {"Beef": (6.7, 3.7), "Lettuce": (6.7, 3.6), "Tomato": (6.0, 3.1), "Cheese": (6.2, 3.3)}


if __name__ == "__main__":
    fill(MAPS / "filling.npz", LAYERS, ROOMS, in_shell, seed=5)
