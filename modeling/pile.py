"""Drops food into its container, for taco_fill.py.

Every piece is a cluster of balls kept in shape by shape matching (Mueller et al. 2005, "Meshless Deformations Based
on Shape Matching"): one cluster for a rigid lump, a row of overlapping ones for a shred that bends.
"""
import numpy as np
from scipy.spatial import cKDTree

GRAVITY, DT, ROUNDS = 300.0, 1 / 150, 4
GOLDEN_ANGLE = np.pi * (3 - np.sqrt(5))
WINDOW = 5


def turned(rng):
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def heading(a, b):
    """Turned by `a` about the vertical and tipped forwards by `b`."""
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])


def leaning_out(outward, spread, rng):
    """Pointing roughly away from the middle of the heap, the far end raised, rolled onto any side."""
    roll = rng.integers(4) * np.pi / 2 + rng.normal(0, 0.3)
    c, s = np.cos(roll), np.sin(roll)
    return heading(outward + rng.normal(0, spread), rng.normal(-0.30, 0.22)) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def curled(length, spacing, rng, wander):
    """A path that strays gently from a straight line."""
    n = max(int(np.ceil(length / spacing)) + 1, 6)
    t = np.linspace(0, 1, n)
    sway = [wander * np.sin(np.pi * rng.uniform(0.7, 1.8) * t + rng.uniform(0, 6.3)) + wander * 0.6 * np.sin(np.pi * rng.uniform(2, 3.6) * t + rng.uniform(0, 6.3)) for _ in range(2)]
    step = np.stack([np.cos(sway[0]) * np.cos(sway[1]), np.sin(sway[0]), np.sin(sway[1])], -1) * length / (n - 1)
    line = np.cumsum(step, 0)
    return line - line.mean(0)


class Pile:
    """Balls in contact, each cluster of them pulled back to its own shape."""

    def __init__(self):
        self.x, self.v = np.zeros((0, 3)), np.zeros((0, 3))
        self.r, self.piece, self.beyond = np.zeros(0), np.zeros(0, int), np.zeros(0)
        self.clusters, self.pieces, self.settled = [], [], 0

    def add(self, layer, seed, balls, radii, rows, turn, at, look):
        start, number = len(self.x), len(self.pieces)
        self.pieces.append((layer, seed, start, len(balls), rows))
        self.x = np.r_[self.x, balls @ turn.T + at]
        self.v = np.r_[self.v, np.tile([0, 0, -30.0], (len(balls), 1))]
        self.r = np.r_[self.r, radii]
        self.piece = np.r_[self.piece, np.full(len(balls), number)]
        self.beyond = np.r_[self.beyond, np.full(len(balls), look["beyond"])]
        if rows is None:
            groups = [np.arange(len(balls))]
        else:
            groups = [np.concatenate([np.arange(i, i + WINDOW) + rows * k for k in range(len(balls) // rows)]) for i in range(rows - WINDOW + 1)]
            if "springy" in look:
                groups += [np.arange(len(balls))]
        stiffness = [look["stiff"]] * len(groups)
        if "springy" in look:
            stiffness[-1] = look["springy"]
        self.clusters += [(start + g, balls[g] - balls[g].mean(0), k) for g, k in zip(groups, stiffness)]
        self.ready = False

    def set_firm(self):
        """Whatever lies in the pile now holds still from here on and carries what falls next."""
        self.settled, self.clusters = len(self.x), []
        self.v[:] = 0

    def prepare(self):
        most = max(len(g) for g, _, _ in self.clusters)
        shape = len(self.clusters), most
        self.index, self.weight, self.rest = np.zeros(shape, int), np.zeros(shape), np.zeros((*shape, 3))
        for i, (g, q, _) in enumerate(self.clusters):
            self.index[i, :len(g)], self.weight[i, :len(g)], self.rest[i, :len(g)] = g, 1, q
        self.stiff = np.array([s for _, _, s in self.clusters])
        self.members = np.bincount(self.index.ravel(), self.weight.ravel(), len(self.x))
        self.ready = True

    def matched(self, x):
        """Every ball moved towards where the shapes it belongs to want it."""
        p = x[self.index]
        middle = (p * self.weight[..., None]).sum(1) / self.weight.sum(1)[:, None]
        spread = np.einsum("nki,nkj,nk->nij", p - middle[:, None], self.rest, self.weight)
        u, _, vt = np.linalg.svd(spread)
        u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
        goal = np.einsum("nij,nkj->nki", u @ vt, self.rest) + middle[:, None]
        push = ((goal - p) * (self.weight * self.stiff[:, None])[..., None]).reshape(-1, 3)
        return x + spread_over(self.index.ravel(), push, len(x)) / np.maximum(self.members, 1)[:, None]

    def step(self, walls, grip=0.6, rounds=ROUNDS):
        if not self.ready:
            self.prepare()
        before = self.x
        falling = np.arange(len(self.x)) >= self.settled
        self.v[falling, 2] -= GRAVITY * DT
        self.v *= 0.985
        x = before + np.clip(self.v * DT, -0.10, 0.10)
        loose = np.flatnonzero(falling)
        near = cKDTree(x).query(x[loose], 24, distance_upper_bound=2 * self.r.max() + 0.10)[1]
        i, j = np.repeat(loose, 24), near.ravel()
        found = j < len(x)
        i, j = i[found], j[found]
        kept = (self.piece[i] != self.piece[j]) & ((i < j) | ~falling[j])
        i, j = i[kept], j[kept]
        for _ in range(rounds):
            x = pushed_apart(x, before, self.r, i, j, grip, falling)
            x[loose] = walls(x[loose], before[loose], self.r[loose], self.beyond[loose])
            x[loose] = self.matched(x)[loose]
        self.v = (x - before) / DT
        self.x = x


def spread_over(index, push, n):
    return np.stack([np.bincount(index, push[:, k], n) for k in range(3)], -1)


def pushed_apart(x, before, r, i, j, grip, falling=None):
    apart = x[i] - x[j]
    distance = np.linalg.norm(apart, axis=1) + 1e-9
    overlap = r[i] + r[j] - distance
    hit = overlap > 0
    i, j, overlap = i[hit], j[hit], overlap[hit]
    n = apart[hit] / distance[hit, None]
    share = np.where(falling[j], 0.5, 1.0) if falling is not None else np.full(len(j), 0.5)
    push = share[:, None] * overlap[:, None] * n
    slide = (x[i] - before[i]) - (x[j] - before[j])
    slide -= (slide * n).sum(1, keepdims=True) * n
    size = np.linalg.norm(slide, axis=1) + 1e-9
    push -= share[:, None] * slide * np.minimum(1, grip * overlap / size)[:, None]
    touching = np.bincount(i, minlength=len(x)) + np.bincount(j, minlength=len(x))
    moves = (spread_over(i, push, len(x)) - spread_over(j, push, len(x))) / np.maximum(touching ** 0.6, 1)[:, None]
    return x + (moves if falling is None else moves * falling[:, None])


def on_tray(room):
    def walls(x, before, r, beyond):
        x = x.copy()
        out = (np.abs(x[:, :2] / room) ** 4).sum(1) ** 0.25
        x[:, :2] /= np.maximum(out, 1)[:, None] ** 0.5
        x[:, 2] = np.maximum(x[:, 2], r)
        return x
    return walls


def laid_loose(pile, layer, room, make, flattened=0.9, clearance=0.0):
    """The pieces of one layer in their own shape, let down on a tray without turning, each `clearance` clear all around, so that they can travel there in a straight line."""
    own = [p for p in pile.pieces if p[0] == layer]
    shapes, middles = [], []
    for _, seed, start, count, _ in own:
        rest, radii, _ = make(seed)
        packed = pile.x[start:start + count]
        u, _, vt = np.linalg.svd((packed - packed.mean(0)).T @ (rest - rest.mean(0)))
        u[:, 2] *= np.sign(np.linalg.det(u @ vt))
        shapes.append(((rest - rest.mean(0)) @ (u @ vt).T, radii))
        middles.append(packed.mean(0))
    middles = np.array(middles)
    middles -= middles.mean(0)
    spans = np.quantile(np.abs(middles), 0.97, axis=0)
    middles *= np.r_[room[0] / spans[0], room[1] / spans[1], flattened] * [0.85, 0.85, 1]
    middles[:, 2] += 2.2
    piece = np.repeat(np.arange(len(own)), [len(s) for s, _ in shapes])
    offsets, r = np.concatenate([s for s, _ in shapes]), np.concatenate([q for _, q in shapes]) + clearance
    count = np.bincount(piece)[:, None]
    walls, speed = on_tray(np.array(room)), np.zeros_like(middles)
    for _ in range(220):
        speed[:, 2] -= GRAVITY * DT
        start = middles
        middles = middles + np.clip(0.93 * speed * DT, -0.10, 0.10)
        before = start[piece] + offsets
        x = middles[piece] + offsets
        i, j = cKDTree(x).query_pairs(2 * r.max() + 0.12, output_type="ndarray").T
        apart = piece[i] != piece[j]
        i, j = i[apart], j[apart]
        for _ in range(ROUNDS):
            moved = walls(pushed_apart(x, before, r, i, j, 0.3), before, r, None)
            nudge = moved - x
            touched = np.maximum(np.bincount(piece, np.abs(nudge).sum(1) > 1e-7), 1)[:, None]
            middles = middles + spread_over(piece, nudge, len(middles)) / touched
            x = middles[piece] + offsets
        speed = (middles - start) / DT
    return x


def pour(pile, layer, look, walls, rng):
    """Drops the pieces of a layer in waves between `walls`, lets them settle and sets them firm. `planted` ones stand in place before the others fall around them, and `scattered` ones fall evenly over the whole room, but for so many centimetres."""
    if "planted" in look:
        for piece_seed, turn, at in look["planted"](rng):
            pile.add(layer, piece_seed, *look["make"](piece_seed), turn, at, look)
        pile.set_firm()
    top = pile.x[:, 2].max() if len(pile.x) else 1.0
    waves = np.array_split(rng.permutation(look["count"]), max(look["count"] // 14, 2))
    for wave in waves:
        top = max(pile.x[:, 2].max() if len(pile.x) else 1.0, 2.0)
        spread = np.linspace(-1, 1, len(wave)) + rng.normal(0, 0.05, len(wave))
        for i, (seed, along) in enumerate(zip(wave, spread)):
            balls, radii, rows = look["make"](int(seed))
            turn = turned(rng)
            if rows is not None:
                a, b = rng.uniform(0, np.pi), rng.normal(0, 0.25)
                turn = heading(a if look.get("any_heading") else rng.normal(0, 0.8), b)
            at = np.array([look["reach"] * along, rng.uniform(-1, 1) * look["wide"], top + 0.9 + 0.7 * (i % 3)])
            if "splayed" in look:
                turn = leaning_out(np.arctan2(1.6 * at[1], at[0]), look["splayed"], rng)
            if "scattered" in look:
                share, around = np.sqrt((seed + 0.5) / look["count"]), seed * GOLDEN_ANGLE
                at[:2] = share * np.array([look["reach"] * np.cos(around), look["wide"] * np.sin(around)]) + rng.normal(0, look["scattered"], 2)
            pile.add(layer, int(seed), balls, radii, rows, turn, at, look)
        for _ in range(24):
            pile.step(walls, rounds=look.get("rounds", ROUNDS))
    for _ in range(int(look["settle"] / DT)):
        pile.step(walls, rounds=look.get("rounds", ROUNDS))
    pile.set_firm()
    own = np.concatenate([np.arange(s, s + n) for name, _, s, n, _ in pile.pieces if name == layer])
    print(layer, "z", pile.x[own, 2].min().round(2), pile.x[own, 2].max().round(2), flush=True)


def fill(path, layers, rooms, walls, seed):
    """Pours every layer in turn and saves where its pieces lie, packed and laid out loose in their room."""
    rng, pile = np.random.default_rng(seed), Pile()
    for layer, look in layers.items():
        pour(pile, layer, look, walls, rng)
    saved = {}
    for layer, look in layers.items():
        own = [p for p in pile.pieces if p[0] == layer]
        saved[f"{layer}_seeds"] = np.array([p[1] for p in own])
        saved[f"{layer}_counts"] = np.array([p[3] for p in own])
        saved[f"{layer}_packed"] = np.concatenate([pile.x[s:s + n] for _, _, s, n, _ in own])
        saved[f"{layer}_loose"] = laid_loose(pile, layer, rooms[layer], look["make"], look.get("flattened", 0.9), look.get("clearance", 0.0))
        saved[f"{layer}_radii"] = np.concatenate([pile.r[s:s + n] for _, _, s, n, _ in own])
        print(layer, "loose up to", saved[f"{layer}_loose"][:, 2].max().round(2), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **saved)
