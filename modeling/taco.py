"""Hard-shell taco ingredients in centimetres, the fold of the shell along x. `fine` works as in ingredients.py."""
import numpy as np

from fields import fbm, hash01, mix, perlin, ring_noise, smoothstep, worley
from ingredients import shell
from surfaces import Surface, angles, grid_normals, shell_rows, shell_uv

RADIUS, THICKNESS = 7.4, 0.17
OFF_CENTRE = 0.65
STEEPEST, BENDS_WITHIN = np.radians(70), 3.2
ARC = np.linspace(0, 16, 3201)
HEADING = STEEPEST * smoothstep(0, BENDS_WITHIN, ARC) ** 0.8
STEP = ARC[1] - ARC[0]
ACROSS = np.r_[0, np.cumsum(np.cos(HEADING[:-1]) * STEP)]
UP = np.r_[0, np.cumsum(np.sin(HEADING[:-1]) * STEP)] + 0.5 * THICKNESS + 0.04


def folded(along, arc):
    """Where a point of the flat tortilla ends up once it is bent into a U."""
    away = np.abs(arc)
    return np.stack([along, np.sign(arc) * np.interp(away, ARC, ACROSS), np.interp(away, ARC, UP)], -1)


def arc_at(height):
    return np.interp(height, UP, ARC)


def specks(q, per_cm, seed):
    """Distance in cm to the nearest of the points strewn over a flat sheet, and a random value for each of them."""
    p = q[..., :2] * per_cm
    cell = np.floor(p).astype(np.int64)
    sheet = np.full(p.shape[:-1], 0) + np.round(q[..., 2]).astype(np.int64)
    nearest, ident = np.full(p.shape[:-1], 9.0), np.zeros(p.shape[:-1])
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            ix, iy = cell[..., 0] + dx, cell[..., 1] + dy
            away = np.hypot(ix + hash01(ix, iy, sheet, seed) - p[..., 0], iy + hash01(ix, iy, sheet, seed + 1) - p[..., 1])
            nearer = away < nearest
            nearest, ident = np.where(nearer, away, nearest), np.where(nearer, hash01(ix, iy, sheet, seed + 2), ident)
    return nearest / per_cm, ident


def tortilla(n_theta, n_rows, fine):
    """A corn tortilla fried in the shape of a U: thin, blistered and toasted along its ragged rim."""
    theta = angles(n_theta)
    rho, zeta, seam = shell_rows(n_rows, max(n_rows // 8, 8), 0.016)
    ragged = 1 + 0.007 * ring_noise(theta, 2.2, 3) + 0.006 * ring_noise(theta, 9, 4) + 0.006 * ring_noise(theta, 26, 5)
    r = rho[:, None] * RADIUS * ragged
    x, s = r * np.cos(theta), r * np.sin(theta)
    q = np.stack([x, s, np.zeros_like(x)], -1)
    side = np.where(np.arange(len(rho)) > seam, 1.0, 0.0)[:, None]
    own = q + side[..., None] * [0, 0, 31.0]
    warp = 0.20 * fbm(q * 0.33, 2, 11) * smoothstep(0.3, 1.0, rho)[:, None]
    mid = folded(x, s + OFF_CENTRE)
    outward = grid_normals(mid)
    outward[seam] = outward[seam - 1]
    mid = mid + outward * ((-1.0) ** (np.arange(len(rho)) > seam)[:, None] * warp)[..., None]

    uneven = own + 0.10 * np.stack([fbm(own * 2.2, 2, 40 + k) for k in range(2)] + [0 * x], -1)
    near, ident = specks(uneven, 0.75, 21)
    blister = smoothstep(0.42, 0.10, near) * (ident < 0.50)
    small, tag = specks(uneven, 2.4, 22)
    bubble = smoothstep(0.19, 0.03, small) * (0.4 + 0.6 * tag)
    grain = fbm(own * 7.0, 3, 23)
    relief = 0.045 * blister + 0.040 * bubble + 0.020 * fbm(own * 1.6, 3, 24)
    pit, chance = specks(own, 5.0, 25)
    if fine:
        relief = relief + 0.020 * grain + 0.014 * fbm(own * 17, 2, 26) - 0.026 * smoothstep(0.065, 0.02, pit) * (chance < 0.45)
    at_edge = smoothstep(0.962, 0.990, rho)[:, None]
    shared = 0.030 * fbm(np.stack([x, s, 0 * x], -1) * 3.0, 3, 34)
    half = 0.5 * THICKNESS * (1 + 0.22 * smoothstep(0.93, 0.99, rho)[:, None]) + mix(relief[..., None], shared[..., None], at_edge)[..., 0]
    P = shell(theta, rho, zeta, mid, half)

    tone = fbm(own * 1.5, 3, 27)
    color = mix(np.broadcast_to([0.88, 0.52, 0.085], P.shape), [0.78, 0.370, 0.036], smoothstep(-0.3, 0.45, tone + 0.7 * grain))
    color = mix(color, [0.88, 0.60, 0.180], 0.60 * smoothstep(0.35, 0.9, bubble + 0.8 * grain))
    color = mix(color, [0.58, 0.215, 0.018], 0.40 * smoothstep(0.35, 0.0, bubble) * smoothstep(-0.1, 0.4, grain))
    toasted = 0
    for per_cm, share, small, large in ((0.70, 0.80, 0.060, 0.150), (1.5, 0.45, 0.026, 0.065), (3.4, 0.30, 0.012, 0.028)):
        spot, dice = specks(uneven, per_cm, int(30 + 10 * per_cm))
        size = small + (large - small) * (dice * 53 % 1) ** 2
        toasted = np.maximum(toasted, smoothstep(size * 1.25, size * 0.6, spot) * (dice < share))
    color = mix(color, [0.40, 0.105, 0.012], 0.55 * smoothstep(0.24, 0.02, near) * (ident < 0.3))
    color = mix(color, [0.165, 0.036, 0.007], 0.90 * toasted)
    rim = smoothstep(0.972, 0.996, rho[:, None] + 0.014 * fbm(own * 2.4, 2, 32))
    color = mix(color, [0.42, 0.135, 0.018], 0.70 * rim * (0.5 + 0.7 * smoothstep(-0.2, 0.4, fbm(own * 3, 2, 33))))
    return Surface(P, color, np.clip(0.42 + 0.16 * grain - 0.06 * bubble, 0.25, 0.7), shell_uv(rho, zeta, seam), seam)


def ball(n_theta, n_rows):
    """Directions of a sphere whose seam runs along its equator."""
    theta, polar = angles(n_theta), np.linspace(0, np.pi, 2 * n_rows + 1)
    d = np.stack([np.sin(polar)[:, None] * np.cos(theta), np.sin(polar)[:, None] * np.sin(theta), np.repeat(np.cos(polar)[:, None], n_theta, 1)], -1)
    out = np.r_[np.linspace(0, 1, n_rows + 1), np.linspace(1, 0, n_rows + 1)[1:]]
    return d, out, n_rows


def crumble_balls(seed):
    """The few overlapping balls that make up one lump of minced beef: middles and radii."""
    rng = np.random.default_rng(seed)
    size = rng.choice([0.62, 0.85, 1.15], p=[0.38, 0.40, 0.22]) * rng.uniform(0.85, 1.15)
    count = int(rng.integers(5, 9))
    radii = size * rng.uniform(0.20, 0.31, count)
    middles = rng.normal(size=(count, 3))
    middles *= (size * rng.uniform(0.18, 0.36, count) / np.linalg.norm(middles, axis=1))[:, None]
    middles = middles * [1.25, 1.0, 0.8]
    return middles - middles.mean(0), radii


def crumble(n_theta, n_rows, fine, seed):
    """A lump of browned mince: knobbly, granular and wet with fat."""
    d, out, seam = ball(n_theta, n_rows)
    middles, radii = crumble_balls(seed)
    ahead = d @ middles.T
    inside = np.maximum(radii ** 2 - (middles ** 2).sum(1) + ahead ** 2, 0)
    reach = np.where(inside > 0, ahead + np.sqrt(inside), 0)
    reach = np.log(np.exp(reach * 16).mean(-1)) / 16 + 0.06
    P = d * np.maximum(reach, 0.12)[..., None]
    q = P + seed * 3.3
    q = q + 0.10 * np.stack([fbm(q * 3.4, 3, seed + k) for k in range(3)], -1)
    grain, _, ident = worley(q * np.array([6.6, 8.6, 7.6]), seed + 4)
    bead = np.sqrt(np.maximum(1 - (grain / 0.78) ** 2, 0))
    rough = fbm(q * 5.0, 4, seed + 7)
    height = 0.080 * (bead - 0.55) + 0.12 * fbm(q * 2.3, 3, seed + 5)
    small, _, tag = worley(q * 13.0, seed + 6)
    bit = np.sqrt(np.maximum(1 - (small / 0.8) ** 2, 0))
    if fine:
        height = height + 0.034 * bit + 0.055 * rough
    P = P + d * height[..., None]
    crevice = smoothstep(0.50, 0.05, bead) * smoothstep(0.25, -0.2, rough)
    color = mix(np.broadcast_to([0.300, 0.086, 0.021], P.shape), [0.165, 0.039, 0.009], smoothstep(-0.35, 0.40, rough + 0.7 * (ident - 0.5)))
    color = mix(color, [0.46, 0.200, 0.075], 0.55 * (ident * 13 % 1 < 0.30) * bead)
    color = mix(color, [0.080, 0.016, 0.004], 0.80 * crevice)
    color = mix(color, [0.36, 0.050, 0.008], 0.45 * (tag < 0.16) * bit)
    return Surface(P, color, np.clip(0.31 + 0.34 * rough + 0.10 * crevice, 0.14, 0.6), out, seam)


def dice_size(seed):
    rng = np.random.default_rng(1000 + seed)
    return rng.uniform(0.92, 1.28, 3) * rng.uniform(0.86, 1.06)


def tomato_dice(n_theta, n_rows, fine, seed, half):
    """A piece chopped from a ripe tomato: along x from its pale core through seeds in jelly and a thick wall to the skin."""
    rng = np.random.default_rng(2000 + seed)
    d, out, seam = ball(n_theta, n_rows)
    unit = d / ((np.abs(d) ** 12).sum(-1, keepdims=True) ** (1 / 12))
    x, y, z = np.moveaxis(unit, -1, 0)
    offset = seed * 2.9
    wobble = np.stack([fbm(unit * 0.8 + offset + 9 * k, 2, seed + k) for k in range(3)], -1)
    wedge = rng.uniform(0.10, 0.26)
    slant = rng.uniform(-0.16, 0.16, 3)
    bow = rng.uniform(0.24, 0.36)
    P = np.stack([x - bow * (y ** 2 - 0.35) * smoothstep(-0.9, 0.9, x) - 0.05 * z ** 2,
                  y * (1 - wedge * (1 - x) / 2 * 1.6) + slant[0] * z,
                  z + slant[1] * x + slant[2] * y], -1) * half
    skin = smoothstep(0.94, 0.985, x)
    P = P + (wobble * [0.10, 0.09, 0.09] * half) * (1 - 0.8 * skin)[..., None]
    q = P + offset
    N = grid_normals(P)

    ragged = 0.30 * fbm(q * 1.7, 3, seed + 11)
    depth = x + ragged
    has_seeds = rng.random() < 0.88
    wall = rng.uniform(0.05, 0.38) if has_seeds else -1.6
    core = rng.uniform(-1.05, -0.72)
    jelly = smoothstep(wall + 0.07, wall - 0.07, depth) * (1 - skin)
    pith = smoothstep(core + 0.16, core - 0.10, depth + 0.35 * np.abs(y) - 0.15) * jelly
    jelly = jelly * (1 - pith)

    kernel, halo = np.zeros_like(x), np.zeros_like(x)
    if has_seeds:
        for face in (-1, 1):
            for _ in range(int(rng.integers(2, 4))):
                spot = np.array([rng.uniform(core + 0.15, wall - 0.10), rng.uniform(-0.75, 0.75), face])
                spot = P.reshape(-1, 3)[np.argmin(((unit - spot) ** 2).sum(-1))]
                a = rng.uniform(0, 2 * np.pi)
                away = P - spot
                along, across = away[..., 0] * np.cos(a) + away[..., 1] * np.sin(a), away[..., 1] * np.cos(a) - away[..., 0] * np.sin(a)
                size = rng.uniform(0.9, 1.15)
                reach = np.sqrt((along / (0.150 * size)) ** 2 + (across / (0.088 * size * (1 - 1.6 * np.clip(along, -0.15, 0.15)))) ** 2 + (away[..., 2] / 0.12) ** 2)
                kernel = np.maximum(kernel, smoothstep(1.0, 0.80, reach))
                halo = np.maximum(halo, np.sqrt(np.maximum(1 - (reach / 1.35) ** 2, 0)))
    kernel, halo = kernel * (1 - skin), halo * (1 - skin)

    fibre = fbm(q * np.array([2.0, 4.5, 4.5]), 3, seed + 12)
    lip = np.exp(-((depth - wall) / 0.09) ** 2) * (1 - skin)
    relief = -0.075 * jelly + 0.030 * lip + 0.050 * halo + 0.030 * jelly * fbm(q * 3.2, 2, seed + 13) + 0.020 * (1 - skin) * fibre
    if fine:
        grain = fbm(q * 13, 2, seed + 14)
        relief = relief + 0.008 * grain * (1 - skin) * (1 - jelly)
    P = P + N * relief[..., None]

    toward_skin = smoothstep(wall if has_seeds else -1.0, 0.95, x)
    flesh = mix(np.broadcast_to([0.86, 0.250, 0.110], P.shape), [0.74, 0.088, 0.030], np.clip(toward_skin + 0.35 * fibre, 0, 1))
    flesh = mix(flesh, [0.60, 0.030, 0.010], 0.85 * smoothstep(0.84, 0.95, x))
    flesh = mix(flesh, [0.90, 0.40, 0.200], 0.35 * lip)
    color = mix(flesh, mix(np.broadcast_to([0.46, 0.052, 0.008], P.shape), [0.62, 0.160, 0.022], smoothstep(-0.3, 0.4, fbm(q * 2.2, 2, seed + 15))), jelly)
    color = mix(color, [0.88, 0.47, 0.200], 0.75 * pith * np.clip(0.85 + fibre, 0, 1))
    color = mix(color, [0.72, 0.330, 0.050], 0.55 * halo * jelly)
    color = mix(color, [0.88, 0.62, 0.210], 0.92 * kernel)
    streak = fbm(np.stack([0 * x, P[..., 1] * 2 + offset, P[..., 2] * 0.7], -1), 2, seed + 16)
    color = mix(color, mix(np.broadcast_to([0.56, 0.020, 0.006], P.shape), [0.68, 0.050, 0.010], smoothstep(-0.3, 0.4, streak)), skin)
    rough = 0.24 + 0.08 * fibre - 0.15 * jelly + 0.08 * kernel
    rough = rough * (1 - skin) + 0.13 * skin
    return Surface(P, color, np.clip(rough, 0.06, 0.4), out, seam)


def frames(line, side):
    """Unit tangents, sides and normals along a path, the sides kept square to it."""
    tangent = np.gradient(line, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = side - (side * tangent).sum(1, keepdims=True) * tangent
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
    return tangent, side, np.cross(tangent, side)


def carried_along(line, first):
    """A direction taken along a path without twisting around it."""
    tangent = np.gradient(line, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    sides = [first]
    for t in tangent[1:]:
        ahead = sides[-1] - (sides[-1] @ t) * t
        sides.append(ahead / np.linalg.norm(ahead))
    return np.array(sides)


def finer(values, n):
    """Smooth curve through evenly spaced values."""
    knots = np.linspace(0, 1, len(values))
    slope = np.gradient(values, knots, axis=0)
    t = np.linspace(0, 1, n)
    i = np.minimum((t * (len(values) - 1)).astype(int), len(values) - 2)
    h, f = knots[1], (t * (len(values) - 1) - i)[:, None]
    return ((2 * f ** 3 - 3 * f ** 2 + 1) * values[i] + (f ** 3 - 2 * f ** 2 + f) * h * slope[i]
            + (3 * f ** 2 - 2 * f ** 3) * values[i + 1] + (f ** 3 - f ** 2) * h * slope[i + 1])


def lettuce_size(seed):
    rng = np.random.default_rng(3000 + seed)
    return rng.uniform(2.6, 5.4), rng.uniform(0.32, 0.72)


def iceberg(n_theta, n_rows, fine, seed, line, side):
    """A ribbon of iceberg lettuce along a path: watery and pale at the rib, crinkled and green at the leaf's edge."""
    rng = np.random.default_rng(4000 + seed)
    length, width = lettuce_size(seed)
    line, side = finer(line, 160), finer(side, 160)
    theta = angles(n_theta)
    rho, zeta, seam = shell_rows(n_rows, max(n_rows // 5, 4), 0.03)
    c, s = np.cos(theta), np.sin(theta)
    outline = (np.abs(c) ** 5 + np.abs(s) ** 5) ** (-1 / 5)
    ragged = 1 + 0.10 * ring_noise(theta, 2.5, seed) + 0.05 * ring_noise(theta, 9, seed + 1)
    r = rho[:, None] * outline
    along, across = np.clip(r * c, -1.12, 1.12), r * s * ragged * width / 2
    across = across * (1 + 0.3 * rng.uniform(-1, 1) * along)
    place = np.clip(0.5 + 0.5 * along / 1.12, 0, 1) * 159
    tangent, side, normal = frames(line, side)
    at = lambda values: np.stack([np.interp(place, np.arange(160), values[:, k]) for k in range(3)], -1)
    q = np.stack([along * length / 2, across, np.full_like(across, seed * 3.1)], -1)
    paleness = rng.uniform(-0.9, 0.55)
    free = smoothstep(-1.1, 1.1, 2 * across / width + 0.5 * fbm(q * 0.8, 2, seed + 3) + paleness)
    lift = 0.12 * (free - 0.2) * np.sin(6.5 * q[..., 0] + 2.5 * perlin(q * 0.9, seed + 4)) + 0.07 * fbm(q * 2.6, 2, seed + 5)
    lift = lift + rng.uniform(-0.5, 0.5) * across ** 2 / width
    mid = at(line) + at(side) * across[..., None] + at(normal) * lift[..., None]
    vein = np.abs(np.sin(4.0 * across + 1.1 * q[..., 0] + 1.6 * perlin(q * 0.8, seed + 6))) ** 0.5
    veins = smoothstep(0.42, 0.10, vein)
    half = 0.020 + 0.034 * (1 - free) ** 2 + 0.010 * veins
    if fine:
        half = half + 0.010 * fbm(q * 5, 3, seed + 7)
    P = shell(theta, rho, zeta, mid, half)
    grain = fbm(q * 2.4, 3, seed + 8)
    color = mix(np.broadcast_to([0.84, 0.87, 0.62], P.shape), [0.68, 0.76, 0.270], smoothstep(0.10, 0.55, free + 0.2 * grain))
    color = mix(color, [0.42, 0.58, 0.085], 0.75 * smoothstep(0.75, 1.15, free + 0.3 * grain))
    color = mix(color, [0.84, 0.88, 0.62], 0.5 * veins)
    return Surface(P, color, np.clip(0.24 + 0.12 * grain, 0.1, 0.45), shell_uv(rho, zeta, seam), seam)


def cheese_size(seed):
    rng = np.random.default_rng(5000 + seed)
    return rng.uniform(1.8, 4.4), rng.uniform(0.22, 0.33), rng.uniform(0.16, 0.22)


def cheddar(n_theta, n_rows, fine, seed, line, side):
    """A shred of cheddar off the grater: a smooth squarish bar, broken off at both ends."""
    length, width, height = cheese_size(seed)
    theta = angles(n_theta)
    turns = 2 * n_rows + 1
    path, side = finer(line, turns), finer(side, turns)
    tangent, side, normal = frames(path, side)
    t = np.linspace(0, 1, turns)
    c, s = np.cos(theta), -np.sin(theta)
    section = (np.abs(c) ** 6 + np.abs(s) ** 6) ** (-1 / 6)
    taper = np.clip(np.minimum(t, 1 - t) / 0.025, 0, 1) ** 0.45 * (1 - 0.35 * smoothstep(0.7, 1, t))
    taper[[0, -1]] = 0
    q = np.stack([np.repeat(t[:, None] * length, n_theta, 1), np.broadcast_to(c * section, (turns, n_theta)) * width, np.broadcast_to(s * section, (turns, n_theta)) * height + seed * 1.7], -1)
    lumpy = 1 + 0.10 * fbm(q * 2.2, 2, seed) + (0.012 * fbm(q * 7, 2, seed + 1) if fine else 0)
    P = path[:, None] + ((c * section * width / 2) * taper[:, None] * lumpy)[..., None] * side[:, None] + ((s * section * height / 2) * taper[:, None] * lumpy)[..., None] * normal[:, None]
    grain = fbm(q * 5, 3, seed + 2)
    color = mix(np.broadcast_to([0.92, 0.345, 0.014], P.shape), [0.95, 0.44, 0.040], smoothstep(-0.35, 0.4, grain))
    out = np.r_[np.linspace(0, 1, n_rows + 1), np.linspace(1, 0, n_rows + 1)[1:]]
    return Surface(P, color, np.clip(0.44 + 0.06 * grain, 0.36, 0.55), out, n_rows, strip=t)


def dollop(n_theta, n_rows, fine, bed, sag=0.0):
    """Thick sour cream dropped off a spoon: slow folds winding up to a soft peak, its foot lying on `bed`.

    Hung in the air it sags, spreading and drooping between the places that hold it."""
    theta = angles(n_theta)
    rho, zeta, seam = shell_rows(n_rows, max(n_rows // 5, 8), 0.14)
    outline = np.array([2.65, 1.95]) * (1 + 0.07 * sag)
    lobes = 1 + 0.10 * ring_noise(theta, 1.1, 71) + 0.05 * ring_noise(theta, 2.8, 72)
    r = rho[:, None] * lobes
    x, y = outline[0] * r * np.cos(theta), outline[1] * r * np.sin(theta)
    wander = 0.10 * ring_noise(theta, 1.0, 73) + 0.05 * ring_noise(theta, 2.6, 74)
    coil = 2.15 * rho[:, None] ** 0.8 - theta / (2 * np.pi) + 3 + wander
    within = coil % 1
    ridge = smoothstep(0.0, 0.45, within) * smoothstep(1.0, 0.60, within)
    swell = 0.62 + 0.38 * np.sin(theta + 1.1)
    ring = smoothstep(0.08, 0.30, rho)[:, None] * smoothstep(1.0, 0.80, rho)[:, None]
    dome = 1.25 * (1 - rho ** 1.7)[:, None] ** 0.85 + 0.55 * np.exp(-(rho / 0.17) ** 1.2)[:, None]
    top = (dome + ring * 0.46 * swell * (ridge - 0.5)) * (1 - 0.22 * sag)
    ground = bed(np.stack([x, y], -1))
    level = ground.mean()
    soft = mix(ground[..., None], np.full((*ground.shape, 1), level), smoothstep(0.95, 0.35, rho)[:, None] * np.ones_like(x))[..., 0]
    foot = 0.20
    upper = soft + foot * (1 + zeta[:, None]) + top * smoothstep(1.0, 0.86, rho)[:, None]
    droop = sag * 0.55 * smoothstep(0.98, 0.55, rho)[:, None] * smoothstep(-0.25, 0.45, fbm(np.stack([x, y, 0 * x], -1) * 0.8, 2, 77))
    lower = ground + foot * (1 + zeta[:, None]) - 0.22 - droop
    is_top = (np.arange(len(rho)) <= seam)[:, None]
    z = np.where(is_top, np.maximum(upper, lower), lower)
    tip = np.exp(-(rho / 0.17) ** 2)[:, None] * is_top
    P = np.stack([x + 0.30 * tip, y - 0.10 * tip, z], -1)
    if fine:
        P = P + grid_normals(P) * (0.010 * fbm(P * 2.6, 2, 75))[..., None]
    color = mix(np.broadcast_to([0.985, 0.945, 0.885], P.shape), [0.96, 0.915, 0.835], smoothstep(-0.3, 0.5, fbm(P * 1.1, 2, 76)))
    return Surface(P, color, np.full(P.shape[:2], 0.24), shell_uv(rho, zeta, seam), seam)
