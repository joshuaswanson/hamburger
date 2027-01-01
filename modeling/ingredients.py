"""Hamburger ingredients in centimetres. `fine` scales detail too small for the game mesh, which is baked instead."""
from functools import lru_cache
from math import factorial
from pathlib import Path

import numpy as np

from fields import blur, fbm, mix, perlin, ring_noise, smoothstep, worley
from surfaces import (ProfileWrap, Surface, angles, grid_normals, resample, revolve, shell_rows, shell_uv)


def droplets(P, per_cm, density, seed):
    """Height in cm and coverage of liquid beads scattered over a surface."""
    distance, _, ident = worley(P * per_cm, seed)
    radius = 0.36 * (0.45 + 0.55 * (ident * 37 % 1))
    cap = np.sqrt(np.maximum(1 - (distance / radius) ** 2, 0)) * (ident < density)
    return cap * radius / per_cm * 0.65, smoothstep(0.0, 0.25, cap)


def crumb(P, seed):
    """Open bread crumb: pore depth (0..1) at three bubble sizes."""
    q = P + 0.06 * fbm(P * 4, 2, seed)[..., None]
    depth = 0
    for scale, reach, weight in ((2.0, 0.42, 1.0), (4.2, 0.5, 0.7), (9.0, 0.55, 0.4)):
        f1, _, ident = worley(q * np.array([scale, scale, scale * 0.7]), seed + int(scale * 10))
        depth = np.maximum(depth, weight * smoothstep(reach * (0.35 + 0.65 * ident), 0.0, f1))
    return depth


def bun_surface(profile, crust_rows, face_is_top, n_theta, seed, fine, bake_tone, lump, toasted):
    theta = angles(n_theta)
    P = revolve(profile, theta)
    N = grid_normals(P)
    rows = np.arange(len(profile))
    crust = (rows >= crust_rows if face_is_top else rows <= crust_rows).astype(float)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
    from_edge = np.abs(distance - distance[crust_rows])[:, None]
    face = (1 - crust)[:, None] * smoothstep(0.0, 0.06, from_edge)
    crust = 1 - face

    swell = fbm(P * 0.28 + seed, 3, seed)
    dimples = fbm(P * 1.1, 3, seed + 5)
    flank = smoothstep(0.15, 0.9, from_edge) * smoothstep(3.4, 1.6, from_edge) * crust
    creases = smoothstep(0.10, 0.55, perlin(P * np.array([0.95, 0.95, 0.30]) + seed, seed + 40)) * flank
    pores = crumb(P, seed) if fine else np.zeros(P.shape[:2])
    leather, skin_pits, dust = 0, 0, 0
    if fine:
        stretched = P * np.array([1, 1, 1.5]) + 0.10 * fbm(P * 3, 2, seed + 6)[..., None]
        near, far, _ = worley(stretched * 6.5, seed + 30)
        leather = smoothstep(0.30, 0.0, far - near) * (0.4 + 0.6 * smoothstep(-0.2, 0.3, fbm(P * 0.9, 2, seed + 32)))
        skin_pits = smoothstep(0.20, 0.02, worley(P * 4.5, seed + 31)[0])
        spot, _, ident = worley(P * 7, seed + 33)
        dust = smoothstep(0.30, 0.16, spot) * (ident < 0.012 + 0.03 * smoothstep(1.6, 0.0, from_edge))
    height = (lump * swell + 0.055 * dimples - 0.10 * creases
              + fine * crust * (0.010 * fbm(P * 8, 3, seed + 9) - 0.004 * leather - 0.007 * skin_pits + 0.012 * dust)
              + fine * face * (0.03 * fbm(P * 3, 3, seed + 3) - 0.13 * pores))
    P = P + N * height[..., None]

    mottle = 0.30 * fbm(P * 0.55, 3, seed + 11) + 0.20 * fbm(P * 2.2, 3, seed + 12)
    speckle = fbm(P * 11, 3, seed + 13)
    base_tone = bake_tone(profile)[:, None]
    tone = base_tone + mottle + speckle * (0.16 + 0.30 * smoothstep(0.75, 0.25, base_tone))
    pale, gold = [0.80, 0.42, 0.115], [0.62, 0.215, 0.030]
    brown, dark = [0.40, 0.092, 0.009], [0.235, 0.044, 0.005]
    crust_color = mix(mix(np.broadcast_to(pale, P.shape), gold, smoothstep(0.02, 0.36, tone)), brown,
                      smoothstep(0.34, 0.74, tone))
    crust_color = mix(crust_color, dark, smoothstep(0.76, 1.25, tone))
    ragged = from_edge + 0.14 * fbm(P * 2.5, 4, seed + 14) + 0.05 * speckle
    patchy = smoothstep(-0.35, 0.25, fbm(P * 0.9, 3, seed + 16))
    scorch = smoothstep(toasted + 0.12, toasted - 0.16, ragged) * (0.72 + 0.28 * patchy)
    crust_color = mix(crust_color, [0.33, 0.115, 0.026], 0.8 * smoothstep(toasted + 0.42, toasted, ragged) * (0.5 + 0.5 * patchy))
    crust_color = mix(crust_color, [0.060, 0.016, 0.005], 0.93 * scorch)
    crust_color = crust_color * (1 - 0.10 * leather - 0.16 * skin_pits)[..., None] if fine else crust_color
    crust_color = mix(crust_color, [0.86, 0.72, 0.50], 0.55 * dust * np.ones(P.shape[:2]))

    toast = (0.48 + 1.15 * fbm(P * 0.6, 3, seed + 20) + 0.65 * fbm(P * 4, 3, seed + 21)
             + 0.45 * smoothstep(0.9, 0.0, from_edge) - 0.75 * pores)
    face_color = mix(mix(np.broadcast_to([0.84, 0.60, 0.26], P.shape), [0.58, 0.245, 0.045], smoothstep(0.1, 0.65, toast)),
                     [0.23, 0.068, 0.013], smoothstep(0.62, 1.15, toast))
    color = mix(crust_color, face_color, face)
    rough = crust * (0.31 + 0.16 * dimples + 0.10 * speckle + 0.08 * leather + 0.5 * scorch + 0.4 * dust
                     + 0.22 * smoothstep(0.55, 0.2, base_tone)) + face * 0.85
    return P, color, rough


TOP_R, TOP_LIFT = 5.65, 0.70
FACE_POINTS = 60


def dished(rim, depth):
    """Cut face from its rim to the centre, hollowed so the rim stands `depth` proud of the middle."""
    inward = np.linspace(1, 0, FACE_POINTS)
    return np.stack([rim[0] * inward, rim[1] + depth * (1 - inward ** 2.4)], -1)


def bun_top(n_theta, n_rows, fine):
    a = np.linspace(0, np.pi / 2, 400)
    dome = np.stack([TOP_R * np.sin(a) ** 0.90, TOP_LIFT + 3.42 * np.cos(a) ** 0.92], -1)
    b = np.linspace(0, np.pi / 2, 100)[1:]
    under = np.stack([TOP_R - 0.42 * (1 - np.cos(b)), TOP_LIFT * (1 - np.sin(b))], -1)
    crust = resample(np.r_[dome, under], int(n_rows * 0.6))
    face = resample(dished(crust[-1], 0.22), int(n_rows * 0.4))
    profile = np.r_[crust, face[1:]]
    seam = len(crust) - 1
    P, color, rough = bun_surface(profile, seam, False, n_theta, 3, fine,
                                  lambda p: 0.20 + 0.80 * smoothstep(0.1, 3.0, p[:, 1]), 0.22, 0.38)
    P[..., 2] -= 0.52 * (P[..., 0] / TOP_R) ** 2 * smoothstep(4.2, 0.0, P[..., 2])
    return Surface(P, color, rough, np.r_[np.linspace(0, 1, len(crust)), np.linspace(1, 0, len(face))[1:]], seam)


BOTTOM_H = 1.75


def bottom_profile():
    a = np.linspace(0, np.pi, 200)
    side = np.stack([5.34 + 0.36 * np.sin(a) ** 0.8, BOTTOM_H / 2 + BOTTOM_H / 2 * np.cos(a)], -1)
    return np.r_[dished(side[0], -0.22)[::-1], side[1:], [[0, 0]]]


def bun_bottom(n_theta, n_rows, fine):
    outline = bottom_profile()
    face = resample(outline[:FACE_POINTS], int(n_rows * 0.4))
    crust = resample(outline[FACE_POINTS - 1:], int(n_rows * 0.6))
    profile = np.r_[face, crust[1:]]
    seam = len(face) - 1
    tone = lambda p: 0.24 + 0.36 * smoothstep(0.9, 0.0, p[:, 1])
    P, color, rough = bun_surface(profile, seam, True, n_theta, 8, fine, tone, 0.16, 0.36)
    side = (np.arange(len(profile)) > seam)[:, None]
    baked = fbm(P * 7, 3, 61) + 0.6 * fbm(P * 16, 2, 62)
    color = color * (1 + side * np.clip(0.55 * baked + 0.25 * fbm(P * 1.6, 3, 63), -0.45, 0.45))[..., None]
    rough = np.clip(rough + side * 0.14, 0, 1)
    if fine:
        P = P + grid_normals(P) * (side * 0.016 * baked)[..., None]
    return Surface(P, color, rough, np.r_[np.linspace(0, 1, len(face)), np.linspace(1, 0, len(crust))[1:]], seam)


def sesame_spots(count=150):
    rng = np.random.default_rng(12)
    spots = []
    while len(spots) < count:
        r = 5.2 * np.sqrt(rng.random())
        if rng.random() < smoothstep(4.1, 5.3, r) * 0.80:
            continue
        tilt = np.arctan2(r, 0.10 + 3.15 * np.sqrt(1 - (r / TOP_R) ** 2))
        azimuth = rng.random() * 2 * np.pi
        d = np.array([np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth), np.cos(tilt)])
        if all(np.linalg.norm(d - s) > 0.10 for s, _, _ in spots):
            spots.append((d, rng.random() * 2 * np.pi, rng.random(4)))
    return spots


def table_crumbs(count=34):
    """Position, size and turn of crumbs fallen around the bun, most of them in front of it."""
    rng = np.random.default_rng(5)
    crumbs = []
    while len(crumbs) < count:
        angle, r = rng.uniform(0, 2 * np.pi), 5.9 + rng.exponential(1.0)
        if r < 10 and rng.random() < 0.55 - 0.45 * np.sin(angle):
            crumbs.append((r * np.cos(angle), r * np.sin(angle), 0.030 + 0.055 * rng.random() ** 2, rng.random() * 6.28))
    return crumbs


def crumb_shape(n_theta, n_rows, seed):
    a, theta = np.linspace(0, np.pi, n_rows)[:, None], angles(n_theta)
    P = np.stack([np.sin(a) * np.cos(theta), np.sin(a) * np.sin(theta), np.repeat(0.7 * np.cos(a), n_theta, 1)], -1)
    return P * (1 + 0.9 * fbm(P * 1.3 + seed * 5, 3, seed))[..., None]


def sesame_seed(n_theta, n_rows):
    """Unit teardrop, flat side down, tip toward +x."""
    a = np.linspace(0, np.pi, n_rows)
    theta = angles(n_theta)
    lobe = np.sin(a)[:, None]
    x = lobe * np.cos(theta)
    narrowing = 1 - 0.26 * smoothstep(-0.2, 1.0, x)
    return np.stack([x, lobe * np.sin(theta) * narrowing * 0.62, np.cos(a)[:, None] * 0.36 * narrowing], -1)


PATTY_R, PATTY_H = 5.32, 2.35
PATTY_DOME = 0.42


def squash(points, base, height, flatten, bulge):
    """Flattens a slab standing on `base`, its sides bulging outward at mid height."""
    t = np.clip((points[..., 2] - base) / height, 0, 1)
    widen = 1 + bulge * 4 * t * (1 - t)
    z = base + (points[..., 2] - base) * (1 - flatten)
    return np.concatenate([points[..., :2] * widen[..., None], z[..., None]], -1)


def under_weight(points):
    """Shape the patty, and whatever hugs it, takes on when the burger is pressed."""
    return squash(points, 0, PATTY_H, 0.07, 0.03)


def patty_profile():
    a = np.linspace(0, np.pi, 600)
    s, c = np.sin(a), np.cos(a)
    r = s ** 0.55
    return np.stack([PATTY_R * r, PATTY_H / 2 * (1 + np.sign(c) * np.abs(c) ** 0.66) + PATTY_DOME * (1 - r ** 2) * (c > 0)], -1)


def patty_outline(theta):
    return 1 + 0.075 * ring_noise(theta, 1.6, 4, 2) + 0.060 * ring_noise(theta, 4.0, 9, 2)


def smooth_patty(n_theta, n_rows):
    theta = angles(n_theta)
    P = revolve(resample(patty_profile(), n_rows), theta)
    P[..., :2] *= patty_outline(theta)[None, :, None]
    return P, grid_normals(P)


def patty(n_theta, n_rows, fine, relaxed=False, juicy=True):
    P, N = smooth_patty(n_theta, n_rows)
    side = smoothstep(0.9, 0.35, np.abs(N[..., 2]))
    pebble = lambda distance, reach: np.sqrt(np.maximum(1 - (distance / reach) ** 2, 0))
    warped = P + 0.20 * np.stack([fbm(P * 1.5, 3, k) for k in (41, 42, 43)], -1)
    a1, a2, _ = worley(warped * np.array([1.15, 1.15, 1.35]), 50)
    b1, b2, small = worley(warped * 2.7 + 0.25 * fbm(P * 4, 2, 44)[..., None], 60)
    knobs = pebble(a1, 1.05) - 0.75
    crumbles = pebble(b1, 0.95) - 0.70
    split = smoothstep(0.20, 0.0, a2 - a1) * (0.4 + 0.6 * smoothstep(-0.1, 0.3, fbm(P * 0.8, 2, 46)))
    m1, _, _ = worley(P * np.array([0.62, 0.62, 0.75]) + 0.25 * fbm(P * 0.9, 2, 47)[..., None], 52)
    lumps = (0.42 + 0.58 * side) * (0.55 * fbm(P * 0.45, 2, 48) + 0.42 * (pebble(m1, 1.0) - 0.68))
    height = lumps + (0.25 + 0.75 * side) * 0.50 * knobs + 0.19 * crumbles - 0.16 * split * (0.4 + 0.6 * side) - 0.04
    grit, wet_bead, bead_height = 0, np.zeros(P.shape[:2]), 0
    if fine:
        c1, c2, granule = worley(warped * 6.2 + 0.35 * fbm(P * 9, 2, 71)[..., None], 80)
        d1, _, _ = worley(warped * 13, 82)
        grit = fbm(P * 16, 3, 70)
        height = height + 0.165 * (pebble(c1, 0.90) - 0.7) + 0.030 * (pebble(d1, 0.90) - 0.7) + 0.034 * grit
        bead_height, wet_bead = droplets(P, 2.6, 0.07, 104)
    height, pooled = height + 0.6 * bead_height, 0 * height
    if juicy:
        juice = juice_level(angles(n_theta), len(P) - 1)
        pooled = smoothstep(-0.015, 0.03, juice - height)
        height = height + 0.012 * np.logaddexp(0, (juice - height) / 0.012)
    P = P + N * height[..., None]

    level = np.abs(P[..., 2] / PATTY_H * 2 - 1)
    raised = smoothstep(-0.28, 0.16, height - 0.6 * lumps)
    patches = fbm(P * 0.8, 3, 90)
    sear = 0.80 * raised + 0.22 * smoothstep(0.10, 0.9, level) + 0.42 * smoothstep(0.9, 2.1, P[..., 2]) + 1.15 * patches + 0.35 * grit
    meat = mix(np.broadcast_to([0.050, 0.014, 0.007], P.shape), [0.235, 0.082, 0.042], raised)
    meat = meat * (0.80 + 0.42 * small)[..., None]
    if fine:
        meat = meat * (0.86 + 0.30 * granule)[..., None]
        meat = mix(meat, [0.36, 0.21, 0.13], 0.5 * (granule > 0.93) * smoothstep(0.5, 0.2, c1))
    color = mix(meat, [0.105, 0.027, 0.011], 0.90 * smoothstep(0.50, 0.80, sear))
    color = mix(color, [0.028, 0.007, 0.005], 0.94 * smoothstep(0.78, 1.08, sear))
    color = mix(color, color * np.array([1.15, 0.85, 0.65]), wet_bead)
    grease = smoothstep(-0.05, 0.28, fbm(P * 1.1, 3, 95) + 0.12 * raised)
    rough = 0.58 - 0.40 * grease - 0.14 * smoothstep(0.6, 1.0, sear) + 0.22 * grit
    rough = rough * (1 - wet_bead) + 0.06 * wet_bead
    color = mix(color, color * np.array([0.85, 0.60, 0.42]), 0.8 * pooled)
    rough = mix(rough[..., None], [0.04], pooled)[..., 0]
    seam = n_rows * 6 // 10
    uv = np.r_[np.linspace(0, 1, seam + 1), np.linspace(1, 0, n_rows - seam)[1:]]
    return Surface(P if relaxed else under_weight(P), color, np.clip(rough, 0.04, 0.9), uv, seam)


def shell(theta, rho, zeta, mid, half_thickness):
    N = grid_normals(mid)
    N[len(rho) // 2 + 1:] *= -1
    N[len(rho) // 2] = N[len(rho) // 2 - 1]
    return mid + N * (zeta[:, None] * half_thickness)[..., None]


def rounded_square(theta, half, power=7.0):
    c, s = np.abs(np.cos(theta)), np.abs(np.sin(theta))
    return half / (c ** power + s ** power) ** (1 / power)


@lru_cache
def patty_envelope():
    """Height of the patty's bumps over its smooth shape, as softened by a melted slice lying on them."""
    n_theta, n_rows = 480, 260
    base, normals = smooth_patty(n_theta, n_rows)
    height = ((patty(n_theta, n_rows, 1.0, relaxed=True, juicy=False).points - base) * normals).sum(-1)
    peaks = np.max([np.roll(np.roll(height, i, 0), j, 1) for i in range(-3, 4) for j in range(-3, 4)], axis=0)
    wrapped = np.concatenate([peaks[:, -30:], peaks, peaks[:, :30]], 1)
    draped = blur(wrapped, 3)[:, 30:-30]
    from_center = smoothstep(4, 28, np.arange(n_rows))[:, None]
    return mix(np.full_like(draped, draped[:28].mean()), draped, np.broadcast_to(from_center, draped.shape))


def patty_bumps(theta, s, length):
    grid = patty_envelope()
    row = np.clip(s / length * (len(grid) - 1), 0, len(grid) - 1.001)
    col = np.broadcast_to(theta / (2 * np.pi) * grid.shape[1], s.shape)
    i, j = row.astype(int), col.astype(int)
    fi, fj = row - i, col - j
    j, j_next = j % grid.shape[1], (j + 1) % grid.shape[1]
    return ((grid[i, j] * (1 - fj) + grid[i, j_next] * fj) * (1 - fi)
            + (grid[i + 1, j] * (1 - fj) + grid[i + 1, j_next] * fj) * fi)


def melted_reach(theta, rho, wrap):
    """How far along the patty's surface the melted slice has run at each fraction `rho` of its width, and its limit."""
    drips = sum(length * np.exp(-((np.angle(np.exp(1j * (theta - at))) / width) ** 2))
                for at, length, width in ((-2.70, 1.35, 0.090), (-2.15, -0.25, 0.20), (-1.72, 0.22, 0.07), (-1.17, 1.30, 0.085), (-0.74, -0.85, 0.20),
                                          (-0.15, 0.55, 0.09), (0.45, 0.45, 0.09), (1.35, 0.6, 0.08), (2.05, 0.45, 0.09), (2.9, 0.6, 0.08)))
    reach = rounded_square(theta + 0.37, 5.25, 4.6) * (1 + 0.075 * ring_noise(theta, 3.4, 6) + 0.030 * ring_noise(theta, 9, 7)) + drips
    tip_height, bend = 0.70, 4.9
    longest = np.interp(-tip_height, -wrap.p[:, 1], wrap.s)
    s = rho * reach
    room = longest - bend
    return np.where(s > bend, bend + room * np.tanh((s - bend) / room), s), longest


def juice_level(theta, n_rows):
    """Height of the juice that clings between the patty and the lip of the melted cheese."""
    wrap = ProfileWrap(patty_profile())
    s = np.linspace(0, wrap.s[-1], n_rows + 1)[:, None] + 0 * theta
    lip, _ = melted_reach(theta, 1.0, wrap)
    beyond = s - lip
    creep = 0.26 * (1 + 0.7 * ring_noise(theta, 7, 31))
    meniscus = 0.34 * (1 - np.exp(-np.maximum(beyond, 0) / creep))
    tucked = 0.22 * smoothstep(0.10, -0.06, beyond)
    return patty_bumps(theta, s, wrap.s[-1]) - meniscus - tucked - 2 * smoothstep(0.7, 1.1, beyond) - 2 * smoothstep(-0.5, -0.9, beyond)


def cheese(n_theta, n_rows, fine, relaxed=False):
    theta = angles(n_theta)
    edge = 0.034
    rho, zeta, seam = shell_rows(n_rows, max(n_rows // 7, 8), edge)
    wrap = ProfileWrap(patty_profile())
    s, longest = melted_reach(theta, rho[:, None], wrap)
    hang = smoothstep(5.0, longest, s)
    flow = np.stack([0.75 * s * np.cos(theta), 0.75 * s * np.sin(theta), 0 * s], -1)
    swell = 0.5 + 0.9 * fbm(flow, 2, 27)
    folds = 0.5 + 0.8 * ring_noise(theta, 7, 28)
    lip = smoothstep(0.68, 0.92, rho)[:, None]
    half = 0.080 + 0.045 * smoothstep(3.6, 5.4, s) + 0.060 * lip
    plump = smoothstep(2.6, 4.6, s) * (0.15 * np.clip(swell, 0, 1.2) + 0.11 * np.clip(folds, 0, 1.2) * (0.4 + 0.6 * hang))
    half = half + 0.5 * plump
    melted_on = 1 - 0.95 * smoothstep(0.93, 1.0, rho)[:, None]
    r, z = wrap(s, half * melted_on + patty_bumps(theta, s, wrap.s[-1]))
    r = r * patty_outline(theta)
    mid = np.stack([r * np.cos(theta), r * np.sin(theta), z], -1)
    if relaxed:
        flat = rho[:, None] * rounded_square(theta + 0.37, 5.25, 16)
        x, y = flat * np.cos(theta), flat * np.sin(theta)
        sag = 0.10 * fbm(np.stack([x, y, 0 * x], -1) * 0.16, 2, 18)
        mid, half = np.stack([x, y, PATTY_H + PATTY_DOME + 0.1 + sag], -1), 0.080
    P = shell(theta, rho, zeta, mid, half)
    blisters = fbm(P * 1.6, 3, 15)
    run = np.stack([5.2 * np.cos(theta) * 1.5 + 0 * s, 5.2 * np.sin(theta) * 1.5 + 0 * s, 0.45 * s], -1)
    streaks = fbm(run + 0.5 * blisters[..., None], 3, 21) * smoothstep(2.5, 5.0, s) * (not relaxed)
    pits = 0
    if fine:
        near, _, ident = worley(P * 2.6, 22)
        pits = smoothstep(0.17, 0.05, near) * (ident < 0.22)
        P = P + grid_normals(P) * (0.055 * blisters + 0.034 * streaks + 0.008 * fbm(P * 5, 3, 16) - 0.020 * pits)[..., None]
    showing_through = 0 if relaxed else smoothstep(0.02, 0.30, patty_bumps(theta, s, wrap.s[-1])) * (1 - 0.6 * hang)
    tone = 0.34 + 0.55 * fbm(P * 0.7, 3, 17) + 0.60 * streaks + 0.30 * fbm(P * 3.5, 3, 23) + 0.20 * hang + 0.25 * showing_through
    if not relaxed:
        P = under_weight(P)
    color = mix(np.broadcast_to([0.66, 0.262, 0.002], P.shape), [0.60, 0.195, 0.002], smoothstep(0.05, 0.70, tone))
    color = mix(color, [0.62, 0.170, 0.002], 0.65 * smoothstep(0.65, 1.25, tone) * np.ones(P.shape[:2]))
    rough = 0.12 + 0.08 * blisters + 0.05 * fbm(P * 8, 2, 24)
    return Surface(P, color, np.clip(rough, 0.07, 0.35), shell_uv(rho, zeta, seam), seam)


@lru_cache
def bun_skin():
    """Distance along the bottom bun's outline, with the surface points and normals found there."""
    outline, rows = bottom_profile(), 300
    points = bun_bottom(360, rows, 0.0).points
    profile = np.r_[resample(outline[:FACE_POINTS], int(rows * 0.4)), resample(outline[FACE_POINTS - 1:], int(rows * 0.6))[1:]]
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))], points, grid_normals(points)


def sample_polar(s_axis, grid, s, theta):
    row = np.interp(s, s_axis, np.arange(len(s_axis))).clip(0, len(s_axis) - 1.001)
    col = np.broadcast_to(theta / (2 * np.pi) * grid.shape[1], s.shape)
    i, j = row.astype(int), col.astype(int)
    fi, fj = row - i, col - j
    if grid.ndim == 3:
        fi, fj = fi[..., None], fj[..., None]
    j, k = j % grid.shape[1], (j + 1) % grid.shape[1]
    return (grid[i, j] * (1 - fj) + grid[i, k] * fj) * (1 - fi) + (grid[i + 1, j] * (1 - fj) + grid[i + 1, k] * fj) * fi


SAUCE_FLOW = Path(__file__).parent / "baked_maps" / "sauce_flow.npz"


def dollop(rho, theta):
    """Distance from the middle, thickness and ridges of thick sauce dropped in one clump, faintly swirled by the bottle."""
    reach = 2.95 * (1 + 0.10 * ring_noise(theta, 1.4, 61) + 0.035 * ring_noise(theta, 4, 62))
    s = rho[:, None] * reach
    flat = np.stack([s * np.cos(theta), s * np.sin(theta), 0 * s], -1)
    body = (1 - rho[:, None] ** 2.4) ** 0.55
    coil = 0.5 + 0.5 * np.cos(2 * np.pi * s / 1.02 - theta + 1.1 * fbm(flat * 0.5, 2, 63))
    tip = np.exp(-((flat[..., 0] - 0.25) ** 2 + (flat[..., 1] + 0.15) ** 2) / 0.42)
    lumps = 1 + 0.55 * fbm(flat * 0.55, 2, 64)
    return s, body * (0.50 * lumps + 0.34 * (1 - rho[:, None] ** 2)), body * (0.07 * coil * smoothstep(0.2, 1.3, s) + 0.16 * tip)


def sauce(n_theta, n_rows, fine, relaxed=False, moment=-1):
    """Sauce at one simulated moment of being squeezed out, or the dollop it was before anything pressed on it when `relaxed`."""
    flow = np.load(SAUCE_FLOW)
    s_axis, film = flow["s"], flow["frames"][moment]
    theta = angles(n_theta)
    rho, zeta, seam = shell_rows(n_rows, max(n_rows // 4, 8), 0.022)
    wetted = 0.022
    last = len(s_axis) - 1 - np.argmax(film[::-1] > wetted, axis=0)
    last = np.minimum(last, len(s_axis) - 2)
    here, beyond = film[last, np.arange(film.shape[1])], film[last + 1, np.arange(film.shape[1])]
    front = s_axis[last] + (s_axis[1] - s_axis[0]) * np.clip((here - wetted) / np.maximum(here - beyond, 1e-6), 0, 1)
    reach = sample_polar(np.array([0.0, 1.0]), np.stack([front, front]), np.zeros((1, n_theta)), theta)[0]
    s = rho[:, None] * reach
    inner = film[0].mean()
    thick = sample_polar(s_axis, film, np.maximum(s, s_axis[0]), theta)
    thick = mix(np.full_like(thick, inner), thick, smoothstep(0.2, s_axis[0], s))
    swirl = 0.02 * np.sin(s * 4.6 - theta) * smoothstep(4.0, 2.5, s)
    if relaxed:
        s, thick, swirl = dollop(rho, theta)
    offset = np.where(zeta[:, None] > 0, (thick + swirl) * np.sqrt(np.abs(zeta))[:, None], 0) + 0.008
    skin_s, skin, normals = bun_skin()
    P = sample_polar(skin_s, skin, s, theta) + sample_polar(skin_s, normals, s, theta) * offset[..., None]
    speck = np.zeros(P.shape[:2])
    if fine:
        f1, _, ident = worley(P * 2.1 + 0.3 * fbm(P * 4, 2, 27)[..., None], 24)
        speck = smoothstep(0.30, 0.16, f1) * (ident > 0.72)
        P = P + grid_normals(P) * (0.02 * speck + 0.006 * fbm(P * 5, 2, 25))[..., None]
    color = mix(np.broadcast_to([0.80, 0.36, 0.130], P.shape), [0.73, 0.28, 0.085], smoothstep(-0.3, 0.4, fbm(P, 3, 26)))
    color = mix(color, [0.42, 0.36, 0.07], 0.75 * speck)
    return Surface(P, color, np.full(P.shape[:2], 0.17), shell_uv(rho, zeta, seam), seam)


def leaf_veins(x, y, seed):
    """Vein strength (0..1) of a leaf whose midrib runs along x."""
    y = y + 0.18 * np.sin(x * 0.55)
    taper = smoothstep(8.5, -7, x)
    rib = np.exp(-(y / (0.12 + 0.40 * taper)) ** 2)
    branches = np.zeros_like(x)
    side = np.sign(y)
    along = x - 0.75 * np.abs(y) + 0.045 * y ** 2 + 0.45 * side
    spacing = 1.55
    k = np.round(along / spacing)
    offset = (along - k * spacing + 0.12 * np.sin(y * 2 + k * 5))
    branches = np.exp(-(offset / (0.11 * smoothstep(8, 0, np.abs(y)) + 0.03)) ** 2)
    flat = np.stack([x, y, np.full_like(x, seed)], -1)
    flat = flat + 0.10 * np.stack([perlin(flat * 2, s) for s in (1, 2, 3)], -1)
    a1, a2, _ = worley(flat * np.array([1.6, 1.6, 1]), seed)
    b1, b2, _ = worley(flat * np.array([4.4, 4.4, 1]), seed + 5)
    net = 0.55 * np.exp(-((a2 - a1) / 0.075) ** 2) + 0.28 * np.exp(-((b2 - b1) / 0.10) ** 2)
    return rib, branches, net


def crumple_height(x, y, turn, blister):
    """Creases and cupping of a leaf nothing is pressing on."""
    flat = np.stack([x, y, np.zeros_like(x)], -1)
    crease = 1 - 2.6 * np.sqrt(perlin(flat * 0.38 + turn, 61) ** 2 + 0.012)
    fold = 1 - 2.6 * np.sqrt(perlin(flat * 0.75 + turn, 62) ** 2 + 0.012)
    return 0.018 * (x ** 2 + y ** 2) + 0.16 * blister + 0.48 * crease + 0.15 * fold


def bessel(order, x):
    return sum((-1) ** m * (x / 2) ** (2 * m + order) / (factorial(m) * factorial(m + order)) for m in range(9))


def ruffle(r, theta, bend, phase, rate):
    """Folds a flat sheet whose rim has outgrown its circle: along each ring the heading swings by `bend` radians."""
    top = len(r) // 2 + 1
    r, bend = r[:top], bend[:top]
    fold = r / rate
    slack = fold / bessel(0, bend)
    sideways = slack * sum(bessel(2 * k, bend) / k * np.sin(2 * k * phase) for k in (1, 2, 3))
    z = -2 * slack * sum(bessel(2 * k + 1, bend) / (2 * k + 1) * np.cos((2 * k + 1) * phase) for k in (0, 1, 2))
    flat_step, climb = np.diff(r, axis=0), np.diff(z, axis=0)
    step = np.sqrt(np.maximum(flat_step ** 2 - (0.8 * climb) ** 2, (0.40 * flat_step) ** 2))
    radius = np.concatenate([r[:1], r[:1] + np.cumsum(step, 0)])
    return [np.concatenate([face, face[-2::-1]]) for face in (radius, theta + sideways / np.maximum(radius, 0.5), z)]


def uneven_phase(theta, count, seed):
    rate = np.maximum(1 + 1.9 * ring_noise(theta, 2.9, seed), 0.45)
    rate = count * rate / rate.mean()
    return np.cumsum(rate) * (theta[1] - theta[0]) + seed, rate


def toppings_edge(theta, circles):
    """Distance from the burger's axis to the outer edge of the slices lying on the lettuce."""
    ring = angles(720)
    edge = np.full(720, 4.5)
    for x, y, radius in circles:
        along, across = x * np.cos(ring) + y * np.sin(ring), y * np.cos(ring) - x * np.sin(ring)
        edge = np.maximum(edge, along + np.sqrt(np.maximum(radius ** 2 - across ** 2, 0)) * (np.abs(across) < radius))
    edge = np.max([np.roll(edge, k) for k in range(-10, 11)], axis=0)
    edge = np.mean([np.roll(edge, k) for k in range(-10, 11)], axis=0)
    return np.interp(np.mod(theta, 2 * np.pi), np.r_[ring, 2 * np.pi], np.r_[edge, edge[0]])


def tucked_reach(theta, center_y, facing, reach):
    """How far a leaf extends from its own centre when its far side ends under the middle of the burger."""
    s = np.sin(theta)
    to_rim = -center_y * s + np.sqrt(reach ** 2 - (center_y * np.cos(theta)) ** 2)
    to_tuck = (0.7 + abs(center_y)) / np.maximum(-facing * s, 0.05)
    return (to_rim ** -5.0 + to_tuck ** -5.0) ** (-1 / 5)


def lettuce(n_theta, n_rows, fine, seed=1, turn=0.5, at=(0, 0), circles=(), relaxed=False):
    theta = angles(n_theta)
    rho, zeta, seam = shell_rows(n_rows, 5, 0.004)
    rho = np.where(rho < 1, 1 - (1 - rho) ** 1.35, 1)
    r = rho[:, None] * (5.9 + 0.5 * ring_noise(theta, 1.5, seed) + 0.05 * ring_noise(theta, 14, seed + 2))
    x, y = r * np.cos(theta + turn), r * np.sin(theta + turn)
    rib, branches, net = leaf_veins(x, y, seed + 30)
    blister = fbm(np.stack([x * 1.5, y * 1.5, np.full_like(x, seed)], -1), 3, seed + 9)

    phase, rate = uneven_phase(theta, 20, seed + 7)
    swing = np.clip(1.50 + 2.8 * ring_noise(theta, 3.6, seed + 8), 0.45, 2.00) * np.clip(rate / 17, 0.45, 1)
    reach = 6.55 + 0.75 * ring_noise(theta, 1.7, seed + 11) + 0.05 * ring_noise(theta, 14, seed + 2)
    flat = rho[:, None] * tucked_reach(theta, at[1], np.sign(at[1]), reach)
    wx, wy = flat * np.cos(theta) + at[0], flat * np.sin(theta) + at[1]
    beyond = np.hypot(wx, wy) - toppings_edge(np.arctan2(wy, wx), circles)
    covered = smoothstep(-0.6, 0.9, wy) if at[1] < 0 else 0
    free = smoothstep(0.12, 1.05, beyond) * (1 - covered)
    frill = np.maximum(free, 0.9 * smoothstep(0.35, 0.95, rho)[:, None])
    radius, angle, z = ruffle(flat, theta, np.maximum(swing * frill, 1e-4), phase, rate)
    ripple = 2.3 * phase + 1.5 * ring_noise(theta, 3, seed + 12)
    crimp = frill ** 3 * (0.6 + 1.2 * ring_noise(theta, 4, seed + 13))
    z = z + 0.10 * frill ** 2 * np.sin(ripple) + 0.085 * crimp * np.sin(2.7 * ripple)
    radius = radius + frill * (0.10 * np.cos(ripple) - 0.10 * np.maximum(z, 0) - 0.25 * np.minimum(z, 0)) + 0.10 * crimp * np.cos(2.7 * ripple + 1)
    z = z - 0.22 * smoothstep(0.42, 1.0, frill)
    lowest = 0.85 + 0.9 * ring_noise(theta, 2.0, seed + 14)
    z = np.where(z < 0, -lowest * np.tanh(-z / lowest), z) + 0.06 * blister * (0.4 + 0.6 * frill)
    across, along = radius * np.cos(angle), radius * np.sin(angle)
    if relaxed:
        z = z + crumple_height(across, along, turn, blister) * (1 - 0.6 * free)
    else:
        z = z * mix(np.full_like(z, 0.32), np.ones_like(z), free)
    mid = np.stack([across, along, z], -1)

    half = 0.020 - 0.008 * smoothstep(0.9, 1.0, rho)[:, None] + 0.05 * rib * smoothstep(6, 2, r)
    dew = np.zeros_like(r)
    if fine:
        bead_height, dew = droplets(np.stack([x, y, np.full_like(x, seed)], -1), 1.7, 0.22, seed + 40)
        bead_height = 0.5 * bead_height
        half = half + bead_height * (zeta > 0)[:, None]
    relief = 0.040 * (1 - np.maximum(net, branches)) - 0.05 * branches
    if fine:
        N = grid_normals(mid)
        N[seam + 1:] *= -1
        N[seam] = N[seam - 1]
        mid = mid + N * relief[..., None]
    P = shell(theta, rho, zeta, mid, half)

    inner = smoothstep(5.8, 2.2, r + 0.8 * blister)
    leaf = mix(np.broadcast_to([0.235, 0.420, 0.014], P.shape), [0.50, 0.61, 0.130], inner)
    leaf = mix(leaf, leaf * 0.72, smoothstep(0.05, -0.45, blister))
    leaf = mix(leaf, [0.360, 0.530, 0.035], 0.75 * smoothstep(0.955, 1.0, rho)[:, None])
    pale = np.clip(np.maximum(0.95 * rib, 0.70 * branches) + 0.30 * net, 0, 1)
    color = mix(leaf, [0.58, 0.68, 0.24], pale * (0.45 + 0.4 * inner))
    color = mix(color, [0.74, 0.80, 0.50], 0.85 * rib * smoothstep(3.0, -4.5, x))
    rough = (0.27 + 0.10 * net + 0.10 * blister) * (1 - dew) + 0.10 * dew
    return Surface(P, color, np.clip(rough, 0.08, 0.6), shell_uv(rho, zeta, seam), seam)


def ellipse_seeds(x, y, seeds):
    body, halo = np.zeros_like(x), np.zeros_like(x)
    for cx, cy, angle, length, width in seeds:
        near = (np.abs(x - cx) < 0.4) & (np.abs(y - cy) < 0.4)
        dx, dy = x[near] - cx, y[near] - cy
        u = (dx * np.cos(angle) + dy * np.sin(angle)) / length
        v = (-dx * np.sin(angle) + dy * np.cos(angle)) / (width * (1 - 0.35 * np.clip(u, -1, 1)))
        d = np.sqrt(u * u + v * v)
        body[near] = np.maximum(body[near], smoothstep(1.0, 0.72, d))
        halo[near] = np.maximum(halo[near], smoothstep(1.9, 1.0, d))
    return body, halo


def tomato(n_theta, n_rows, fine, seed=1, radius=2.40, relaxed=False, half=0.285):
    rng = np.random.default_rng(seed)
    count = int(rng.integers(5, 8))
    theta = angles(n_theta)
    rho, zeta, seam = shell_rows(n_rows, max(n_rows // 5, 8), 0.010)
    lobes = 1 + 0.006 * np.cos(count * theta + seed) + 0.045 * ring_noise(theta, 0.9, seed)
    r = np.repeat(rho[:, None] * radius, n_theta, 1)
    x, y = r * lobes * np.cos(theta), r * lobes * np.sin(theta)
    q = np.stack([x, y, np.full_like(x, seed * 5.0)], -1)

    spacing = np.cumsum(rng.uniform(0.75, 1.25, count))
    centers = 2 * np.pi * spacing / spacing[-1] + rng.random() * 6
    cavity = np.full_like(x, 9.0)
    streak = np.zeros_like(x)
    seeds = []
    ragged = 0.42 * fbm(q * 1.5, 3, seed + 4) + 0.16 * fbm(q * 5, 2, seed + 15)
    for k, c in enumerate(centers):
        before, after = (c - centers[k - 1]) % (2 * np.pi), (centers[(k + 1) % count] - c) % (2 * np.pi)
        width = 0.5 * min(before, after) * rng.uniform(0.84, 0.94)
        outer, inner = radius * rng.uniform(0.82, 0.88), radius * rng.uniform(0.24, 0.40)
        mid_r, half_r = (outer + inner) / 2, (outer - inner) / 2
        u = np.angle(np.exp(1j * (theta - c - 0.10 * ragged))) / width
        v = (r - mid_r) / half_r
        taper = 0.62 + 0.38 * smoothstep(-1, 0.5, v)
        pocket = (np.abs(u / taper) ** 3 + np.abs(v) ** 3) ** (1 / 3) + ragged
        broad, tip = rng.uniform(0.28, 0.50), rng.uniform(-0.30, 0.35)
        tongue = (np.abs(u / broad) ** 2.4 + np.maximum(1 + (v - tip) / 0.8, 0) ** 2.4) ** (1 / 2.4) + 1.5 * ragged
        cavity = np.minimum(cavity, np.maximum(pocket, 2 - tongue))
        reach_in = smoothstep(-0.25, tip, v) * smoothstep(tip + 0.55, tip, v)
        streak = np.maximum(streak, np.exp(-(u / (0.8 * broad)) ** 2) * (0.35 + 0.65 * reach_in) * smoothstep(0.05, 0.35, rho[:, None]) * smoothstep(0.9, 0.3, v))
        for bearing in np.linspace(-1.0, 1.0, int(rng.integers(3, 6))) + rng.normal(0, 0.12):
            aside = np.clip(bearing * rng.uniform(0.75, 0.90), -0.85, 0.85)
            depth = tip + 0.38 - 0.75 * aside ** 2 + rng.normal(0, 0.13)
            a, d = c + width * aside, mid_r + half_r * np.clip(depth, -0.7, 0.72)
            inward = a + np.pi - 0.6 * aside + rng.normal(0, 0.3)
            seeds.append((d * np.cos(a), d * np.sin(a), inward, 0.150 * rng.uniform(0.85, 1.1), 0.088 * rng.uniform(0.85, 1.1)))
    gel = smoothstep(1.06, 0.94, cavity)
    lip = np.exp(-((cavity - 1.08) / 0.07) ** 2)
    kernel, halo = ellipse_seeds(x, y, seeds)
    kernel, halo = kernel * gel, halo * gel
    face = smoothstep(0.80, 0.97, np.abs(zeta))[:, None]
    skin = smoothstep(0.955, 0.975, rho)[:, None] * smoothstep(1.0, 0.90, np.abs(zeta))[:, None]

    fibre = fbm(np.stack([np.cos(theta) * 9 + 0 * r, np.sin(theta) * 9 + 0 * r, r * 1.6], -1), 3, seed + 6)
    grain = fbm(q * 9, 3, seed + 7)
    height = face * (-0.19 * half * smoothstep(1.10, 0.80, cavity) + 0.030 * halo + 0.022 * kernel + 0.010 * fbm(q * 3, 2, seed + 16))
    height = height + fine * face * (0.012 * grain + 0.012 * fibre) * (1 - 0.7 * gel)
    mid = np.stack([x, y, 0.05 * fbm(q * 0.35, 2, seed + 8)], -1)
    P = shell(theta, rho, zeta, mid, half + height)
    level = P[..., 2:] / half
    P[..., :2] *= 1 + smoothstep(0.80, 1.0, rho)[:, None, None] * (0.014 * (1 - level ** 2) - 0.014 * level - 0.006)

    flesh = mix(np.broadcast_to([0.52, 0.045, 0.014], P.shape), [0.64, 0.115, 0.042], smoothstep(-0.45, 0.55, fibre * smoothstep(0.1, 0.5, rho[:, None]) + 0.6 * grain))
    heart = smoothstep(0.42, 0.0, rho[:, None]) * smoothstep(-0.35, 0.35, fbm(q * 1.1, 3, seed + 17))
    pale = np.clip(0.95 * streak + 0.75 * heart, 0, 1) * np.clip(0.95 + 0.5 * fibre + 0.4 * grain, 0, 1)
    flesh = mix(flesh, [0.86, 0.50, 0.25], 0.85 * pale)
    flesh = mix(flesh, [0.80, 0.42, 0.07], 0.5 * smoothstep(0.15, 0.5, fbm(q * 1.6, 3, seed + 18)) * pale)
    flesh = mix(flesh, [0.48, 0.022, 0.012], 0.6 * smoothstep(0.86, 0.96, rho)[:, None])
    flesh = mix(flesh, [0.80, 0.36, 0.20], 0.45 * smoothstep(0.30, 0.55, fbm(q * 14, 2, seed + 9)))
    flesh = mix(flesh, [0.42, 0.025, 0.010], 0.45 * lip * (1 - pale))
    jelly = mix(np.broadcast_to([0.27, 0.022, 0.005], P.shape), [0.38, 0.080, 0.010], smoothstep(-0.25, 0.4, fbm(q * 1.8, 2, seed + 10)))
    jelly = mix(jelly, [0.44, 0.160, 0.018], 0.70 * halo)
    color = mix(flesh, jelly, gel)
    color = mix(color, [0.74, 0.44, 0.10], 0.80 * kernel)
    speckle = smoothstep(0.15, 0.55, fbm(P * 11, 2, seed + 14))[..., None]
    color = mix(color, np.array([0.60, 0.034, 0.013]) + speckle * [0.08, 0.050, 0.020], skin)
    rough = 0.30 + 0.10 * grain - 0.20 * gel + 0.05 * kernel
    rough = rough * (1 - skin) + 0.25 * skin
    if fine:
        bead_height, bead = droplets(P, 3.2, 0.35, seed + 12)
        P = P + grid_normals(P) * (bead_height * skin)[..., None]
        rough = mix(rough, 0.04 + 0 * rough, bead * skin)
    if not relaxed:
        P = squash(P, -half, 2 * half, 0.14, 0.004)
    return Surface(P, color, np.clip(rough, 0.07, 0.6), shell_uv(rho, zeta, seam), seam)


def limp(x, y, at, support, clearance):
    """Height of a floppy slice lying on `support`, its outer edge sagging where nothing holds it up."""
    outward = np.array(at) / max(np.hypot(*at), 1e-6)
    overhang = np.maximum(x * outward[0] + y * outward[1] + 0.5, 0)
    bed = support(np.stack([x + at[0], y + at[1]], -1)) + clearance
    sagging = np.quantile(bed, 0.6) - 0.115 * overhang ** 2
    return sagging + 0.06 * np.logaddexp(0, (bed - sagging) / 0.06)


def pickle(n_theta, n_rows, fine, support, seed=1, radius=1.75, turn=0.0, at=(0, 0), relaxed=False):
    rng = np.random.default_rng(seed + 100)
    theta = angles(n_theta)
    rho, zeta, seam = shell_rows(n_rows, max(n_rows // 5, 8), 0.045)
    bumps = 0.020 * ring_noise(theta, 6, seed + 3)
    lobes = 1 + 0.02 * np.cos(3 * theta) + 0.03 * ring_noise(theta, 1.2, seed + 1) + bumps
    r = np.repeat(rho[:, None] * radius, n_theta, 1)
    x, y = r * lobes * np.cos(theta), r * lobes * np.sin(theta) * 0.95
    q = np.stack([x, y, np.full_like(x, seed * 3.0)], -1)
    across = x * np.cos(turn) + y * np.sin(turn)
    furrow = across * 2 * np.pi / 0.50 + 0.5 * perlin(q * 0.9, seed + 8)
    crinkle = 0.085 * np.sin(furrow) * (1 + 0.5 * perlin(q * 1.3, seed + 9))
    mid = np.stack([x, y, crinkle + 0.05 * fbm(q * 0.6, 2, seed)], -1)

    lying = limp(x, y, at, support, 0.255)
    mid[..., 2] += lying.max() if relaxed else lying
    seeds = []
    for lobe in range(3):
        base = lobe * 2 * np.pi / 3 + rng.random() * 0.2
        for k in range(7):
            a = base + (k - 3) * 0.23 + rng.normal(0, 0.03)
            d = radius * (0.47 + 0.07 * np.cos((k - 3) * 1.0) + rng.normal(0, 0.015))
            seeds.append((d * np.cos(a), d * np.sin(a) * 0.95, a + np.pi, 0.125, 0.052))
    kernel, halo = ellipse_seeds(x, y, seeds)
    face = smoothstep(0.80, 0.97, np.abs(zeta))[:, None]
    grain = fbm(q * 7, 3, seed + 5)
    P = mid + np.array([0, 0, 1.0]) * (zeta[:, None] * (0.225 + face * (0.012 * kernel - 0.012 * (halo - kernel) + 0.010 * fine * grain)))[..., None]
    if fine:
        wart = fbm(P * 5, 3, seed + 21)
        P[..., :2] *= 1 + (smoothstep(0.95, 1.0, rho)[:, None] * 0.018 * wart)[..., None]

    heart = smoothstep(0.72, 0.58, rho[:, None] + 0.03 * np.cos(3 * theta) + 0.04 * grain)
    flesh = mix(np.broadcast_to([0.42, 0.345, 0.050], P.shape), [0.30, 0.240, 0.020], smoothstep(-0.3, 0.4, grain))
    flesh = mix(flesh, [0.36, 0.33, 0.045], 0.75 * heart)
    septa = np.exp(-(np.abs(np.sin(1.5 * theta + np.pi / 2)) / 0.10) ** 2) * heart
    flesh = mix(flesh, [0.52, 0.52, 0.16], 0.5 * septa)
    flesh = mix(flesh, [0.22, 0.24, 0.025], 0.45 * (halo - kernel))
    flesh = mix(flesh, [0.60, 0.55, 0.22], 0.8 * kernel)
    flesh = mix(flesh, [0.21, 0.20, 0.016], smoothstep(0.86, 0.975, rho)[:, None] * 0.85)
    flesh = flesh * (1 + 0.28 * np.sin(furrow) * np.sign(zeta + 1e-6)[:, None])[..., None]
    skin = smoothstep(0.955, 0.98, rho)[:, None] * smoothstep(1.0, 0.85, np.abs(zeta))[:, None]
    color = mix(flesh, mix(np.broadcast_to([0.085, 0.080, 0.006], P.shape), [0.195, 0.165, 0.012], smoothstep(-0.2, 0.5, grain)), skin)
    return Surface(P, color, np.clip(0.30 + 0.14 * grain, 0.12, 0.6), shell_uv(rho, zeta, seam), seam)


def square_section(n):
    """Walks once around a square of half width 1, crowding its points towards the four corners."""
    quarter = angles(n)[::-1][:, None] / (np.pi / 2) + 0.5
    face = np.floor(quarter).astype(int) % 4
    along = np.sin(np.pi * (quarter % 1 - 0.5))
    return np.choose(face, [np.ones_like(along), -along, -np.ones_like(along), along]), np.choose(face, [along, np.ones_like(along), -along, -np.ones_like(along)])


def onion_ring(n_theta, n_rows, fine, support, center, radius, seed=1, turn=0.0, relaxed=False, spring=0.0):
    """Red onion ring draped over `support(xy) -> z`; relaxed, it lies flat, `spring` higher to clear a ring below."""
    theta = angles(n_theta)
    c, s = square_section(n_rows)
    bent = 0.25 if relaxed else 1.0
    line = radius * (1 + bent * (0.035 * np.cos(2 * theta + turn) + 0.030 * ring_noise(theta, 1.3, seed // 4)))
    path = np.stack([line * np.cos(theta), line * np.sin(theta)], -1) + center
    bed = support(path)
    waves = np.fft.rfft(bed)
    waves[2:] *= np.r_[0.05, 0.0, np.zeros(len(waves) - 4)]
    stiff = np.fft.irfft(waves, n_theta)
    past_rim = np.maximum(np.hypot(*np.moveaxis(path, -1, 0)) - 4.3, 0)
    z = stiff + float(np.quantile(bed - stiff, 0.84)) - 0.22 * past_rim ** 2
    z = z + 0.09 * np.logaddexp(0, (bed - z) / 0.09)
    if relaxed:
        z = np.full_like(z, z.max() + spring)
    pinched = 0 * z if relaxed else smoothstep(0.02, 0.45, z - z.min())
    slice_seed = (seed - 1) // 3
    knife_tilt = 0.30 * np.cos(theta - (2.6, 0.5)[slice_seed % 2]) * radius / 2.75
    knife_wobble = 0.05 * ring_noise(theta, 1.6, 40 + slice_seed)
    wide = 0.29 * (1 + 0.26 * ring_noise(theta, 1.5, seed))
    tall = 0.31 * (1 + knife_tilt + knife_wobble) * (1 - 0.10 * pinched)
    out, up = wide * c, tall * s
    level = up / tall
    belly = 0.075 * (1 - level ** 2) * (1 + 0.5 * ring_noise(theta, 2.5, seed + 2))
    slant = min(1.25 / radius, 0.80)
    r = line + out - slant * up + belly * np.where(c > 0, 1.0, 0.7)
    x, y = r * np.cos(theta), r * np.sin(theta)
    P = np.stack([x, y, z + tall + up], -1)
    outer = smoothstep(-0.03, 0.03, c - np.abs(s)) * np.ones(P.shape[:2])
    inner = smoothstep(-0.03, 0.03, -c - np.abs(s)) * np.ones(P.shape[:2])
    cut = 1 - np.maximum(outer, inner)
    around = lambda freq: np.stack([np.cos(theta) * radius * freq + 0 * r, np.sin(theta) * radius * freq + 0 * r, 0.35 * freq * up / radius + 0 * r], -1)
    fibre = fbm(around(9), 3, seed + 3)
    dew = np.zeros_like(r)
    if fine:
        cells = worley(P * 13, seed + 4)
        bead_height, dew = droplets(P, 3.4, 0.16, seed + 12)
        grain = 0.007 * fibre * (1 - cut) + 0.006 * cut * smoothstep(0.0, 0.35, cells[1] - cells[0])
        P = P + grid_normals(P, True) * (grain + 0.9 * bead_height * outer)[..., None]
        dew = dew * outer
    mottled = fbm(P * np.array([1.6, 1.6, 1]), 3, seed + 5)
    depth = out / wide
    flesh = mix(np.broadcast_to([0.80, 0.71, 0.71], P.shape), [0.70, 0.42, 0.54], 0.8 * smoothstep(0.05, 1.05, depth + 0.3 * mottled))
    flesh = mix(flesh, [0.62, 0.30, 0.45], 0.45 * np.exp(-((depth + 0.90) / 0.10) ** 2) * np.ones(P.shape[:2]))
    if fine:
        flesh = flesh * (0.93 + 0.12 * cells[2])[..., None]
    skin = mix(np.broadcast_to([0.185, 0.010, 0.100], P.shape), [0.310, 0.034, 0.185], smoothstep(-0.55, 0.65, 0.75 * fibre + 0.8 * mottled + 0.35 * (1 - level ** 2)))
    skin = mix(skin, [0.140, 0.004, 0.062], 0.75 * smoothstep(0.72, 1.0, np.abs(level)) * np.ones(P.shape[:2]))
    color = mix(flesh, skin, outer)
    color = mix(color, mix(np.broadcast_to([0.74, 0.55, 0.62], P.shape), [0.56, 0.24, 0.40], smoothstep(-0.3, 0.5, fibre + mottled)), 0.85 * inner)
    rough = np.clip(0.19 + 0.10 * mottled + 0.10 * cut + 0.05 * fibre * (1 - cut), 0.09, 0.5)
    return Surface(P, color, rough * (1 - dew) + 0.05 * dew, np.linspace(0, 1, n_rows + 1), 0, ring=True)


def press_bun(points, height, support, offset):
    """Sinks the soft cut face around what lies under it; the crust keeps its shape."""
    above_cut = points[..., 2]
    r = np.hypot(points[..., 0], points[..., 1])
    crumb = smoothstep(TOP_R - 0.30, TOP_R - 0.60, r)
    bed = support(points[..., :2] + offset) + 0.03 - height
    swollen = above_cut - 0.16 * smoothstep(TOP_R - 0.55, TOP_R - 2.2, r)
    dented = np.maximum(swollen, mix(above_cut, bed, crumb))
    z = np.where(above_cut < 0.5, dented, above_cut)
    return np.concatenate([points[..., :2], z[..., None]], -1)


def rim_overlap(points, height, support, offset):
    """How far a bun resting `height` up must rise for its firm rim to clear what lies under it."""
    r, z = np.hypot(points[..., 0], points[..., 1]), points[..., 2]
    rim = (r > TOP_R - 0.38) & (z < 1.0)
    return max(0.0, float((support(points[rim][:, :2] + offset) + 0.02 - height - z[rim]).max()))


def rest_leaf(points, height, support, offset):
    """Drapes a pressed leaf over whatever lies under it, both faces of the leaf moving together."""
    z = points[..., 2]
    underside = np.minimum(z, z[::-1])
    bed = support(points[..., :2] + offset) + 0.02 - height
    lift = 0.04 * np.logaddexp(0, (bed - underside) / 0.04)
    return np.concatenate([points[..., :2], (z + np.maximum(lift, lift[::-1]))[..., None]], -1)


def press_patty(points, height, support, offset):
    """Slumps the patty's underside, right out to its rounded edge, onto whatever it rests on."""
    z = points[..., 2]
    profile = patty_profile()
    under = profile[len(profile) // 2:][::-1]
    natural = np.interp(np.hypot(points[..., 0], points[..., 1]) / 1.02, under[:, 0], under[:, 1])
    bed = np.maximum(support(points[..., :2] + offset) + 0.01 - height, -0.15)
    slumped = z + (bed - np.minimum(natural, 0.60)) * smoothstep(1.45, 0.30, z)
    z = np.where(z < 1.0, np.maximum(slumped, bed), slumped)
    return np.concatenate([points[..., :2], z[..., None]], -1)


def drape_support(field, reach=16, softness=4, empty=None):
    """Smooth surface that never dips below what it rests on: the widening exceeds the blur kernel."""
    known = np.isfinite(field.z)
    solid = np.where(known, field.z, field.z[known].min() if empty is None else empty)
    raised = solid.copy()
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            if dx * dx + dy * dy <= reach * reach:
                raised = np.maximum(raised, np.roll(solid, (dx, dy), (0, 1)))
    smooth = blur(raised, softness)
    return lambda xy: field.sample(smooth, xy)
