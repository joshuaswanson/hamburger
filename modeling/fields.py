import numpy as np


def smoothstep(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim == 1 or b.ndim == 1 or a.ndim == np.ndim(t) + 1:
        t = np.asarray(t)[..., None]
    return a * (1 - t) + b * t


def hash01(ix, iy, iz, seed):
    h = (ix.astype(np.uint32) * np.uint32(374761393)
         + iy.astype(np.uint32) * np.uint32(668265263)
         + iz.astype(np.uint32) * np.uint32(2147483647 - 1274126177)
         + np.uint32((seed * 144665 + 1013) & 0xFFFFFFFF))
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    h = (h ^ (h >> np.uint32(16))) * np.uint32(2246822519)
    h ^= h >> np.uint32(13)
    return h.astype(np.float32) / np.float32(4294967295)


def perlin(p, seed=0):
    p = np.asarray(p, np.float32)
    cell = np.floor(p).astype(np.int64)
    f = p - cell
    w = f * f * f * (f * (f * 6 - 15) + 10)
    out = np.zeros(p.shape[:-1], np.float32)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ix, iy, iz = cell[..., 0] + dx, cell[..., 1] + dy, cell[..., 2] + dz
                azimuth = hash01(ix, iy, iz, seed) * 2 * np.pi
                gz = hash01(ix, iy, iz, seed + 57) * 2 - 1
                gr = np.sqrt(np.maximum(1 - gz * gz, 0))
                dot = (gr * np.cos(azimuth) * (f[..., 0] - dx)
                       + gr * np.sin(azimuth) * (f[..., 1] - dy) + gz * (f[..., 2] - dz))
                weight = ((w[..., 0] if dx else 1 - w[..., 0])
                          * (w[..., 1] if dy else 1 - w[..., 1])
                          * (w[..., 2] if dz else 1 - w[..., 2]))
                out += weight * dot
    return out * 1.5


def fbm(p, octaves=4, seed=0, gain=0.5):
    p = np.asarray(p, np.float32)
    total, amp, norm = 0, 1.0, 0
    for o in range(octaves):
        total = total + amp * perlin(p * 2.03 ** o + 17.3 * o, seed + o)
        norm += amp
        amp *= gain
    return total / norm


def worley(p, seed=0):
    """Nearest and second-nearest feature distance, plus a random value per nearest cell."""
    p = np.asarray(p, np.float32)
    cell = np.floor(p).astype(np.int64)
    f1 = np.full(p.shape[:-1], 9.0, np.float32)
    f2 = f1.copy()
    ident = np.zeros_like(f1)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                ix, iy, iz = cell[..., 0] + dx, cell[..., 1] + dy, cell[..., 2] + dz
                d = np.sqrt((ix + hash01(ix, iy, iz, seed) - p[..., 0]) ** 2
                            + (iy + hash01(ix, iy, iz, seed + 1) - p[..., 1]) ** 2
                            + (iz + hash01(ix, iy, iz, seed + 2) - p[..., 2]) ** 2)
                nearer = d < f1
                f2 = np.where(nearer, f1, np.minimum(f2, d))
                ident = np.where(nearer, hash01(ix, iy, iz, seed + 3), ident)
                f1 = np.where(nearer, d, f1)
    return f1, f2, ident


def ring_noise(theta, freq, seed=0, octaves=2):
    p = np.stack([np.cos(theta) * freq, np.sin(theta) * freq, np.full_like(theta, seed * 3.7)], -1)
    return fbm(p, octaves, seed)


def blur(grid, radius):
    k = np.exp(-0.5 * (np.arange(-3 * radius, 3 * radius + 1) / radius) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (3 * radius, 3 * radius)
        padded = np.pad(grid, pad, mode="edge")
        grid = np.apply_along_axis(lambda row: np.convolve(row, k, "valid"), axis, padded)
    return grid
