from dataclasses import dataclass

import numpy as np


@dataclass
class Surface:
    """Grid of points: rows run from the top pole over the rim to the bottom pole, columns run around.

    `strip` unrolls it lengthwise by giving how far along each row lies.
    """
    points: np.ndarray
    color: np.ndarray
    roughness: np.ndarray
    uv_radius: np.ndarray
    seam_row: int
    ring: bool = False
    strip: np.ndarray | None = None


def angles(n):
    return np.arange(n) * 2 * np.pi / n


def grid_normals(P, ring=False):
    if ring:
        along = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    else:
        along = np.gradient(P, axis=0)
    around = np.roll(P, -1, 1) - np.roll(P, 1, 1)
    n = np.cross(along, around)
    if not ring:
        n[0] = n[1].mean(0)
        n[-1] = n[-2].mean(0)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def resample(polyline, n):
    polyline = np.asarray(polyline, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(polyline, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, polyline[:, k]) for k in (0, 1)], -1)


def revolve(profile, theta):
    r, z = profile[:, :1], profile[:, 1:]
    return np.stack([r * np.cos(theta), r * np.sin(theta), np.broadcast_to(z, (len(z), len(theta)))], -1)


def shell_rows(n_face, n_rim, edge):
    """Radius fraction and signed height fraction for a slab whose rim is an ellipse `edge` wide."""
    face = np.linspace(0, 1 - edge, n_face, endpoint=False)
    a = np.linspace(0, np.pi / 2, n_rim)
    rho = np.r_[face, 1 - edge + edge * np.sin(a)]
    zeta = np.r_[np.ones(n_face), np.cos(a)]
    return np.r_[rho, rho[-2::-1]], np.r_[zeta, -zeta[-2::-1]], len(rho) - 1


def shell_uv(rho, zeta, seam):
    arc = rho + 0.12 * (1 - np.abs(zeta))
    return arc / arc[seam]


class ProfileWrap:
    """Lays arc-length distances onto the outside of a revolved profile."""

    def __init__(self, profile):
        self.p = resample(profile, 2000)
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))]
        t = np.gradient(self.p, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        self.n = np.stack([-t[:, 1], t[:, 0]], -1)

    def __call__(self, s, offset):
        r, z, nr, nz = (np.interp(s, self.s, c) for c in (*self.p.T, *self.n.T))
        return r + nr * offset, z + nz * offset


class HeightField:
    cell = 0.1
    half = 90

    def __init__(self):
        self.z = np.full((2 * self.half, 2 * self.half), -np.inf)

    def _index(self, xy):
        return tuple(np.clip(np.floor(xy / self.cell).astype(int) + self.half, 0, 2 * self.half - 1).T)

    def add(self, points):
        p = points.reshape(-1, 3)
        np.maximum.at(self.z, self._index(p[:, :2]), p[:, 2])

    def rest_height(self, points, contact=0.985):
        p = points.reshape(-1, 3)
        under = np.full_like(self.z, np.inf)
        np.minimum.at(under, self._index(p[:, :2]), p[:, 2])
        both = np.isfinite(self.z) & np.isfinite(under)
        return float(np.quantile((self.z - under)[both], contact))

    def sample(self, field, xy):
        g = np.clip(xy / self.cell + self.half - 0.5, 0, 2 * self.half - 1.001)
        i = g.astype(int)
        f = g - i
        x, y = i[..., 0], i[..., 1]
        fx, fy = f[..., 0], f[..., 1]
        return ((field[x, y] * (1 - fx) + field[x + 1, y] * fx) * (1 - fy)
                + (field[x, y + 1] * (1 - fx) + field[x + 1, y + 1] * fx) * fy)
