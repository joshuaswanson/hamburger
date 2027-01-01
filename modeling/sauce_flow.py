"""Simulates sauce squeezed out over the bottom bun as a thin film of yield-stress liquid.

Lengths are centimetres; time is in units of viscosity / (density * gravity). Run with Blender's Python or any
Python with numpy: writes the film thickness at several moments to baked_maps/sauce_flow.npz.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fields import ring_noise, smoothstep
from ingredients import bottom_profile
from surfaces import ProfileWrap, angles

OUT = Path(__file__).parent / "baked_maps" / "sauce_flow.npz"
INNER, STEP, N_THETA = 3.6, 0.065, 360
CAPILLARY = 0.030
YIELD = 0.024
LID_STIFFNESS = 14.0
START_THICKNESS, START_REACH = 0.19, 4.5
PRESS_TIME, END_TIME = 50.0, 135.0
FILM = 0.004
MOMENTS = (0.0, 0.17, 0.36, 0.62, 1.0)


def simulate():
    wrap = ProfileWrap(bottom_profile())
    s = np.arange(INNER, wrap.s[-1] - 5.6, STEP)
    theta = angles(N_THETA)
    r = np.interp(s, wrap.s, wrap.p[:, 0])
    kernel = np.ones(7) / 7
    slope = np.gradient(np.interp(s, wrap.s, wrap.p[:, 1]), s)
    downhill = np.convolve(np.pad(-slope, 3, mode="edge"), kernel, "valid").clip(0, 1)[:, None]
    facing_up = np.convolve(np.pad(np.interp(s, wrap.s, wrap.n[:, 1]), 3, mode="edge"), kernel, "valid")[:, None]
    radius = r[:, None]
    across = radius * 2 * np.pi / N_THETA
    radius_out = 0.5 * (radius[1:] + radius[:-1])

    channels = np.clip(0.75 + 1.3 * ring_noise(theta, 1.3, 71, 2) + 3.0 * ring_noise(theta, 4.2, 72, 2), 0.05, 3.2)
    edge = START_REACH + 0.35 * ring_noise(theta, 1.6, 27)
    h = FILM + START_THICKNESS * np.sqrt(smoothstep(edge + 0.10, edge - 0.25, s[:, None]))
    final_gap = 0.07 + 0.045 * channels
    covered = smoothstep(5.05, 4.75, s)[:, None]
    squeezed = 0.095 * channels

    def laplacian(f):
        ds = np.diff(f, axis=0) * radius_out / STEP
        radial = np.zeros_like(f)
        radial[:-1] += ds
        radial[1:] -= ds
        around = np.roll(f, -1, 1) - 2 * f + np.roll(f, 1, 1)
        return radial / (radius * STEP) + around / across ** 2

    def mobility(thick, drive):
        moving = np.maximum(thick - YIELD / np.maximum(drive, 1e-6), 0)
        return moving ** 2 * (3 * thick - moving) / 6

    frames, t, steps = [], 0.0, 0
    while len(frames) < len(MOMENTS):
        if t >= MOMENTS[len(frames)] * END_TIME:
            frames.append(h.astype(np.float32).copy())
            print(f"t {t:.1f} steps {steps} volume {(h * radius).sum() * STEP * 2 * np.pi / N_THETA:.2f}", flush=True)
            continue
        closing = min(t / PRESS_TIME, 1)
        gap = START_THICKNESS + (final_gap - START_THICKNESS) * closing
        pressure = facing_up * h - CAPILLARY * laplacian(h) + LID_STIFFNESS * covered * np.maximum(h - gap, 0)
        push_s = 0.5 * (downhill[1:] + downhill[:-1]) - np.diff(pressure, axis=0) / STEP
        push_a = -(np.roll(pressure, -1, 1) - pressure) / across
        center_s = np.zeros_like(h)
        center_s[1:-1] = 0.5 * (push_s[1:] + push_s[:-1])
        center_a = 0.5 * (push_a + np.roll(push_a, 1, 1))
        strength_s = np.hypot(push_s, 0.5 * (center_a[1:] + center_a[:-1]))
        strength_a = np.hypot(push_a, 0.5 * (center_s + np.roll(center_s, -1, 1)))
        mobile_s = mobility(np.where(push_s > 0, h[:-1], h[1:]), strength_s)
        mobile_a = mobility(np.where(push_a > 0, h, np.roll(h, -1, 1)), strength_a)
        flow_s, flow_a = mobile_s * push_s, mobile_a * push_a
        change = np.zeros_like(h)
        change[:-1] -= flow_s * radius_out
        change[1:] += flow_s * radius_out
        if closing < 1:
            change[0] += squeezed / PRESS_TIME * INNER ** 2 / 2
        change = change / (radius * STEP) - (flow_a - np.roll(flow_a, 1, 1)) / across
        peak = max(mobile_s.max(), mobile_a.max(), 1e-6)
        fine = min(STEP, across.min())
        dt = min(0.022 * fine ** 4 / (CAPILLARY * peak), 0.10 * fine ** 2 / (LID_STIFFNESS * peak), 0.25)
        h = np.maximum(h + dt * change, FILM)
        t += dt
        steps += 1
    np.savez_compressed(OUT, s=s.astype(np.float32), frames=np.stack(frames))


if __name__ == "__main__":
    simulate()
