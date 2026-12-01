"""Labelled control images for calibrating a judge, rendered through the same camera.

python controls.py --out runs/controls
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import boids
import render

N = 500

# Hand-picked simulator settings that look like plausible flocks (genome space).
PLAUSIBLE = {
    "flock_dense_k7": [0.55, 0.62, 0.50, 0.28, 0.45, 0.50, 0.30, 0.60],
    "flock_irregular_k7": [0.60, 0.75, 0.40, 0.28, 0.60, 0.55, 0.30, 0.60],
    "flock_spaced_k6": [0.70, 0.65, 0.30, 0.20, 0.75, 0.55, 0.25, 0.62],
}


def _random_dirs(rng, n):
    v = rng.normal(0, 1, (n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def control_scenes(seed: int = 0) -> list[tuple[str, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    scenes = []
    # Gas: uniform scatter filling most of the view volume, random headings.
    scenes.append(("gas_uniform_scatter", rng.uniform(-22, 22, (N, 3)), _random_dirs(rng, N)))
    # One tight ball (radius ~2.5), random headings.
    p = _random_dirs(rng, N) * (2.5 * rng.random((N, 1)) ** (1 / 3))
    scenes.append(("tight_ball", p, _random_dirs(rng, N)))
    # Regular 3D lattice (8x8x8 trimmed to N), spacing 1.6, all heading the same way.
    g = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1).reshape(-1, 3)[:N]
    a, b = np.radians(25), np.radians(15)  # yaw then pitch, so it is not seen square-on
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    lat = ((g - 3.5) * 1.6) @ (rx @ ry).T
    scenes.append(("lattice_3d", lat, np.tile(rx @ ry @ [1.0, 0.0, 0.0], (N, 1))))
    # Single straight line of birds flying along it.
    t = np.linspace(-18, 18, N)[:, None]
    d = np.array([[0.9, 0.25, 0.35]]) / np.linalg.norm([0.9, 0.25, 0.35])
    scenes.append(("straight_line", t * d, np.tile(d, (N, 1))))
    # Empty sky.
    scenes.append(("empty_sky", np.zeros((0, 3)), np.zeros((0, 3))))
    for i, (label, g) in enumerate(PLAUSIBLE.items()):
        pos, vel = boids.simulate(boids.decode(np.array(g)), N, 400, seed=100 + i)
        f = render.view_plan(len(pos), 100 + i)["ref_frame"]
        scenes.append((label, pos[f], vel[f]))
    return scenes


def control_images(size: int = 448, seed: int = 0):
    """[(label, PIL.Image)] through the judged camera (azimuth 0, elevation 10)."""
    return [(label, render.render(p, v, size=size)) for label, p, v in control_scenes(seed)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=448)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for i, (label, img) in enumerate(control_images(a.size)):
        path = a.out / f"{i:02d}_{label}.png"
        img.save(path)
        print(path)


if __name__ == "__main__":
    main()
