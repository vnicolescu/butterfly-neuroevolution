"""Fixed-camera perspective renderer (PIL only). No text ever goes into these images."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

CAM_DIST = 70.0      # camera distance from the origin (the roost)
FOV_DEG = 40.0       # horizontal and vertical field of view
SS = 2               # supersampling factor
HORIZON_FRAC = 0.035 # height of the dark band at the bottom
SKY_TOP = np.array([52, 62, 96], float)      # dusk blue
SKY_MID = np.array([150, 132, 150], float)   # mauve
SKY_LOW = np.array([236, 168, 120], float)   # warm glow near the horizon
HORIZON = (28, 24, 30)
BIRD = (18, 16, 22)


@lru_cache(maxsize=8)
def _sky(w: int, h: int) -> Image.Image:
    t = np.linspace(0.0, 1.0, h)[:, None]
    col = np.where(t < 0.6, SKY_TOP + (SKY_MID - SKY_TOP) * (t / 0.6),
                   SKY_MID + (SKY_LOW - SKY_MID) * ((t - 0.6) / 0.4))
    arr = np.repeat(col[:, None, :], w, axis=1)
    band = int(round(h * HORIZON_FRAC))
    arr[h - band:] = HORIZON
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def _camera(azimuth_deg: float, elevation_deg: float):
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    eye = CAM_DIST * np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
    fwd = -eye / np.linalg.norm(eye)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return eye, fwd, right, up


def project(points, azimuth_deg=0.0, elevation_deg=10.0, size=448):
    """World points [n,3] -> (pixel xy [n,2], depth [n]). Depth <= 0 means behind the camera."""
    eye, fwd, right, up = _camera(azimuth_deg, elevation_deg)
    rel = np.asarray(points, float) - eye
    depth = rel @ fwd
    f = (size / 2) / np.tan(np.radians(FOV_DEG / 2))
    safe = np.where(depth > 1e-3, depth, 1e-3)
    px = size / 2 + f * (rel @ right) / safe
    py = size / 2 - f * (rel @ up) / safe
    return np.stack([px, py], 1), depth


def render(positions_frame, velocities_frame, azimuth_deg=0.0, elevation_deg=10.0,
           size=448, crop=None) -> Image.Image:
    """Render one frame. crop=(cx, cy, frac): cx, cy in [0,1] image coords, frac = window side / size."""
    big = size * SS
    img = _sky(big, big).copy()
    pos = np.asarray(positions_frame, float).reshape(-1, 3)
    if len(pos):
        vel = np.asarray(velocities_frame, float).reshape(-1, 3)
        xy, depth = project(pos, azimuth_deg, elevation_deg, big)
        tip, _ = project(pos + _unit(vel) * 0.5, azimuth_deg, elevation_deg, big)
        ok = depth > 1.0
        # Stroke: 0.5 world units long along the velocity, half behind and half ahead
        # of the bird; width falls with distance (about 1.2 px at the roost at 448).
        half = (tip - xy) * 0.5
        width = np.clip(2.4 * SS * CAM_DIST / np.maximum(depth, 1e-3) * 0.5, 1, 8 * SS)
        order = np.argsort(-depth)  # far first
        draw = ImageDraw.Draw(img)
        for i in order:
            if not ok[i]:
                continue
            (x0, y0), (dx, dy) = xy[i], half[i]
            if not (-50 < x0 < big + 50 and -50 < y0 < big + 50):
                continue
            wi = int(round(width[i]))
            draw.line([(x0 - dx, y0 - dy), (x0 + dx, y0 + dy)], fill=BIRD, width=wi)
            if wi >= 2:  # round the body so strokes read as birds, not dashes
                r = wi / 2
                draw.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill=BIRD)
    if crop is not None:
        cx, cy, frac = crop
        side = frac * big
        x0 = float(np.clip(cx * big - side / 2, 0, big - side))
        y0 = float(np.clip(cy * big - side / 2, 0, big - side))
        img = img.resize((size, size), Image.LANCZOS, box=(x0, y0, x0 + side, y0 + side))
    else:
        img = img.resize((size, size), Image.LANCZOS)
    return img


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def view_plan(n_frames: int, seed: int) -> dict:
    """Which frames/angles the three views use, seeded. Exposed for logging and tests."""
    rng = np.random.default_rng([seed, 7])
    ref = int(round(0.6 * (n_frames - 1)))
    lo = min(n_frames - 1, ref + max(1, (n_frames - 1) // 10))
    moment = int(rng.integers(lo, n_frames)) if lo < n_frames - 1 else n_frames - 1
    rot = float(rng.uniform(90.0, 270.0))
    return {"ref_frame": ref, "moment_frame": moment, "rotation_az": rot}


def flock_centroid_uv(positions_frame, azimuth_deg=0.0, elevation_deg=10.0):
    xy, depth = project(positions_frame, azimuth_deg, elevation_deg, 1.0)
    m = depth > 1.0
    if not m.any():
        return 0.5, 0.5
    c = np.median(xy[m], axis=0)  # median: a few stragglers do not drag the crop off the flock
    return float(np.clip(c[0], 0, 1)), float(np.clip(c[1], 0, 1))


def three_views(sim_result, seed: int, size: int = 448):
    """Return ([img_moment, img_rotation, img_crop], img_reference)."""
    pos, vel = sim_result
    plan = view_plan(len(pos), seed)
    r, m = plan["ref_frame"], plan["moment_frame"]
    ref = render(pos[r], vel[r], size=size)
    moment = render(pos[m], vel[m], size=size)
    rotation = render(pos[r], vel[r], azimuth_deg=plan["rotation_az"], size=size)
    cx, cy = flock_centroid_uv(pos[r])
    crop = render(pos[r], vel[r], size=size, crop=(cx, cy, 0.6))
    return [moment, rotation, crop], ref
