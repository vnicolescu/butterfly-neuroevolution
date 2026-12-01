"""Abstract images from pixel coordinates (the Picbreeder / CPPN idea), NumPy only.

A fixed-topology network maps each pixel's inputs (x, y, r, |x|, bias) through three
hidden layers of 16 units to RGB. The genome is the flat real-valued weight vector;
each unit's activation (tanh, sin, gaussian, abs, sigmoid) is fixed by the run seed.
Views are made by transforming the input coordinates, so they are evaluated sharp,
never resampled.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

N_IN = 5                      # x, y, r, |x|, bias
HIDDEN = [16, 16, 16]
N_OUT = 3
ACTS = ["tanh", "sin", "gauss", "abs", "sigmoid"]
W_SCALE = 1.0                 # std of genome weights; per-layer gains below set the image scale
GAINS = [3.0, 4.0, 4.0, 9.0]  # per weight layer, divided by sqrt(fan-in) (tuned on 24-image grids)
DENSITY = 0.25                # fraction of non-zero weights in a random genome: sparse = shapes, dense = mush
IN_GAIN = 2.0                 # coordinate span: x, y in [-IN_GAIN, IN_GAIN] for the reference
VIEW_NAMES = ["rotation", "zoom_out", "mirror_zoom"]


def _layer_shapes():
    """(fan_in incl. bias, units) per weight layer. Layer 1's bias is the bias input."""
    shapes, fan = [], N_IN
    for i, h in enumerate(HIDDEN + [N_OUT]):
        shapes.append((fan + (0 if i == 0 else 1), h))
        fan = h
    return shapes


SHAPES = _layer_shapes()
N_WEIGHTS = sum(a * b for a, b in SHAPES)


def unit_slices() -> list[np.ndarray]:
    """Index arrays into the genome, one per unit: that unit's incoming weights (and bias)."""
    out, off = [], 0
    for fan, units in SHAPES:
        idx = np.arange(off, off + fan * units).reshape(fan, units)
        out.extend(idx[:, u] for u in range(units))
        off += fan * units
    return out


UNITS = unit_slices()


def activations(seed: int) -> list[list[str]]:
    """The activation of every hidden unit, fixed by the run seed (every kind appears in every layer)."""
    rng = np.random.default_rng([seed, 4242])
    out = []
    for h in HIDDEN:
        names = (ACTS * (h // len(ACTS) + 1))[:h]
        out.append([names[i] for i in rng.permutation(h)])
    return out


def _apply(z: np.ndarray, names: list[str]) -> np.ndarray:
    out = np.empty_like(z)
    for kind in ACTS:
        cols = [i for i, n in enumerate(names) if n == kind]
        if not cols:
            continue
        v = z[:, cols]
        if kind == "tanh":
            r = np.tanh(v)
        elif kind == "sin":
            r = np.sin(v)
        elif kind == "gauss":
            r = np.exp(-v * v) * 2.0 - 1.0
        elif kind == "abs":
            r = np.abs(v) - 1.0
        else:
            r = np.tanh(v * 0.5)  # = 2*sigmoid(v) - 1, without overflow
        out[:, cols] = r
    return out


def coords(size: int, rot_deg: float = 0.0, scale: float = 1.0, offset=(0.0, 0.0),
           mirror: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Input coordinates for a size x size image. scale > 1 shows more of the plane (zoom out)."""
    t = (np.arange(size, dtype=np.float32) + 0.5) / size * 2.0 - 1.0
    x, y = np.meshgrid(t, -t)
    if mirror:
        x = -x
    x, y = x * scale * IN_GAIN, y * scale * IN_GAIN
    if rot_deg:
        a = np.radians(rot_deg)
        c, s = np.float32(np.cos(a)), np.float32(np.sin(a))
        x, y = c * x - s * y, s * x + c * y
    return x + np.float32(offset[0] * IN_GAIN), y + np.float32(offset[1] * IN_GAIN)


def paint(genome, acts, size: int = 448, **view) -> Image.Image:
    """Evaluate the network on every pixel of a size x size view."""
    g = np.asarray(genome, dtype=np.float32)
    assert g.shape == (N_WEIGHTS,), g.shape
    x, y = coords(size, **view)
    x, y = x.reshape(-1), y.reshape(-1)
    r = np.sqrt(x * x + y * y) / np.float32(1.4)
    h = np.stack([x, y, r, np.abs(x), np.ones_like(x)], 1)
    off = 0
    for li, (fan, units) in enumerate(SHAPES):
        w = g[off: off + fan * units].reshape(fan, units) * np.float32(GAINS[li] / np.sqrt(fan))
        off += fan * units
        z = h @ w if li == 0 else h @ w[:-1] + w[-1]
        h = _apply(z, acts[li]) if li < len(HIDDEN) else z
    rgb = 0.5 + 0.5 * np.tanh(h * 0.5)  # sigmoid, without overflow
    arr = (rgb.reshape(size, size, 3) * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def view_plan(seed: int) -> dict:
    """The seeded transforms of the three judged views."""
    rng = np.random.default_rng([seed, 7])
    rot = float(rng.uniform(20.0, 40.0)) * (1 if rng.random() < 0.5 else -1)
    off = [round(float(v), 4) for v in rng.uniform(-0.12, 0.12, 2)]
    return {"rotation_deg": round(rot, 3), "zoom_out_scale": round(1 / 0.75, 4), "zoom_out_offset": off,
            "mirror_zoom_scale": 0.85}


def views(genome, acts, seed: int, size: int = 448):
    """([rotation, zoom_out, mirror_zoom], reference)."""
    p = view_plan(seed)
    ref = paint(genome, acts, size)
    v1 = paint(genome, acts, size, rot_deg=p["rotation_deg"])
    v2 = paint(genome, acts, size, scale=p["zoom_out_scale"], offset=p["zoom_out_offset"])
    v3 = paint(genome, acts, size, scale=p["mirror_zoom_scale"], mirror=True)
    return [v1, v2, v3], ref


def random_genome(rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, W_SCALE, N_WEIGHTS) * (rng.random(N_WEIGHTS) < DENSITY)


def schedule(gen: int, gens: int) -> tuple[float, float]:
    """(sigma, fraction of weights mutated), both decaying linearly over the run."""
    t = 0.0 if gens <= 1 else gen / (gens - 1)
    return 0.45 * W_SCALE * (1 - t) + 0.12 * W_SCALE * t, 0.25 * (1 - t) + 0.06 * t


def mutate(rng: np.random.Generator, g: np.ndarray, gen: int, gens: int) -> np.ndarray:
    sigma, frac = schedule(gen, gens)
    mask = rng.random(N_WEIGHTS) < frac
    return g + mask * rng.normal(0.0, sigma, N_WEIGHTS)


def crossover(rng: np.random.Generator, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Uniform per unit: each unit's incoming weights come together from one parent."""
    child = np.array(a, dtype=float, copy=True)
    take_b = rng.random(len(UNITS)) < 0.5
    for idx, tb in zip(UNITS, take_b):
        if tb:
            child[idx] = b[idx]
    return child


HUES = ["red", "orange", "yellow", "green", "cyan", "blue", "violet", "magenta"]


def describe(ref: Image.Image) -> str:
    """Short label from the reference image: dominant hue, left-right symmetry, detail."""
    a = np.asarray(ref.resize((64, 64)), dtype=np.float32) / 255.0
    hsv = np.asarray(ref.resize((64, 64)).convert("HSV"), dtype=np.float32) / 255.0
    sat = hsv[..., 1]
    if sat.mean() < 0.15:
        hue = "grey"
    else:
        w = sat.reshape(-1)
        ang = hsv[..., 0].reshape(-1) * 2 * np.pi
        m = np.arctan2((np.sin(ang) * w).sum(), (np.cos(ang) * w).sum()) % (2 * np.pi)
        hue = HUES[int(round(m / (2 * np.pi) * 8)) % 8]
    lum = a.mean(-1)
    sym = 1.0 - float(np.abs(lum - lum[:, ::-1]).mean()) / max(float(lum.std()) * 2, 1e-3)
    detail = float(np.abs(np.diff(lum, axis=0)).mean() + np.abs(np.diff(lum, axis=1)).mean())
    return f"{hue} · sym {np.clip(sym, 0, 1):.2f} · detail {detail:.2f}"


class CppnDomain:
    name = "cppn"
    view_names = VIEW_NAMES

    def __init__(self, cfg: dict):
        self.acts = activations(cfg["seed"])
        self.size = cfg.get("size", 448)
        self.last_info = {}

    def random_genome(self, rng):
        return random_genome(rng)

    def crossover(self, rng, a, b):
        return crossover(rng, np.asarray(a, float), np.asarray(b, float))

    def mutate(self, rng, g, gen, gens):
        return mutate(rng, g, gen, gens)

    def views(self, genome, seed):
        out = views(genome, self.acts, seed, self.size)
        self.last_info = {"views": view_plan(seed)}
        return out

    def describe(self, genome, ref=None):
        return describe(ref if ref is not None else paint(genome, self.acts, 128))

    def paint(self, genome, size):
        return paint(genome, self.acts, size)


if __name__ == "__main__":
    import sys
    import time
    from pathlib import Path

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/cppn_grid.png")
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    acts = activations(seed)
    rng = np.random.default_rng(seed)
    gs = [random_genome(rng) for _ in range(24)]
    t = time.perf_counter()
    imgs = [paint(g, acts, 448) for g in gs]
    dt = (time.perf_counter() - t) / len(gs)
    th = 180
    sheet = Image.new("RGB", (6 * (th + 6) + 6, 4 * (th + 6) + 6), (20, 20, 20))
    for i, im in enumerate(imgs):
        sheet.paste(im.resize((th, th), Image.LANCZOS), (6 + (i % 6) * (th + 6), 6 + (i // 6) * (th + 6)))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"{out}  {dt * 1000:.1f} ms per 448 px image")
