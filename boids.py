"""3D boids in NumPy, with topological (k-nearest) neighbourhoods.

World units: the roost is the origin; a typical flock is 5-30 units across and
the camera in render.py sits 70 units away.
"""
from __future__ import annotations

import numpy as np

# (name, low, high, log_scale). Genome gene g in [0,1] maps to low..high.
PARAMS: list[tuple[str, float, float, bool]] = [
    ("separation", 0.01, 10.0, True),   # weight of the push away from close neighbours
    ("alignment", 0.01, 10.0, True),    # weight of matching neighbours' velocity
    ("cohesion", 0.01, 10.0, True),     # weight of the pull toward neighbours' centre
    ("k_neighbors", 2, 20, False),      # topological neighbourhood size (integer)
    ("sep_radius", 0.2, 6.0, True),     # separation acts below this distance
    ("speed", 0.3, 3.0, True),          # cruise speed (units per time unit)
    ("noise", 0.001, 1.0, True),        # random heading jitter
    ("roost_pull", 0.0005, 0.3, True),  # spring toward the origin
]
PARAM_NAMES = [p[0] for p in PARAMS]
N_PARAMS = len(PARAMS)
DT = 0.2


def decode(genome) -> dict:
    g = np.clip(np.asarray(genome, dtype=float), 0.0, 1.0)
    assert g.shape == (N_PARAMS,), g.shape
    out = {}
    for gi, (name, lo, hi, log) in zip(g, PARAMS):
        v = float(np.exp(np.log(lo) + gi * (np.log(hi) - np.log(lo)))) if log else lo + gi * (hi - lo)
        out[name] = int(round(v)) if name == "k_neighbors" else v
    return out


def random_genome(rng: np.random.Generator) -> np.ndarray:
    return rng.random(N_PARAMS)


def _unit(v, eps=1e-9):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def simulate(params: dict, n_birds: int = 500, steps: int = 400, seed: int = 0,
             record_every: int = 4):
    """Run the flock. Returns (positions, velocities), each [frames, n, 3] float32.

    Frame f is the state after f*record_every steps (frame 0 = initial state).
    Deterministic for a given seed; the random stream does not depend on `steps`,
    so a longer run with the same seed extends a shorter one.
    """
    rng = np.random.default_rng(seed)
    sep_w, ali_w, coh_w = params["separation"], params["alignment"], params["cohesion"]
    k = int(np.clip(params["k_neighbors"], 1, n_birds - 1))
    r_sep = params["sep_radius"]
    speed = params["speed"]
    noise = params["noise"]
    roost = params["roost_pull"]
    vmin, vmax = 0.6 * speed, 1.4 * speed
    max_acc = 4.0 * speed  # cap on steering so one step cannot flip a bird

    # Start: a loose blob near the roost, headings around a shared direction.
    x = rng.normal(0.0, 6.0, (n_birds, 3))
    heading = _unit(rng.normal(0, 1, 3))
    v = _unit(heading + 0.8 * rng.normal(0, 1, (n_birds, 3))) * speed

    pos_rec, vel_rec = [x.astype(np.float32)], [v.astype(np.float32)]
    rows = np.arange(n_birds)[:, None]
    for step in range(1, steps + 1):
        sq = np.einsum("ij,ij->i", x, x)
        d2 = sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)
        np.maximum(d2, 0.0, out=d2)
        d2[np.arange(n_birds), np.arange(n_birds)] = np.inf
        nbr = np.argpartition(d2, k - 1, axis=1)[:, :k]          # [n, k]
        nd = np.sqrt(d2[rows, nbr])                                # [n, k]
        diff = x[:, None, :] - x[nbr]                              # [n, k, 3] points away from neighbour

        # Separation: linear falloff to zero at r_sep, direction away from neighbour.
        w = np.clip(1.0 - nd / r_sep, 0.0, None)[..., None]
        sep = (diff / np.maximum(nd, 1e-6)[..., None] * w).sum(1) * speed
        ali = v[nbr].mean(1) - v
        coh = x[nbr].mean(1) - x
        acc = sep_w * sep + ali_w * ali + 0.2 * coh_w * coh - roost * x
        acc += noise * speed * rng.normal(0, 1, (n_birds, 3)) / np.sqrt(DT)
        an = np.linalg.norm(acc, axis=1, keepdims=True)
        acc *= np.minimum(1.0, max_acc / np.maximum(an, 1e-9))

        v = v + DT * acc
        s = np.linalg.norm(v, axis=1, keepdims=True)
        v = np.where(s > 1e-9, v / np.maximum(s, 1e-9), heading) * np.clip(s, vmin, vmax)
        x = x + DT * v
        if step % record_every == 0:
            pos_rec.append(x.astype(np.float32))
            vel_rec.append(v.astype(np.float32))
    return np.stack(pos_rec), np.stack(vel_rec)


if __name__ == "__main__":
    import time
    p = decode(np.full(N_PARAMS, 0.5))
    t = time.perf_counter()
    pos, vel = simulate(p, 500, 400, seed=1)
    print(p, pos.shape, f"{time.perf_counter() - t:.2f}s")
