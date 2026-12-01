"""What evolve.py evolves. A domain supplies a random genome, crossover, mutation,
views(genome, seed) -> ([three images], reference), and a short description for labels.

`last_info` after views() holds the domain's own fields for the judgment record.
The boids domain draws its random numbers in exactly the order the original loop
did, so boids runs (and resumes of runs made before domains existed) are unchanged.
"""
from __future__ import annotations

import time

import numpy as np

import boids
import render


def boids_sigma(gen: int, gens: int) -> float:
    if gens <= 1:
        return 0.05
    return 0.15 + (0.05 - 0.15) * gen / (gens - 1)


class BoidsDomain:
    name = "boids"
    view_names = ["moment", "rotation", "crop"]

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.last_info = {}

    def random_genome(self, rng):
        return boids.random_genome(rng)

    def crossover(self, rng, a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        u = rng.uniform(-0.25, 1.25, boids.N_PARAMS)  # BLX-0.25 blend crossover
        return a + u * (b - a)

    def mutate(self, rng, g, gen, gens):
        return np.clip(g + rng.normal(0.0, boids_sigma(gen, gens), boids.N_PARAMS), 0.0, 1.0)

    def views(self, genome, seed):
        cfg = self.cfg
        params = boids.decode(genome)
        t0 = time.perf_counter()
        sim = boids.simulate(params, cfg["n_birds"], cfg["steps"], seed, cfg["record_every"])
        t1 = time.perf_counter()
        out = render.three_views(sim, seed)
        self.last_info = {"params": params, "sim_seed": seed, "views": render.view_plan(len(sim[0]), seed),
                          "t_sim": round(t1 - t0, 4)}
        return out

    def describe(self, genome, ref=None):
        p = boids.decode(genome)
        short = {"separation": "sep", "alignment": "ali", "cohesion": "coh", "k_neighbors": "k",
                 "sep_radius": "r_sep", "speed": "spd", "noise": "noise", "roost_pull": "roost"}
        return "  ".join(f"{short[k]}={v}" if k == "k_neighbors" else f"{short[k]}={v:.3g}"
                         for k, v in p.items())


def make_domain(cfg: dict):
    name = cfg.get("domain", "boids")
    if name == "boids":
        return BoidsDomain(cfg)
    if name == "cppn":
        from cppn import CppnDomain
        return CppnDomain(cfg)
    raise ValueError(f"unknown domain {name!r}")
