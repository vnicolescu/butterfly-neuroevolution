"""The two-tier loop for the cppn domain: a fast judge scores everyone, a slow judge audits a few.

Tier 1 (fitness): SigLIP 2 embeddings (fast_judge.py) on whole generations, painted on
the GPU in batches (cppn_mlx.py). Per candidate, three pictures: the reference, a
rotation and a zoom-out (the seeded views of cppn.view_plan). On each,
contrast = cos(target) - max cos(contrast phrase). Fitness = the mean of the three.
Tier 2 (audit, never in fitness): every --audit-every generations (and the last), the
audit judge (Qwen, or FakeJudge in tests) answers "Is this {target}? ..." on the
--audit-top references, re-painted at 448 px. Human picks work as in evolve.py.

Files (per generation, compact): gens/gNNN.jsonl (one row per candidate: scores,
parents), gens/gNNN.npy (all genomes, float32: anything can be re-painted),
generations.csv. Images (thumbs/, views/) only for the top 40 of each generation, the
audited candidates and human picks. audits.jsonl: one row per audited candidate.
events.jsonl: one event per generation (with its top 40) and one per audit; status.json.
Steering: picks.jsonl, a `pause` file (checked between batches: the loop holds within
about a second), --pause-every N (writes the pause file after every Nth generation).

Reproducible: same seed and same picks give the same run, with or without audit, and
--resume continues exactly (genomes are kept as float32, the values breeding uses).
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import cppn
from domains import make_domain
from evolve import QUESTION, THUMB, VIEW_PX, _font, _rewrite_jsonl, breed, read_jsonl, sim_seed

VIEWS = ["reference", "rotation", "zoom_out"]
TOP_SAVE = 40
PHASES = ["loading judge", "painting", "scoring", "auditing", "breeding"]
CSV_FIELDS = ["gen", "best", "median", "mean", "worst_of_top5", "seconds", "elapsed", "picks", "cps",
              "audit_mean", "audit_of_best"]


def cid(gen: int, idx: int) -> str:
    return f"g{gen:03d}_{idx:03d}"


def parse_id(c: str) -> tuple[int, int]:
    g, i = c[1:].split("_")
    return int(g), int(i)


def fitness_from(cos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """cos (N, 3 views, K phrases; phrase 0 = target) -> cos_target (N, 3), contrast (N, 3), fitness (N,).
    Fitness is the mean of the three contrasts: one bad view cannot bury a candidate."""
    t = cos[..., 0]
    con = t - cos[..., 1:].max(-1) if cos.shape[-1] > 1 else t
    return t, con, con.mean(-1)


class FastStatus:
    """status.json for the dashboard, written atomically."""

    def __init__(self, out: Path, cfg: dict, elapsed0=0.0, history=None, judged0=0):
        self.out, self.cfg = out, cfg
        self.t0, self.elapsed0 = time.perf_counter(), elapsed0
        self.rate: list[tuple[float, int]] = []  # (seconds of work, candidates) per batch
        self.d = {"run": out.name, "domain": "cppn", "format": "fast", "judge": cfg["judge"],
                  "audit_judge": cfg.get("audit_judge", "none"), "target": cfg["target"],
                  "contrast": cfg["contrast"], "decoys": [], "also": [], "questions": [],
                  "phases": PHASES, "view_names": VIEWS, "gens": cfg["gens"], "pop": cfg["pop"],
                  "gen": 0, "cand": 0, "current": None, "phase": "loading judge", "history": history or [],
                  "judged": judged0, "cps": None, "top_n": TOP_SAVE}

    def add_rate(self, secs: float, n: int):
        self.rate.append((secs, n))
        self.rate = self.rate[-24:]

    def set(self, **kw):
        d = self.d
        d.update(kw)
        d["elapsed"] = round(self.elapsed0 + time.perf_counter() - self.t0, 1)
        if self.rate:
            s, n = sum(r[0] for r in self.rate), sum(r[1] for r in self.rate)
            d["cps"] = round(n / s, 1) if s > 0 else None
        left = (d["gens"] - d["gen"]) * d["pop"] - d["cand"]
        d["eta"] = 0.0 if d["phase"] == "done" else (round(left / d["cps"], 1) if d.get("cps") else None)
        d["updated"] = time.time()
        tmp = self.out / "status.json.tmp"
        tmp.write_text(json.dumps(d))
        os.replace(tmp, self.out / "status.json")


def save_images(out: Path, rid: str, u8: np.ndarray) -> dict:
    """u8: (3, 448, 448, 3) reference, rotation, zoom_out -> thumb + 224 px views (JPEG)."""
    paths = {"thumb": f"thumbs/{rid}.jpg", "views": {}}
    ims = [Image.fromarray(a, "RGB") for a in u8]
    ims[0].resize((THUMB, THUMB), Image.LANCZOS).save(out / paths["thumb"], quality=85)
    for name, im in zip(VIEWS, ims):
        p = f"views/{rid}_{name}.jpg"
        im.resize((VIEW_PX, VIEW_PX), Image.LANCZOS).save(out / p, quality=85)
        if name == "reference":
            paths["reference"] = p
        else:
            paths["views"][name] = p
    return paths


def image_paths(rid: str) -> dict:
    return {"thumb": f"thumbs/{rid}.jpg", "reference": f"views/{rid}_reference.jpg",
            "views": {v: f"views/{rid}_{v}.jpg" for v in VIEWS[1:]}}


class Genomes:
    """Genome lookup by candidate id, from the per-generation .npy files (memory-mapped)."""

    def __init__(self, out: Path):
        self.out, self.cache = out, {}

    def get(self, c: str) -> np.ndarray | None:
        try:
            g, i = parse_id(c)
        except ValueError:
            return None
        if g not in self.cache:
            p = self.out / "gens" / f"g{g:03d}.npy"
            if not p.exists():
                return None
            self.cache[g] = np.load(p, mmap_mode="r")
        arr = self.cache[g]
        return np.array(arr[i], dtype=np.float32) if 0 <= i < len(arr) else None


def wait_if_paused(out: Path, status: FastStatus) -> float:
    """Hold while the pause file exists. Returns the seconds held."""
    if not (out / "pause").exists():
        return 0.0
    t = time.perf_counter()
    prev_phase = status.d["phase"]
    print("paused (remove the pause file to continue)", flush=True)
    while (out / "pause").exists():
        status.set(phase="paused")
        time.sleep(0.2)
    print("resumed", flush=True)
    status.set(phase=prev_phase)
    return time.perf_counter() - t


def _lineage(out: Path, painter, rows: list[tuple[int, str, float, np.ndarray]]):
    th, pad, lab = 160, 6, 18
    img = Image.new("RGB", (pad + len(rows) * (th + pad), th + 2 * pad + lab), (16, 16, 18))
    d = ImageDraw.Draw(img)
    from cppn_mlx import affine
    u8 = painter.paint(np.stack([r[3] for r in rows]), np.stack([affine()] * len(rows)))
    for k, (g, rid, fit, _) in enumerate(rows):
        x = pad + k * (th + pad)
        img.paste(Image.fromarray(u8[k]).resize((th, th), Image.LANCZOS), (x, pad))
        d.text((x + 2, pad + th + 3), f"g{g:03d}  {fit:.3f}", fill=(200, 200, 200), font=_font(12))
    img.save(out / "lineage.png")


def finish(out: Path, cfg: dict, painter, gens_best: list[tuple[int, str, float, np.ndarray]]):
    from cppn_mlx import affine
    g, rid, fit, genome = max(gens_best, key=lambda r: r[2])
    u8 = painter.paint(genome[None], affine()[None], 1024)[0]
    Image.fromarray(u8).save(out / "best.png")
    n = len(gens_best)
    step = max(1, -(-n // 20))  # at most about 20 tiles
    pick = sorted(set(list(range(0, n, step)) + [n - 1]))
    _lineage(out, painter, [gens_best[k] for k in pick])
    (out / "best.json").write_text(json.dumps({"id": rid, "gen": g, "fitness": fit,
                                               "genome": [round(float(x), 7) for x in genome]}, indent=2))


def make_audit_judge(name: str):
    if name in (None, "none"):
        return None
    from judge import make_judge
    return make_judge(name)


def run(cfg: dict, out: Path, resume: bool = False, fast_judge=None, audit_judge=None):
    """fast_judge / audit_judge: pass loaded judges to reuse them (tests); else loaded here."""
    out.mkdir(parents=True, exist_ok=True)
    for d in ["gens", "thumbs", "views"]:
        (out / d).mkdir(exist_ok=True)
    domain = make_domain(cfg)
    pop, gens = cfg["pop"], cfg["gens"]
    start_gen, prev, elapsed0, history, injected = 0, None, 0.0, [], set()
    gens_best: list[tuple[int, str, float, np.ndarray]] = []
    if resume:
        rows = []
        if (out / "generations.csv").exists():
            with open(out / "generations.csv") as f:
                rows = list(csv.DictReader(f))
        last = max([int(r["gen"]) for r in rows], default=-1)
        rows = [r for r in rows if int(r["gen"]) <= last]
        with open(out / "generations.csv", "w", newline="") as f:
            w = csv.DictWriter(f, CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
        _rewrite_jsonl(out / "events.jsonl", [e for e in read_jsonl(out / "events.jsonl") if e["gen"] <= last])
        _rewrite_jsonl(out / "audits.jsonl", [e for e in read_jsonl(out / "audits.jsonl") if e["gen"] <= last])
        inj = [e for e in read_jsonl(out / "picks_injected.jsonl") if e["gen"] <= last]
        _rewrite_jsonl(out / "picks_injected.jsonl", inj)
        injected = {i for e in inj for i in e["ids"]}
        for p in (out / "gens").glob("g*.*"):
            if int(p.stem[1:]) > last:
                p.unlink()
        if rows:
            elapsed0 = float(rows[-1]["elapsed"])
        history = [_hist(r) for r in rows]
        for g in range(last + 1):
            recs = read_jsonl(out / "gens" / f"g{g:03d}.jsonl")
            gen_g = np.load(out / "gens" / f"g{g:03d}.npy")
            b = max(range(len(recs)), key=lambda i: recs[i]["fitness"])
            gens_best.append((g, recs[b]["id"], recs[b]["fitness"], gen_g[b]))
            if g == last:
                prev = [{"id": r["id"], "fitness": r["fitness"], "genome": gen_g[i]} for i, r in enumerate(recs)]
        start_gen = last + 1
        print(f"resuming {out} at generation {start_gen}", flush=True)
    else:
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
        with open(out / "generations.csv", "w", newline="") as f:
            csv.DictWriter(f, CSV_FIELDS).writeheader()
        for name in ["events.jsonl", "picks_injected.jsonl", "audits.jsonl"]:
            open(out / name, "w").close()

    status = FastStatus(out, cfg, elapsed0, history, judged0=start_gen * pop)
    status.set(phase="loading judge", gen=start_gen, cand=0)
    from cppn_mlx import Painter, view_affines
    painter = Painter(domain.acts)
    if fast_judge is None:
        from fast_judge import SiglipJudge
        fast_judge = SiglipJudge(cfg["target"], cfg["contrast"])
    if audit_judge is None:
        audit_judge = make_audit_judge(cfg.get("audit_judge", "none"))
    phrases = [cfg["target"]] + list(cfg["contrast"])
    question = QUESTION.format(cfg["target"])
    genomes_by_id = Genomes(out)
    batch = cfg.get("batch", 64)
    t_run = time.perf_counter()

    for gen in range(start_gen, gens):
        wait_if_paused(out, status)  # a pause at the end of a generation holds before breeding
        tg = time.perf_counter()
        held_gen = 0.0
        status.set(phase="breeding", gen=gen, cand=0)
        picks = []
        if prev is None:
            rng = np.random.default_rng([cfg["seed"], gen, 999])
            cands = [{"genome": domain.random_genome(rng), "parents": [], "elite": False,
                      "pick_parents": [], "from_pick": False} for _ in range(pop)]
        else:
            ids = []
            for p in read_jsonl(out / "picks.jsonl"):
                c = p.get("id")
                if c and c not in injected and c not in ids and genomes_by_id.get(c) is not None:
                    ids.append(c)
            ids = ids[: max(1, pop // 4)]
            if ids:
                injected.update(ids)
                with open(out / "picks_injected.jsonl", "a") as f:
                    f.write(json.dumps({"gen": gen, "ids": ids, "time": time.time()}) + "\n")
                print(f"gen {gen:3d}  breeding: {len(ids)} pick(s) injected: {' '.join(ids)}", flush=True)
                picks = [{"id": c, "genome": genomes_by_id.get(c)} for c in ids]
                for c in ids:  # a pick always has images (normally saved already as a top-40 tile)
                    if not (out / "thumbs" / f"{c}.jpg").exists():
                        g_, i_ = parse_id(c)
                        aff = view_affines(sim_seed(cfg["seed"], g_, i_))
                        save_images(out, c, painter.paint(np.stack([genomes_by_id.get(c)] * 3),
                                                          np.stack([aff[v] for v in VIEWS])))
            cands = breed(prev, gen, cfg, domain, picks)
        # float32 is what is painted and stored; breeding the next generation uses the same values
        G = np.stack([np.asarray(c["genome"], dtype=np.float32) for c in cands])
        A = np.stack([[view_affines(sim_seed(cfg["seed"], gen, i))[v] for v in VIEWS] for i in range(pop)])
        status.set(picks_this_gen=[p["id"] for p in picks])

        cos = np.zeros((pop, len(VIEWS), len(phrases)), np.float32)
        for b0 in range(0, pop, batch):
            held_gen += wait_if_paused(out, status)
            tb = time.perf_counter()
            b1 = min(pop, b0 + batch)
            status.set(phase="painting", cand=b0)
            x = painter.siglip_batch(np.repeat(G[b0:b1], len(VIEWS), 0), A[b0:b1].reshape(-1, 6))
            status.set(phase="scoring")
            cos[b0:b1] = fast_judge.cosines(x).reshape(b1 - b0, len(VIEWS), len(phrases))
            status.add_rate(time.perf_counter() - tb, b1 - b0)
            status.set(cand=b1, judged=gen * pop + b1)
        cos_t, con, fit = fitness_from(cos)
        order = np.argsort(-fit, kind="stable")
        rank = np.empty(pop, int)
        rank[order] = np.arange(1, pop + 1)
        ids = [cid(gen, i) for i in range(pop)]
        do_audit = audit_judge is not None and (gen % cfg.get("audit_every", 10) == 0 or gen == gens - 1)
        audit_idx = list(order[: cfg.get("audit_top", 8)]) if do_audit else []
        save_idx = list(dict.fromkeys(list(order[:TOP_SAVE]) + audit_idx))
        u8 = painter.paint(np.repeat(G[save_idx], len(VIEWS), 0), A[save_idx].reshape(-1, 6))
        u8 = u8.reshape(len(save_idx), len(VIEWS), *u8.shape[1:])
        for k, i in enumerate(save_idx):
            save_images(out, ids[i], u8[k])

        np.save(out / "gens" / f"g{gen:03d}.npy", G)
        recs = []
        with open(out / "gens" / f"g{gen:03d}.jsonl", "w") as f:
            for i, c in enumerate(cands):
                r = {"id": ids[i], "parents": c["parents"], "elite": bool(c["elite"]),
                     "pick_parents": c.get("pick_parents", []), "from_pick": bool(c.get("from_pick", False)),
                     "fitness": round(float(fit[i]), 6),
                     "cos_target": {v: round(float(cos_t[i, k]), 6) for k, v in enumerate(VIEWS)},
                     "contrast": {v: round(float(con[i, k]), 6) for k, v in enumerate(VIEWS)}}
                recs.append(r)
                f.write(json.dumps(r) + "\n")
        seconds = time.perf_counter() - tg - held_gen
        cps_gen = pop / max(seconds, 1e-9)

        top = []
        for i in order[:TOP_SAVE]:
            t = dict(recs[i])
            t.update(gen=gen, rank=int(rank[i]), images=image_paths(ids[i]),
                     phrases={p: round(float(cos[i, 0, k]), 5) for k, p in enumerate(phrases)})
            top.append(t)
        ev_gen = {"type": "gen", "gen": gen, "best": round(float(fit.max()), 6),
                  "median": round(float(np.median(fit)), 6), "mean": round(float(fit.mean()), 6),
                  "n": pop, "seconds": round(seconds, 2), "cps": round(cps_gen, 1),
                  "picks": [p["id"] for p in picks], "top": top, "t": round(time.time(), 2)}
        with open(out / "events.jsonl", "a") as ev:
            ev.write(json.dumps(ev_gen) + "\n")

        audit_mean = audit_best = ""
        if audit_idx:
            status.set(phase="auditing", gen=gen, cand=pop)
            ims = [Image.fromarray(u8[save_idx.index(i), 0], "RGB") for i in audit_idx]
            scores = [float(s) for s in audit_judge.score(ims, question=question)]
            items = [{"gen": gen, "id": ids[i], "fast": round(float(fit[i]), 6), "fast_rank": int(rank[i]),
                      "audit": round(s, 6), "question": question, "audit_judge": cfg.get("audit_judge")}
                     for i, s in zip(audit_idx, scores)]
            with open(out / "audits.jsonl", "a") as f:
                for it in items:
                    f.write(json.dumps(it) + "\n")
            with open(out / "events.jsonl", "a") as ev:
                ev.write(json.dumps({"type": "audit", "gen": gen, "question": question,
                                     "items": [{k: it[k] for k in ["id", "fast", "fast_rank", "audit"]} for it in items],
                                     "t": round(time.time(), 2)}) + "\n")
            audit_mean, audit_best = round(float(np.mean(scores)), 5), round(scores[0], 5)
            print(f"gen {gen:3d}  audit top {len(items)}: mean {audit_mean:.3f}  best-fast {audit_best:.3f}", flush=True)

        elapsed = elapsed0 + time.perf_counter() - t_run
        row = {"gen": gen, "best": round(float(fit.max()), 5), "median": round(float(np.median(fit)), 5),
               "mean": round(float(fit.mean()), 5), "worst_of_top5": round(float(fit[order[:5]].min()), 5),
               "seconds": round(seconds, 2), "elapsed": round(elapsed, 2), "picks": len(picks),
               "cps": round(cps_gen, 1), "audit_mean": audit_mean, "audit_of_best": audit_best}
        with open(out / "generations.csv", "a", newline="") as f:
            csv.DictWriter(f, CSV_FIELDS).writerow(row)
            f.flush()
            os.fsync(f.fileno())
        print(f"gen {gen:3d}  best {row['best']:.4f}  median {row['median']:.4f}  {seconds:5.1f}s  "
              f"{cps_gen:5.0f} cand/s", flush=True)
        history.append(_hist(row))
        status.set(history=history)
        b = int(order[0])
        gens_best.append((gen, ids[b], float(fit[b]), G[b]))
        prev = [{"id": ids[i], "fitness": float(fit[i]), "genome": G[i]} for i in range(pop)]
        pe = cfg.get("pause_every", 0)
        if pe and (gen + 1) % pe == 0 and gen < gens - 1 and not (out / "pause").exists():
            (out / "pause").write_text(f"auto after g{gen:03d}")
            print(f"gen {gen:3d}  auto-pause (--pause-every {pe})", flush=True)

    if gens_best:
        finish(out, cfg, painter, gens_best)
    status.set(phase="done", gen=gens - 1, cand=pop)
    return out


def _hist(r: dict) -> dict:
    def num(v):
        return None if v in ("", None) else float(v)
    return {"gen": int(r["gen"]), "best": float(r["best"]), "median": float(r["median"]),
            "picks": int(r.get("picks") or 0), "audit_mean": num(r.get("audit_mean"))}
