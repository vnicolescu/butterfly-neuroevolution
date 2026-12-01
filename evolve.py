"""Evolve genomes of a domain (boids flocks or CPPN images) against a visual judge.

Fitness = the lowest over three views of [p(target) - max p(decoy)] (no decoy: the
lowest p(target)). Every probability is logged per view per question.

Reproducible: every random choice derives from (--seed, generation, index), so a
resumed run makes the same choices as an uninterrupted one (given the same picks).

Live files for the dashboard (dash.py): status.json (atomic), events.jsonl (one line
per judged candidate), thumbs/ and views/ (small JPEGs of every candidate). Human
input: picks.jsonl (candidate ids, read at the start of every generation) and a
`pause` file (the loop waits at the end of a generation while it exists).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from domains import make_domain
from judge import make_judge

N_ELITE = 2
TOP_N = 5
THUMB, VIEW_PX = 160, 224
CSV_FIELDS = ["gen", "best", "median", "mean", "worst_of_top5", "seconds", "elapsed", "picks"]
QUESTION = "Is this {}? Answer with one word: Yes or No."
DEFAULT_TARGET = {"cppn": "a butterfly"}  # boids: None = the judge's default murmuration question


def sim_seed(seed: int, gen: int, idx: int) -> int:
    return int(np.random.SeedSequence([seed, gen, idx]).generate_state(1)[0])


def questions(cfg: dict) -> list[tuple[str, str, str | None]]:
    """(role, label, question text) for target, decoys, also-questions. Text None = judge default."""
    t = cfg.get("target")
    qs = [("target", t if t else "default question", QUESTION.format(t) if t else None)]
    qs += [("decoy", d, QUESTION.format(d)) for d in cfg.get("decoys", [])]
    qs += [("also", a, QUESTION.format(a)) for a in cfg.get("also", [])]
    return qs


def view_scores(probs: dict, qs, view_names) -> dict:
    """Per view: p(target) - max p(decoy), or p(target) with no decoy."""
    target = next(label for role, label, _ in qs if role == "target")
    decoys = [label for role, label, _ in qs if role == "decoy"]
    out = {}
    for v in view_names:
        s = probs[target][v]
        if decoys:
            s -= max(probs[d][v] for d in decoys)
        out[v] = s
    return out


def breed(prev: list[dict], gen: int, cfg: dict, domain, picks: list[dict] = ()) -> list[dict]:
    """Next generation's genomes from the previous generation's records, plus human picks.

    Picks join the parent pool, are carried as extra elites for this generation, and
    together parent at least a quarter of the children (split evenly between them).
    With no picks the random draws are exactly those of the original loop.
    """
    pop = cfg["pop"]
    rng = np.random.default_rng([cfg["seed"], gen, 999])
    ranked = sorted(prev, key=lambda r: -r["fitness"])
    pick_ids = {p["id"] for p in picks}

    def entry(genome, parents, elite):
        pp = [p for p in parents if p in pick_ids]
        return {"genome": np.array(genome), "parents": parents, "elite": elite,
                "pick_parents": pp, "from_pick": bool(pp)}

    out = [entry(r["genome"], [r["id"]], True) for r in ranked[:cfg.get("elites", N_ELITE)]]
    pool = ranked[: max(2, len(ranked) // 4)]
    in_pool = {r["id"] for r in pool}
    pool = pool + [p for p in picks if p["id"] not in in_pool]
    elite_ids = {o["parents"][0] for o in out}
    out += [entry(p["genome"], [p["id"]], True) for p in picks if p["id"] not in elite_ids]

    n_children = pop - len(out)
    n_forced = 0
    if picks and n_children > 0:
        n_forced = max(math.ceil(n_children / 4), len(picks))
        n_forced = min(n_children, math.ceil(n_forced / len(picks)) * len(picks))
    pool_index = {r["id"]: i for i, r in enumerate(pool)}
    k = 0
    while len(out) < pop:
        if k < n_forced:
            i = pool_index[picks[k % len(picks)]["id"]]
            j = int(rng.choice([x for x in range(len(pool)) if x != i]))
        else:
            i, j = rng.choice(len(pool), 2, replace=False)
        k += 1
        a, b = np.array(pool[i]["genome"]), np.array(pool[j]["genome"])
        child = domain.mutate(rng, domain.crossover(rng, a, b), gen, cfg["gens"])
        out.append(entry(child, [pool[i]["id"], pool[j]["id"]], False))
    return out


class Status:
    """status.json, written atomically; the dashboard polls it."""

    def __init__(self, out: Path, cfg: dict, qs, elapsed0: float = 0.0, history=None):
        self.out, self.cfg = out, cfg
        self.t0, self.elapsed0 = time.perf_counter(), elapsed0
        self.cand_secs: list[float] = []
        self.d = {"run": out.name, "domain": cfg.get("domain", "boids"), "judge": cfg["judge"],
                  "target": qs[0][1], "decoys": [q[1] for q in qs if q[0] == "decoy"],
                  "also": [q[1] for q in qs if q[0] == "also"],
                  "questions": [{"role": r, "label": l, "text": t} for r, l, t in qs],
                  "view_names": [], "gens": cfg["gens"], "pop": cfg["pop"], "gen": 0, "cand": 0,
                  "current": None, "phase": "loading judge", "history": history or []}

    def set(self, **kw):
        self.d.update(kw)
        d = self.d
        d["elapsed"] = round(self.elapsed0 + time.perf_counter() - self.t0, 1)
        if self.cand_secs and d["phase"] != "done":
            per = float(np.mean(self.cand_secs[-3 * self.cfg["pop"]:]))
            left = (d["pop"] - d["cand"]) + (d["gens"] - d["gen"] - 1) * d["pop"]
            d["eta"] = round(per * max(left, 0), 1)
        else:
            d["eta"] = 0.0 if d["phase"] == "done" else None
        d["updated"] = time.time()
        tmp = self.out / "status.json.tmp"
        tmp.write_text(json.dumps(d))
        os.replace(tmp, self.out / "status.json")


def save_small(out: Path, rid: str, ref, views, view_names) -> dict:
    (out / "thumbs").mkdir(exist_ok=True)
    (out / "views").mkdir(exist_ok=True)
    paths = {"thumb": f"thumbs/{rid}.jpg", "views": {}}
    ref.resize((THUMB, THUMB), Image.LANCZOS).save(out / paths["thumb"], quality=85)
    for name, im in zip(view_names, views):
        p = f"views/{rid}_{name}.jpg"
        im.resize((VIEW_PX, VIEW_PX), Image.LANCZOS).save(out / p, quality=85)
        paths["views"][name] = p
    p = f"views/{rid}_reference.jpg"
    ref.resize((VIEW_PX, VIEW_PX), Image.LANCZOS).save(out / p, quality=85)
    paths["reference"] = p
    return paths


def evaluate(cand: dict, gen: int, idx: int, cfg: dict, judge, domain, qs, out: Path, status: Status):
    seed = sim_seed(cfg["seed"], gen, idx)
    rid = f"g{gen:02d}_{idx:03d}"
    status.set(phase="rendering", gen=gen, cand=idx, current=rid)
    t1 = time.perf_counter()
    views, ref = domain.views(cand["genome"], seed)
    t2 = time.perf_counter()
    status.set(phase="judging")
    probs = {}
    for _, label, q in qs:
        probs[label] = dict(zip(domain.view_names, [float(s) for s in judge.score(views, question=q)]))
    t3 = time.perf_counter()
    scores = view_scores(probs, qs, domain.view_names)
    rec = {"gen": gen, "id": rid, "elite": cand["elite"], "parents": cand["parents"],
           "pick_parents": cand.get("pick_parents", []), "from_pick": cand.get("from_pick", False),
           "genome": [round(float(g), 6) for g in cand["genome"]]}
    rec.update(domain.last_info)
    if "sim_seed" not in rec:
        rec["view_seed"] = seed
    rec.update({"scores": scores, "fitness": min(scores.values()), "probs": probs,
                "desc": domain.describe(cand["genome"], ref)})
    rec["images"] = save_small(out, rid, ref, views, domain.view_names)
    rec.update({"t_render": round(t2 - t1, 4), "t_judge": round(t3 - t2, 4)})
    return rec, [ref] + views


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def contact_sheet(rows: list[tuple[dict, list[Image.Image]]], path: Path, view_names, thumb=256):
    """One row per candidate: reference, then the three views. Text only in the margins."""
    pad, label_h, score_h = 8, 22, 20
    f_label, f_score = _font(13), _font(13)
    cols = ["reference"] + list(view_names)
    w = pad + len(cols) * (thumb + pad)
    row_h = label_h + thumb + score_h + pad
    sheet = Image.new("RGB", (w, pad + len(rows) * row_h), (245, 245, 242))
    d = ImageDraw.Draw(sheet)
    for r, (rec, imgs) in enumerate(rows):
        y = pad + r * row_h
        d.text((pad, y + 4), f"#{r + 1}  fit {rec['fitness']:.3f}  {rec['id']}   {rec['desc']}",
               fill=(20, 20, 20), font=f_label)
        for c, (name, im) in enumerate(zip(cols, imgs)):
            x = pad + c * (thumb + pad)
            sheet.paste(im.resize((thumb, thumb), Image.LANCZOS), (x, y + label_h))
            txt = name if c == 0 else f"{name}  {rec['scores'][name]:.3f}"
            d.text((x + 2, y + label_h + thumb + 3), txt, fill=(60, 60, 60), font=f_score)
    sheet.save(path)


def read_done(out: Path) -> tuple[list[dict], int]:
    """Records of complete generations, and the last complete gen (-1 if none)."""
    last = -1
    csv_path = out / "generations.csv"
    if csv_path.exists():
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                last = max(last, int(row["gen"]))
    recs = []
    jl = out / "judgments.jsonl"
    if jl.exists():
        for line in jl.read_text().splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a torn last line from a crash
                if rec["gen"] <= last:
                    recs.append(rec)
    return recs, last


def read_jsonl(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def _rewrite_jsonl(path: Path, rows: list[dict]):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def new_picks(out: Path, injected: set, known: dict, limit: int) -> list[dict]:
    """Picked candidates not yet injected, in pick order, at most `limit` (the rest wait)."""
    ids = []
    for p in read_jsonl(out / "picks.jsonl"):
        pid = p.get("id")
        if pid in known and pid not in injected and pid not in ids:
            ids.append(pid)
    return [known[i] for i in ids[:limit]]


def finish_cppn(out: Path, domain, all_recs: dict, gens_best: list[dict]):
    best = max(all_recs.values(), key=lambda r: r["fitness"])
    domain.paint(best["genome"], 1024).save(out / "best.png")
    th, pad, lab = 192, 6, 18
    row = Image.new("RGB", (pad + len(gens_best) * (th + pad), th + 2 * pad + lab), (16, 16, 18))
    d = ImageDraw.Draw(row)
    for i, r in enumerate(gens_best):
        x = pad + i * (th + pad)
        row.paste(domain.paint(r["genome"], th), (x, pad))
        d.text((x + 2, pad + th + 3), f"g{r['gen']:02d}  {r['fitness']:.3f}", fill=(200, 200, 200), font=_font(12))
    row.save(out / "lineage.png")
    (out / "best.json").write_text(json.dumps({k: best[k] for k in best if k != "images"}, indent=2))


def run(cfg: dict, out: Path, resume: bool = False, slow: float = 0.0):
    out.mkdir(parents=True, exist_ok=True)
    qs = questions(cfg)
    domain = make_domain(cfg)
    start_gen, prev = 0, None
    elapsed0, history = 0.0, []
    all_recs: dict[str, dict] = {}
    injected: set[str] = set()
    if resume:
        recs, last = read_done(out)
        # rewrite the logs without any partial generation
        _rewrite_jsonl(out / "judgments.jsonl", recs)
        _rewrite_jsonl(out / "events.jsonl", [e for e in read_jsonl(out / "events.jsonl") if e["gen"] <= last])
        inj = [e for e in read_jsonl(out / "picks_injected.jsonl") if e["gen"] <= last]
        _rewrite_jsonl(out / "picks_injected.jsonl", inj)
        injected = {i for e in inj for i in e["ids"]}
        rows = []
        if (out / "generations.csv").exists():
            with open(out / "generations.csv") as f:
                rows = [r for r in csv.DictReader(f) if int(r["gen"]) <= last]
        with open(out / "generations.csv", "w", newline="") as f:
            w = csv.DictWriter(f, CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
        if rows:
            elapsed0 = float(rows[-1]["elapsed"])
        history = [{"gen": int(r["gen"]), "best": float(r["best"]), "median": float(r["median"]),
                    "picks": int(r.get("picks") or 0)} for r in rows]
        all_recs = {r["id"]: r for r in recs}
        start_gen = last + 1
        prev = [r for r in recs if r["gen"] == last] or None
        print(f"resuming {out} at generation {start_gen}", flush=True)
    else:
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
        with open(out / "generations.csv", "w", newline="") as f:
            csv.DictWriter(f, CSV_FIELDS).writeheader()
        for name in ["judgments.jsonl", "events.jsonl", "picks_injected.jsonl"]:
            open(out / name, "w").close()

    status = Status(out, cfg, qs, elapsed0, history)
    status.set(phase="loading judge", view_names=list(domain.view_names), gen=start_gen, cand=0)
    judge = make_judge(cfg["judge"])

    t_run = time.perf_counter()
    for gen in range(start_gen, cfg["gens"]):
        tg = time.perf_counter()
        status.set(phase="breeding", gen=gen, cand=0, current=None)
        picks = []
        if prev is None:
            rng = np.random.default_rng([cfg["seed"], gen, 999])
            cands = [{"genome": domain.random_genome(rng), "parents": [], "elite": False}
                     for _ in range(cfg["pop"])]
        else:
            picks = new_picks(out, injected, all_recs, max(1, cfg["pop"] // 4))
            if picks:
                ids = [p["id"] for p in picks]
                injected.update(ids)
                with open(out / "picks_injected.jsonl", "a") as f:
                    f.write(json.dumps({"gen": gen, "ids": ids, "time": time.time()}) + "\n")
                print(f"gen {gen:2d}  breeding: {len(ids)} pick(s) injected: {' '.join(ids)}", flush=True)
            cands = breed(prev, gen, cfg, domain, picks)
        status.set(picks_this_gen=[p["id"] for p in picks])

        results = []
        with open(out / "events.jsonl", "a") as ev:
            for i, c in enumerate(cands):
                tc = time.perf_counter()
                rec, imgs = evaluate(c, gen, i, cfg, judge, domain, qs, out, status)
                if slow:
                    time.sleep(slow)
                results.append((rec, imgs))
                event = {k: rec[k] for k in ["id", "gen", "parents", "pick_parents", "from_pick", "elite",
                                             "fitness", "scores", "probs", "images", "desc"]}
                event["t"] = round(time.time(), 2)
                ev.write(json.dumps(event) + "\n")
                ev.flush()
                status.cand_secs.append(time.perf_counter() - tc)
                status.set(cand=i + 1)
        recs = [r for r, _ in results]
        fit = np.array([r["fitness"] for r in recs])
        order = np.argsort(-fit, kind="stable")
        seconds = time.perf_counter() - tg

        gdir = out / f"gen_{gen:02d}"
        gdir.mkdir(exist_ok=True)
        top = [results[i] for i in order[:TOP_N]]
        for rank, (rec, imgs) in enumerate(top, 1):
            for name, im in zip(["reference"] + list(domain.view_names), imgs):
                im.save(gdir / f"rank{rank}_{rec['id']}_{name}.png")
        if gen % cfg["sheet_every"] == 0 or gen == cfg["gens"] - 1:
            contact_sheet(top, out / f"sheet_gen{gen:02d}.png", domain.view_names)

        with open(out / "judgments.jsonl", "a") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        elapsed = elapsed0 + time.perf_counter() - t_run
        row = {"gen": gen, "best": round(float(fit.max()), 5), "median": round(float(np.median(fit)), 5),
               "mean": round(float(fit.mean()), 5), "worst_of_top5": round(float(fit[order[:TOP_N]].min()), 5),
               "seconds": round(seconds, 2), "elapsed": round(elapsed, 2), "picks": len(picks)}
        with open(out / "generations.csv", "a", newline="") as f:
            csv.DictWriter(f, CSV_FIELDS).writerow(row)
            f.flush()
            os.fsync(f.fileno())
        print(f"gen {gen:2d}  best {row['best']:.3f}  median {row['median']:.3f}  {seconds:6.1f}s", flush=True)
        for r in recs:
            all_recs[r["id"]] = r
        history.append({"gen": gen, "best": row["best"], "median": row["median"], "picks": len(picks)})
        status.set(history=history, current=None)
        prev = recs

        if gen < cfg["gens"] - 1 and (out / "pause").exists():
            print("paused (remove the pause file to continue)", flush=True)
            while (out / "pause").exists():
                status.set(phase="paused")
                time.sleep(0.5)
            print("resumed", flush=True)

    if cfg.get("domain") == "cppn" and all_recs:
        gens_best = [max((r for r in all_recs.values() if r["gen"] == g), key=lambda r: r["fitness"])
                     for g in range(cfg["gens"])]
        finish_cppn(out, domain, all_recs, gens_best)
    status.set(phase="done", gen=cfg["gens"] - 1, cand=cfg["pop"], current=None)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", choices=["boids", "cppn"], default="cppn",
                    help='default cppn; with no arguments the run evolves "a butterfly" on the two-tier loop')
    ap.add_argument("--pop", type=int, default=None, help="default 24; 512 with --judge siglip")
    ap.add_argument("--gens", type=int, default=None, help="default 20; 200 with --judge siglip")
    ap.add_argument("--judge", choices=["fake", "qwen", "siglip"], default=None,
                    help="siglip: the two-tier loop (evolve_fast.py, cppn only). "
                         "Default: siglip for --domain cppn, fake for --domain boids")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--target", default=None,
                    help='what the judge should see, e.g. "a butterfly" (boids default: the murmuration question)')
    ap.add_argument("--decoy", action="append", default=[], help="subtracted from the target (repeatable)")
    ap.add_argument("--also", action="append", default=[], help="judged and logged, never in fitness (repeatable)")
    ap.add_argument("--n-birds", type=int, default=500)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--record-every", type=int, default=4)
    ap.add_argument("--sheet-every", type=int, default=5)
    ap.add_argument("--slow", type=float, default=0.0,
                    help="seconds to sleep after each candidate (to watch a fake-judge run on the dashboard)")
    ap.add_argument("--contrast", action="append", default=None,
                    help="siglip: phrase subtracted from the target cosine (repeatable; default: eight phrases)")
    ap.add_argument("--audit-judge", choices=["qwen", "fake", "none"], default="none",
                    help="siglip: the slow judge that audits the top candidates (logged, never in fitness)")
    ap.add_argument("--audit-every", type=int, default=10)
    ap.add_argument("--audit-top", type=int, default=8)
    ap.add_argument("--pause-every", type=int, default=0, help="siglip: pause after every Nth generation (0 = off)")
    ap.add_argument("--elites", type=int, default=None, help="siglip: elites carried and re-scored (default 4)")
    ap.add_argument("--batch", type=int, default=64, help="siglip: candidates painted and scored per batch")
    ap.add_argument("--resume", type=Path, default=None,
                    help="run dir to continue from its last complete generation (its config.json wins; --gens may extend)")
    a = ap.parse_args(argv)
    if a.resume:
        cfg = json.loads((a.resume / "config.json").read_text())
        if a.gens is not None:
            cfg["gens"] = a.gens
            (a.resume / "config.json").write_text(json.dumps(cfg, indent=2))
        if cfg.get("judge") == "siglip":
            import evolve_fast
            evolve_fast.run(cfg, a.resume, resume=True)
        else:
            run(cfg, a.resume, resume=True, slow=a.slow)
        return
    if a.judge is None:
        a.judge = "siglip" if a.domain == "cppn" else "fake"
    fast = a.judge == "siglip"
    a.pop = a.pop if a.pop is not None else (512 if fast else 24)
    a.gens = a.gens if a.gens is not None else (200 if fast else 20)
    if fast:
        if a.domain != "cppn":
            ap.error("--judge siglip works on --domain cppn")
        if a.decoy or a.also:
            ap.error("--judge siglip uses --contrast, not --decoy / --also")
        if importlib.util.find_spec("mlx") is None:
            ap.error("the two-tier loop (--judge siglip, the default for cppn) needs MLX, which runs on "
                     "Apple Silicon only. Elsewhere try: python evolve.py --judge fake --pop 8 --gens 3")
        from fast_judge import DEFAULT_CONTRAST
        target = a.target or DEFAULT_TARGET["cppn"]
        contrast = a.contrast if a.contrast is not None else list(DEFAULT_CONTRAST)
        if target in contrast or len(set(contrast)) != len(contrast):
            ap.error("target and contrast phrases must all differ")
        if a.pop < 8:
            ap.error("--pop must be at least 8")
        cfg = {"domain": "cppn", "judge": "siglip", "pop": a.pop, "gens": a.gens, "seed": a.seed,
               "target": target, "contrast": contrast, "elites": a.elites if a.elites is not None else 4,
               "audit_judge": a.audit_judge, "audit_every": a.audit_every, "audit_top": a.audit_top,
               "pause_every": a.pause_every, "batch": a.batch}
        out = a.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
        import evolve_fast
        evolve_fast.run(cfg, out)
        return
    if a.pop < 4:
        ap.error("--pop must be at least 4")
    labels = [x for x in [a.target] + a.decoy + a.also if x]
    if len(labels) != len(set(labels)):
        ap.error("target, decoys and also-questions must all differ")
    cfg = {"pop": a.pop, "gens": a.gens, "judge": a.judge, "seed": a.seed, "n_birds": a.n_birds,
           "steps": a.steps, "record_every": a.record_every, "sheet_every": a.sheet_every}
    if a.domain != "boids" or a.target or a.decoy or a.also:
        cfg.update(domain=a.domain, target=a.target or DEFAULT_TARGET.get(a.domain),
                   decoys=a.decoy, also=a.also)
    out = a.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    run(cfg, out, slow=a.slow)


if __name__ == "__main__":
    main()
