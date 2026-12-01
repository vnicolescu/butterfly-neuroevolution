"""The two-tier loop: GPU painter, SigLIP fast judge, mean-of-three fitness, audit tier,
pause between batches, picks, resume, and the dashboard API on per-generation events.
Loads the small SigLIP model (0.4 GB, cached); never Qwen (the audit tier runs on FakeJudge)."""
import csv
import http.client
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cppn  # noqa: E402
import cppn_mlx  # noqa: E402
import dash  # noqa: E402
from evolve_fast import VIEWS, fitness_from  # noqa: E402

PY = sys.executable


def _jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def _run(*args):
    r = subprocess.run([PY, "evolve.py", *args], cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    return r


def _fitness_table(out):
    gens = sorted((out / "gens").glob("g*.jsonl"))
    return [[(r["id"], r["fitness"], r["parents"]) for r in _jsonl(p)] for p in gens]


# ---------------------------------------------------------------- painter

def test_painter_matches_numpy():
    acts = cppn.activations(2)
    rng = np.random.default_rng(11)
    G = np.stack([cppn.random_genome(rng) for _ in range(8)])
    P = cppn_mlx.Painter(acts)
    worst, frac = 0, []
    for k, name in enumerate(["reference", "rotation", "zoom_out", "mirror_zoom"]):
        A = np.stack([cppn_mlx.view_affines(50 + i)[name] for i in range(8)])
        out = P.paint(G, A)
        for i in range(8):
            v, ref = cppn.views(G[i], acts, 50 + i)
            want = np.asarray([ref, *v][k], dtype=np.int16)
            d = np.abs(want - out[i].astype(np.int16))
            worst = max(worst, int(d.max()))
            frac.append(float((d > 0).mean()))
    assert worst <= 2, worst            # float rounding only (measured: max 1 level)
    assert max(frac) < 1e-3, max(frac)  # on a handful of pixels in 200,704


def test_siglip_tensor_matches_stock_preprocessing():
    """The GPU tensor equals what SigLIP's own processor makes from the 448 px picture."""
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained("google/siglip2-base-patch16-224").image_processor
    acts = cppn.activations(0)
    rng = np.random.default_rng(3)
    G = np.stack([cppn.random_genome(rng) for _ in range(4)])
    t = np.array(cppn_mlx.Painter(acts).siglip_batch(G, np.stack([cppn_mlx.affine()] * 4)))
    for i in range(4):
        pv = proc(images=[cppn.paint(G[i], acts, 448)], return_tensors="np")["pixel_values"][0].transpose(1, 2, 0)
        d = np.abs(t[i] - pv)
        assert d.max() <= 2 / 127.5 + 1e-6 and (d > 1e-4).mean() < 1e-3


# ---------------------------------------------------------------- fast judge

@pytest.fixture(scope="module")
def siglip():
    from fast_judge import SiglipJudge
    return SiglipJudge("a butterfly")


def test_fast_judge_tensor_path_matches_stock_path(siglip):
    acts = cppn.activations(0)
    rng = np.random.default_rng(7)
    G = np.stack([cppn.random_genome(rng) for _ in range(12)])
    A = np.stack([cppn_mlx.view_affines(i)[VIEWS[i % 3]] for i in range(12)])
    fast = siglip.cosines(cppn_mlx.Painter(acts).siglip_batch(G, A))
    pils = []
    for i in range(12):
        v, ref = cppn.views(G[i], acts, i)
        pils.append({"reference": ref, "rotation": v[0], "zoom_out": v[1]}[VIEWS[i % 3]])
    stock = siglip.stock_cosines(pils)
    assert fast.shape == stock.shape == (12, 9)
    assert np.abs(fast - stock).max() < 2e-4, np.abs(fast - stock).max()  # measured 5e-5; cosines span 0.01-0.15
    drawn = siglip.stock_cosines([Image.open(ROOT / "tests/fixtures/drawn_butterfly.png").convert("RGB")])[0]
    assert drawn[0] > 0.12  # an obvious drawn butterfly is far above random pictures (0.03-0.08)


def test_fitness_is_mean_of_three():
    rng = np.random.default_rng(0)
    cos = rng.uniform(0, 0.2, (5, 3, 9)).astype(np.float32)
    t, con, fit = fitness_from(cos)
    want = cos[..., 0] - cos[..., 1:].max(-1)
    assert np.allclose(con, want) and np.allclose(fit, want.mean(1)) and np.allclose(t, cos[..., 0])
    cos[0, 1, 1:] = 0.9  # one terrible view lowers the mean by a third of its drop, never to the minimum
    _, con2, fit2 = fitness_from(cos)
    assert fit2[0] > con2[0].min()


# ---------------------------------------------------------------- runs

BASE = ["--domain", "cppn", "--judge", "siglip", "--pop", "64", "--gens", "3", "--seed", "5"]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("fast")
    a, b = d / "audit", d / "noaudit"
    _run(*BASE, "--audit-judge", "fake", "--audit-every", "1", "--audit-top", "6", "--out", str(a))
    _run(*BASE, "--audit-judge", "none", "--out", str(b))
    return a, b


def test_run_files_and_mean_fitness(runs):
    a, _ = runs
    rows = list(csv.DictReader(open(a / "generations.csv")))
    assert [int(r["gen"]) for r in rows] == [0, 1, 2]
    for g in range(3):
        recs = _jsonl(a / "gens" / f"g{g:03d}.jsonl")
        G = np.load(a / "gens" / f"g{g:03d}.npy")
        assert len(recs) == 64 and G.shape == (64, cppn.N_WEIGHTS) and G.dtype == np.float32
        for r in recs:
            assert set(r["contrast"]) == set(VIEWS)
            assert r["fitness"] == pytest.approx(np.mean([r["contrast"][v] for v in VIEWS]), abs=2e-6)
        top = sorted(recs, key=lambda r: -r["fitness"])[:40]
        assert all((a / "thumbs" / f"{r['id']}.jpg").exists() for r in top)
    assert len(list((a / "thumbs").glob("*.jpg"))) == 3 * 40  # images for the top 40 only
    ev = _jsonl(a / "events.jsonl")
    gen_ev = [e for e in ev if e["type"] == "gen"]
    assert [e["gen"] for e in gen_ev] == [0, 1, 2] and all(len(e["top"]) == 40 for e in gen_ev)
    t0 = gen_ev[0]["top"][0]
    assert set(t0["phrases"]) == {"a butterfly", "a flower", "a teapot", "a moth", "a bird", "a face",
                                  "an abstract pattern", "a colourful gradient", "a blurry image"}
    assert t0["phrases"]["a butterfly"] == pytest.approx(t0["cos_target"]["reference"], abs=1e-4)
    for name in ["best.png", "lineage.png", "best.json"]:
        assert (a / name).exists()


def test_audit_logged_and_never_in_fitness(runs):
    a, b = runs
    au = _jsonl(a / "audits.jsonl")
    assert [x["gen"] for x in au] == [0] * 6 + [1] * 6 + [2] * 6
    for x in au:
        assert {"id", "fast", "fast_rank", "audit", "question"} <= set(x)
        assert x["question"] == "Is this a butterfly? Answer with one word: Yes or No."
        assert 0 <= x["audit"] <= 1
    assert [x["fast_rank"] for x in au[:6]] == [1, 2, 3, 4, 5, 6]
    assert sum(e["type"] == "audit" for e in _jsonl(a / "events.jsonl")) == 3
    assert _fitness_table(a) == _fitness_table(b)  # identical history with and without audit
    for g in range(3):
        assert np.array_equal(np.load(a / "gens" / f"g{g:03d}.npy"), np.load(b / "gens" / f"g{g:03d}.npy"))
    assert not (b / "audits.jsonl").read_text().strip()


def test_resume_reproduces(runs, tmp_path):
    _, b = runs
    part = tmp_path / "part"
    shutil.copytree(b, part)
    for p in (part / "gens").glob("g002.*"):
        p.unlink()
    lines = (part / "generations.csv").read_text().splitlines()
    (part / "generations.csv").write_text("\n".join(lines[:3]) + "\n")
    _run("--resume", str(part))
    assert _fitness_table(part) == _fitness_table(b)
    assert np.array_equal(np.load(part / "gens" / "g002.npy"), np.load(b / "gens" / "g002.npy"))
    assert [e["gen"] for e in _jsonl(part / "events.jsonl") if e["type"] == "gen"] == [0, 1, 2]


def _status(out):
    try:
        return json.loads((out / "status.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def test_pause_mid_generation(tmp_path):
    """The pause file stops the loop between batches: within two seconds, in the middle of a generation."""
    out = tmp_path / "p"
    proc = subprocess.Popen([PY, "evolve.py", "--domain", "cppn", "--judge", "siglip", "--pop", "512", "--gens", "2",
                             "--seed", "1", "--out", str(out)], cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            st = _status(out)
            if st.get("phase") in ("painting", "scoring") and 64 <= st.get("cand", 0) <= 256:
                break
            time.sleep(0.05)
        else:
            pytest.fail("never got into generation 0")
        t_req = time.time()
        (out / "pause").write_text("x")
        while time.time() - t_req < 5:
            if _status(out).get("phase") == "paused":
                break
            time.sleep(0.05)
        latency = time.time() - t_req
        st = _status(out)
        assert st.get("phase") == "paused" and latency < 2.0, (latency, st.get("phase"))
        assert st["gen"] == 0 and st["cand"] < 512  # mid-generation
        cand = st["cand"]
        time.sleep(1.5)
        assert _status(out)["cand"] == cand  # nothing moves while paused
        (out / "pause").unlink()
        _, err = proc.communicate(timeout=300)
        assert proc.returncode == 0, err[-2000:]
    finally:
        if proc.poll() is None:
            proc.kill()
    assert _status(out)["phase"] == "done"


def test_pause_every_and_picks(tmp_path):
    """--pause-every 1 holds after generation 0; two picks made then are injected into generation 1."""
    out = tmp_path / "k"
    proc = subprocess.Popen([PY, "evolve.py", *BASE, "--pause-every", "1", "--out", str(out)], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        t0 = time.time()
        while time.time() - t0 < 120 and _status(out).get("phase") != "paused":
            time.sleep(0.1)
        st = _status(out)
        assert st.get("phase") == "paused" and len(st["history"]) == 1
        top = [e for e in _jsonl(out / "events.jsonl") if e["type"] == "gen"][0]["top"]
        picks = [top[5]["id"], top[9]["id"]]
        with open(out / "picks.jsonl", "w") as f:
            for p in picks:
                f.write(json.dumps({"id": p, "time": time.time()}) + "\n")
        (out / "pause").unlink()
        while time.time() - t0 < 120 and not (out / "pause").exists():  # paused again after generation 1
            time.sleep(0.1)
        assert (out / "pause").read_text().startswith("auto")
        (out / "pause").unlink()
        _, err = proc.communicate(timeout=300)
        assert proc.returncode == 0, err[-2000:]
    finally:
        if proc.poll() is None:
            proc.kill()
    assert [(e["gen"], e["ids"]) for e in _jsonl(out / "picks_injected.jsonl")] == [(1, picks)]
    g1 = _jsonl(out / "gens" / "g001.jsonl")
    assert sorted(r["parents"][0] for r in g1 if r["elite"] and r["parents"][0] in picks) == sorted(picks)
    children = [r for r in g1 if not r["elite"]]
    assert sum(r["from_pick"] for r in children) >= len(children) / 4
    assert not any(r["from_pick"] for r in _jsonl(out / "gens" / "g002.jsonl"))
    rows = list(csv.DictReader(open(out / "generations.csv")))
    assert [int(r["picks"]) for r in rows] == [0, 2, 0]


# ---------------------------------------------------------------- dashboard

def _req(port, method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=json.dumps(body) if body is not None else None,
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def test_dashboard_serves_generation_events(runs, tmp_path):
    a, _ = runs
    run = tmp_path / "dashrun"
    shutil.copytree(a, run)
    srv = dash.serve(run, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        st = json.loads(_req(port, "GET", "/api/status")[1])
        assert st["format"] == "fast" and st["phase"] == "done" and st["judged"] == 192
        assert st["phases"] == ["loading judge", "painting", "scoring", "auditing", "breeding"]
        assert st["cps"] > 0 and len(st["history"]) == 3 and st["history"][0]["audit_mean"] is not None
        ev = json.loads(_req(port, "GET", "/api/events?since=0")[1])
        kinds = [e["type"] for e in ev["events"]]
        assert kinds == ["gen", "audit"] * 3 and ev["next"] == 6
        top_id = ev["events"][2]["top"][0]["id"]
        assert _req(port, "GET", "/run/" + ev["events"][2]["top"][0]["images"]["thumb"])[0] == 200
        assert _req(port, "POST", "/api/pick", {"id": top_id})[0] == 200
        all_ids = {r["id"] for r in _jsonl(run / "gens" / "g001.jsonl")}
        not_top = sorted(all_ids - {t["id"] for t in ev["events"][2]["top"]})[0]
        assert _req(port, "POST", "/api/pick", {"id": not_top})[0] == 404  # only shown candidates can be picked
        code, page = _req(port, "GET", "/")
        assert code == 200 and b"gslider" in page
    finally:
        srv.shutdown()
        srv.server_close()
