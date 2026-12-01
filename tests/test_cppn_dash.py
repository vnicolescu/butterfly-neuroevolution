"""The cppn domain, questions/decoys, human picks, pause, resume, and the dashboard API."""
import csv
import http.client
import json
import math
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cppn  # noqa: E402
import dash  # noqa: E402
from evolve import QUESTION  # noqa: E402
from judge import FakeJudge  # noqa: E402

PY = sys.executable


def test_cppn_deterministic_and_varied():
    acts = cppn.activations(0)
    assert cppn.activations(0) == acts and cppn.activations(1) != acts
    rng = np.random.default_rng(0)
    gs = [cppn.random_genome(rng) for _ in range(12)]
    a = np.asarray(cppn.paint(gs[0], acts, 96), dtype=np.int16)
    assert np.array_equal(a, np.asarray(cppn.paint(gs[0], acts, 96), dtype=np.int16))
    imgs = [np.asarray(cppn.paint(g, acts, 96), dtype=np.float32) for g in gs]
    for im in imgs:  # not grey mush: real contrast inside each image
        assert im.std() > 12.0
    diffs = [np.abs(imgs[i] - imgs[j]).mean() for i in range(12) for j in range(i + 1, 12)]
    assert min(diffs) > 8.0
    child = cppn.crossover(np.random.default_rng(1), gs[0], gs[1])
    for idx in cppn.UNITS:  # a unit's incoming weights travel together
        assert np.array_equal(child[idx], gs[0][idx]) or np.array_equal(child[idx], gs[1][idx])
    m = cppn.mutate(np.random.default_rng(2), gs[0], 0, 10)
    assert 0 < (m != gs[0]).sum() < cppn.N_WEIGHTS


def test_cppn_views_differ():
    acts = cppn.activations(3)
    g = cppn.random_genome(np.random.default_rng(5))
    views, ref = cppn.views(g, acts, seed=11, size=128)
    arrs = [np.asarray(im, dtype=np.int16) for im in [ref] + views]
    for i in range(4):
        for j in range(i + 1, 4):
            assert np.abs(arrs[i] - arrs[j]).mean() > 1.0, (i, j)
    p = cppn.view_plan(11)
    assert 20 <= abs(p["rotation_deg"]) <= 40


def test_fake_judge_depends_on_question():
    acts = cppn.activations(0)
    rng = np.random.default_rng(0)
    ims = [cppn.paint(cppn.random_genome(rng), acts, 64) for _ in range(6)]
    j = FakeJudge()
    a, b = j.score(ims, QUESTION.format("a butterfly")), j.score(ims, QUESTION.format("a moth"))
    assert a != b and all(0 <= x <= 1 for x in a + b)
    assert j.score(ims, QUESTION.format("a butterfly")) == a


def _run(*args, **kw):
    return subprocess.run([PY, *args], cwd=ROOT, capture_output=True, text=True, timeout=600, **kw)


def _jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


COMMON = ["--domain", "cppn", "--judge", "fake", "--pop", "8", "--seed", "4", "--target", "a butterfly",
          "--decoy", "a moth", "--decoy", "a wasp", "--also", "a flower"]
PICKS = ["g00_005", "g00_006"]


@pytest.fixture(scope="module")
def picked_run(tmp_path_factory):
    """3 generations; a pause file present from the start holds the loop after gen 0,
    the test then picks two gen-0 candidates and removes the pause."""
    out = tmp_path_factory.mktemp("cppn") / "run"
    out.mkdir()
    (out / "pause").write_text("x")
    proc = subprocess.Popen([PY, "evolve.py", *COMMON, "--gens", "3", "--out", str(out)], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t0 = time.time()
    while time.time() - t0 < 120:
        st = out / "status.json"
        if st.exists() and json.loads(st.read_text())["phase"] == "paused":
            break
        time.sleep(0.2)
    else:
        proc.kill()
        pytest.fail("never paused")
    time.sleep(1.5)
    held = json.loads((out / "status.json").read_text())
    n_events_paused = len(_jsonl(out / "events.jsonl"))
    with open(out / "picks.jsonl", "w") as f:
        for p in PICKS:
            f.write(json.dumps({"id": p, "time": time.time()}) + "\n")
    (out / "pause").unlink()
    stdout, stderr = proc.communicate(timeout=300)
    assert proc.returncode == 0, stderr
    return out, held, n_events_paused, stdout


def test_pause_holds_and_releases(picked_run):
    out, held, n_paused, stdout = picked_run
    assert held["phase"] == "paused" and n_paused == 8  # only gen 0 was judged while paused
    assert "paused" in stdout and "resumed" in stdout
    assert json.loads((out / "status.json").read_text())["phase"] == "done"
    assert len(_jsonl(out / "events.jsonl")) == 24


def test_fitness_with_decoys(picked_run):
    out, *_ = picked_run
    for r in _jsonl(out / "judgments.jsonl"):
        assert set(r["probs"]) == {"a butterfly", "a moth", "a wasp", "a flower"}
        want = {v: r["probs"]["a butterfly"][v] - max(r["probs"]["a moth"][v], r["probs"]["a wasp"][v])
                for v in cppn.VIEW_NAMES}
        assert r["scores"] == pytest.approx(want)
        assert r["fitness"] == pytest.approx(min(want.values()))
        assert (out / r["images"]["thumb"]).exists()
        assert all((out / p).exists() for p in r["images"]["views"].values())
    for name in ["best.png", "lineage.png", "sheet_gen00.png"]:
        assert (out / name).exists()


def test_picks_injected_next_generation(picked_run):
    out, *_ = picked_run
    inj = _jsonl(out / "picks_injected.jsonl")
    assert [(e["gen"], e["ids"]) for e in inj] == [(1, PICKS)]
    rows = list(csv.DictReader(open(out / "generations.csv")))
    assert [int(r["picks"]) for r in rows] == [0, 2, 0]
    g1 = [r for r in _jsonl(out / "judgments.jsonl") if r["gen"] == 1]
    carried = [r for r in g1 if r["elite"] and r["parents"][0] in PICKS]
    assert sorted(r["parents"][0] for r in carried) == PICKS
    children = [r for r in g1 if not r["elite"]]
    n_forced = math.ceil(len(children) / 4)
    for p in PICKS:
        assert sum(p in r["parents"] for r in children) >= n_forced / len(PICKS)
    assert sum(r["from_pick"] for r in children) >= n_forced
    for r in children:
        assert r["pick_parents"] == [p for p in r["parents"] if p in PICKS]
    g2 = [r for r in _jsonl(out / "judgments.jsonl") if r["gen"] == 2]
    assert not any(r["from_pick"] for r in g2)  # injected once only


def test_cppn_resume_reproduces(picked_run, tmp_path):
    out, *_ = picked_run
    part = tmp_path / "part"
    shutil.copytree(out, part)
    shutil.rmtree(part / "gen_02")
    keep = [x for x in (part / "judgments.jsonl").read_text().splitlines() if json.loads(x)["gen"] < 2]
    (part / "judgments.jsonl").write_text("\n".join(keep) + '\n{"gen": 2, "id": "g02_000", "fit')
    rows = (part / "generations.csv").read_text().splitlines()[:3]
    (part / "generations.csv").write_text("\n".join(rows) + "\n")
    r = _run("evolve.py", "--resume", str(part))
    assert r.returncode == 0, r.stderr
    full, res = _jsonl(out / "judgments.jsonl"), _jsonl(part / "judgments.jsonl")
    assert [(a["genome"], a["fitness"], a["parents"]) for a in full] == \
           [(b["genome"], b["fitness"], b["parents"]) for b in res]
    assert len(_jsonl(part / "events.jsonl")) == 24


@pytest.fixture()
def server(picked_run, tmp_path):
    out, *_ = picked_run
    run = tmp_path / "dashrun"
    shutil.copytree(out, run)
    srv = dash.serve(run, 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield run, srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def _req(port, method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=json.dumps(body) if body is not None else None,
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def test_dashboard_api(server):
    run, port = server
    code, data = _req(port, "GET", "/api/status")
    st = json.loads(data)
    assert code == 200 and st["phase"] == "done" and st["picks"] == PICKS and st["injected"] == {p: 1 for p in PICKS}
    code, data = _req(port, "GET", "/api/events?since=0")
    ev = json.loads(data)
    assert len(ev["events"]) == 24 and ev["next"] == 24
    code, data = _req(port, "GET", "/api/events?since=20")
    assert [e["id"] for e in json.loads(data)["events"]] == [f"g02_{i:03d}" for i in range(4, 8)]
    # pick, unpick
    assert _req(port, "POST", "/api/pick", {"id": "g02_003"})[0] == 200
    assert "g02_003" in [p["id"] for p in _jsonl(run / "picks.jsonl")]
    assert _req(port, "POST", "/api/unpick", {"id": "g02_003"})[0] == 200
    assert "g02_003" not in [p["id"] for p in _jsonl(run / "picks.jsonl")]
    code, data = _req(port, "POST", "/api/unpick", {"id": PICKS[0]})
    assert code == 409 and b"injected" in data
    assert _req(port, "POST", "/api/pick", {"id": "g99_999"})[0] == 404
    # pause / resume
    assert _req(port, "POST", "/api/pause", {})[0] == 200 and (run / "pause").exists()
    assert _req(port, "POST", "/api/resume", {})[0] == 200 and not (run / "pause").exists()
    # files: inside yes, outside no
    assert _req(port, "GET", "/run/thumbs/g00_000.jpg")[0] == 200
    for bad in ["/run/../evolve.py", "/run/%2e%2e/%2e%2e/evolve.py", "/run//etc/passwd", "/run/..%2fconfig.json"]:
        assert _req(port, "GET", bad)[0] == 404, bad
    code, data = _req(port, "GET", "/")
    assert code == 200 and b"<title>" in data


def test_dashboard_reads_legacy_boids_run(tmp_path):
    """A run written before status.json / events.jsonl existed still opens, complete."""
    out = tmp_path / "old"
    r = _run("evolve.py", "--domain", "boids", "--judge", "fake", "--pop", "4", "--gens", "2", "--n-birds", "60", "--steps", "40",
             "--out", str(out))
    assert r.returncode == 0, r.stderr
    for name in ["status.json", "events.jsonl"]:
        (out / name).unlink()
    run = dash.Run(out)
    st = run.status()
    assert st["phase"] == "done" and len(st["history"]) == 2
    ev = run.events()
    assert len(ev) == 8 and ev[0]["images"]["thumb"] is None or ev[0]["images"]["thumb"].endswith(".png")
