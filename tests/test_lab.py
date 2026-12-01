import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import boids  # noqa: E402
import render  # noqa: E402
from controls import control_images  # noqa: E402
from judge import FakeJudge  # noqa: E402

FFPROBE = shutil.which("ffprobe") or "ffprobe"
NORMAL = boids.decode(np.array([0.60, 0.75, 0.40, 0.28, 0.60, 0.55, 0.30, 0.60]))


def test_decode_ranges():
    lo, hi = boids.decode(np.zeros(8)), boids.decode(np.ones(8))
    for name, a, b, _ in boids.PARAMS:
        assert lo[name] == pytest.approx(a) and hi[name] == pytest.approx(b)
    assert isinstance(boids.decode(np.full(8, 0.3))["k_neighbors"], int)


def test_determinism():
    a = boids.simulate(NORMAL, 200, 80, seed=5)
    b = boids.simulate(NORMAL, 200, 80, seed=5)
    c = boids.simulate(NORMAL, 200, 80, seed=6)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])


def test_longer_run_extends_shorter():
    short = boids.simulate(NORMAL, 100, 40, seed=2, record_every=1)
    long = boids.simulate(NORMAL, 100, 60, seed=2, record_every=1)
    assert np.array_equal(short[0], long[0][:41])


def test_no_nan_across_random_genomes():
    rng = np.random.default_rng(0)
    genomes = [rng.random(8) for _ in range(48)] + [np.zeros(8), np.ones(8)]
    for i, g in enumerate(genomes):
        pos, vel = boids.simulate(boids.decode(g), 150, 120, seed=i)
        assert np.isfinite(pos).all() and np.isfinite(vel).all(), boids.decode(g)
        sp = np.linalg.norm(vel, axis=-1)
        assert sp.max() < 10.0


def _dark_fraction(img):
    a = np.asarray(img.convert("L"))[: int(img.size[1] * 0.94)]
    return float((a < 45).mean())


def test_render_size_and_not_blank():
    pos, vel = boids.simulate(NORMAL, 500, 200, seed=1)
    img = render.render(pos[-1], vel[-1])
    assert img.size == (448, 448) and img.mode == "RGB"
    assert _dark_fraction(img) > 0.001
    empty = render.render(np.zeros((0, 3)), np.zeros((0, 3)))
    assert _dark_fraction(empty) == 0.0
    assert render.render(pos[-1], vel[-1], size=200, crop=(0.5, 0.5, 0.6)).size == (200, 200)


def test_three_views_differ():
    sim = boids.simulate(NORMAL, 300, 200, seed=4)
    views, ref = render.three_views(sim, seed=4)
    assert len(views) == 3
    arrs = [np.asarray(im, dtype=np.int16) for im in [ref] + views]
    for i in range(4):
        for j in range(i + 1, 4):
            assert np.abs(arrs[i] - arrs[j]).mean() > 0.05, (i, j)
    plan = render.view_plan(len(sim[0]), 4)
    assert plan["moment_frame"] > plan["ref_frame"] and 90 <= plan["rotation_az"] <= 270


def test_fake_judge_and_controls():
    ctrl = control_images(size=224)
    assert len(ctrl) >= 8 and len({label for label, _ in ctrl}) == len(ctrl)
    scores = FakeJudge().score([im for _, im in ctrl])
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert dict(zip([label for label, _ in ctrl], scores))["empty_sky"] == 0.0


def _run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=600)


@pytest.fixture(scope="module")
def dry_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("run") / "dry"
    common = ["--domain", "boids", "--judge", "fake", "--pop", "8", "--n-birds", "150", "--steps", "120",
              "--sheet-every", "2", "--seed", "3"]
    r = _run("evolve.py", *common, "--gens", "3", "--out", str(out))
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("gen ") == 3
    return out, common


def test_dry_run_logs(dry_run):
    out, _ = dry_run
    for name in ["config.json", "judgments.jsonl", "generations.csv", "sheet_gen00.png", "sheet_gen02.png"]:
        assert (out / name).exists(), name
    recs = [json.loads(line) for line in (out / "judgments.jsonl").read_text().splitlines()]
    assert len(recs) == 24
    for r in recs:
        assert set(r["scores"]) == {"moment", "rotation", "crop"}
        assert r["fitness"] == min(r["scores"].values())
        assert {"gen", "id", "genome", "params", "sim_seed", "t_sim", "t_render", "t_judge"} <= set(r)
    assert sum(r["elite"] for r in recs if r["gen"] == 1) == 2
    rows = list(csv.DictReader(open(out / "generations.csv")))
    assert [int(r["gen"]) for r in rows] == [0, 1, 2]
    for g in range(3):
        assert len(list((out / f"gen_{g:02d}").glob("rank*_*.png"))) == 20
    sheet = Image.open(out / "sheet_gen02.png")
    assert sheet.width > 4 * 200


def test_resume_matches_uninterrupted(dry_run, tmp_path):
    out, common = dry_run
    # Crash the 3-generation run during generation 2: keep gens 0-1 plus a torn line.
    # Resuming must reproduce the uninterrupted run exactly.
    import shutil
    part = tmp_path / "part"
    shutil.copytree(out, part)
    shutil.rmtree(part / "gen_02")
    (part / "sheet_gen02.png").unlink()
    keep = [x for x in (part / "judgments.jsonl").read_text().splitlines() if json.loads(x)["gen"] < 2]
    (part / "judgments.jsonl").write_text("\n".join(keep) + '\n{"gen": 2, "id": "g02_000", "fitn')
    rows = (part / "generations.csv").read_text().splitlines()[:3]
    (part / "generations.csv").write_text("\n".join(rows) + "\n")
    r = _run("evolve.py", "--resume", str(part))
    assert r.returncode == 0, r.stderr
    assert "resuming" in r.stdout and r.stdout.count("gen ") == 1
    full = [json.loads(x) for x in (out / "judgments.jsonl").read_text().splitlines()]
    res = [json.loads(x) for x in (part / "judgments.jsonl").read_text().splitlines()]
    assert len(res) == 24
    assert [(a["genome"], a["sim_seed"], a["fitness"]) for a in full] == \
           [(b["genome"], b["sim_seed"], b["fitness"]) for b in res]
    assert (part / "sheet_gen02.png").exists()


def test_clip(dry_run):
    out, _ = dry_run
    r = _run("clip.py", str(out))
    assert r.returncode == 0, r.stderr
    probe = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_frames",
                            "-show_entries", "stream=codec_name,width,height,pix_fmt,nb_read_frames",
                            "-of", "json", str(out / "best.mp4")], capture_output=True, text=True)
    assert probe.returncode == 0, probe.stderr
    s = json.loads(probe.stdout)["streams"][0]
    assert s["codec_name"] == "h264" and s["pix_fmt"] == "yuv420p"
    assert s["width"] == 720 and int(s["nb_read_frames"]) == 300
    best = json.loads((out / "best_params.json").read_text())
    recs = [json.loads(x) for x in (out / "judgments.jsonl").read_text().splitlines()]
    assert best["fitness"] == max(r["fitness"] for r in recs)
