"""The defaults: no arguments evolve "a butterfly" on the two-tier loop; the dashboard
refuses requests that name another host and POSTs that are not JSON."""
import http.client
import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

import dash  # noqa: E402
import evolve  # noqa: E402
import evolve_fast  # noqa: E402


HAS_MLX = importlib.util.find_spec("mlx") is not None


@pytest.mark.skipif(not HAS_MLX, reason="MLX (Apple Silicon) not installed")
def test_no_arguments_is_a_butterfly_on_the_two_tier_loop(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(evolve_fast, "run", lambda cfg, out, **kw: seen.update(cfg=cfg, out=out))
    monkeypatch.chdir(tmp_path)
    evolve.main([])
    cfg = seen["cfg"]
    assert cfg["domain"] == "cppn" and cfg["judge"] == "siglip" and cfg["target"] == "a butterfly"
    assert cfg["pop"] == 512 and cfg["gens"] == 200 and cfg["audit_judge"] == "none"


def test_without_mlx_the_default_run_says_why(monkeypatch, capsys):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "mlx" else real(name, *a))
    with pytest.raises(SystemExit):
        evolve.main([])
    assert "Apple Silicon" in capsys.readouterr().err


@pytest.mark.skipif(not HAS_MLX, reason="MLX (Apple Silicon) not installed")
def test_fast_judge_does_not_force_offline_mode():
    """A fresh clone must be able to fetch the SigLIP weights on first use."""
    env = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"}
    r = subprocess.run([sys.executable, "-c", "import os, fast_judge; print(os.environ.get('HF_HUB_OFFLINE'))"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "None", r.stderr


def test_boids_still_defaults_to_the_fake_judge(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(evolve, "run", lambda cfg, out, **kw: seen.update(cfg=cfg))
    evolve.main(["--domain", "boids", "--out", str(tmp_path / "r")])
    assert seen["cfg"]["judge"] == "fake" and "domain" not in seen["cfg"]  # the old boids config


def _req(port, method, path, host=None, ctype="application/json", body=b"{}"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.putrequest(method, path, skip_host=host is not None)
    if host is not None:
        c.putheader("Host", host)
    if method == "POST":
        if ctype:
            c.putheader("Content-Type", ctype)
        c.putheader("Content-Length", str(len(body)))
    c.endheaders(body if method == "POST" else None)
    r = c.getresponse()
    r.read()
    c.close()
    return r.status


def test_dashboard_refuses_foreign_host_and_non_json(tmp_path):
    srv = dash.serve(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        assert srv.server_address[0] == "127.0.0.1"
        assert _req(port, "GET", "/api/status") == 200
        assert _req(port, "GET", "/api/status", host=f"localhost:{port}") == 200
        assert _req(port, "GET", "/api/status", host="evil.example.com") == 403
        assert _req(port, "POST", "/api/pause", host="evil.example.com") == 403
        assert _req(port, "POST", "/api/pause", ctype="text/plain") == 415
        assert not (tmp_path / "pause").exists()
        assert _req(port, "POST", "/api/pause") == 200 and (tmp_path / "pause").exists()
        assert _req(port, "POST", "/api/unpick", body=b'{"id": "../x"}') == 404
    finally:
        srv.shutdown()
        srv.server_close()
