"""python clip.py <run_dir>: re-simulate the run's best candidate and write best.mp4 + best_params.json."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import boids
import render

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FPS, SECONDS, SIZE = 30, 10, 720
ORBIT_DEG = 120.0  # total camera orbit over the clip


def best_record(run_dir: Path) -> dict:
    best = None
    for line in (run_dir / "judgments.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if best is None or rec["fitness"] > best["fitness"]:
            best = rec
    if best is None:
        raise SystemExit(f"no judgments in {run_dir}")
    return best


def make_clip(run_dir: Path, size: int = SIZE, seconds: float = SECONDS) -> Path:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    rec = best_record(run_dir)
    n_frames = int(FPS * seconds)
    # Same seed; the random stream does not depend on run length, so this is the
    # judged flight, recorded every step. Play the stretch that ends where the
    # judged run ended (or the first n_frames steps if the run was shorter).
    total = max(cfg["steps"], n_frames)
    pos, vel = boids.simulate(rec["params"], cfg["n_birds"], total, rec["sim_seed"], record_every=1)
    end = cfg["steps"] if cfg["steps"] >= n_frames else n_frames
    frames = range(end - n_frames + 1, end + 1)

    out = run_dir / "best.mp4"
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{size}x{size}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "20", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i, f in enumerate(frames):
        az = ORBIT_DEG * i / max(1, n_frames - 1)
        img = render.render(pos[f], vel[f], azimuth_deg=az, size=size)
        proc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")

    info = {k: rec[k] for k in ["id", "gen", "fitness", "scores", "sim_seed", "genome", "params"]}
    info.update(n_birds=cfg["n_birds"], steps=cfg["steps"], judge=cfg["judge"],
                clip={"fps": FPS, "seconds": seconds, "size": size, "orbit_deg": ORBIT_DEG,
                      "sim_steps": [frames.start, frames.stop - 1]})
    (run_dir / "best_params.json").write_text(json.dumps(info, indent=2))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(make_clip(Path(sys.argv[1])))
