# Reference: options, files and the dashboard

Two domains on one loop (`evolve.py`). The judge is a vision model read as a yes-probability (`qwen_judge.py`; `judge.py` holds the cheap `FakeJudge` for tests). Each candidate gets three views, and its fitness is the score of the worst one. Every probability is logged.

## Domain 1: murmuration on demand (boids)
Evolve the eight rule parameters of a 3D boids flock (`boids.py`, NumPy) until the judge says "starling murmuration". The views are a later moment, a rotated camera and a crop, all rendered by a fixed camera (`render.py`).

- Calibrate: `python controls.py --out runs/controls`
- Dry run: `python evolve.py --domain boids --judge fake --pop 8 --gens 3 --out runs/dry`
- Real run: `python evolve.py --domain boids --judge qwen --pop 24 --gens 20 --seed 0`
- Clip of the best: `python clip.py runs/<dir>` -> `best.mp4`, `best_params.json`

## Domain 2: fool the judge (cppn)
Abstract images painted from pixel coordinates (`cppn.py`, the Picbreeder idea). Inputs are x, y, r, |x| and a bias. They pass through three hidden layers of 16 units, each with an activation (tanh, sin, gauss, abs or sigmoid) fixed by the seed, and come out as RGB. The genome is the 675 weights. A 448 px image takes about 30 ms. Random genomes are sparse (25 % non-zero): sparse genomes give shapes (blobs, stripes, rings, symmetric forms), dense ones give mush. `python cppn.py runs/look/grid.png 1` draws 24 of them.
The views are a rotation (seeded, ±20-40°), a zoom out to 75 % with a seeded shift, and a left-right mirror zoomed in to 85 %. All three are made by moving the input coordinates, so nothing is resampled.

```
python evolve.py --domain cppn --judge qwen --pop 32 --gens 20 --seed 0 \
  --target "a butterfly" --decoy "a moth" --also "a flower" --out runs/butterfly-1
```
- Every question is `Is this {thing}? Answer with one word: Yes or No.`
- Fitness is the lowest over the views of p(target) minus the largest p(decoy). `--decoy` and `--also` can be repeated. An `--also` question is logged but never counts toward fitness.
- At the end the run writes `best.png` (1024 px), `lineage.png` (the best of each generation) and `best.json`.

### The two-tier loop (fast judge + audit), the default for cppn now
`python evolve.py` with no arguments runs it on "a butterfly" (`--pop 512 --gens 200`, no audit judge). With the audit:
```
python evolve.py --domain cppn --judge siglip --target "a butterfly" --seed 0 \
  --audit-judge qwen --audit-every 10 --audit-top 8 --out runs/butterfly-fast-1
```
- **Fitness (tier 1)**: SigLIP 2 base (`fast_judge.py`, 0.4 GB) scores every candidate. It looks at three pictures: the reference, a rotation and a zoom-out. On each one, contrast = cos("a butterfly") − the largest cosine among the `--contrast` phrases (repeatable; the default is eight: a flower, a teapot, a moth, a bird, a face, an abstract pattern, a colourful gradient, a blurry image). **Fitness = the mean of the three contrasts**, so one bad view cannot bury a candidate.
- **Painter**: `cppn_mlx.py` paints whole batches on the GPU (two Metal kernels). It paints at 448 px and reduces the image to 224 px exactly the way SigLIP's own preprocessing does (PIL bilinear, then /255, −0.5, /0.5), so no PIL runs in the hot path. Its pictures match `cppn.paint` to within 1 level in a few pixels per image. The tensors match the stock processor to within 1 level, and the cosines match `generate(..., images=[PIL])` to within 5e-5.
- **Audit (tier 2)**: every `--audit-every` generations, and at the last one, the audit judge asks Qwen "Is this a butterfly? Answer with one word: Yes or No." about the `--audit-top` references, re-painted at 448 px. The answers go to `audits.jsonl` (candidate, fast score, fast rank, audit score). They are logged only and never used in fitness.
- Defaults: `--pop 512 --gens 200`, 4 elites, batches of 64 candidates. Speed is about 90 candidates/s end to end (SigLIP is the bottleneck at about 330 images/s, 3 images per candidate). A 512 × 200 run takes about 20 minutes plus the audits.
- `--pause-every N` writes the pause file after every Nth generation. The loop holds before breeding, so picks made during the pause join the next generation.
- Files: `gens/gNNN.jsonl` (every candidate's scores and parents) and `gens/gNNN.npy` (all genomes as float32, so anything can be re-painted). Images in `thumbs/` and `views/` exist only for the top 40 of each generation, the audited candidates and the picks. `events.jsonl` gets one event per generation, carrying its top 40, and one per audit.
- `--resume` and seeds work as before. The same seed and picks give the same run with or without the audit.

## Watching and steering a run: the dashboard
```
python dash.py --run runs/butterfly-1 --port 8200     # then open http://127.0.0.1:8200/
```
Start it before the run or during it; a finished run opens complete. It uses only the standard library, binds 127.0.0.1 and makes no external requests.
- **Wall**: candidates appear as they are judged; the one being judged is outlined. Tabs switch generation (`live` follows the current one). Sort by arrival or by fitness.
- **Click a tile** to see the reference, the three views, every probability per view (the row that set the fitness is marked ◂) and the parents.
- **Pick** (`p`): the candidate joins the parent pool at the start of the next generation and is carried over once as an elite. Together the picks parent at least a quarter of the children. A pick that has already been injected cannot be undone. A tile with the PICK badge is a pick; a dot means a direct child of one.
- **Pause** (space): the old loop stops at the end of the current generation; the two-tier loop stops between batches (under a second). The button reads "Pausing…" until the run reports it has stopped, then "Resume".
- **Two-tier runs**: the wall shows the top 40 of a generation in fitness order. Use the slider, or `[` and `]`, to change generation. "live" follows the newest generation. Hovering the wall, selecting a tile, scrubbing or clicking the curve holds the wall until "live" is pressed again (`l`); while held, the button reads "live +N", N being the number of newer generations. A `Q0.24` on a tile is the audit judge's score. The small chart under the curve shows the audit scores (the ring marks the fast judge's #1). The detail panel shows each view's contrast and cosine, plus the reference's cosine against every phrase (the closest rival phrase is in red).
- Keys: arrows move the selection, `p` picks or unpicks, space pauses or resumes. Deep link: `?gen=3&sel=g003_007&sort=fit`.
- Watching a fake run: add `--slow 0.5` (seconds of sleep per candidate).

## Files in a run
`config.json`, `judgments.jsonl` (everything, genomes included), `generations.csv` (with `picks` injected per generation), `gen_XX/` (full-size top five), `sheet_genXX.png`. Live files: `status.json`, `events.jsonl`, `thumbs/` and `views/` (small JPEGs of every candidate). Steering files: `picks.jsonl`, `picks_injected.jsonl`, `pause`.

- Resume after a crash: `python evolve.py --resume runs/<dir>`. It repeats the run exactly, given the same picks. Passing `--gens` extends the run but changes the mutation schedule.
- Tests: `python -m pytest -q` (Python is `.venv/bin/python`).
