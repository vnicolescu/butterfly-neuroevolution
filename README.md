<p align="center">
  <img src="docs/readme/hero.png" alt="Neuroevolution: five pictures from one run, from a random blur at generation 0 to a blue butterfly at generation 199." width="100%">
</p>

# Butterfly Neuroevolution

A population of tiny networks paints abstract pictures. A vision model looks at each picture and says how much it resembles a butterfly. The pictures it likes more have more children. After two hundred generations there is a butterfly, and nobody drew it.

Nothing is trained here. No gradient is computed and no image dataset is involved. The only thing that changes is 675 numbers per picture, by mixing two parents and adding a little noise, and the only teacher is a model's opinion.

I built it to watch what a judge model actually rewards. When the judge is the whole fitness function, the population finds whatever the judge will accept, and you can see how wide or how narrow that is.

```bash
python evolve.py
```

That is the whole default: a butterfly, 512 pictures a generation, 200 generations, about 20 minutes on an Apple Silicon laptop.

<p align="center">
  <img src="docs/explainers/5-the-result.png" alt="The best picture of seven generations of one run, from generation 0 to 199, with the score of each." width="100%">
</p>

## How it works

<p align="center">
  <img src="docs/explainers/1-the-loop.png" alt="One generation: 512 candidates, paint each one, a judge scores it, keep the best, breed 508 children. A person can pick a candidate, and an optional second judge audits the top 8." width="100%">
</p>

**The painter.** Each candidate is a small network, a CPPN. It takes the position of a pixel and returns a colour, and it is asked once for every pixel. Evolution changes the network's weights and never touches a pixel.

<p align="center">
  <img src="docs/explainers/2-the-painter.png" alt="The painter: five numbers for a pixel's position go through three layers of 16 units and come out as red, green and blue." width="100%">
</p>

**The score.** The fast judge is SigLIP, a model that compares a picture with words. A picture scores well when it is closer to "a butterfly" than to the closest of eight other things, seen as painted, rotated and zoomed out. The score is the mean of the three.

<p align="center">
  <img src="docs/explainers/3-the-score.png" alt="How a picture is scored: three views of one candidate, each compared with the phrase a butterfly and with the closest other thing; the fitness is the mean of the three contrasts." width="100%">
</p>

**Breeding.** The best 4 are copied unchanged. The top quarter become parents. A child takes each unit's incoming weights from one parent or the other, and then a share of its weights get a small random change. The changes get smaller as the run goes on.

**Your hand in it.** A dashboard shows the run while it happens. You can pause it and pick a candidate you like. A pick joins the parents of the next generation.

```bash
python dash.py --run runs/<your run> --port 8200      # http://127.0.0.1:8200
```

## What the run above shows, and what it does not

The pictures are from one run: seed 0, 512 pictures, 200 generations, 102,400 pictures judged in 20.5 minutes.

- The score rose from -0.040 to 0.054. The scores are small because they are differences between two similarities. A positive score means "a butterfly" beats every other phrase on the list.
- **Most of the gain came early, and then it flattened.** Half of the whole gain was made in the first 10 generations and 90 % of it by generation 53. From there to the end the best score rose by 0.009. The last 100 generations added 0.004, which is 4 % of the gain for half of the computing time. If you stop at generation 60 you have nearly the same butterfly.

<p align="center">
  <img src="docs/explainers/6-the-curve.png" alt="The score of the best picture and of the median picture for all 200 generations. The best rises steeply to generation 53, where 90 percent of the gain is made, and is nearly flat afterwards. The median closes on the best." width="100%">
</p>

- **A second judge agreed.** Every ten generations a much larger model was shown the top 8 and asked "Is this a butterfly? Answer with one word." Its answers were logged and never used for selection. Its mean yes-probability went from 0.14 at the start to 0.92 at generation 100 and 0.97 at the end.

<p align="center">
  <img src="docs/explainers/4-two-judges.png" alt="Two judges: the fast judge scores all 512 every generation; the audit judge checks the top 8 every 10 generations. A chart of the audit judge's mean yes-probability, from 0.14 to 0.97." width="100%">
</p>

- **The judges did not always agree.** The widest gap after the run settled: a picture the fast judge ranked 2nd of 512 got 0.41 from the second judge. In `docs/results/picks_and_disagreements.png` the first nine tiles are my picks and the last three are the three widest disagreements.
- **The population converged early.** By about generation 50 every picture was a flat blue outline on magenta, and the last 150 generations polished that one look. The curve shows it: the median of all 512 pictures closes on the best. Nothing in the loop keeps variety alive. The look is also narrow for a reason: the score rewards whatever is least like a flower, a moth, a face or a gradient.
- **I picked nine candidates by hand during this run.** They came from generations 40 to 79 and were bred into generations 43 to 86. Whether that changed where it ended is not measured. There is no run on the same seed without the picks.
- One run on one seed is one run. I have not repeated it enough to say what is typical.

## Quick start

The default needs a Mac with Apple Silicon, because the painter and the judge run on MLX. Python 3.13.

```bash
git clone https://github.com/vnicolescu/butterfly-neuroevolution.git
cd butterfly-neuroevolution
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python evolve.py --pop 64 --gens 20 --out runs/short      # 20 seconds, to see it move
python evolve.py                                          # the full run
```

The first run downloads the SigLIP model, about 0.4 GB. A run writes `best.png`, `lineage.png` and every score into its folder.

Try another target:

```bash
python evolve.py --target "a cat" --out runs/cat
```

The second judge is optional and off by default, because the model I used for it takes about 20 GB of memory. Add `--audit-judge qwen` to switch it on.

Without Apple Silicon, the older single-judge loop, the CPU painter and the dashboard still run with a stand-in judge (`python evolve.py --judge fake --pop 8 --gens 3`). That shows the machinery and evolves nothing meaningful.

Every option, the files of a run and the dashboard's keys are in [docs/REFERENCE.md](docs/REFERENCE.md). The repository also holds a second domain that shares the loop: the rules of a flock of birds, evolved until a judge calls it a murmuration.

## Tested

- 34 tests pass (`python -m pytest -q`). With MLX blocked, 22 pass and 2 are skipped.
- `python evolve.py` with no arguments reproduces the first generation of the run shown above, to the fourth decimal.
- A short run (64 pictures, 20 generations) took 19 seconds and went from -0.054 to 0.015.
- The dashboard listens on your own machine only. It refuses requests that come from another web page, and it serves no file outside the run's folder.

Not tested: Linux, Windows or an Intel Mac. A first download of the model on a clean machine. The second judge was not run again for this repository, so its numbers are from the recorded run.

## Licence

MIT.
