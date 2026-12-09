# TwinProof prototype

**Don't trust the simulator. Measure how far it can be trusted, for one robot at one site, and turn that into a guarantee.**

TwinProof takes a robot policy and a digital twin of the place it will work, and produces a *Reality Passport*: a lower bound on real-world success, valid at 95% confidence, plus a map of where the simulation can't vouch for the robot, a catalogue of failures, and a monitor that withdraws the passport when the site drifts.

This folder is a working, end-to-end prototype in [MuJoCo](https://mujoco.org) on a deliberately small task, a robot pushing boxes of different weights into a target zone. The "real world" is also simulated, but it has hidden parameters and physics the twin does not model (a different contact model, a slight floor tilt, patchy friction, sensor noise, and a motor that loses force at speed). That way every claim TwinProof makes can be checked against the truth.

See [`results/REPORT.md`](results/REPORT.md) for the latest full run.

## Run it

You need Python 3.10 or newer. It runs on Windows, macOS or Linux, on an ordinary laptop with no GPU.

```bash
cd twinproof
pip install -r requirements.txt
python run_demo.py --quick     # about 1.5 minutes
python run_demo.py             # full run, about 6 minutes on 2 CPU cores
pytest tests                   # 13 fast checks
```

Results land in `results/`: `REPORT.md`, `passport.json` and four figures.

## The six stages

| Stage | What it does | Where |
| --- | --- | --- |
| 1. Capture | The twin holds a *range* of hypotheses about the site (651 combinations of floor friction and drive strength), not one guess | `core.Twin` |
| 2. Probe | Picks the few real test pushes that most reduce doubt about **task success**, not about every parameter | `core.choose_probe` |
| 3. Jurors | Three models predict success: physics engine A, physics engine B (different contact model) and a hybrid (physics plus a correction learned from real logs). Where they disagree, the cell is flagged | `core.ResidualJuror`, `run_demo.py` |
| 4. Attack | Searches the twin for failures and labels each one trusted or flagged | `core.failure_search` |
| 5. Certify | Combines twin predictions over the whole deployment with a few real trials into a finite-sample 95% lower bound (prediction-powered inference with a betting confidence bound) | `core.ppi_lower` |
| 6. Monitor | After deployment, compares every real episode with the twin and raises an alarm on drift (CUSUM) | `core.cusum` |

## Results

Full run (seeded, reproducible). Hidden true success rate: **73.4%**. The developers' generic simulator claimed **92%**.

| Stage | Question | Result |
| --- | --- | --- |
| 2. Probe | After 3 real pushes, how wrong is the predicted success rate? | task-focused 10.6 pts off, parameter-focused 13.3, random 12.2 (30 repeats) |
| 3. Jurors | Does juror disagreement point at where the twin is wrong? | yes: correlation 0.88; twin error 0.02 in trusted cells vs 0.60 in flagged ones |
| 4. Attack | Do failures found in the twin happen for real? | 83% of the time in trusted cells, 58% in flagged ones |
| 5. Certify | Real-only trials needed to match the twin's guarantee | 40 → 50, 80 → 125, 160 → 262, 320 → 559 (about 1.25–1.75× fewer with the twin) |
| 5. Certify | Do the bounds really hold 95% of the time? | yes for the betting bound (95–100%); the textbook normal approximation held only 87% at 20 trials |
| 6. Monitor | Does the shadow twin catch a floor change? | drift starts day 20, alarm on day 23, success drops below the bound on day 31; 1 false alarm in 20 no-drift runs |

![trust map](results/trust_map.png)
![certificate](results/certificate.png)
![drift](results/drift.png)

The issued passport: **real success is at least 64.7% with 95% confidence** (truth 73.4%), from 43 real trials. On this particular draw, the same 40 certification trials without the twin happened to give a slightly higher bound (66.8%). The twin helps on average, not on every draw.

## What this prototype taught us

1. **Calibration can make a twin confidently wrong.** Reality's motor loses force at speed; the twin can't express that, so fitting its two parameters to real pushes bent them (identified friction 0.57 against a true 0.34) and the twin predicted 82% success against a true 73%. More probing does not fix a model-form gap.
2. **Juror disagreement is a useful gap detector, but only with a juror that has seen real data.** Two physics engines agree with each other even where both are wrong. The hybrid juror (physics plus a correction learned from 40 real logs) is what exposed the light-box and heavy-box failures.
3. **Valid guarantees cost real trials.** With 20 trials no method certified much: about 55% against a true 73%. The twin's value grows with trial count, saving about 40% of trials at 160 or more.
4. **Picking trials where the twin is unsure did not beat random picking** under a finite-sample bound. Importance weights widen the range the bound must allow for. This was a pitch idea; the data says no, for now.
5. **The textbook statistics are not safe at small sample sizes.** The normal-approximation bound looked tighter but held only 87% of the time at 20 trials, against a promised 95%.

## Using it with a real robot

Everything that touches "reality" goes through `core.RealRobot.run(conditions)`, which returns the measured final box position for each trial. Replace that method with code that drives your robot and reads your sensor, and replace `sim.py` with a scene that matches your task. The statistics, trust map and monitor do not change.

## Files

| File | Contents |
| --- | --- |
| `sim.py` | MuJoCo scene, the policy under test, the deployment distribution |
| `core.py` | The six stages |
| `run_demo.py` | Runs everything, checks it against the hidden truth, writes the report |
| `tests/test_twinproof.py` | Unit tests for the scene and the statistics |

## References

- Waudby-Smith & Ramdas, [Estimating means of bounded random variables by betting](https://arxiv.org/abs/2010.09686) (betting confidence bounds)
- Angelopoulos et al., [Prediction-powered inference](https://arxiv.org/abs/2301.09633)
- [Prediction-powered inference for robot policy evaluation](https://arxiv.org/html/2510.04354v1)
- Memmel et al., [ASID: Active Exploration for System Identification](https://arxiv.org/abs/2404.12308v2)
- Li et al., [SIMPLER: Evaluating Real-World Robot Manipulation Policies in Simulation](https://simpler-env.github.io)
