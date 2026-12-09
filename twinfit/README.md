# TwinFit

**Calibrate a MuJoCo digital twin of your SO-101 arm from data you already recorded. No robot connection, no GPU, one command.**

Every LeRobot dataset already contains what a simulator needs to learn your arm: the commands that were sent (`action`) and where the arm actually went (`observation.state`). TwinFit replays those commands in MuJoCo, measures joint by joint how far the stock simulated arm drifts from your real one, and tunes the simulated servos until they match. You get back a calibrated MuJoCo model to train in, plus a report on what is physically different about your arm.

```bash
pip install -e twinfit
twinfit lerobot/svla_so101_pickplace --out my_twin/      # any Hugging Face LeRobot dataset id
twinfit path/to/my/local/dataset --out my_twin/           # or a local dataset folder
```

Outputs in `my_twin/`:

| File | What it is |
| --- | --- |
| `so101_calibrated.xml` | MuJoCo model with fitted servo stiffness, damping, torque limits, joint friction and armature |
| `twinfit_params.json` | All fitted values, including what MJCF can't express: command delay, leader/follower bias, calibration offsets |
| `report.html` | Before/after error per joint on held-out episodes, replay plots, and plain-English findings |
| `summary.json` | Machine-readable results |

## Result on real SO-101 recordings

On the 20 real episodes in [`samples/so101_pickplace`](../samples/so101_pickplace) (from `lerobot/svla_so101_pickplace`), fitted on 14 and tested on 6 it never saw:

| Joint | Stock MuJoCo model | Calibrated twin | Reduction |
| --- | --- | --- | --- |
| Shoulder pan | 2.97 | 0.24 | 92% |
| Shoulder lift | 3.54 | 0.55 | 84% |
| Elbow | 3.51 | 0.55 | 84% |
| Wrist flex | 2.22 | 0.39 | 82% |
| Wrist roll | 1.18 | 0.16 | 86% |
| **Mean** | **2.68** | **0.38** | **86%** |

Mean absolute joint-position error in LeRobot's -100..100 units (about 1° per unit on most joints). The fit took 3.7 minutes on a laptop-class CPU.

What it found about this arm:

- **The arm lags its commands by 107 ms.** The stock model assumes zero delay. This alone is most of the gap.
- **The elbow's leader and follower disagree by 2.3 units** (about 2°). The follower settles away from what the leader commands, a calibration mismatch worth fixing before collecting more demonstrations.
- Shoulder-pan friction is far higher than the stock model's, and its servo is softer.

See [`examples/so101_pickplace/report.html`](examples/so101_pickplace/report.html) for the full report.

## TwinFit Studio: fork reality

Reality gives you one timeline. Because the calibrated twin stays locked to the real arm (on held-out episodes, started from any real moment, it stays within about 0.43 units of the real arm for the next 3 seconds, with no drift), you can take any real moment and branch it:

- **As recorded**: replay the real commands from that moment (the trust check)
- **1.5x faster**, **+300 g payload**, **worn servos** (60 ms more lag, 40% softer), **calibration fixed**, **weak power supply**, **shoulder bump**

Each fork starts from the real recorded state and is driven by the real recorded commands, modified by the what-if. The Studio also shows what the real arm never recorded: estimated torque in every joint as a percentage of its limit.

```bash
twinfit lerobot/svla_so101_pickplace --out my_twin/
twinfit-studio lerobot/svla_so101_pickplace --params my_twin/twinfit_params.json --out studio/
cd studio && python -m http.server     # open http://localhost:8000
```

What it showed on the real sample: a 300 g payload barely moves the arm's path (position servos hold it) but lifts shoulder torque from about 62% to 70% of its limit on average; worn servos move the arm 1.3 units away from reality; fixing the elbow calibration changes its path by about 0.9 units.

## Pre-flight: check a run before the real arm moves

SO-101 owners are told to "let servos cool" and keep payloads under "about 500 g at full extension", with no tool that puts numbers on a specific run. Pre-flight drives your calibrated twin with any command sequence (a policy rollout, a teleop recording) and reports:

- **Holding load** per joint: torque needed against gravity as a fraction of the STS3215's rated torque, and the longest stretch above 50% (heat build-up)
- **Payload margin**: how much extra mass the gripper could hold at the worst moment, keeping 20% of torque in reserve
- **Where the servos max out** on fast moves (where the real arm will lag) and any joint-limit contact

```bash
twinfit-preflight lerobot/svla_so101_pickplace --params my_twin/twinfit_params.json --episodes 2 5
```

Sanity check: the twin's worst-case static payload at full extension (0.44 m reach) is 505 g, matching the vendor's ~500 g guidance. On the real sample episodes, peak holding load stays at or under 16% of rated torque and the payload margin never drops below about 820 g.

## Using the calibrated twin

```python
import mujoco
model = mujoco.MjModel.from_xml_path("my_twin/so101_calibrated.xml")

# Command delay and leader/follower bias are not expressible in MJCF; this helper applies them:
from twinfit import CalibratedSO101
arm = CalibratedSO101("my_twin/twinfit_params.json", xml="my_twin/so101_calibrated.xml", fps=30)
arm.reset(first_state)          # joint positions in LeRobot units
q = arm.step(command)           # one control tick; returns simulated positions in LeRobot units
```

Training a policy in the calibrated twin means it learns against the delay and servo behaviour of your real arm instead of an idealised one.

## How it works

1. **Load** `action` and `observation.state` for the five arm joints from a LeRobot v2/v3 dataset (local or Hugging Face). Units (degrees or the default -100..100 range) are detected.
2. **Replay** each episode open-loop in the [MuJoCo Menagerie SO-101 model](twinfit/model/README.md): the simulated servos receive exactly the recorded commands at the dataset's frame rate.
3. **Fit** a global command delay, then for each joint its servo stiffness and damping, torque limit, friction loss, armature, leader/follower bias and (for gravity-loaded joints) a calibration offset, by coordinate-wise Nelder-Mead on the tracking error. Two sweeps.
4. **Validate** on held-out episodes (every third by default) and write the model and report.

## Limits

- Joint positions only; LeRobot datasets have no torque data, so mass and inertia are taken from the stock model.
- The gripper is left out: it closes on objects, which a free-space replay can't model.
- With the default -100..100 units, the mapping assumes each joint's calibrated range spans the model joint's range; the fitted offset and bias absorb most of the difference.
- Built for the SO-101 (and the mechanically similar SO-100). Other arms need their own MJCF.

## Tests

```bash
cd twinfit && pytest tests        # runs the fit and the studio on the real sample data, ~80 s
```

The bundled SO-101 model and meshes are from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0); see `twinfit/model/LICENSE`.
