# robot-data-quality

Find the robot demonstrations that make your robot worse, before you train on them.

`quality_check.py` scores every episode in a [LeRobot](https://github.com/huggingface/lerobot)-format dataset and gives it a verdict, **keep / review / reject**, with the reasons. It also says what to trim. In a controlled experiment, training on the filtered data raised robot task success from **20% to 35%** while using 37% fewer demos.

![Filtering bad demos raised robot success from 20% to 35%](results/e2_filtering_result.svg)

## Quick start

```bash
pip install -r requirements.txt

# check any LeRobot-format dataset
python quality_check.py path/to/dataset --report report.html

# or download a public one first
pip install huggingface_hub
huggingface-cli download lerobot/pusht --repo-type dataset --local-dir pusht
python quality_check.py pusht --report pusht_report.html
```

Open the `.html` report in a browser: worst episodes first, each with its action trace and reasons. Scores are also saved to `quality_scores.csv`.

```bash
# write a cleaned copy: kept episodes only, dead time after success trimmed
python quality_check.py path/to/dataset --export path/to/clean --json summary.json
```

## Real robot data

`real_data_check.py` downloads public LeRobot datasets (tables only, no videos), checks each one, and writes a comparison to [`results/real/SUMMARY.md`](results/real/SUMMARY.md). A GitHub Actions job reruns it whenever the checker or [`datasets.txt`](datasets.txt) changes, so every improvement is tested on real SO-100 and ALOHA data, not just simulation.

**Latest run** (7 datasets, 514 episodes):

| Dataset | Episodes | Keep | Review | Reject | What it found |
|---|---|---|---|---|---|
| svla_so100_stacking (real SO-100) | 56 | 48 | 3 | 5 | 3 aborted recordings (1 to 28 frames), 2 episodes idle the whole time |
| svla_so100_sorting (real SO-100) | 52 | 49 | 1 | 2 | 1 aborted recording, 1 episode idle 10 of 11 seconds |
| svla_so100_pickplace (real SO-100) | 50 | 49 | 1 | 0 | 1 unusually long episode |
| aloha_static_coffee (real ALOHA) | 50 | 50 | 0 | 0 | nothing |
| pusht (sim, human) | 206 | 201 | 5 | 0 | success labels never set (dataset warning); 5 shaky episodes |
| aloha_sim_insertion_human | 50 | 50 | 0 | 0 | nothing |
| aloha_sim_transfer_cube_human | 50 | 50 | 0 | 0 | nothing |

The first real run exposed three false alarms or misses, now fixed and covered by tests: a success column that is never true rejected all 206 PushT demos; joints in different units (the ALOHA gripper) broke the tracking check; and aborted or all-idle SO-100 recordings were only marked "review". The verdicts above still need checking against the videos.

## What it checks

| Check | Catches | Verdict |
|---|---|---|
| Outcome | Episodes where the task failed (needs `next.success`) | reject |
| Frame drops | Gaps in timestamps: the logger lost data | review above 2%, reject above 10% |
| Shaky actions | High-frequency jitter in the commands while the task is in progress | review |
| Idle time | Long pauses before the task is done | review |
| Length | Active time far longer than the rest of the dataset | review |
| Dead time | Recording that continues after success | a "trim" fix, not a flag |
| Frozen sensor | The robot's measured state stops changing while commands keep moving (stuck or disconnected sensor) | review |
| Robot not following commands | Measured joint positions stray far from the commanded ones (stall, collision, bad calibration); position-controlled arms only | review |

Limits for shakiness, idle time and length come from each dataset's own median and spread, so it works on any robot without tuning.

The dataset needs `meta/info.json` and `data/**/*.parquet` with `episode_index` and `action` columns. One file per episode and many episodes per file both work.

## Experiment E2: does filtering help?

150 simulated PushT demos: 100 from good operators, 50 from jittery, hesitant, lost or laggy ones. The same behaviour-cloning policy with action chunking was trained 3 times on each dataset and tested on 50 starting positions it never saw.

| Training data | Demos | Success (150 trials) | 95% range |
|---|---|---|---|
| Mixed (as received) | 150 | 20% | 14 to 27% |
| Filtered (after the checker) | 94 | 35% | 28 to 43% |
| Clean (good operators only) | 100 | 31% | 24 to 39% |

Filtered vs mixed: p = 0.004. Adding one bad type at a time showed **hesitant (18%) and lost (15%) demos hurt; jittery (30%) and laggy (33%) did no measurable harm** to this policy (good-only baseline 29%, 100 trials each). Raw trials and summaries are in [`results/`](results/).

Reproduce (about 20 minutes on a laptop CPU, needs `pip install torch`):

```bash
python record_demos.py e2/mixed --good 100 --jittery 15 --hesitant 15 --lost 10 --laggy 10 --seed-offset 2000 --no-video
python quality_check.py e2/mixed --report e2/mixed_report.html --csv e2/mixed_scores.csv
python make_splits.py e2/mixed e2/mixed_scores.csv e2/splits.json
python e2_train_eval.py e2/mixed e2/splits.json --seeds 3 --episodes 50
```

## Files

| File | What it does |
|---|---|
| `quality_check.py` | The checker: per-episode scores, verdicts, HTML report |
| `record_demos.py` | Records simulated demos from five operator styles, with hidden ground truth |
| `make_splits.py` | Builds the clean / mixed / filtered training sets |
| `e2_train_eval.py` | Trains and tests policies on each training set |
| `real_data_check.py` | Downloads public datasets and checks them all; `datasets.txt` is the list |
| `tests/` | Planted-problem tests for every check, plus simulator and training smoke tests |

Run the tests with `pytest`. They also run on every push via GitHub Actions.

## Known limitations

- The shakiness measure can mistake very fast, curvy motion for shake.
- It flags jittery demos that E2 showed are harmless for this policy, so it currently throws away some useful data. What counts as harmful depends on the model; measuring each demo's real effect on the robot (influence-based curation, e.g. [CUPID](https://arxiv.org/abs/2506.19121)) is the next step.
- Datasets without a usable `next.success` column can't be checked for outcome (true of all 7 public datasets tested).
- The tracking check can't separate joints that share units but not scale: on `aloha_sim_transfer_cube_human` it includes the gripper, so every episode reads about 34% and the check has no power there.
- Verdicts on real data are not yet confirmed by watching the episode videos.

## Roadmap

1. Run on real public LeRobot datasets and on our own SO-101 recordings.
2. Add checks: frozen camera, gripper events with no effect, joint limits.
3. Influence-based scoring that measures each demo's effect on the trained policy.
