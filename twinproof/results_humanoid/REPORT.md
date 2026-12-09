# TwinProof demo: Reality Passport (walking humanoid)

**Real success rate is at least 41.5% with 95% confidence (point estimate 45.2%).** Real trials used: 43 (3 installation probes + 40 certification trials). The same 40 trials without the twin give a bound of 43.3%. Hidden true success: 50.7%. The developers' generic simulator claimed 64.0%.

A walking humanoid (hips, knees, ankles, shoulders, elbows) walks up to a crate and pushes it into a target zone. A safety gantry stops it tipping over but gives no forward help. Everything here is simulated, including the "real world". It has hidden parameters, a different contact model, a 0.5° floor slope, patchy friction, sensor noise, and dusty soles that grip less than the twin assumes. The twins model none of those. That lets every claim be checked against the truth.

## Results at a glance

| Stage | What we checked | Result |
| --- | --- | --- |
| 2. Probe | Width of predicted-success range after 3 real pushes (smaller is better) | task-focused 14%, parameter-focused 19%, random 18% |
| 2. Probe | Error of that prediction vs truth (percentage points) | task-focused 6.7, parameter-focused 3.5, random 4.2 |
| 3. Jurors | Does juror disagreement point at twin error? | correlation 0.24; error 0.03 in trusted cells vs 0.23 in flagged |
| 4. Attack | Do twin-found failures happen for real? | 90% in trusted cells, 95% in flagged |
| 5. Certify | Real-only trials needed to match the twin's bound | 20 → 18, 40 → 46, 80 → 90, 160 → 200, 320 → 393 |
| 6. Monitor | Drift alarm (drift starts day 20) | day 24; false alarms 0/3 in no-drift runs |

## 1–2. Capture and probe

The twin starts with 66 hypotheses about crate friction and drive strength. Three real pushes, chosen to reduce doubt about *task success*, narrowed the predicted success range from 65% wide to 14% (averaged over 30 repeats). Identified friction 0.14 ± 0.01 (true 0.13) and drive 0.99 ± 0.16 (true 0.9).

Here the calibrated physics twin lands close to the truth (53% predicted, 51% real): the unmodelled effects mostly cancel out on average, though not case by case.

![probing](probing.png)

## 3. Trust map

Three jurors: physics engine A, physics engine B (different contact and integration model), and a hybrid (physics plus a Gaussian-process correction learned from 40 logged real episodes, all loads, from the robot's usual starting spots). They agree on 15 of 24 cells. Where they agree, the physics twin's error against the truth is 0.03. Where they disagree, it is 0.23.

![trust map](trust_map.png)

## 4. Failure catalogue

10 distinct failures found in the twin. Each was rerun 10 times in reality.

| Box start (m) | Load (kg) | Twin misses zone by (m) | Trusted | Real failure rate |
| --- | --- | --- | --- | --- |
| 1.292 | 60.0 | 0.496 | yes | 100% |
| 1.292 | 55.4 | 0.457 | no | 100% |
| 1.289 | 48.94 | 0.394 | yes | 100% |
| 1.356 | 59.71 | 0.324 | yes | 100% |
| 1.252 | 20.0 | 0.309 | yes | 100% |
| 1.289 | 43.93 | 0.299 | no | 100% |
| 1.354 | 54.38 | 0.255 | no | 100% |
| 1.365 | 20.24 | 0.174 | yes | 100% |
| 1.378 | 24.9 | 0.155 | no | 80% |
| 1.254 | 24.75 | 0.155 | yes | 40% |

## 5. Certificate

The hybrid juror predicts 57% success over the deployment pool (truth 51%); the physics twin alone predicts 53%. Real trials then correct whatever bias is left (prediction-powered inference). The bound comes from a betting confidence bound, which is valid for any number of trials.

The table shows the average one-sided 95% lower bound and how often it really held (coverage, should be at least 95%), over 300 simulated certification runs per row. The normal-approximation column is the textbook shortcut: it gives higher numbers but can fall below 95% coverage, so TwinProof does not use it.

| Real trials | Real only (exact) | Twin + random, normal approx. | Twin + random, betting bound | Twin + sentinel, betting bound |
| --- | --- | --- | --- | --- |
| 20 | 30.6% (cov 98%) | 36.6% (cov 94%) | 30.1% (cov 98%) | 26.3% (cov 100%) |
| 40 | 37.6% (cov 94%) | 41.6% (cov 93%) | 37.9% (cov 97%) | 34.9% (cov 99%) |
| 80 | 40.8% (cov 97%) | 43.8% (cov 97%) | 41.6% (cov 98%) | 40.6% (cov 98%) |
| 160 | 44.0% (cov 94%) | 46.1% (cov 93%) | 44.6% (cov 97%) | 44.0% (cov 98%) |
| 320 | 45.9% (cov 98%) | 47.2% (cov 96%) | 46.4% (cov 97%) | 46.4% (cov 93%) |

Sampling trials where the twin is unsure (sentinel) did not beat random sampling under a valid bound here: its importance weights widen the range the bound must allow for.

![certificate](certificate.png)

## 6. Shadow-mode drift

From day 20 the floor gets polished (friction falls 2.5% a day, down to 65%). Every real episode is compared with the twin's prediction. The drift alarm fired on day 24. The real success rate first fell below the certified bound on day 20. In 3 runs with no drift, the alarm fired 0 times.

![drift](drift.png)

## Limits of this demo

- One task, rigid objects, two uncertain parameters. Real sites have many more.
- Coverage is checked against one hidden world. A real deployment should check it on held-out sites.
- Juror B is a second MuJoCo contact model, not a separate engine. The hybrid juror is a Gaussian process, not a video world model.
- The trust threshold (spread 0.25) and the drift alarm threshold were set by hand.
