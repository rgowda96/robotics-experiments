# TwinProof demo: Reality Passport

**Real success rate is at least 64.7% with 95% confidence (point estimate 71.7%).** Real trials used: 43 (3 installation probes + 40 certification trials). The same 40 trials without the twin give a bound of 66.8%. Hidden true success: 73.4%. The developers' generic simulator claimed 92.0%.

Everything here is simulated, including the "real world". It has hidden parameters, a different contact model, a 0.4° floor tilt, patchy friction, sensor noise, and a motor that loses force at speed. The twins model none of those. That lets every claim be checked against the truth.

## Results at a glance

| Stage | What we checked | Result |
| --- | --- | --- |
| 2. Probe | Width of predicted-success range after 3 real pushes (smaller is better) | task-focused 6%, parameter-focused 7%, random 11% |
| 2. Probe | Error of that prediction vs truth (percentage points) | task-focused 10.6, parameter-focused 13.3, random 12.2 |
| 3. Jurors | Does juror disagreement point at twin error? | correlation 0.88; error 0.02 in trusted cells vs 0.60 in flagged |
| 4. Attack | Do twin-found failures happen for real? | 83% in trusted cells, 58% in flagged |
| 5. Certify | Real-only trials needed to match the twin's bound | 20 → 23, 40 → 50, 80 → 125, 160 → 262, 320 → 559 |
| 6. Monitor | Drift alarm (drift starts day 20) | day 23; false alarms 1/20 in no-drift runs |

## 1–2. Capture and probe

The twin starts with 651 hypotheses about floor friction and drive strength. Three real pushes, chosen to reduce doubt about *task success*, narrowed the predicted success range from 57% wide to 6% (averaged over 30 repeats). Identified friction 0.57 ± 0.07 (true 0.34) and drive 0.96 ± 0.13 (true 0.88).

**Main lesson:** every strategy ends up confidently wrong. Reality's motor droop cannot be expressed by the twin's two parameters, so calibration bends them to fit and the physics twin predicts 82% success against a true 73%. Calibration alone cannot close a model-form gap, which is why stages 3 and 5 exist.

![probing](probing.png)

## 3. Trust map

Three jurors: physics engine A, physics engine B (different contact and integration model), and a hybrid (physics plus a Gaussian-process correction learned from 40 logged real episodes, all loads, box start up to 0.22 m). They agree on 36 of 54 cells. Where they agree, the physics twin's error against the truth is 0.02. Where they disagree, it is 0.60.

![trust map](trust_map.png)

## 4. Failure catalogue

10 distinct failures found in the twin. Each was rerun 10 times in reality.

| Box start (m) | Load (kg) | Twin misses zone by (m) | Trusted | Real failure rate |
| --- | --- | --- | --- | --- |
| 0.12 | 2.0 | 0.238 | yes | 90% |
| 0.156 | 2.0 | 0.212 | yes | 70% |
| 0.195 | 2.0 | 0.193 | yes | 100% |
| 0.227 | 1.99 | 0.166 | yes | 90% |
| 0.265 | 2.0 | 0.133 | yes | 100% |
| 0.296 | 2.0 | 0.119 | no | 60% |
| 0.134 | 1.84 | 0.073 | no | 50% |
| 0.257 | 1.83 | 0.056 | yes | 50% |
| 0.209 | 1.84 | 0.041 | no | 60% |
| 0.169 | 1.84 | 0.033 | no | 60% |

## 5. Certificate

The hybrid juror predicts 75% success over the deployment pool (truth 73%); the physics twin alone predicts 82%. Real trials then correct whatever bias is left (prediction-powered inference). The bound comes from a betting confidence bound, which is valid for any number of trials.

The table shows the average one-sided 95% lower bound and how often it really held (coverage, should be at least 95%), over 1,000 simulated certification runs per row. The normal-approximation column is the textbook shortcut: it gives higher numbers but can fall below 95% coverage, so TwinProof does not use it.

| Real trials | Real only (exact) | Twin + random, normal approx. | Twin + random, betting bound | Twin + sentinel, betting bound |
| --- | --- | --- | --- | --- |
| 20 | 53.3% (cov 98%) | 63.4% (cov 87%) | 54.7% (cov 100%) | 50.5% (cov 100%) |
| 40 | 59.9% (cov 96%) | 66.2% (cov 91%) | 61.4% (cov 98%) | 60.6% (cov 100%) |
| 80 | 64.4% (cov 96%) | 68.5% (cov 92%) | 66.1% (cov 96%) | 65.5% (cov 100%) |
| 160 | 67.0% (cov 96%) | 69.8% (cov 95%) | 68.5% (cov 97%) | 68.7% (cov 98%) |
| 320 | 69.1% (cov 94%) | 70.9% (cov 92%) | 70.1% (cov 95%) | 70.5% (cov 98%) |

Sampling trials where the twin is unsure (sentinel) did not beat random sampling under a valid bound here: its importance weights widen the range the bound must allow for.

![certificate](certificate.png)

## 6. Shadow-mode drift

From day 20 the floor gets polished (friction falls 2.5% a day, down to 65%). Every real episode is compared with the twin's prediction. The drift alarm fired on day 23. The real success rate first fell below the certified bound on day 31. In 20 runs with no drift, the alarm fired 1 times.

![drift](drift.png)

## Limits of this demo

- One task, rigid objects, two uncertain parameters. Real sites have many more.
- Coverage is checked against one hidden world. A real deployment should check it on held-out sites.
- Juror B is a second MuJoCo contact model, not a separate engine. The hybrid juror is a Gaussian process, not a video world model.
- The trust threshold (spread 0.25) and the drift alarm threshold were set by hand.
