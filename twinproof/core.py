"""
TwinProof pipeline, stage by stage.

  1. capture   - a twin whose physics are ranges, not single numbers (a grid of hypotheses)
  2. probe     - pick the few real test pushes that best pin down *task success*, not every parameter
  3. jurors    - three different models predict success; where they disagree, the sim can't vouch
  4. attack    - hunt for failures, and label each one trusted or not
  5. certify   - combine many twin runs with a handful of real "sentinel" trials into a
                 statistically valid lower bound on real success (active prediction-powered inference)
  6. monitor   - after deployment, compare every real episode with the twin and alarm on drift

"Reality" here is also simulated, with hidden parameters and effects the twin does not model
(floor tilt, patchy friction, sensor noise, a different contact model). That lets us check
every claim against ground truth. On a real robot, `RealRobot.run` would drive the hardware.
"""
import multiprocessing as mp
import os
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta, norm

SCENE = os.environ.get("TWINPROOF_SCENE", "pusher")      # "pusher" (sim.py) or "humanoid"

if SCENE == "humanoid":
    from humanoid import (PHYSICS_A, PHYSICS_B, PHYSICS_REAL, ZONE, Scene, Site, policy,
                          sample_conditions, success)
    # Reality: a different contact model, a 0.5 degree slope, patchy rolling resistance, sensor noise,
    # and dusty soles that grip less than the twin assumes (the twin has no knob for that).
    REAL_SITE = Site(friction=0.13, drive=0.9, foot_friction=0.6, tilt_deg=0.5, patchiness=0.08,
                     sensor_noise=0.01, physics=PHYSICS_REAL)
    FRICTION_GRID = np.round(np.arange(0.04, 0.241, 0.02), 3)
    DRIVE_GRID = np.round(np.arange(0.6, 1.101, 0.1), 3)
    MODEL_ERR = 0.12
    CFG = dict(x0=(1.25, 1.5), mass=(20.0, 60.0), x0_label="Trolley start (m)", mass_label="Trolley load (kg)",
               x0_jitter=0.02, mass_jitter=3.0, cell=(0.06, 6.0), gp_scale=10.0,
               probes=[(1.35, m, v, t) for m in (20.0, 40.0, 60.0) for v in (0.08, 0.12, 0.16) for t in (0.5, 0.8)])
else:
    from sim import PHYSICS_A, PHYSICS_B, ZONE, Scene, Site, policy, sample_conditions, success
    # Reality: hidden from the pipeline. A third contact model, plus unmodelled effects.
    PHYSICS_REAL = dict(integrator="RK4", cone="elliptic", impratio=3, solref="0.015 1")
    REAL_SITE = Site(friction=0.34, drive=0.88, tilt_deg=0.4, patchiness=0.06,
                     sensor_noise=0.003, physics=PHYSICS_REAL, droop_v0=1.3)
    # Stage 1 prior: what a scan plus a vision-language guess can say about the floor and the robot.
    FRICTION_GRID = np.round(np.arange(0.20, 0.801, 0.02), 3)
    DRIVE_GRID = np.round(np.arange(0.70, 1.101, 0.02), 3)
    MODEL_ERR = 0.012     # metres of disagreement we allow between twin and reality per measurement
    CFG = dict(x0=(0.12, 0.30), mass=(0.4, 2.0), x0_label="Box start position (m)", mass_label="Box load (kg)",
               x0_jitter=0.01, mass_jitter=0.08, cell=(0.03, 0.2), gp_scale=1.0,
               probes=[(0.20, m, v, t) for m in (0.5, 1.2, 2.0) for v in (0.35, 0.6, 0.85) for t in (0.5, 0.8)])

SITES = {"A": Site(physics=PHYSICS_A), "B": Site(physics=PHYSICS_B), "real": REAL_SITE}

# --------------------------------------------------------------------------- parallel rollouts
_scenes = {}


def _run(job):
    key, x0, mass, speed, mu, dr, seed = job
    if key not in _scenes:
        _scenes[key] = Scene(SITES[key])
    rng = np.random.default_rng(seed) if seed is not None else None
    return _scenes[key].rollout(x0, mass, speed, rng=rng, friction=mu, drive=dr)


_pool = None


def rollouts(jobs):
    """Run many episodes in parallel. Each job: (site, x0, mass, speed, friction, drive, seed)."""
    global _pool
    if _pool is None:
        _pool = mp.get_context("fork").Pool(max(1, mp.cpu_count()))
    return np.array(_pool.map(_run, jobs, chunksize=max(1, len(jobs) // (8 * mp.cpu_count()) + 1)))


def close_pool():
    global _pool
    if _pool is not None:
        _pool.close()
        _pool.join()
        _pool = None


class RealRobot:
    """Stand-in for the physical robot. Every call is a real trial and is counted."""

    def __init__(self, seed=0, friction_scale=1.0):
        self.rng = np.random.default_rng(seed)
        self.trials = 0
        self.friction_scale = friction_scale

    def run(self, conds, speeds=None):
        conds = np.atleast_2d(conds)
        speeds = [policy(x0) for x0, _ in conds] if speeds is None else speeds
        mu = REAL_SITE.friction * self.friction_scale
        jobs = [("real", x0, m, v, mu, None, int(self.rng.integers(2**31)))
                for (x0, m), v in zip(conds, speeds)]
        self.trials += len(jobs)
        return rollouts(jobs)


# --------------------------------------------------------------------------- 1. capture
@dataclass
class Twin:
    """Hypotheses about the site and how much we currently believe each one."""
    friction: np.ndarray
    drive: np.ndarray
    weight: np.ndarray
    physics: str = "A"

    @classmethod
    def from_prior(cls, physics="A"):
        f, d = np.meshgrid(FRICTION_GRID, DRIVE_GRID, indexing="ij")
        w = np.ones(f.size) / f.size
        return cls(f.ravel(), d.ravel(), w, physics)

    def predict(self, conds, speeds=None, idx=None):
        """Final box x for every hypothesis (rows) and condition (columns)."""
        idx = np.arange(len(self.weight)) if idx is None else idx
        conds = np.atleast_2d(conds)
        speeds = [policy(x0) for x0, _ in conds] if speeds is None else speeds
        jobs = [(self.physics, x0, m, v, self.friction[i], self.drive[i], None)
                for i in idx for (x0, m), v in zip(conds, speeds)]
        return rollouts(jobs).reshape(len(idx), len(conds))

    def update(self, y_pred_per_hyp, y_obs):
        sigma = np.hypot(REAL_SITE.sensor_noise, MODEL_ERR)
        ll = norm.logpdf(y_obs, y_pred_per_hyp, sigma)
        loglik = np.where(np.isfinite(ll), ll, -np.inf).sum(axis=1)   # unstable run = ruled out
        w = np.log(self.weight + 1e-300) + loglik
        w = np.exp(w - w.max())
        self.weight = w / w.sum()

    def top(self, mass=0.99, cap=6 if SCENE == "humanoid" else 16):
        order = np.argsort(-self.weight)
        k = int(np.searchsorted(np.cumsum(self.weight[order]), mass) + 1)
        return order[:min(k, cap)]

    def summary(self):
        w = self.weight
        mf, md = w @ self.friction, w @ self.drive
        return dict(friction=(float(mf), float(np.sqrt(w @ (self.friction - mf) ** 2))),
                    drive=(float(md), float(np.sqrt(w @ (self.drive - md) ** 2))))


# --------------------------------------------------------------------------- 2. probe
PROBES = CFG["probes"]


def probe_predictions(twin, probes=PROBES):
    """Predicted outcome of every candidate probe under every hypothesis: (hyp, probe)."""
    out = np.empty((len(twin.weight), len(probes)))
    for j, (x0, m, v, t) in enumerate(probes):
        jobs = [(twin.physics, x0, m, v, twin.friction[i], twin.drive[i], None, t)
                for i in range(len(twin.weight))]
        out[:, j] = rollouts_t(jobs)
    return out


def _run_t(job):
    key, x0, mass, speed, mu, dr, seed, t = job
    if key not in _scenes:
        _scenes[key] = Scene(SITES[key])
    rng = np.random.default_rng(seed) if seed is not None else None
    return _scenes[key].rollout(x0, mass, speed, rng=rng, friction=mu, drive=dr, push_time=t)


def rollouts_t(jobs):
    rollouts([])  # make sure the pool exists
    return np.array(_pool.map(_run_t, jobs, chunksize=max(1, len(jobs) // (8 * mp.cpu_count()) + 1)))


def real_probe(robot, probe):
    x0, m, v, t = probe
    robot.trials += 1
    job = ("real", x0, m, v, REAL_SITE.friction * robot.friction_scale, None,
           int(robot.rng.integers(2**31)), t)
    return float(rollouts_t([job])[0])


def task_success_per_hypothesis(twin, conds):
    """S(theta): predicted success rate over the deployment conditions, for each hypothesis."""
    return success(twin.predict(conds)).mean(axis=1)


def expected_posterior_var(weight, target, y_pred, sigma):
    """For one candidate probe: how uncertain will `target` still be after we see its result?
    Averages over which hypothesis is actually true (weighted by current belief)."""
    lik = norm.pdf(y_pred[None, :], y_pred[:, None], sigma)       # [truth k, hyp j]
    post = weight[None, :] * lik
    post /= post.sum(axis=1, keepdims=True)
    mean = post @ target
    var = post @ target**2 - mean**2
    return float(weight @ var)


def choose_probe(twin, probe_pred, strategy, S, rng, used):
    sigma = np.hypot(REAL_SITE.sensor_noise, MODEL_ERR)
    cands = [j for j in range(probe_pred.shape[1]) if j not in used]
    if strategy == "random":
        return int(rng.choice(cands))
    if strategy == "decision":           # shrink doubt about task success itself
        scores = [expected_posterior_var(twin.weight, S, probe_pred[:, j], sigma) for j in cands]
    else:                                # "parameter": classic system identification
        fz = (twin.friction - twin.friction.mean()) / np.ptp(FRICTION_GRID)
        dz = (twin.drive - twin.drive.mean()) / np.ptp(DRIVE_GRID)
        scores = [expected_posterior_var(twin.weight, fz, probe_pred[:, j], sigma) +
                  expected_posterior_var(twin.weight, dz, probe_pred[:, j], sigma) for j in cands]
    return cands[int(np.argmin(scores))]


def interval(weight, values, lo=0.05, hi=0.95):
    o = np.argsort(values)
    c = np.cumsum(weight[o])
    return float(values[o][np.searchsorted(c, lo)]), float(values[o][np.searchsorted(c, hi)])


# --------------------------------------------------------------------------- 3. jurors
_LS_GRID = [(lx, lm, lv) for lx in (0.05, 0.15, 0.5) for lm in (0.1, 0.2, 0.4, 0.8) for lv in (0.05, 0.15, 0.5)]
# length scales are written for the pusher scene; stretch them to each scene's ranges
_LS_SCALE = np.array([(CFG["x0"][1] - CFG["x0"][0]) / 0.18, (CFG["mass"][1] - CFG["mass"][0]) / 1.6,
                      1.0 if SCENE == "pusher" else 0.15])


class GPJuror:
    """A data-driven 'world model': a Gaussian process fitted only to logged real episodes.
    It knows nothing about physics, so it is confident only near data it has seen."""

    def __init__(self, X, y, ls=None, sf=None, sn=None):
        self.X, self.y = np.asarray(X, float), np.asarray(y, float)
        self.mu = float(np.mean(self.y))
        if ls is None:                       # pick hyperparameters by marginal likelihood
            g = CFG["gp_scale"]
            best = max(((np.array(l) * _LS_SCALE, f * g, n * g) for l in _LS_GRID for f in (0.02, 0.05, 0.1)
                        for n in (0.004, 0.008, 0.016)), key=lambda h: self._evidence(*h))
            ls, sf, sn = best
        self.ls, self.sf, self.sn = np.array(ls), sf, sn
        K = self._k(self.X, self.X) + sn**2 * np.eye(len(self.X))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.y - self.mu))

    def _evidence(self, ls, sf, sn):
        self.ls, self.sf = ls, sf
        K = self._k(self.X, self.X) + sn**2 * np.eye(len(self.X))
        L = np.linalg.cholesky(K)
        a = np.linalg.solve(L, self.y - self.mu)
        return -0.5 * a @ a - np.log(np.diag(L)).sum()

    def _k(self, A, B):
        d = (A[:, None, :] - B[None, :, :]) / self.ls
        return self.sf**2 * np.exp(-0.5 * (d**2).sum(-1))

    def predict(self, X):
        X = np.atleast_2d(X)
        ks = self._k(X, self.X)
        mean = self.mu + ks @ self.alpha
        v = np.linalg.solve(self.L, ks.T)
        var = np.maximum(self.sf**2 - (v**2).sum(0), 1e-10) + self.sn**2
        return mean, np.sqrt(var)

    def p_success(self, conds):
        X = np.column_stack([conds, [policy(x0) for x0 in conds[:, 0]]])
        m, s = self.predict(X)
        return norm.cdf(ZONE[1], m, s) - norm.cdf(ZONE[0], m, s)


class ResidualJuror(GPJuror):
    """Hybrid juror: physics twin + a Gaussian process that learns, from real logs, what the
    physics gets wrong (residual physics). Far from the logs it falls back to the physics."""

    def __init__(self, X, y_real, y_physics, **kw):
        super().__init__(X, np.asarray(y_real) - np.asarray(y_physics), **kw)

    def p_success(self, conds, y_physics):
        X = np.column_stack([conds, [policy(x0) for x0 in conds[:, 0]]])
        r, s = self.predict(X)
        m = y_physics + r
        self.last_fit = dict(length_scales=self.ls.tolist(), signal=self.sf, noise=self.sn)
        return norm.cdf(ZONE[1], m, s) - norm.cdf(ZONE[0], m, s)


def physics_predict(twin, conds):
    """Posterior-weighted success probability and mean final position, from one batch of runs."""
    idx = twin.top()
    y = twin.predict(conds, idx=idx)
    w = twin.weight[idx][:, None] * np.ones_like(y)
    ok = np.isfinite(y)
    w = np.where(ok, w, 0.0)
    w = w / w.sum(0)
    return (w * success(np.nan_to_num(y))).sum(0), (w * np.nan_to_num(y)).sum(0)


def physics_p_success(twin, conds):
    idx = twin.top()
    w = twin.weight[idx] / twin.weight[idx].sum()
    return w @ success(twin.predict(conds, idx=idx)).astype(float)


def physics_mean_prediction(twin, conds):
    idx = twin.top()
    y = twin.predict(conds, idx=idx)
    w = np.where(np.isfinite(y), twin.weight[idx][:, None], 0.0)
    return (w * np.nan_to_num(y)).sum(0) / w.sum(0)


# --------------------------------------------------------------------------- 4. attack
def failure_search(twin, rng, n_start=600, rounds=3, keep=40):
    """Cross-entropy style search for conditions where the policy fails in the twin.
    Returns distinct failure conditions and how far outside the zone each lands."""
    lo, hi = np.array([CFG["x0"][0], CFG["mass"][0]]), np.array([CFG["x0"][1], CFG["mass"][1]])
    X = sample_conditions(rng, n_start)
    found = []
    for _ in range(rounds):
        y = physics_mean_prediction(twin, X)
        miss = np.maximum(ZONE[0] - y, y - ZONE[1])          # >0 means failure
        found += [(x, m) for x, m in zip(X, miss) if m > 0]
        elite = X[np.argsort(-miss)[:keep]]
        X = np.clip(elite[rng.integers(len(elite), size=n_start // 2)] +
                    rng.normal(0, [CFG["x0_jitter"], CFG["mass_jitter"]], (n_start // 2, 2)), lo, hi)
    found.sort(key=lambda t: -t[1])
    distinct = []
    for x, m in found:
        if all(abs(x[0] - d[0][0]) > CFG["cell"][0] or abs(x[1] - d[0][1]) > 0.75 * CFG["cell"][1] for d in distinct):
            distinct.append((x, m))
    return distinct


# --------------------------------------------------------------------------- 5. certify
def clopper_pearson_lower(k, n, alpha=0.05):
    """Exact one-sided lower bound on a success rate from k successes in n trials."""
    return 0.0 if k == 0 else float(beta.ppf(alpha, k, n - k + 1))


def betting_lower(x, alpha=0.05, lo=None, grid=np.linspace(0.0, 1.0, 801)[1:], c=0.9):
    """Finite-sample lower confidence bound on the mean of values in [0, 1].
    Betting confidence bound (Waudby-Smith & Ramdas, 2023): for each candidate mean m we
    'bet' that the data beat m; if our wealth ever reaches 1/alpha, m is ruled out.
    Valid for any sample size, with no normal approximation.
    lo: optional per-sample lower limits of x known *before* each sample is drawn (e.g. from
    the twin's prediction). Where x cannot fall below m, the bet can be larger."""
    x = np.asarray(x, float)
    n = len(x)
    t = np.arange(1, n + 1)
    mu = (0.5 + np.cumsum(x)) / (t + 1)
    sig2 = (0.25 + np.cumsum((x - mu) ** 2)) / (t + 1)
    sig2_prev = np.concatenate([[0.25], sig2[:-1]])           # only past data sets each bet
    lam = np.sqrt(2 * np.log(1 / alpha) / (n * sig2_prev))
    lo = np.zeros(n) if lo is None else np.asarray(lo, float)
    gap = grid[:, None] - lo[None, :]                          # how far x_i could fall below m
    cap = np.where(gap > 1e-9, c / np.maximum(gap, 1e-9), 1e6)
    lam = np.minimum(lam[None, :], cap)                        # (grid, n)
    logk = np.cumsum(np.log1p(lam * (x[None, :] - grid[:, None])), axis=1)
    alive = logk.max(axis=1) < np.log(1 / alpha)
    return float(grid[np.argmax(alive)]) if alive.any() else 1.0


def sentinel_probs(f_pool, mix=0.5):
    """Where to spend real trials: half uniform, half on conditions the twin is unsure about."""
    s = np.sqrt(f_pool * (1 - f_pool))
    u = np.ones_like(f_pool) / len(f_pool)
    return mix * u + (1 - mix) * (s / s.sum() if s.sum() > 0 else u)


def ppi_lower(f_pool, y, f, q=None, alpha=0.05):
    """Prediction-powered lower bound: twin's average over the whole pool, plus a
    correction measured on the real trials. q = sampling probabilities (None = uniform)."""
    N = len(f_pool)
    wgt = np.ones_like(f) if q is None else 1.0 / (N * q)
    R = 1.0 if q is None else 1.0 / (N * np.min(sentinel_probs(f_pool)))
    d = (y - f) * wgt
    d_min = -f * wgt                                           # worst case: the trial fails
    lb = 2 * R * betting_lower((d + R) / (2 * R), alpha, lo=(d_min + R) / (2 * R)) - R
    return float(f_pool.mean() + lb), float(f_pool.mean() + d.mean())


def lower_bounds(f_pool, y_pool, n, rng, reps=1000, z=1.645):
    """Simulate many certification runs with n real trials each, comparing:
      real_only     - exact bound from real trials alone (Clopper-Pearson)
      ppi_normal    - twin + random trials with the usual normal approximation (can undercover)
      ppi_uniform   - twin + random trials, finite-sample betting bound
      ppi_sentinel  - twin + sentinel trials chosen where the twin is unsure, betting bound"""
    N = len(f_pool)
    q = sentinel_probs(f_pool)
    out = {k: [] for k in ("real_only", "ppi_normal", "ppi_uniform", "ppi_sentinel")}
    for _ in range(reps):
        i = rng.integers(N, size=n)
        y, f = y_pool[i], f_pool[i]
        out["real_only"].append(clopper_pearson_lower(int(y.sum()), n))
        d = y - f
        out["ppi_normal"].append(f_pool.mean() + d.mean() - z * d.std(ddof=1) / np.sqrt(n))
        out["ppi_uniform"].append(ppi_lower(f_pool, y, f)[0])
        j = rng.choice(N, size=n, p=q)
        out["ppi_sentinel"].append(ppi_lower(f_pool, y_pool[j], f_pool[j], q[j])[0])
    return {k: np.array(v) for k, v in out.items()}


def sentinel_trials(f_pool, n, rng):
    q = sentinel_probs(f_pool)
    return rng.choice(len(f_pool), size=n, p=q), q


def sentinel_bound(f_pool, y_sent, idx, q):
    lb, est = ppi_lower(f_pool, y_sent, f_pool[idx], q[idx])
    return est, lb


# --------------------------------------------------------------------------- 6. monitor
def cusum(z, k=0.5, h=5.0):
    """Two-sided CUSUM on standardised residuals: k = shift (in SDs) it ignores, h = alarm level. Returns statistic path and first alarm index."""
    hi = lo = 0.0
    path, alarm = [], None
    for i, v in enumerate(z):
        hi, lo = max(0.0, hi + v - k), max(0.0, lo - v - k)
        path.append(max(hi, lo))
        if alarm is None and max(hi, lo) > h:
            alarm = i
    return np.array(path), alarm
