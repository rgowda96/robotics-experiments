"""
Fast checks for TwinProof: the scene runs, the statistics are valid, the monitor alarms on drift.
Skipped if MuJoCo isn't installed (pip install -r twinproof/requirements.txt).
"""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("mujoco")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import (GPJuror, betting_lower, clopper_pearson_lower, cusum, expected_posterior_var,
                  ppi_lower)
from sim import ZONE, Scene, Site, policy, success


def test_scene_runs_and_policy_succeeds_at_its_design_point():
    s = Scene(Site(friction=0.5))
    x = s.rollout(0.2, 1.2, policy(0.2))
    assert ZONE[0] <= x <= ZONE[1]


def test_more_friction_means_shorter_push():
    s = Scene(Site())
    assert s.rollout(0.2, 1.0, 0.7, friction=0.3) > s.rollout(0.2, 1.0, 0.7, friction=0.7)


def test_motor_droop_hurts_heavy_loads():
    ideal, droop = Scene(Site(friction=0.34)), Scene(Site(friction=0.34, droop_v0=1.3))
    assert droop.rollout(0.2, 2.0, 0.7) < ideal.rollout(0.2, 2.0, 0.7) - 0.02


def test_success_zone():
    assert list(success(np.array([0.5, 0.6, 0.75]))) == [False, True, False]


def test_clopper_pearson_known_values():
    assert clopper_pearson_lower(0, 10) == 0.0
    assert abs(clopper_pearson_lower(10, 10) - 0.05 ** (1 / 10)) < 1e-9


@pytest.mark.parametrize("p", [0.3, 0.7, 0.95])
def test_betting_bound_covers(p):
    rng = np.random.default_rng(0)
    misses = sum(betting_lower(rng.binomial(1, p, 40).astype(float)) > p for _ in range(400))
    assert misses / 400 <= 0.05 + 0.03          # 95% bound, allow Monte Carlo slack


def test_ppi_bound_covers_even_with_a_biased_twin():
    rng = np.random.default_rng(1)
    N = 3000
    f_pool = rng.uniform(0, 1, N)
    y_pool = (rng.uniform(0, 1, N) < np.clip(f_pool - 0.15, 0, 1)).astype(float)  # twin is optimistic
    truth = y_pool.mean()
    misses = 0
    for _ in range(300):
        i = rng.integers(N, size=40)
        misses += ppi_lower(f_pool, y_pool[i], f_pool[i])[0] > truth
    assert misses / 300 <= 0.08


def test_ppi_beats_real_only_when_twin_is_good():
    rng = np.random.default_rng(2)
    N = 3000
    f_pool = rng.choice([0.02, 0.98], N, p=[0.3, 0.7])
    y_pool = (rng.uniform(0, 1, N) < f_pool).astype(float)
    twin, real = [], []
    for _ in range(60):                           # compare on average, not one lucky draw
        i = rng.integers(N, size=160)
        twin.append(ppi_lower(f_pool, y_pool[i], f_pool[i])[0])
        real.append(clopper_pearson_lower(int(y_pool[i].sum()), 160))
    assert np.mean(twin) > np.mean(real) + 0.01


def test_informative_probe_reduces_expected_variance():
    w = np.ones(50) / 50
    target = np.linspace(0, 1, 50)
    informative = np.linspace(0.3, 0.6, 50)       # probe outcome tracks the target
    useless = np.full(50, 0.45)                   # same outcome under every hypothesis
    assert expected_posterior_var(w, target, informative, 0.01) < \
        expected_posterior_var(w, target, useless, 0.01)


def test_gp_interpolates_and_is_unsure_far_away():
    X = np.column_stack([np.linspace(0, 1, 20), np.zeros(20), np.zeros(20)])
    gp = GPJuror(X, np.sin(3 * X[:, 0]))
    m, s_near = gp.predict([[0.5, 0, 0]])
    _, s_far = gp.predict([[0.5, 5.0, 0]])
    assert abs(m[0] - np.sin(1.5)) < 0.05 and s_far[0] > 3 * s_near[0]


def test_cusum_alarms_on_shift_not_on_noise():
    rng = np.random.default_rng(3)
    _, quiet = cusum(rng.normal(0, 1, 30))
    _, shifted = cusum(np.concatenate([rng.normal(0, 1, 15), rng.normal(2, 1, 15)]))
    assert quiet is None and shifted is not None and shifted >= 15
