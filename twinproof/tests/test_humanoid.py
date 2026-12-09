"""Checks for the walking-humanoid scene. Skipped if MuJoCo isn't installed."""
import collections
import os
import sys

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from humanoid import DT, HumanoidScene, Site, policy


def _run(stride, mass=30.0, x0=1.35, site=None):
    sc = HumanoidScene(site or Site())
    m, d = sc.m, sc.d
    m.body_mass[sc.crate] = mass
    m.body_inertia[sc.crate] = sc.base_inertia * mass / 40.0
    mujoco.mj_resetData(m, d)
    d.qpos[sc.cq] = x0
    mujoco.mj_forward(m, d)
    touch, tilt = collections.Counter(), 0.0
    handle = m.geom("handle").id
    for i in range(int(5.0 / DT)):
        for j, v in sc.targets(i * DT, stride, i < int(4.0 / DT)).items():
            d.ctrl[sc.act[j]] = v
        mujoco.mj_step(m, d)
        tilt = max(tilt, abs(float(d.qpos[sc.cq + 5])))
        for c in d.contact[:d.ncon]:
            for tg in (sc.crate_g, handle):
                if tg in (c.geom1, c.geom2):
                    other = c.geom2 if c.geom1 == tg else c.geom1
                    if other != sc.floor:
                        touch[m.body(m.geom_bodyid[other]).name] += 1
    return float(d.qpos[sc.gx_q]), float(d.qpos[sc.cq]), touch, tilt


def test_humanoid_walks_forward_on_its_own_feet():
    # Marching in place (stride 0) drifts backwards with this scripted gait; the policy's strides
    # (0.10-0.14 rad) walk forward. Forward progress comes only from foot friction.
    marching, _, _, _ = _run(0.0, x0=5.0)
    walking, _, _, _ = _run(0.12, x0=5.0)
    no_grip, _, _, _ = _run(0.12, x0=5.0, site=Site(foot_friction=0.05))
    assert walking > 1.5 and walking > marching + 2.0 and no_grip < walking - 1.0


def test_only_the_hands_push_and_the_trolley_stays_upright():
    _, crate_x, touch, tilt = _run(policy(1.35), mass=40.0)
    assert crate_x > 1.6                                    # it was pushed
    assert set(touch) <= {"l_farm", "r_farm"}              # hands are on the forearm bodies
    assert tilt < 0.05


def test_slippery_soles_shorten_the_push():
    _, grippy, _, _ = _run(0.14, mass=40.0, site=Site(foot_friction=0.9))
    _, slippy, _, _ = _run(0.14, mass=40.0, site=Site(foot_friction=0.5))
    assert slippy < grippy - 0.1
