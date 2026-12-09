"""
Walking-humanoid version of the test scene.

A planar-walking humanoid (hips, knees, ankles, shoulders, elbows; about 54 kg) walks up to a
tall crate and pushes it with both hands into a target zone. Like early humanoid testing in real
labs, a safety gantry stops it from tipping over: springs on pelvis roll, pitch, yaw and part of
its height. The gantry gives no forward help. Every metre the robot covers comes from its own
feet gripping the floor, so floor friction and motor strength change where the crate ends up.

`HumanoidScene.rollout()` has the same signature as `sim.Scene.rollout()`, so the TwinProof
pipeline in core.py runs unchanged on top of it.
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

ZONE = (2.0, 3.0)          # trolley centre must end inside this x-range (m)
WALK_TIME = 4.0            # seconds of walking
SETTLE_TIME = 1.0          # seconds standing still afterwards
DT = 0.002
STEP_HZ = 1.4              # steps per second (each leg)

_XML = """
<mujoco model="humanoid_push">
  <option timestep="{dt}" integrator="{integrator}" cone="{cone}" impratio="{impratio}"
          gravity="{gx} 0 -9.81"/>
  <default>
    <geom solref="{solref}" contype="2" conaffinity="1" friction="1.0 0.005 0.0001" rgba=".25 .45 .85 1"/>
    <joint damping="2" armature="0.02"/>
    <position kp="{kp}" forcelimited="true" forcerange="-{fr} {fr}"/>
  </default>
  <worldbody>
    <light pos="0 0 4" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="6 3 0.1" contype="1" conaffinity="2" friction="0.01 0.005 0.0001" rgba=".8 .8 .78 1"/>
    <body name="pelvis" pos="0 0 0.93">
      <joint name="gx" type="slide" axis="1 0 0" damping="5"/>
      <joint name="gz" type="slide" axis="0 0 1" stiffness="{gantry_k}" springref="0.10" damping="200"/>
      <joint name="groll" type="hinge" axis="1 0 0" stiffness="4000" damping="300"/>
      <joint name="gpitch" type="hinge" axis="0 1 0" stiffness="4000" damping="300"/>
      <joint name="gyaw" type="hinge" axis="0 0 1" stiffness="4000" damping="300"/>
      <geom name="pelvis" type="capsule" fromto="0 -.1 0 0 .1 0" size=".09" mass="8"/>
      <geom name="torso" type="capsule" fromto="0 0 .05 0 0 .45" size=".13" mass="15"/>
      <geom name="head" type="sphere" pos="0 0 .62" size=".1" mass="4" rgba=".9 .9 .92 1"/>
      {arms}
      {legs}
    </body>
    <body name="crate" pos="1.0 0 0.35">
      <freejoint/>
      <!-- a loaded warehouse trolley; wheel rolling resistance is modelled as low sliding friction -->
      <geom name="crate" type="box" size="0.45 0.3 0.35" mass="40" contype="1" conaffinity="3"
            friction="0.12 0.005 0.0001" rgba=".9 .55 .2 1"/>
      <geom name="handle" type="box" pos="-0.6 0 0.80" size="0.02 0.28 0.18" mass="0.5" contype="1" conaffinity="2"
            friction="0.8 0.005 0.0001" rgba=".3 .3 .33 1"/>
      <geom name="post_l" type="box" pos="-0.52 0.26 0.62" size="0.08 0.015 0.27" mass="0.3" contype="0" conaffinity="0" rgba=".3 .3 .33 1"/>
      <geom name="post_r" type="box" pos="-0.52 -0.26 0.62" size="0.08 0.015 0.27" mass="0.3" contype="0" conaffinity="0" rgba=".3 .3 .33 1"/>
    </body>
  </worldbody>
  <actuator>{acts}</actuator>
</mujoco>
"""

_ARM = """
      <body name="{s}_uarm" pos="0 {y} .42">
        <joint name="{s}_shoulder" type="hinge" axis="0 1 0" range="-160 60"/>
        <geom type="capsule" fromto="0 0 0 0 0 -.28" size=".045" mass="2"/>
        <body name="{s}_farm" pos="0 0 -.28">
          <joint name="{s}_elbow" type="hinge" axis="0 1 0" range="-150 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -.25" size=".04" mass="1.5"/>
          <geom name="{s}_hand" type="sphere" pos="0 0 -.28" size=".055" mass=".5" rgba=".9 .9 .92 1"/>
        </body>
      </body>"""

_LEG = """
      <body name="{s}_thigh" pos="0 {y} -.05">
        <joint name="{s}_hip" type="hinge" axis="0 1 0" range="-100 60"/>
        <geom type="capsule" fromto="0 0 0 0 0 -.4" size=".06" mass="5"/>
        <body name="{s}_shin" pos="0 0 -.4">
          <joint name="{s}_knee" type="hinge" axis="0 1 0" range="0 150"/>
          <geom type="capsule" fromto="0 0 0 0 0 -.4" size=".05" mass="3"/>
          <body name="{s}_foot" pos="0 0 -.42">
            <joint name="{s}_ankle" type="hinge" axis="0 1 0" range="-60 60"/>
            <geom name="{s}_foot" type="box" pos=".05 0 -.02" size=".12 .05 .025" mass="1"
                  friction="{foot_mu} 0.005 0.0001" rgba=".15 .15 .18 1"/>
          </body>
        </body>
      </body>"""

JOINTS = ["l_hip", "l_knee", "l_ankle", "r_hip", "r_knee", "r_ankle",
          "l_shoulder", "l_elbow", "r_shoulder", "r_elbow"]

PHYSICS_A = dict(integrator="Euler", cone="pyramidal", impratio=1, solref="0.02 1")
PHYSICS_B = dict(integrator="implicitfast", cone="elliptic", impratio=3, solref="0.03 1.2")
PHYSICS_REAL = dict(integrator="RK4", cone="elliptic", impratio=3, solref="0.015 1")

KP, FORCE = 600.0, 220.0


@dataclass
class Site:
    friction: float = 0.12       # trolley rolling resistance (as sliding friction)
    drive: float = 1.0           # motor strength relative to spec
    foot_friction: float = 0.9   # sole-floor friction
    tilt_deg: float = 0.0        # floor slope, not modelled by the twin
    patchiness: float = 0.0      # per-episode friction spread (lognormal sigma), not modelled
    sensor_noise: float = 0.0    # std of the final crate-position measurement (m)
    droop_v0: float = 0.0        # kept for interface compatibility with sim.Site
    physics: dict = field(default_factory=lambda: dict(PHYSICS_A))


class HumanoidScene:
    def __init__(self, site: Site):
        self.site = site
        arms = "".join(_ARM.format(s=s, y=y) for s, y in (("l", .19), ("r", -.19)))
        legs = "".join(_LEG.format(s=s, y=y, foot_mu=site.foot_friction) for s, y in (("l", .1), ("r", -.1)))
        acts = "".join(f'<position name="{j}" joint="{j}"' + (' kp="250"' if j[2:] in ("shoulder", "elbow") else "") + "/>"
                       for j in JOINTS)                      # arms are compliant, like pushing arms
        gx = 9.81 * np.sin(np.radians(site.tilt_deg))
        xml = _XML.format(dt=DT, gx=gx, kp=KP, fr=FORCE, gantry_k=2600.0, arms=arms, legs=legs,
                          acts=acts, **site.physics)
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.floor, self.crate_g = m.geom("floor").id, m.geom("crate").id
        self.crate = m.body("crate").id
        self.feet = [m.geom("l_foot").id, m.geom("r_foot").id]
        self.base_inertia = m.body_inertia[self.crate].copy()
        self.cq = m.jnt_qposadr[m.body_jntadr[self.crate]]
        self.act = {j: m.actuator(j).id for j in JOINTS}
        self.gx_q = m.jnt_qposadr[m.joint("gx").id]

    def targets(self, t, stride, walking):
        """Scripted walking gait: hips swing, knee lifts the swinging leg, ankle keeps the sole flat.
        stride (rad) is the hip swing amplitude, chosen by the policy."""
        ph = 2 * np.pi * STEP_HZ * t
        tgt = {}
        for s, off in (("l", 0.0), ("r", np.pi)):
            if walking:
                hip = -stride * np.sin(ph + off)                    # + = leg back
                lift = max(0.0, np.cos(ph + off))                   # swing phase
                knee = 0.15 + 0.9 * lift
                ankle = -0.5 * knee                                 # keep the sole roughly flat
                hip_t = hip - 0.25 * lift
            else:
                hip_t, knee, ankle = -0.08, 0.15, -0.07
            tgt[f"{s}_hip"], tgt[f"{s}_knee"], tgt[f"{s}_ankle"] = hip_t, knee, ankle
            tgt[f"{s}_shoulder"], tgt[f"{s}_elbow"] = -1.35, -0.15   # arms out to the trolley handle
        return tgt

    def rollout(self, x0, mass, speed, rng=None, friction=None, drive=None, push_time=None,
                record=None):
        """One episode. `speed` is the policy's stride (rad); x0 the crate start; mass its load.
        Returns the measured final x of the crate centre."""
        s, m, d = self.site, self.m, self.d
        mu = s.friction if friction is None else friction
        dr = s.drive if drive is None else drive
        if rng is not None and s.patchiness > 0:
            mu = mu * float(np.exp(rng.normal(0, s.patchiness)))
        m.geom_friction[self.crate_g, 0] = mu
        m.body_mass[self.crate] = mass
        m.body_inertia[self.crate] = self.base_inertia * mass / 40.0
        m.actuator_forcerange[:] = [[-FORCE * dr, FORCE * dr]] * len(JOINTS)
        mujoco.mj_resetData(m, d)
        d.qpos[self.cq] = x0
        mujoco.mj_forward(m, d)
        walk_t = WALK_TIME if push_time is None else push_time * WALK_TIME / 0.8
        n_walk, n_all = int(walk_t / DT), int((walk_t + SETTLE_TIME) / DT)
        for i in range(n_all):
            t = i * DT
            for j, v in self.targets(t, speed, i < n_walk).items():
                d.ctrl[self.act[j]] = v
            mujoco.mj_step(m, d)
            if record is not None and i % 10 == 0:
                record.append(d.qpos.copy())
        x = float(d.qpos[self.cq])
        if not np.isfinite(x) or abs(x) > 10:
            return float("nan")
        if rng is not None and s.sensor_noise > 0:
            x += rng.normal(0, s.sensor_noise)
        return x


def success(x_final):
    return (x_final >= ZONE[0]) & (x_final <= ZONE[1])


ZONE = (2.0, 3.0)


def policy(x0):
    """The humanoid's walking policy under test: stride (hip swing, rad) from where the trolley is.
    Tuned in a generic simulator (rolling resistance 0.12, sole friction 0.9, motors at spec)."""
    return float(0.12 + 0.10 * (1.35 - x0))


def sample_conditions(rng, n):
    """Deployment distribution: trolley start position (m) and trolley load (kg)."""
    return np.stack([rng.uniform(1.25, 1.5, n), rng.uniform(20.0, 60.0, n)], axis=1)


Scene = HumanoidScene
DRIVE_FORCE = FORCE
