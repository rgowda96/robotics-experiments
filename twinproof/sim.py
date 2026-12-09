"""
The test scene: a robot pusher shoves a box along the floor into a target zone.

Two kinds of numbers decide whether a push succeeds:
  * site parameters the twin is unsure about (floor friction, how strong the drive is), and
  * per-episode conditions (where the box starts, how heavy its load is).

`rollout()` runs one episode in MuJoCo. The same code builds the "real world"
(hidden true parameters plus effects the twin does not model) and the twin.
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

ZONE = (0.55, 0.70)          # box centre must end inside this x-range (m)
PUSH_TIME = 0.8              # seconds the pusher drives forward
SETTLE_TIME = 0.8            # seconds afterwards for the box to stop
DT = 0.005

_XML = """
<mujoco model="push_box">
  <option timestep="{dt}" integrator="{integrator}" cone="{cone}" impratio="{impratio}"
          gravity="{gx} 0 -9.81"/>
  <default><geom solref="{solref}"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1" friction="0.5 0.005 0.0001"/>
    <body name="pusher" pos="0 0 0.055">
      <joint name="px" type="slide" axis="1 0 0"/>
      <geom name="pad" type="box" size="0.02 0.08 0.04" mass="1.5" friction="0.3 0.005 0.0001"/>
    </body>
    <body name="box" pos="0.2 0 0.05">
      <freejoint/>
      <geom name="boxg" type="box" size="0.05 0.05 0.05" mass="1.0" friction="0.5 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <velocity name="drive" joint="px" kv="400" forcelimited="true" forcerange="-14 14"/>
  </actuator>
</mujoco>
"""

PHYSICS_A = dict(integrator="Euler", cone="pyramidal", impratio=1, solref="0.02 1")
# A second physics "juror": same scene, different contact and integration model.
PHYSICS_B = dict(integrator="implicitfast", cone="elliptic", impratio=3, solref="0.03 1.2")

DRIVE_FORCE = 14.0           # nominal force limit (N)


@dataclass
class Site:
    """Physical parameters of one installation."""
    friction: float = 0.5        # box-floor sliding friction
    drive: float = 1.0           # drive strength relative to spec (motor wear, battery)
    tilt_deg: float = 0.0        # floor slope, not modelled by the twin
    patchiness: float = 0.0      # per-episode friction spread (lognormal sigma), not modelled
    sensor_noise: float = 0.0    # std of the final-position measurement (m)
    droop_v0: float = 0.0        # motor torque-speed droop: force falls to 0 at this speed (m/s);
                                 # 0 = ideal motor. Not modelled by the twins.
    physics: dict = field(default_factory=lambda: dict(PHYSICS_A))


class Scene:
    """One compiled MuJoCo model, reused for many rollouts."""

    def __init__(self, site: Site):
        self.site = site
        gx = 9.81 * np.sin(np.radians(site.tilt_deg))
        xml = _XML.format(dt=DT, gx=gx, **site.physics)
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.floor = self.m.geom("floor").id
        self.boxg = self.m.geom("boxg").id
        self.box = self.m.body("box").id
        self.base_inertia = self.m.body_inertia[self.box].copy()
        self.box_qadr = self.m.jnt_qposadr[self.m.body_jntadr[self.box]]
        self.n_push = int(round(PUSH_TIME / DT))
        self.n_settle = int(round(SETTLE_TIME / DT))

    def rollout(self, x0, mass, speed, rng=None, friction=None, drive=None, push_time=None):
        """Run one push. Returns the measured final x of the box centre."""
        s = self.site
        mu = s.friction if friction is None else friction
        dr = s.drive if drive is None else drive
        if rng is not None and s.patchiness > 0:
            mu = mu * float(np.exp(rng.normal(0, s.patchiness)))
        m, d = self.m, self.d
        m.geom_friction[self.floor, 0] = mu
        m.geom_friction[self.boxg, 0] = mu
        m.body_mass[self.box] = mass
        m.body_inertia[self.box] = self.base_inertia * mass
        m.actuator_forcerange[0] = [-DRIVE_FORCE * dr, DRIVE_FORCE * dr]
        mujoco.mj_resetData(m, d)
        d.qpos[self.box_qadr] = x0
        mujoco.mj_forward(m, d)
        n_push = self.n_push if push_time is None else int(round(push_time / DT))
        d.ctrl[0] = speed
        if s.droop_v0 > 0:
            fmax = DRIVE_FORCE * dr
            for _ in range(n_push):
                f = fmax * max(0.15, 1.0 - abs(d.qvel[0]) / s.droop_v0)
                m.actuator_forcerange[0] = [-f, f]
                mujoco.mj_step(m, d)
            m.actuator_forcerange[0] = [-fmax, fmax]
        else:
            mujoco.mj_step(m, d, nstep=n_push)
        d.ctrl[0] = 0.0
        mujoco.mj_step(m, d, nstep=self.n_settle)
        x = float(d.qpos[self.box_qadr])
        if not np.isfinite(x) or abs(x) > 3.0:        # solver blew up: report, don't guess
            return float("nan")
        if rng is not None and s.sensor_noise > 0:
            x += rng.normal(0, s.sensor_noise)
        return x


def success(x_final):
    return (x_final >= ZONE[0]) & (x_final <= ZONE[1])


def policy(x0):
    """The robot's policy checkpoint under test: push speed chosen from where the box starts.
    Its developers tuned it in a generic simulator (friction 0.5, drive at spec, 1.2 kg box),
    where it succeeds about 94% of the time."""
    return float(0.7286 - 0.0637 * x0)


def sample_conditions(rng, n):
    """Deployment distribution: box start position (m) and load mass (kg)."""
    x0 = rng.uniform(0.12, 0.30, n)
    mass = rng.uniform(0.4, 2.0, n)
    return np.stack([x0, mass], axis=1)
