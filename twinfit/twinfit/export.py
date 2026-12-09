"""Write the calibrated model: a MuJoCo XML with fitted servo parameters, plus the parameters
MJCF cannot express (command delay, leader/follower bias, calibration offsets) as JSON and a
small runtime helper."""
import json
import os
import shutil
from collections import deque

import mujoco
import numpy as np

from .core import ASSETS, JOINTS, MODEL_XML, Params, Twin


def write_model(p: Params, out_dir, copy_meshes=True):
    os.makedirs(out_dir, exist_ok=True)
    spec = mujoco.MjSpec.from_file(MODEL_XML)
    for j in JOINTS:
        jt, act = spec.joint(j), spec.actuator(j)
        jt.frictionloss, jt.armature = p.frictionloss[j], p.armature[j]
        act.gainprm[0] = p.kp[j]
        act.biasprm[1], act.biasprm[2] = -p.kp[j], -p.kv[j]
        act.forcerange = [-p.force[j], p.force[j]]
    if copy_meshes:
        dst = os.path.join(out_dir, "assets")
        if not os.path.exists(dst):
            shutil.copytree(os.path.join(ASSETS, "assets"), dst)
        spec.meshdir = "assets"
    else:
        spec.meshdir = os.path.join(ASSETS, "assets")
    spec.modelname = "so101_calibrated"
    spec.compile()                                   # fail loudly if anything is inconsistent
    xml = spec.to_xml()
    note = (f"<!-- Calibrated by TwinFit. Servo gains, force limits, friction and armature are fitted.\n"
            f"     Not expressible in MJCF, see twinfit_params.json: command delay "
            f"{1000 * p.delay_s:.0f} ms, leader/follower bias, calibration offsets. -->\n")
    path = os.path.join(out_dir, "so101_calibrated.xml")
    with open(path, "w") as fh:
        fh.write(xml.replace("?>\n", "?>\n" + note, 1) if xml.startswith("<?xml") else note + xml)
    with open(os.path.join(out_dir, "twinfit_params.json"), "w") as fh:
        json.dump(p.to_json(), fh, indent=2)
    return path


class CalibratedSO101:
    """Drive the calibrated twin with commands in LeRobot dataset units, applying the fitted
    command delay, leader/follower bias and calibration offsets.

        arm = CalibratedSO101("out/twinfit_params.json")
        arm.reset(state_units)
        for cmd in commands:              # one per control tick (dataset fps)
            q_units = arm.step(cmd)       # simulated joint positions, dataset units
    """

    def __init__(self, params_json, xml=MODEL_XML, units="range_m100_100", fps=30.0):
        raw = json.load(open(params_json))
        self.p = Params(**{k: (dict(v) if isinstance(v, dict) else v) for k, v in raw.items()})
        self.twin = Twin(xml)
        self.twin.apply(self.p)
        self.units, self.fps = units, fps
        self.off = np.array([self.p.offset[j] for j in JOINTS])
        self.bias = np.array([self.p.cmd_bias[j] for j in JOINTS])
        self.sub = max(1, int(round(1.0 / (fps * self.twin.m.opt.timestep))))
        self.queue = deque()

    def reset(self, state_units):
        tw = self.twin
        q0 = tw.to_rad(np.asarray(state_units, float), self.units, self.off)
        mujoco.mj_resetData(tw.m, tw.d)
        for k, qa in enumerate(tw.qadr):
            tw.d.qpos[qa] = q0[k]
        tw.d.ctrl[tw.aid] = q0
        mujoco.mj_forward(tw.m, tw.d)
        nd = self.p.delay_s * self.fps                 # delay in (fractional) frames
        self.lo, self.frac = int(np.floor(nd)), nd - np.floor(nd)
        self.queue = deque(maxlen=self.lo + 2)

    def step(self, cmd_units):
        tw = self.twin
        c = tw.to_rad(np.asarray(cmd_units, float) + self.bias, self.units, self.off)
        if not self.queue:
            self.queue.extend([c] * (self.lo + 2))
        self.queue.append(c)
        tw.d.ctrl[tw.aid] = (1 - self.frac) * self.queue[-1 - self.lo] + self.frac * self.queue[-2 - self.lo]
        mujoco.mj_step(tw.m, tw.d, nstep=self.sub)
        return tw.to_units(np.array([tw.d.qpos[qa] for qa in tw.qadr]), self.units, self.off)
