"""
Core of TwinFit: load LeRobot episodes, replay their motor commands in a MuJoCo SO-101,
and measure how far the simulated arm drifts from the real one.

Units. LeRobot SO-100/SO-101 datasets store joint positions either in degrees or, by default,
normalised to -100..100 over each joint's calibrated range (gripper 0..100). Both are mapped to
the MuJoCo joint's radians; an extra per-joint offset (fitted) absorbs calibration differences.
"""
import glob
import json
import os
from dataclasses import dataclass, field

import mujoco
import numpy as np

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
MODEL_XML = os.path.join(ASSETS, "so101.xml")
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]   # gripper excluded
GRAVITY_JOINTS = ["shoulder_lift", "elbow_flex", "wrist_flex"]


# --------------------------------------------------------------------------- data
def _clean(name):
    n = str(name).split(".")[0].lower()
    for pre in ("main_", "follower_", "observation_", "action_"):
        n = n[len(pre):] if n.startswith(pre) else n
    return n


def joint_indices(names, dim):
    """Column of each arm joint in a dataset's action/state vector. Handles LeRobot v3 names
    ('shoulder_pan.pos'), older v2 names ('main_shoulder_pan') and nested name dicts; falls back
    to the standard SO-100/101 order for an unnamed 6-dim vector."""
    if isinstance(names, dict):
        names = next(iter(names.values()))
    if names:
        clean = [_clean(n) for n in names]
        if all(j in clean for j in JOINTS):
            return [clean.index(j) for j in JOINTS]
    if dim == 6:
        return list(range(5))
    raise ValueError(f"Can't find SO-100/101 arm joints in action names {names}")



@dataclass
class Dataset:
    name: str
    fps: float
    episodes: list            # list of (actions [T,5], states [T,5]) in dataset units
    units: str                # "range_m100_100" or "degrees"
    robot_type: str = ""


def load_dataset(source, max_episodes=None, cache_dir=None):
    """source: a local LeRobot dataset folder (meta/info.json + data/**.parquet, or info.json +
    data.parquet) or a Hugging Face dataset id such as 'lerobot/svla_so101_pickplace'."""
    import pandas as pd

    path = source
    if not os.path.exists(source):
        from huggingface_hub import snapshot_download
        path = snapshot_download(source, repo_type="dataset", cache_dir=cache_dir,
                                 allow_patterns=["meta/info.json", "data/**"])
    info_file = next((f for f in (os.path.join(path, "meta", "info.json"), os.path.join(path, "info.json"))
                      if os.path.exists(f)), None)
    if info_file is None:
        raise FileNotFoundError(f"No info.json found in {path}")
    info = json.load(open(info_file))
    files = sorted(glob.glob(os.path.join(path, "data", "**", "*.parquet"), recursive=True)) or \
        sorted(glob.glob(os.path.join(path, "*.parquet")))
    if not files:
        raise FileNotFoundError(f"No parquet data found in {path}")
    df = pd.concat([pd.read_parquet(f, columns=["action", "observation.state", "episode_index", "frame_index"])
                    for f in files], ignore_index=True)
    idx = joint_indices(info["features"]["action"].get("names"), info["features"]["action"]["shape"][0])
    eps = []
    for e, g in df.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        a = np.stack(g["action"].values)[:, idx].astype(float)
        s = np.stack(g["observation.state"].values)[:, idx].astype(float)
        if len(a) > 20:
            eps.append((a, s))
        if max_episodes and len(eps) >= max_episodes:
            break
    allv = np.concatenate([s for _, s in eps])
    units = "degrees" if np.abs(allv).max() > 100.5 else "range_m100_100"
    return Dataset(name=str(source), fps=float(info.get("fps", 30)), episodes=eps, units=units,
                   robot_type=info.get("robot_type", ""))


# --------------------------------------------------------------------------- parameters
@dataclass
class Params:
    """Per-joint actuator/joint parameters plus a command delay."""
    kp: dict = field(default_factory=lambda: {j: 998.22 for j in JOINTS})
    kv: dict = field(default_factory=lambda: {j: 2.731 for j in JOINTS})
    force: dict = field(default_factory=lambda: {j: 2.94 for j in JOINTS})
    frictionloss: dict = field(default_factory=lambda: {j: 0.052 for j in JOINTS})
    armature: dict = field(default_factory=lambda: {j: 0.028 for j in JOINTS})
    offset: dict = field(default_factory=lambda: {j: 0.0 for j in JOINTS})    # rad, dataset->model
    cmd_bias: dict = field(default_factory=lambda: {j: 0.0 for j in JOINTS})  # dataset units: where the
    # follower actually aims relative to the recorded command (leader/follower calibration mismatch)
    delay_s: float = 0.0                                                     # command latency

    def copy(self):
        return Params(**{k: (dict(v) if isinstance(v, dict) else v) for k, v in self.__dict__.items()})

    def to_json(self):
        return {k: (({j: round(float(x), 6) for j, x in v.items()}) if isinstance(v, dict) else round(float(v), 6))
                for k, v in self.__dict__.items()}


# --------------------------------------------------------------------------- simulator
class Twin:
    def __init__(self, xml=MODEL_XML):
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.jid = [m.joint(j).id for j in JOINTS]
        self.qadr = [m.jnt_qposadr[i] for i in self.jid]
        self.dadr = [m.jnt_dofadr[i] for i in self.jid]
        self.aid = [m.actuator(j).id for j in JOINTS]
        self.range = np.array([m.jnt_range[i] for i in self.jid])
        g = m.actuator("gripper").id
        self.grip = (g, m.jnt_qposadr[m.joint("gripper").id])

    # dataset units <-> radians
    def to_rad(self, u, units, offset):
        if units == "degrees":
            return np.radians(u) + offset
        lo, hi = self.range[:, 0], self.range[:, 1]
        return (lo + hi) / 2 + u / 100.0 * (hi - lo) / 2 + offset

    def to_units(self, q, units, offset):
        if units == "degrees":
            return np.degrees(q - offset)
        lo, hi = self.range[:, 0], self.range[:, 1]
        return (q - offset - (lo + hi) / 2) / ((hi - lo) / 2) * 100.0

    def apply(self, p: Params):
        m = self.m
        for j, a, d in zip(JOINTS, self.aid, self.dadr):
            kp, kv = p.kp[j], p.kv[j]
            m.actuator_gainprm[a, 0] = kp
            m.actuator_biasprm[a, 1] = -kp
            m.actuator_biasprm[a, 2] = -kv
            m.actuator_forcerange[a] = [-p.force[j], p.force[j]]
            m.dof_frictionloss[d] = p.frictionloss[j]
            m.dof_armature[d] = p.armature[j]
            m.dof_damping[d] = 0.6

    def replay(self, actions, states, fps, units, p: Params):
        """Replay commanded positions; return simulated positions in dataset units, aligned so
        sim[t] is the prediction of states[t]."""
        m, d = self.m, self.d
        off = np.array([p.offset[j] for j in JOINTS])
        bias = np.array([p.cmd_bias[j] for j in JOINTS])
        cmd = self.to_rad(actions + bias, units, off)
        q0 = self.to_rad(states[0], units, off)
        mujoco.mj_resetData(m, d)
        for k, qa in enumerate(self.qadr):
            d.qpos[qa] = q0[k]
        d.ctrl[self.aid] = q0
        d.ctrl[self.grip[0]] = 0.0
        mujoco.mj_forward(m, d)
        sub = max(1, int(round(1.0 / (fps * m.opt.timestep))))
        n_delay = p.delay_s * fps                      # fractional frames
        lo, frac = int(np.floor(n_delay)), n_delay - np.floor(n_delay)
        T = len(actions)
        out = np.empty((T, len(JOINTS)))
        out[0] = states[0]
        for t in range(1, T):
            i0, i1 = max(0, t - 1 - lo), max(0, t - 2 - lo)
            target = (1 - frac) * cmd[i0] + frac * cmd[i1]          # command issued `delay` ago
            d.ctrl[self.aid] = target
            mujoco.mj_step(m, d, nstep=sub)
            q = np.array([d.qpos[qa] for qa in self.qadr])
            if not np.all(np.isfinite(q)):
                out[t:] = np.nan
                break
            out[t] = self.to_units(q, units, off)
        return out


def episode_errors(twin, ds, p, episodes=None):
    """Mean absolute tracking error per joint (dataset units), over the chosen episodes."""
    twin.apply(p)
    eps = ds.episodes if episodes is None else [ds.episodes[i] for i in episodes]
    errs = []
    for a, s in eps:
        sim = twin.replay(a, s, ds.fps, ds.units, p)
        errs.append(np.nanmean(np.abs(sim[1:] - s[1:]), axis=0))
    return np.mean(errs, axis=0)
