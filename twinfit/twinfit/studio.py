"""
TwinFit Studio: fork reality.

Reality gives you one timeline. A twin calibrated to your own recordings lets you take any
real moment and ask "what if": faster motion, a heavier payload, a worn servo, a fixed
calibration. Each fork starts from the real recorded state and is driven by the real recorded
commands (modified by the what-if), so it is anchored to what your robot actually did.
It also shows what the real arm never recorded: the torque in every joint.

    twinfit-studio samples/so101_pickplace --params my_twin/twinfit_params.json --out studio/

writes studio/index.html + studio/data.json, a self-contained app for your robot.
"""
import argparse
import json
import os
import shutil

import mujoco
import numpy as np

from .core import JOINTS, Params, Twin, episode_errors, load_dataset
from .preflight import analyse as pf_analyse, summarise as pf_summarise

BODIES = ["base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper"]
HORIZON_S = 3.0

WHATIFS = [
    ("asis", "As recorded", "The real commands, replayed from this moment"),
    ("fast", "1.5x faster", "The same motion, executed 1.5 times faster"),
    ("payload", "+300 g payload", "Carrying 300 g more in the gripper"),
    ("worn", "Worn servos", "60 ms more lag and 40% softer servos"),
    ("fixcal", "Calibration fixed", "Leader/follower mismatch removed"),
    ("weak", "Weak power supply", "40% less torque available"),
    ("bump", "Shoulder bump", "A 0.3 s push on the shoulder command"),
]


def _load_params(path):
    raw = json.load(open(path))
    return Params(**{k: (dict(v) if isinstance(v, dict) else v) for k, v in raw.items()})


class _Runner:
    def __init__(self, p: Params):
        self.base = p
        self.tw = Twin()
        m = self.tw.m
        self.bids = [m.body(b).id for b in BODIES]
        self.site = m.site("gripperframe").id
        self.grip_body = m.body("gripper").id
        self.grip_mass = float(m.body_mass[self.grip_body])

    def run(self, ds, a, s, t0, frames, whatif, record_torque=True):
        """Simulate from the real state at frame t0 for `frames` frames under a what-if."""
        p = self.base.copy()
        cmd_units = a.copy()
        if whatif == "worn":
            p.delay_s += 0.06
            for j in JOINTS:
                p.kp[j] *= 0.6
        if whatif == "weak":
            for j in JOINTS:
                p.force[j] *= 0.6
        if whatif == "fixcal":
            for j in JOINTS:
                p.cmd_bias[j] = 0.0
        if whatif == "fast":                         # time-compress the commands after t0
            idx = np.clip(t0 + (np.arange(len(a) - t0) * 1.5).round().astype(int), 0, len(a) - 1)
            cmd_units = np.vstack([a[:t0], a[idx]])
        if whatif == "bump":
            k = np.arange(len(a))
            cmd_units = a.copy()
            cmd_units[(k >= t0 + 5) & (k < t0 + 5 + int(0.3 * ds.fps)), 1] += 15.0
        tw, m, d = self.tw, self.tw.m, self.tw.d
        tw.apply(p)
        m.body_mass[self.grip_body] = self.grip_mass + (0.3 if whatif == "payload" else 0.0)
        mujoco.mj_setConst(m, d)
        off = np.array([p.offset[j] for j in JOINTS])
        bias = np.array([p.cmd_bias[j] for j in JOINTS])
        cmd = tw.to_rad(cmd_units + bias, ds.units, off)
        q_real = tw.to_rad(s, ds.units, off)
        qd0 = (q_real[t0] - q_real[max(0, t0 - 1)]) * ds.fps
        mujoco.mj_resetData(m, d)
        for k, (qa, da) in enumerate(zip(tw.qadr, tw.dadr)):
            d.qpos[qa], d.qvel[da] = q_real[t0, k], qd0[k]
        sub = max(1, int(round(1.0 / (ds.fps * m.opt.timestep))))
        nd = p.delay_s * ds.fps
        lo, frac = int(np.floor(nd)), nd - np.floor(nd)
        sent = lambda t: (1 - frac) * cmd[max(0, t - lo)] + frac * cmd[max(0, t - 1 - lo)]
        d.ctrl[tw.aid] = sent(t0 - 1)
        mujoco.mj_forward(m, d)
        q_out, pts, tq = [], [], []

        def rec():
            q = np.array([d.qpos[qa] for qa in tw.qadr])
            q_out.append(tw.to_units(q, ds.units, off))
            pts.append(np.vstack([d.xpos[b] for b in self.bids] + [d.site_xpos[self.site]]))
            tq.append(np.abs(d.actuator_force[tw.aid]) / np.array([p.force[j] for j in JOINTS]))
        rec()
        for t in range(t0 + 1, min(len(a), t0 + 1 + frames)):
            d.ctrl[tw.aid] = sent(t - 1)
            mujoco.mj_step(m, d, nstep=sub)
            rec()
        m.body_mass[self.grip_body] = self.grip_mass
        mujoco.mj_setConst(m, d)
        return np.array(q_out), np.array(pts), np.array(tq)


def build(dataset, params_path, out_dir, episodes=None, fork_every_s=0.5, max_episodes=30):
    ds = load_dataset(dataset, max_episodes=max_episodes)
    p = _load_params(params_path)
    summary_path = os.path.join(os.path.dirname(params_path), "summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    test = summary.get("test") or list(range(2, len(ds.episodes), 3))
    episodes = episodes or test[:4]
    R = _Runner(p)
    H = int(HORIZON_S * ds.fps)

    # trust: how far the twin drifts from reality over the horizon, on held-out episodes
    hor = np.zeros(H + 1); cnt = 0
    for e in test:
        a, s = ds.episodes[e]
        for t0 in range(5, len(a) - H - 1, int(ds.fps / 2)):
            q, _, _ = R.run(ds, a, s, t0, H, "asis")
            hor[:len(q)] += np.abs(q - s[t0:t0 + len(q)]).mean(1); cnt += 1
    hor = (hor / max(cnt, 1)).round(3).tolist()

    eps = []
    for e in episodes:
        a, s = ds.episodes[e]
        full_q, full_pts, full_tq = R.run(ds, a, s, 0, len(a), "asis")
        # positions of the real arm: kinematics of the recorded joint angles
        off = np.array([p.offset[j] for j in JOINTS])
        tw = R.tw
        real_pts = []
        for t in range(len(s)):
            q = tw.to_rad(s[t], ds.units, off)
            for k, qa in enumerate(tw.qadr):
                tw.d.qpos[qa] = q[k]
            mujoco.mj_kinematics(tw.m, tw.d)
            real_pts.append(np.vstack([tw.d.xpos[b] for b in R.bids] + [tw.d.site_xpos[R.site]]))
        forks = {}
        for t0 in range(0, len(a) - 15, int(fork_every_s * ds.fps)):
            for key, _, _ in WHATIFS:
                q, pts, tq = R.run(ds, a, s, t0, H, key)
                forks[f"{t0}:{key}"] = dict(q=np.round(q, 2).tolist(), p=np.round(pts, 4).tolist(),
                                            tq=np.round(tq, 3).tolist())
        hold, sat, margin, track, at_lim = pf_analyse(Twin(), p, a, s[0], ds.fps, ds.units)
        pre = pf_summarise(hold, sat, margin, track, at_lim, ds.fps)
        pre["margin_series"] = [None if not np.isfinite(v) else round(float(v), 3) for v in margin]
        pre["hold_series"] = np.round(hold, 3).tolist()
        eps.append(dict(index=e, frames=len(a), real_q=np.round(s, 2).tolist(), preflight=pre,
                        real_p=np.round(real_pts, 4).tolist(), real_tq=np.round(full_tq, 3).tolist(),
                        forks=forks))
    data = dict(dataset=str(dataset), fps=ds.fps, units=ds.units, joints=JOINTS, bodies=BODIES + ["tip"],
                whatifs=[dict(key=k, label=l, desc=dsc) for k, l, dsc in WHATIFS], fork_every=int(fork_every_s * ds.fps),
                horizon=H, trust=hor, params=p.to_json(), summary=summary, episodes=eps)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(data, open(os.path.join(out_dir, "data.json"), "w"), separators=(",", ":"))
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "studio.html"),
                os.path.join(out_dir, "index.html"))
    return os.path.join(out_dir, "index.html")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="twinfit-studio", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--params", required=True, help="twinfit_params.json from `twinfit`")
    ap.add_argument("--out", default="twinfit_studio")
    ap.add_argument("--episodes", type=int, nargs="*")
    a = ap.parse_args(argv)
    path = build(a.dataset, a.params, a.out, a.episodes)
    print(f"Studio written to {path}. Serve the folder (python -m http.server) and open index.html.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
