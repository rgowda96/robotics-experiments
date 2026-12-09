"""
Pre-flight: run a command sequence (a policy rollout, a teleop recording, a planned motion) on
your calibrated twin before it touches the real arm, and get the numbers nobody gives you:

  * how the real arm will actually move (tracking error vs the command, from the calibrated twin)
  * servo load: % of torque limit per joint over time, time spent above 80%, longest stretch
  * payload margin: how much extra mass the gripper could carry at the worst moment
  * joint-limit contacts

    twinfit-preflight path/to/dataset --params my_twin/twinfit_params.json [--episodes 0 3]
"""
import argparse
import json

import mujoco
import numpy as np

from .core import JOINTS, Params, Twin, load_dataset

RATED_NM = 2.94     # STS3215 stall torque used by the stock SO-101 model (12 V follower)
HOLD_HIGH = 0.5     # holding (gravity) load above this fraction of rated torque heats the servo
SUSTAIN_S = 2.0     # continuous high holding load longer than this is flagged
SAFETY = 0.8        # payload margin keeps 20% of rated torque in reserve


def _params(path):
    raw = json.load(open(path))
    return Params(**{k: (dict(v) if isinstance(v, dict) else v) for k, v in raw.items()})


def analyse(twin: Twin, p: Params, actions, start_state, fps, units):
    """Drive the twin with the commands; return per-frame torque fraction, payload margin and
    tracking deviation from the command."""
    m, d = twin.m, twin.d
    twin.apply(p)
    off = np.array([p.offset[j] for j in JOINTS])
    bias = np.array([p.cmd_bias[j] for j in JOINTS])
    cmd = twin.to_rad(actions + bias, units, off)
    q0 = twin.to_rad(start_state, units, off)
    mujoco.mj_resetData(m, d)
    for k, qa in enumerate(twin.qadr):
        d.qpos[qa] = q0[k]
    d.ctrl[twin.aid] = q0
    mujoco.mj_forward(m, d)
    sub = max(1, int(round(1.0 / (fps * m.opt.timestep))))
    nd = p.delay_s * fps
    lo, frac = int(np.floor(nd)), nd - np.floor(nd)
    lim = np.array([p.force[j] for j in JOINTS])
    site = m.site("gripperframe").id
    jacp = np.zeros((3, m.nv))
    hold, sat, margin, track, at_limit = [], [], [], [], []
    rng = np.array([m.jnt_range[i] for i in twin.jid])
    for t in range(1, len(actions)):
        tgt = (1 - frac) * cmd[max(0, t - 1 - lo)] + frac * cmd[max(0, t - 2 - lo)]
        d.ctrl[twin.aid] = tgt
        mujoco.mj_step(m, d, nstep=sub)
        mujoco.mj_rnePostConstraint(m, d)
        g = np.abs(d.qfrc_bias[twin.dadr])                       # torque needed to hold against gravity
        hold.append(g / RATED_NM)
        sat.append(np.abs(d.actuator_force[twin.aid]) >= 0.99 * lim)
        mujoco.mj_jacSite(m, d, jacp, None, site)
        per_kg = np.abs(jacp[2, twin.dadr]) * 9.81                # extra holding torque per kg at the gripper
        spare = np.maximum(SAFETY * RATED_NM - g, 0.0)
        ok = per_kg > 1e-4
        margin.append(float(np.min(spare[ok] / per_kg[ok])) if ok.any() else float("inf"))
        q = np.array([d.qpos[qa] for qa in twin.qadr])
        track.append(np.abs(twin.to_units(q, units, off) - actions[max(0, t - 1)]))
        at_limit.append((q <= rng[:, 0] + 0.02) | (q >= rng[:, 1] - 0.02))
    return np.array(hold), np.array(sat), np.array(margin), np.array(track), np.array(at_limit)


NICE = {"shoulder_pan": "Shoulder pan", "shoulder_lift": "Shoulder lift", "elbow_flex": "Elbow",
        "wrist_flex": "Wrist flex", "wrist_roll": "Wrist roll"}


def max_payload_full_extension(twin=None):
    """Static check: the most the gripper can hold at the arm's worst pose (no reserve)."""
    tw = twin or Twin()
    m, d = tw.m, tw.d
    site, jac, best = m.site("gripperframe").id, np.zeros((3, m.nv)), np.inf
    for sl in np.linspace(-1.7, 1.7, 35):
        for el in np.linspace(-1.6, 1.6, 33):
            d.qpos[:] = 0; d.qvel[:] = 0
            d.qpos[tw.qadr[1]], d.qpos[tw.qadr[2]] = sl, el
            mujoco.mj_forward(m, d)
            g = np.abs(d.qfrc_bias[tw.dadr])
            mujoco.mj_jacSite(m, d, jac, None, site)
            pk = np.abs(jac[2, tw.dadr]) * 9.81
            ok = pk > 1e-4
            best = min(best, float(np.min((RATED_NM - g[ok]) / pk[ok])))
    return best


def summarise(hold, sat, margin, track, at_limit, fps):
    out = {"joints": {}}
    for i, j in enumerate(JOINTS):
        hi = hold[:, i] >= HOLD_HIGH
        longest, cur = 0, 0
        for h in hi:
            cur = cur + 1 if h else 0
            longest = max(longest, cur)
        out["joints"][j] = dict(peak_hold=round(float(hold[:, i].max()), 3),
                                mean_hold=round(float(hold[:, i].mean()), 3),
                                longest_high_hold_s=round(longest / fps, 2),
                                saturated_s=round(float(sat[:, i].sum() / fps), 2),
                                lag_error=round(float(track[:, i].mean()), 2),
                                limit_contact_s=round(float(at_limit[:, i].sum() / fps), 2))
    finite = margin[np.isfinite(margin)]
    out["payload_margin_kg_worst"] = round(float(finite.min()), 3) if len(finite) else None
    out["payload_margin_kg_median"] = round(float(np.median(finite)), 3) if len(finite) else None
    out["payload_margin_t"] = round(float(np.argmin(np.where(np.isfinite(margin), margin, np.inf)) / fps), 2) if len(finite) else None
    warn, notes = [], []
    for j, s in out["joints"].items():
        if s["longest_high_hold_s"] >= SUSTAIN_S:
            warn.append(f"{NICE[j]}: holds over {int(100 * HOLD_HIGH)}% of rated torque against gravity for "
                        f"{s['longest_high_hold_s']:.1f} s straight (heat build-up)")
        if s["limit_contact_s"] > 0.2:
            warn.append(f"{NICE[j]}: pressed against its joint limit for {s['limit_contact_s']:.1f} s")
        if s["saturated_s"] > 0.3:
            notes.append(f"{NICE[j]}: servo maxed out for {s['saturated_s']:.1f} s on fast moves, so the real arm lags there")
    if out["payload_margin_kg_worst"] is not None and out["payload_margin_kg_worst"] < 0.15:
        warn.append(f"only {1000 * out['payload_margin_kg_worst']:.0f} g of payload margin at t = {out['payload_margin_t']} s")
    out["warnings"], out["notes"] = warn, notes
    out["verdict"] = "caution" if warn else "clear"
    return out


def run_preflight(dataset, params_path, episodes=None, max_episodes=50):
    ds = load_dataset(dataset, max_episodes=max_episodes)
    p = _params(params_path)
    tw = Twin()
    episodes = episodes if episodes else list(range(len(ds.episodes)))
    reports = {}
    for e in episodes:
        a, s = ds.episodes[e]
        reports[e] = summarise(*analyse(tw, p, a, s[0], ds.fps, ds.units), ds.fps)
    return reports


def main(argv=None):
    ap = argparse.ArgumentParser(prog="twinfit-preflight", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--params", required=True)
    ap.add_argument("--episodes", type=int, nargs="*")
    ap.add_argument("--json", help="write the full report here")
    a = ap.parse_args(argv)
    reps = run_preflight(a.dataset, a.params, a.episodes)
    for e, r in reps.items():
        flag = "CAUTION" if r["warnings"] else "clear"
        print(f"episode {e}: {flag}; payload margin worst {r['payload_margin_kg_worst']} kg")
        for w in r["warnings"]:
            print(f"   ! {w}")
        for n in r["notes"]:
            print(f"   - {n}")
    if a.json:
        json.dump({str(k): v for k, v in reps.items()}, open(a.json, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
