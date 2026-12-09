"""Fit the twin's actuator parameters to recorded episodes (system identification)."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .core import GRAVITY_JOINTS, JOINTS, Params, episode_errors

# search bounds, in the space the optimiser sees (log for scale-type parameters)
BOUNDS = {"kp": (np.log(30.0), np.log(5000.0)), "kv": (np.log(0.02), np.log(30.0)),
          "force": (np.log(0.3), np.log(15.0)), "frictionloss": (np.log(1e-4), np.log(3.0)),
          "armature": (np.log(1e-4), np.log(0.3)), "offset": (-0.35, 0.35), "cmd_bias": (-10.0, 10.0)}


LINEAR = ("offset", "cmd_bias")


def _keys(joint):
    return ["kp", "kv", "force", "frictionloss", "armature", "cmd_bias"] + (["offset"] if joint in GRAVITY_JOINTS else [])


def _get(p, joint, keys):
    return np.array([getattr(p, k)[joint] if k in LINEAR else np.log(getattr(p, k)[joint]) for k in keys])


def _set(p, joint, keys, x):
    for k, v in zip(keys, x):
        lo, hi = BOUNDS[k]
        v = float(np.clip(v, lo, hi))
        if k in LINEAR:
            getattr(p, k)[joint] = v
        else:
            getattr(p, k)[joint] = float(np.exp(v))


def fit(twin, ds, train, p0=None, sweeps=2, log=print):
    """Coordinate-wise system identification on the training episodes.
    1) global command delay, 2) each joint's servo gains, limits, friction, armature and
    (for gravity-loaded joints) calibration offset, 3) delay again."""
    p = (p0 or Params()).copy()
    total = lambda q: float(np.mean(episode_errors(twin, ds, q, train)))

    def fit_delay(lo, hi):
        def f(dl):
            q = p.copy(); q.delay_s = dl
            return total(q)
        r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 2e-3})
        p.delay_s = float(r.x)
        return r.fun

    e0 = total(p)
    log(f"  start: mean error {e0:.3f}")
    e = fit_delay(0.0, 0.3)
    log(f"  command delay {1000 * p.delay_s:.0f} ms: mean error {e:.3f}")
    for s in range(sweeps):
        for j_i, j in enumerate(JOINTS):
            keys = _keys(j)

            def f(x):
                q = p.copy(); _set(q, j, keys, x)
                err = episode_errors(twin, ds, q, train)
                return float(err[j_i] + 0.2 * err.mean())          # own joint, plus coupling
            x0 = _get(p, j, keys)
            r = minimize(f, x0, method="Nelder-Mead",
                         options={"maxfev": 160 if s == 0 else 100, "xatol": 1e-3, "fatol": 1e-4,
                                  "initial_simplex": _simplex(x0, keys)})
            _set(p, j, keys, r.x)
        e = fit_delay(max(0.0, p.delay_s - 0.05), p.delay_s + 0.05)
        log(f"  sweep {s + 1}: mean error {e:.3f} (delay {1000 * p.delay_s:.0f} ms)")
    return p


def _simplex(x0, keys):
    step = {"kp": 0.7, "kv": 0.9, "force": 0.6, "frictionloss": 1.5, "armature": 1.0, "offset": 0.08,
            "cmd_bias": 1.5}
    s = [x0]
    for i, k in enumerate(keys):
        x = x0.copy(); x[i] += step[k]; s.append(x)
    return np.array(s)
