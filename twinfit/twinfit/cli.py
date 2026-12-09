"""twinfit: calibrate a MuJoCo SO-101 twin from a recorded LeRobot dataset.

    twinfit lerobot/svla_so101_pickplace --out twin/
    twinfit path/to/local/dataset --out twin/ --max-episodes 30
"""
import argparse
import json
import os
import time

import numpy as np

from .core import JOINTS, Params, Twin, episode_errors, load_dataset
from .export import write_model
from .fit import fit
from .report import write_report


def run(argv=None):
    ap = argparse.ArgumentParser(prog="twinfit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="local LeRobot dataset folder or Hugging Face dataset id")
    ap.add_argument("--out", default="twinfit_out", help="output folder")
    ap.add_argument("--max-episodes", type=int, default=30)
    ap.add_argument("--test-every", type=int, default=3, help="hold out every Nth episode for testing")
    ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--no-copy-meshes", action="store_true", help="reference the packaged meshes instead")
    a = ap.parse_args(argv)

    print(f"Loading {a.dataset} ...")
    ds = load_dataset(a.dataset, max_episodes=a.max_episodes)
    n = len(ds.episodes)
    if n < 3:
        raise SystemExit(f"Need at least 3 episodes, found {n}.")
    test = list(range(a.test_every - 1, n, a.test_every))
    train = [i for i in range(n) if i not in test]
    print(f"  {n} episodes at {ds.fps:.0f} fps, units: {ds.units}; fitting on {len(train)}, testing on {len(test)}")

    twin = Twin()
    t0 = time.time()
    print("Fitting ...")
    p = fit(twin, ds, train, sweeps=a.sweeps)
    secs = time.time() - t0

    base, e_base = Params(), episode_errors(twin, ds, Params(), test)
    e_cal = episode_errors(twin, ds, p, test)
    ex = max(test, key=lambda i: len(ds.episodes[i][0]))
    act, st = ds.episodes[ex]
    twin.apply(base); sim_b = twin.replay(act, st, ds.fps, ds.units, base)
    twin.apply(p); sim_c = twin.replay(act, st, ds.fps, ds.units, p)
    traces = [(st[:, i], sim_b[:, i], sim_c[:, i]) for i in range(len(JOINTS))]

    os.makedirs(a.out, exist_ok=True)
    xml = write_model(p, a.out, copy_meshes=not a.no_copy_meshes)
    write_report(os.path.join(a.out, "report.html"), ds, twin, p, train, test, e_base, e_cal, traces, secs)
    summary = dict(dataset=a.dataset, episodes=n, train=train, test=test, units=ds.units,
                   heldout_error_stock={j: round(float(e), 4) for j, e in zip(JOINTS, e_base)},
                   heldout_error_calibrated={j: round(float(e), 4) for j, e in zip(JOINTS, e_cal)},
                   reduction_pct=round(float(100 * (1 - e_cal.mean() / e_base.mean())), 1),
                   fit_seconds=round(secs, 1))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(f"\nHeld-out mean error: stock {e_base.mean():.3f} -> calibrated {e_cal.mean():.3f} "
          f"({summary['reduction_pct']:.0f}% lower); command delay {1000 * p.delay_s:.0f} ms")
    print(f"Wrote {xml}\n      {os.path.join(a.out, 'twinfit_params.json')}\n      {os.path.join(a.out, 'report.html')}")
    return summary


def main(argv=None):
    run(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
