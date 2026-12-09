"""
Run the whole TwinProof pipeline on the box-pushing scene and write a Reality Passport.

    python run_demo.py            # full run, about 3 minutes on 2 CPU cores
    python run_demo.py --quick    # smaller run for a smoke test

Outputs go to results/: passport.json, REPORT.md and four figures.
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import core
from scipy.stats import binom

from core import (PROBES, RealRobot, ResidualJuror, Twin, choose_probe, clopper_pearson_lower,
                  cusum, failure_search, interval, lower_bounds, physics_mean_prediction,
                  physics_p_success, physics_predict, ppi_lower, probe_predictions, real_probe,
                  task_success_per_hypothesis)
from core import PHYSICS_A, Scene, Site, policy, sample_conditions, success, CFG, SCENE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results" if SCENE == "pusher" else "results_humanoid")
HUM = SCENE == "humanoid"
BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#2b2b2b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "lines.linewidth": 2})


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(quick=False):
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(7)
    robot = RealRobot(seed=11)
    if HUM:   # a humanoid episode costs ~40x a pusher episode, so the run is smaller
        n_S, n_pool, n_rep, n_cert = (20, 300, 6, 300) if quick else (40, 800, 12, 1000)
    else:
        n_S, n_pool, n_rep, n_cert = (30, 800, 15, 300) if quick else (60, 4000, 40, 1000)

    # ---------------------------------------------------------------- truth (for checking only)
    log("Ground truth: running the hidden 'real world' on the deployment pool (validation only)")
    pool = sample_conditions(rng, n_pool)
    y_pool = success(RealRobot(seed=99).run(pool)).astype(float)
    true_rate = float(y_pool.mean())
    generic = Scene(Site(physics=PHYSICS_A))
    generic_rate = float(np.mean([success(generic.rollout(x0, m, policy(x0))) for x0, m in pool[:300 if HUM else 600]]))
    log(f"  real success {true_rate:.3f}; developers' generic simulator says {generic_rate:.3f}")

    # ---------------------------------------------------------------- 1. capture
    log("1. Capture: twin with uncertain friction and drive strength")
    twin = Twin.from_prior("A")
    conds_S = sample_conditions(rng, n_S)
    S = task_success_per_hypothesis(twin, conds_S)
    prior_iv = interval(twin.weight, S)
    log(f"  {len(twin.weight)} hypotheses; predicted success 90% range {prior_iv[0]:.2f}-{prior_iv[1]:.2f}")

    # ---------------------------------------------------------------- 2. probe
    log("2. Probe: compare probe-selection strategies, then run the chosen probes on the robot")
    probe_pred = probe_predictions(twin)
    bench_robot = RealRobot(seed=5)
    real_outcomes = [[real_probe(bench_robot, p) for _ in range(6 if quick else 12)] for p in PROBES]
    curves = {}
    for strat in ("decision", "parameter", "random"):
        widths, errs = [], []
        for rep in range(10 if quick else 30):
            r = np.random.default_rng(1000 + rep)
            w = twin.weight.copy()
            t = Twin(twin.friction, twin.drive, w, "A")
            used, wd, er = [], [np.subtract(*interval(t.weight, S)[::-1])], [abs(t.weight @ S - true_rate)]
            for _ in range(4):
                j = choose_probe(t, probe_pred, strat, S, r, used)
                used.append(j)
                y = real_outcomes[j][r.integers(len(real_outcomes[j]))]
                t.update(probe_pred[:, [j]], np.array([y]))
                wd.append(np.subtract(*interval(t.weight, S)[::-1]))
                er.append(abs(t.weight @ S - true_rate))
            widths.append(wd)
            errs.append(er)
        curves[strat] = (np.mean(widths, 0), np.mean(errs, 0))
        log(f"  {strat:9s}: range width after 3 probes {curves[strat][0][3]:.3f}, error {curves[strat][1][3]:.3f}")

    used, probe_log = [], []
    for _ in range(3):
        j = choose_probe(twin, probe_pred, "decision", S, rng, used)
        used.append(j)
        y = real_probe(robot, PROBES[j])
        twin.update(probe_pred[:, [j]], np.array([y]))
        probe_log.append(dict(box_start=PROBES[j][0], mass_kg=PROBES[j][1], speed=PROBES[j][2],
                              push_s=PROBES[j][3], measured_x=round(y, 4)))
    post_iv = interval(twin.weight, S)
    summ = twin.summary()
    log(f"  after 3 real probes: friction {summ['friction'][0]:.3f}±{summ['friction'][1]:.3f}, "
        f"drive {summ['drive'][0]:.3f}±{summ['drive'][1]:.3f}; success range {post_iv[0]:.2f}-{post_iv[1]:.2f}")

    # ---------------------------------------------------------------- 3. jurors
    log("3. Jurors: physics A, physics B, and a learned model fitted to logged real episodes")
    twin_b = Twin.from_prior("B")
    pred_b = probe_predictions(twin_b, [PROBES[j] for j in used])
    twin_b.update(pred_b, np.array([p["measured_x"] for p in probe_log]))
    # Existing real logs: all loads, but only from the robot's usual starting spots (first 55% of starts)
    x_lo, x_hi = CFG["x0"]
    log_conds = np.column_stack([rng.uniform(x_lo, x_lo + 0.55 * (x_hi - x_lo), 40), rng.uniform(*CFG["mass"], 40)])
    log_speeds = [policy(x0) + rng.normal(0, 0.06) for x0 in log_conds[:, 0]]
    log_y = RealRobot(seed=21).run(log_conds, log_speeds)      # existing teleop/deployment logs
    idx_top = twin.top()
    w_top = twin.weight[idx_top] / twin.weight[idx_top].sum()
    log_phys = w_top @ twin.predict(log_conds, log_speeds, idx=idx_top)
    gp = ResidualJuror(np.column_stack([log_conds, log_speeds]), log_y, log_phys)

    xs, ms = np.linspace(*CFG["x0"], 4 if HUM else 6), np.linspace(*CFG["mass"], 6 if HUM else 9)
    grid = np.array([(x, m) for m in ms for x in xs])
    pA, yA = physics_predict(twin, grid)
    pB, pC = physics_p_success(twin_b, grid), gp.p_success(grid, yA)
    spread = np.max([pA, pB, pC], 0) - np.min([pA, pB, pC], 0)
    trusted = spread <= 0.25
    p_real = success(RealRobot(seed=31).run(np.repeat(grid, n_rep, 0))).reshape(len(grid), n_rep).mean(1)
    errA = np.abs(pA - p_real)
    corr = float(np.corrcoef(spread, errA)[0, 1])
    log(f"  trusted cells {trusted.sum()}/{len(grid)}; twin error trusted {errA[trusted].mean():.3f} "
        f"vs flagged {errA[~trusted].mean():.3f}; corr(disagreement, error) {corr:.2f}")

    # ---------------------------------------------------------------- 4. attack
    log("4. Attack: search for failures, label each trusted or flagged, check a few for real")
    fails = failure_search(twin, rng, n_start=300 if quick else 600)[:10]
    catalogue = []
    for (x0, m), miss in fails:
        cell = int(np.argmin((grid[:, 0] - x0) ** 2 / CFG['cell'][0]**2 + (grid[:, 1] - m) ** 2 / CFG['cell'][1]**2))
        real_fail = 1 - success(RealRobot(seed=int(1e3 * x0 + m * 7)).run(np.tile([x0, m], (10, 1)))).mean()
        catalogue.append(dict(box_start=round(float(x0), 3), mass_kg=round(float(m), 2),
                              twin_miss_m=round(float(miss), 3), trusted=bool(trusted[cell]),
                              real_failure_rate=round(float(real_fail), 2)))
    tr = [c["real_failure_rate"] for c in catalogue if c["trusted"]]
    fl = [c["real_failure_rate"] for c in catalogue if not c["trusted"]]
    log(f"  {len(catalogue)} failures; real repro trusted {np.mean(tr) if tr else float('nan'):.2f} "
        f"flagged {np.mean(fl) if fl else float('nan'):.2f}")

    # ---------------------------------------------------------------- 5. certify
    log("5. Certify: twin predictions on the whole deployment pool + a few real trials")
    fA, yA_pool = physics_predict(twin, pool)
    f_pool = np.clip(gp.p_success(pool, yA_pool), 0.0, 1.0)    # hybrid: physics + learned correction
    log(f"  predicted success: physics twin {fA.mean():.3f}, hybrid {f_pool.mean():.3f}; truth {true_rate:.3f}")
    np.savez(os.path.join(OUT, "pool_cache.npz"), pool=pool, y_pool=y_pool, fA=fA, f_pool=f_pool)
    bench = {}
    for n in (20, 40, 80, 160, 320):
        lbs = lower_bounds(f_pool, y_pool, n, np.random.default_rng(n), reps=n_cert)
        bench[n] = {k: dict(mean_lower_bound=float(v.mean()), coverage=float((v <= true_rate).mean()))
                    for k, v in lbs.items()}
        log("  n=%-3d " % n + "  ".join(f"{k} LB {d['mean_lower_bound']:.3f} cov {d['coverage']:.2f}"
                                        for k, d in bench[n].items()))
    # How many real-only trials give the same average bound? (exact, from the binomial)
    ns_cp = np.arange(10, 1001, 5)
    cp_mean = np.array([sum(binom.pmf(k, n, true_rate) * clopper_pearson_lower(k, n)
                            for k in range(n + 1)) for n in ns_cp])
    equiv = {n: int(np.interp(bench[n]["ppi_uniform"]["mean_lower_bound"], cp_mean, ns_cp))
             for n in bench}
    log("  real-only trials needed for the same bound: " +
        ", ".join(f"{n} with twin = {e} without" for n, e in equiv.items()))
    n_cert_real = 40
    cert_idx = rng.integers(len(pool), size=n_cert_real)
    y_cert = success(robot.run(pool[cert_idx])).astype(float)
    lb, est = ppi_lower(f_pool, y_cert, f_pool[cert_idx])
    lb_real_only = clopper_pearson_lower(int(y_cert.sum()), n_cert_real)
    log(f"  passport: estimate {est:.3f}, 95% lower bound {lb:.3f} (same trials, real only: "
        f"{lb_real_only:.3f}; truth {true_rate:.3f}); real trials used {robot.trials}")

    # ---------------------------------------------------------------- 6. monitor
    log("6. Monitor: 40 days in shadow mode; the floor gets polished from day 20 (plus a no-drift control)")
    days, per_day = (30, 10) if quick else (40, 12 if HUM else 15)
    CAL_DAYS = 10

    def hybrid_mean(c):
        feats = np.column_stack([c, [policy(x0) for x0 in c[:, 0]]])
        return physics_mean_prediction(twin, c) + gp.predict(feats)[0]

    def monitor(scale, seed, measure=False):
        r = np.random.default_rng(seed)
        mon, chk = RealRobot(seed=seed + 1), RealRobot(seed=seed + 2)
        resid, exp_succ = [], []
        for d in range(days):
            c = sample_conditions(r, per_day)
            mon.friction_scale = scale[d]
            resid.append(mon.run(c) - hybrid_mean(c))
            if measure:
                chk.friction_scale = scale[d]
                exp_succ.append(success(chk.run(pool[:(100 if HUM else 400) if quick else (200 if HUM else 1500)])).mean())
        resid = np.array(resid)
        cal = resid[:CAL_DAYS].ravel()              # first days = calibration of the residuals
        lo, hi = np.percentile(cal, [5, 95])        # clip outliers so one odd episode can't alarm
        resid, cal = np.clip(resid, lo, hi), np.clip(cal, lo, hi)
        # the calibration mean is itself uncertain; count that, or it acts like a permanent offset
        se = cal.std(ddof=1) * np.sqrt(1 / per_day + 1 / len(cal))
        path, alarm = cusum((resid.mean(1)[CAL_DAYS:] - cal.mean()) / se, k=0.75, h=5.0)
        return path, (None if alarm is None else int(alarm + CAL_DAYS)), exp_succ

    scale = np.array([1.0 if d < 20 else max(0.65, 1 - 0.025 * (d - 19)) for d in range(days)])
    path, alarm_day, exp_succ = monitor(scale, 41, measure=True)
    control_alarms = [monitor(np.ones(days), 500 + k)[1] for k in range(3 if quick else (6 if HUM else 20))]
    false_alarms = sum(a is not None for a in control_alarms)
    breach = next((d for d in range(days) if exp_succ[d] < lb), None)
    log(f"  drift starts day 20; alarm day {alarm_day}; success below the bound from day {breach}; "
        f"false alarms in {false_alarms}/{len(control_alarms)} no-drift runs")
    day_succ = exp_succ

    # ---------------------------------------------------------------- outputs
    passport = {
        "robot_policy": "walking humanoid pushing a crate, policy() in humanoid.py" if HUM else "box pusher, checkpoint policy() in sim.py",
        "site": "simulated warehouse aisle (hidden truth in core.REAL_SITE)",
        "claim": f"Real success rate is at least {lb:.1%} with 95% confidence "
                 f"(point estimate {est:.1%}).",
        "real_trials_used": robot.trials,
        "breakdown": {"installation_probes": 3, "certification_trials": n_cert_real},
        "same_trials_without_twin_lower_bound": round(lb_real_only, 4),
        "conditions_of_validity": {
            "start_m": list(CFG["x0"]), "load_kg": list(CFG["mass"]),
            "floor_friction_identified": [round(summ["friction"][0] - 2 * summ["friction"][1], 3),
                                          round(summ["friction"][0] + 2 * summ["friction"][1], 3)],
            "drive_strength_identified": [round(summ["drive"][0] - 2 * summ["drive"][1], 3),
                                          round(summ["drive"][0] + 2 * summ["drive"][1], 3)],
            "void_if": "shadow-mode drift alarm fires, or floor surface / robot hardware changes",
        },
        "trust_map": {"cells_trusted": int(trusted.sum()), "cells_total": int(len(grid)),
                      "flagged": [dict(box_start=round(float(x), 3), mass_kg=round(float(m), 2),
                                       juror_spread=round(float(s), 2))
                                  for (x, m), s, t in zip(grid, spread, trusted) if not t]},
        "failure_catalogue": catalogue,
        "installation_probes": probe_log,
        "validation_against_hidden_truth": {
            "true_success_rate": round(true_rate, 4),
            "generic_simulator_predicted": round(generic_rate, 4),
            "bound_holds": bool(lb <= true_rate),
            "drift_alarm_day": alarm_day, "drift_start_day": 20, "bound_breached_day": breach,
            "false_alarms_no_drift": f"{false_alarms}/{len(control_alarms)}",
            "real_only_trials_for_same_bound": {str(k): v for k, v in equiv.items()},
        },
    }
    with open(os.path.join(OUT, "passport.json"), "w") as fh:
        json.dump(passport, fh, indent=2)

    make_figures(curves, prior_iv, grid, xs, ms, p_real, pA, spread, trusted, bench, true_rate,
                 generic_rate, day_succ, exp_succ, path, alarm_day, lb, days)
    write_report(passport, curves, bench, corr, errA, trusted, true_rate, generic_rate, est, lb,
                 summ, catalogue, alarm_day, breach, equiv, fA.mean(), f_pool.mean(), lb_real_only,
                 false_alarms, len(control_alarms), n_cert)
    core.close_pool()
    log("Done. See results/REPORT.md")
    return passport


def make_figures(curves, prior_iv, grid, xs, ms, p_real, pA, spread, trusted, bench, true_rate,
                 generic_rate, day_succ, exp_succ, path, alarm_day, lb, days):
    # Probing
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    names = {"decision": ("Task-focused probes (TwinProof)", BLUE),
             "parameter": ("Parameter-focused probes (classic sys-id)", ORANGE),
             "random": ("Random probes", AQUA)}
    for k, (lab, col) in names.items():
        ax.plot(range(5), curves[k][0], color=col, marker="o", markersize=5, label=lab)
    ax.set_xticks(range(5))
    ax.set_xlabel("Real probe pushes at installation")
    ax.set_ylabel("Width of 90% range of predicted\nsuccess rate (percentage points)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}"))
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Which pokes shrink doubt about success fastest", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "probing.png"), dpi=160)
    plt.close(fig)

    # Trust map
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True)
    shape = (len(ms), len(xs))
    hx, hm = (xs[1] - xs[0]) / 2, (ms[1] - ms[0]) / 2
    ext = [xs[0] - hx, xs[-1] + hx, ms[0] - hm, ms[-1] + hm]
    panels = [(p_real, "Real success (hidden truth)", "Blues"),
              (pA, "Twin prediction (physics juror A)", "Blues"),
              (spread, "Juror disagreement", "Oranges")]
    for ax, (vals, title, cmap) in zip(axs, panels):
        im = ax.imshow(vals.reshape(shape), origin="lower", extent=ext, aspect="auto",
                       cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel(CFG["x0_label"])
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    for (x, m), t in zip(grid, trusted):
        if not t:
            axs[2].add_patch(plt.Rectangle((x - hx, m - hm), 2 * hx, 2 * hm, fill=False,
                                           edgecolor=INK, lw=1.2))
    axs[0].set_ylabel(CFG["mass_label"])
    axs[2].text(1.0, -0.22, "outlined = sim can't vouch (spread > 0.25)", transform=axs[2].transAxes,
                ha="right", fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "trust_map.png"), dpi=160)
    plt.close(fig)

    # Certificate
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ns = sorted(bench)
    names = {"ppi_uniform": ("Hybrid twin + random real trials (TwinProof)", BLUE),
             "ppi_sentinel": ("Hybrid twin + sentinel trials", ORANGE),
             "real_only": ("Real trials only (exact)", AQUA)}
    for k, (lab, col) in names.items():
        ax.plot(ns, [bench[n][k]["mean_lower_bound"] for n in ns], color=col, marker="o",
                markersize=5, label=lab)
    ax.axhline(true_rate, color=INK, lw=1, ls="--")
    ax.text(ns[-1], true_rate + 0.01, f"true real success {true_rate:.0%}", ha="right", fontsize=8)
    ax.axhline(generic_rate, color=GREY, lw=1, ls=":")
    ax.text(ns[-1], generic_rate - 0.035, f"generic simulator claimed {generic_rate:.0%}", ha="right",
            fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels(ns)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Real trials spent on certification")
    ax.set_ylabel("Average 95% lower bound\non real success")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Higher is better: a tighter, still-valid guarantee", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "certificate.png"), dpi=160)
    plt.close(fig)

    # Drift (two separate panels, not two y-axes)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True)
    a1.plot(range(days), exp_succ, color=BLUE, label="Real success rate")
    a1.axhline(lb, color=INK, lw=1, ls="--")
    a1.text(0, lb + 0.004, f"certified lower bound {lb:.0%}", fontsize=8, va="bottom")
    a1.set_ylabel("Real success")
    a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.plot(range(days - len(path), days), path, color=ORANGE)
    a2.axhline(5.0, color=INK, lw=1, ls="--")
    a2.text(days - len(path) + 0.2, 5.3, "alarm threshold", fontsize=8)
    a2.set_ylabel("Drift statistic (CUSUM)")
    a2.set_xlabel("Day of deployment")
    for a in (a1, a2):
        a.axvline(20, color=GREY, lw=1, ls=":")
        if alarm_day is not None:
            a.axvline(alarm_day, color=ORANGE, lw=1)
    a1.text(20.3, a1.get_ylim()[1] * 0.98, "floor polish starts", fontsize=8, va="top")
    if alarm_day is not None:
        a2.text(alarm_day + 0.3, max(path) * 0.9, f"alarm, day {alarm_day}", fontsize=8, color=INK)
    a1.set_title("Shadow twin catches the floor change", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "drift.png"), dpi=160)
    plt.close(fig)


def write_report(pp, curves, bench, corr, errA, trusted, true_rate, generic_rate, est, lb, summ,
                 catalogue, alarm_day, breach, equiv, twin_only_rate, hybrid_rate, lb_real_only,
                 false_alarms, n_control, n_cert):
    tr = [c for c in catalogue if c["trusted"]]
    fl = [c for c in catalogue if not c["trusted"]]
    rate = lambda cs: f"{np.mean([c['real_failure_rate'] for c in cs]):.0%}" if cs else "n/a"
    n_trials = pp["breakdown"]["certification_trials"]
    lines = [
        "# TwinProof demo: Reality Passport" + (" (walking humanoid)" if HUM else ""),
        "",
        f"**{pp['claim']}** Real trials used: {pp['real_trials_used']} (3 installation probes + "
        f"{n_trials} certification trials). The same {n_trials} trials without the twin give a bound "
        f"of {lb_real_only:.1%}. Hidden true success: {true_rate:.1%}. The developers' generic "
        f"simulator claimed {generic_rate:.1%}.",
        "",
        ("A walking humanoid (hips, knees, ankles, shoulders, elbows) walks up to a crate and pushes "
         "it into a target zone. A safety gantry stops it tipping over but gives no forward help. "
         if HUM else "")
        + "Everything here is simulated, including the \"real world\". It has hidden parameters, a "
        + ("different contact model, a 0.5° floor slope, patchy friction, sensor noise, and dusty soles "
           "that grip less than the twin assumes. " if HUM else
           "different contact model, a 0.4° floor tilt, patchy friction, sensor noise, and a motor that "
           "loses force at speed. ")
        + "The twins model none of those. That lets every claim be checked against the truth.",
        "",
        "## Results at a glance",
        "",
        "| Stage | What we checked | Result |",
        "| --- | --- | --- |",
        f"| 2. Probe | Width of predicted-success range after 3 real pushes (smaller is better) | "
        f"task-focused {curves['decision'][0][3]:.0%}, parameter-focused {curves['parameter'][0][3]:.0%}, "
        f"random {curves['random'][0][3]:.0%} |",
        f"| 2. Probe | Error of that prediction vs truth (percentage points) | task-focused "
        f"{100 * curves['decision'][1][3]:.1f}, parameter-focused {100 * curves['parameter'][1][3]:.1f}, "
        f"random {100 * curves['random'][1][3]:.1f} |",
        f"| 3. Jurors | Does juror disagreement point at twin error? | correlation {corr:.2f}; error "
        f"{errA[trusted].mean():.2f} in trusted cells vs {errA[~trusted].mean():.2f} in flagged |",
        f"| 4. Attack | Do twin-found failures happen for real? | {rate(tr)} in trusted cells, "
        f"{rate(fl)} in flagged |",
        f"| 5. Certify | Real-only trials needed to match the twin's bound | "
        + ", ".join(f"{n} → {e}" for n, e in equiv.items()) + " |",
        f"| 6. Monitor | Drift alarm (drift starts day 20) | day {alarm_day}; false alarms "
        f"{false_alarms}/{n_control} in no-drift runs |",
        "",
        "## 1–2. Capture and probe",
        "",
        f"The twin starts with {len(core.FRICTION_GRID) * len(core.DRIVE_GRID)} hypotheses about "
        f"{'crate' if HUM else 'floor'} friction and drive strength. Three real "
        f"pushes, chosen to reduce doubt about *task success*, narrowed the predicted success range "
        f"from {curves['decision'][0][0]:.0%} wide to {curves['decision'][0][3]:.0%} "
        f"(averaged over 30 repeats). Identified friction {summ['friction'][0]:.2f} ± "
        f"{summ['friction'][1]:.2f} (true {core.REAL_SITE.friction}) and drive {summ['drive'][0]:.2f} ± "
        f"{summ['drive'][1]:.2f} (true {core.REAL_SITE.drive}).",
        "",
        (f"**Main lesson:** calibration leaves the twin wrong. Reality has an effect "
         f"({'slippery soles' if HUM else 'motor droop'}) that the twin's two parameters cannot express, "
         f"so calibration bends them to fit and the physics twin predicts {twin_only_rate:.0%} success "
         f"against a true {true_rate:.0%}. Calibration alone cannot close a model-form gap, which is why "
         "stages 3 and 5 exist." if abs(twin_only_rate - true_rate) > 0.05 else
         f"Here the calibrated physics twin lands close to the truth ({twin_only_rate:.0%} predicted, "
         f"{true_rate:.0%} real): the unmodelled effects mostly cancel out on average, though not case by case."),
        "",
        "![probing](probing.png)",
        "",
        "## 3. Trust map",
        "",
        f"Three jurors: physics engine A, physics engine B (different contact and integration "
        f"model), and a hybrid (physics plus a Gaussian-process correction learned from 40 logged "
        f"real episodes, all loads, from the robot's usual starting spots). They agree on {int(trusted.sum())} of "
        f"{len(trusted)} cells. Where they agree, the physics twin's error against the truth is "
        f"{errA[trusted].mean():.2f}. Where they disagree, it is {errA[~trusted].mean():.2f}.",
        "",
        "![trust map](trust_map.png)",
        "",
        "## 4. Failure catalogue",
        "",
        f"{len(catalogue)} distinct failures found in the twin. Each was rerun 10 times in reality.",
        "",
        "| Box start (m) | Load (kg) | Twin misses zone by (m) | Trusted | Real failure rate |",
        "| --- | --- | --- | --- | --- |",
    ] + [f"| {c['box_start']} | {c['mass_kg']} | {c['twin_miss_m']} | {'yes' if c['trusted'] else 'no'} "
         f"| {c['real_failure_rate']:.0%} |" for c in catalogue] + [
        "",
        "## 5. Certificate",
        "",
        f"The hybrid juror predicts {hybrid_rate:.0%} success over the deployment pool (truth "
        f"{true_rate:.0%}); the physics twin alone predicts {twin_only_rate:.0%}. Real trials "
        "then correct whatever bias is left (prediction-powered inference). The bound comes from "
        "a betting confidence bound, which is valid for any number of trials.",
        "",
        f"The table shows the average one-sided 95% lower bound and how often it really held "
        f"(coverage, should be at least 95%), over {n_cert:,} simulated certification runs per row. "
        "The normal-approximation column is the textbook shortcut: it gives higher numbers but "
        "can fall below 95% coverage, so TwinProof does not use it.",
        "",
        "| Real trials | Real only (exact) | Twin + random, normal approx. | Twin + random, betting bound | Twin + sentinel, betting bound |",
        "| --- | --- | --- | --- | --- |",
    ] + [f"| {n} | " + " | ".join(f"{bench[n][k]['mean_lower_bound']:.1%} (cov {bench[n][k]['coverage']:.0%})"
                                  for k in ("real_only", "ppi_normal", "ppi_uniform", "ppi_sentinel")) + " |"
         for n in sorted(bench)] + [
        "",
        "Sampling trials where the twin is unsure (sentinel) did not beat random sampling under a "
        "valid bound here: its importance weights widen the range the bound must allow for.",
        "",
        "![certificate](certificate.png)",
        "",
        "## 6. Shadow-mode drift",
        "",
        f"From day 20 the floor gets polished (friction falls 2.5% a day, down to 65%). Every real "
        f"episode is compared with the twin's prediction. The drift alarm fired on day {alarm_day}. "
        + (f"The real success rate first fell below the certified bound on day {breach}. "
           if breach is not None else "The real success rate never fell below the certified bound. ")
        + f"In {n_control} runs with no drift, the alarm fired {false_alarms} times.",
        "",
        "![drift](drift.png)",
        "",
        "## Limits of this demo",
        "",
        "- One task, rigid objects, two uncertain parameters. Real sites have many more.",
        "- Coverage is checked against one hidden world. A real deployment should check it on "
        "held-out sites.",
        "- Juror B is a second MuJoCo contact model, not a separate engine. The hybrid juror is a "
        "Gaussian process, not a video world model.",
        "- The trust threshold (spread 0.25) and the drift alarm threshold were set by hand.",
    ]
    with open(os.path.join(OUT, "REPORT.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
