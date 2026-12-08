"""
Robot demonstration quality checker  (v0)

Usage:
    python quality_check.py <dataset_dir> [--report report.html]

Reads a LeRobot-style dataset (meta/info.json + data/**/*.parquet, one row per
timestep, an `episode_index` column, an `action` column, optional
`timestamp`, `next.success`, `next.reward`). Works with one file per episode
or many episodes per file.

For every episode it measures five things a data buyer cares about:

  1. outcome      did the task succeed? (from next.success, if recorded)
  2. frame drops  gaps in the timestamps -> the logger lost data
  3. idle time    stretches where the operator's command didn't change
  4. jitter       high-frequency shake in the actions (unsteady hands)
  5. length       unusually long/short compared with the rest of the dataset
  6. frozen sensor the robot's measured state stops changing while commands move
  7. tracking      the robot's measured position strays far from its commands
                   (only when state and action have the same size, e.g. joint
                   position control on SO-100 / ALOHA arms)

Thresholds for idle, jitter and length are set *relative to the dataset
itself* (median + spread), so the tool works on any robot without tuning.
Then each episode gets a score (0-100) and a verdict: keep / review / reject.
"""
import argparse, base64, glob, json, os
import numpy as np, pandas as pd

# ---------- loading ----------

def load_dataset(root):
    info_path = os.path.join(root, "meta", "info.json")
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    files = sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))
    if not files:
        raise SystemExit(f"No parquet files found under {root}/data")
    import pyarrow.parquet as pq
    wanted = ["episode_index", "frame_index", "timestamp", "action",
              "observation.state", "next.success", "next.reward"]
    have = set(pq.read_schema(files[0]).names)
    if "episode_index" not in have or "action" not in have:
        raise SystemExit("Dataset needs 'episode_index' and 'action' columns")
    cols = [c for c in wanted if c in have]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    return info, df


def stack(col):
    """Turn a column of per-row arrays into a 2-D numpy array."""
    return np.stack([np.asarray(v, dtype=float).ravel() for v in col])

# ---------- per-episode measurements ----------

def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def comparable_dims(s, a, state_span, action_span):
    """Joints where command and measured position are in the same units: similar range
    (within 2x) and typically close to each other (median gap under 15% of the range)."""
    ratio = state_span / np.maximum(action_span, 1e-9)
    gap = np.median(np.abs(s - a), axis=0) / np.maximum(state_span, 1e-9)
    return (ratio > 0.5) & (ratio < 2.0) & (gap < 0.15)


def measure_episode(ep, fps, action_span, state_span=None, track_dims=None):
    a = stack(ep["action"])
    n = len(a)
    out = {"frames": n}

    # timestamps -> duration and dropped frames
    if "timestamp" in ep:
        ts = ep["timestamp"].to_numpy(float)
        dt = np.diff(ts)
        expected = round((ts[-1] - ts[0]) * fps) + 1
        out["duration_s"] = ts[-1] - ts[0]
        out["frame_drop_pct"] = 100 * max(0, expected - n) / max(expected, 1)
        out["max_gap_s"] = float(dt.max()) if len(dt) else 0.0
    else:
        out["duration_s"] = n / fps
        out["frame_drop_pct"] = 0.0
        out["max_gap_s"] = 1 / fps

    # idle: command barely changes (relative to the size of the workspace)
    da = np.linalg.norm(np.diff(a, axis=0) / action_span, axis=1)
    idle = da < 0.002
    # only judge pauses while the task is in progress: stop at the first success
    # frame (or ignore the last 10% if success isn't recorded)
    end = int(len(idle) * 0.9)
    out["trim_after_success_s"] = 0.0
    if "next.success" in ep and ep["next.success"].any():
        first = int(np.argmax(ep["next.success"].to_numpy()))
        end = max(first, 1)
        out["trim_after_success_s"] = (n - 1 - first) / fps
    core = idle[:end]
    out["idle_pct"] = 100 * core.mean() if len(core) else 0.0
    out["longest_idle_s"] = longest_run(core) / fps

    # jitter: how far each action sits from a short moving average
    k = 5
    if n > k:
        kernel = np.ones(k) / k
        smooth = np.column_stack([np.convolve(a[:, j], kernel, mode="same") for j in range(a.shape[1])])
        resid = np.linalg.norm(((a - smooth) / action_span)[k:-k], axis=1)
        active_end = max(end - k, 1)                     # only while the task is in progress
        out["jitter"] = float(np.mean(resid[:active_end])) * 100
    else:
        out["jitter"] = 0.0

    # frozen sensor and tracking: need the robot's measured state
    out["longest_freeze_s"] = 0.0
    if "observation.state" in ep and state_span is not None and n > 2:
        s = stack(ep["observation.state"])
        ds = np.linalg.norm(np.diff(s, axis=0) / state_span, axis=1)
        moving_cmd = da > 0.002
        frozen = (ds < 1e-7) & moving_cmd             # state identical while commands move
        out["longest_freeze_s"] = longest_run(frozen) / fps
        if s.shape[1] == a.shape[1]:
            # position control: compare where the robot is with where it was told to go,
            # allowing up to ~0.3 s of lag; error as % of each joint's range, worst joint.
            # Only joints whose command and reading are in the same units count (e.g. ALOHA's
            # gripper command and gripper reading use different scales).
            dims = track_dims if track_dims is not None else comparable_dims(s, a, state_span, action_span)
            out["tracking_dims"] = int(dims.sum())
            if dims.any():
                errs = []
                for lag in range(0, max(1, int(0.3 * fps)) + 1):
                    e = np.abs(s[lag:, dims] - a[:n - lag, dims]) / state_span[dims]
                    errs.append(float(np.median(np.max(e, axis=1))) * 100)
                out["tracking_err"] = min(errs)

    # outcome
    if "next.success" in ep:
        out["success"] = bool(ep["next.success"].any())
    if "next.reward" in ep:
        out["best_reward"] = float(ep["next.reward"].max())
    out["_actions"] = a
    return out

# ---------- scoring ----------

def robust_upper(x, k=3.0):
    """median + k * (scaled median absolute deviation): 'unusually high' for this dataset."""
    x = np.asarray(x, float)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    return med + k * max(mad, 1e-9)


def score_all(rows, warnings=None):
    """Score every episode. `warnings` (a list) collects dataset-level problems."""
    warnings = [] if warnings is None else warnings
    # A. a success column that is never true says nothing about individual episodes
    if any("success" in r for r in rows) and not any(r.get("success") for r in rows):
        warnings.append("success labels are never true in this dataset; outcome check skipped")
        for r in rows:
            r.pop("success", None)
    jits = [r["jitter"] for r in rows]
    jit_hi = max(robust_upper(jits), 1.5 * float(np.median(jits)))  # floor: near-identical demos
    idle_hi = max(robust_upper([r["longest_idle_s"] for r in rows]), 1.0)
    trk = [r["tracking_err"] for r in rows if "tracking_err" in r]
    trk_hi = max(robust_upper(trk), 2.0 * float(np.median(trk)), 5.0) if trk else None
    # judge length on the active part only: dead time after success is reported as a trim
    active = lambda r: r["duration_s"] - r.get("trim_after_success_s", 0.0)
    durs = np.array([active(r) for r in rows])
    d_med = np.median(durs)
    # spread floor of 5% of the median, so near-identical lengths don't make tiny gaps look extreme
    d_mad = max(np.median(np.abs(durs - d_med)) * 1.4826, 0.05 * d_med, 1e-9)
    for r in rows:
        flags, score = [], 100.0
        if r.get("success") is False:
            flags.append("task failed"); score -= 60
        # far shorter than the rest and not a quick success: the recording was cut off
        aborted = r["frames"] < 2 or (active(r) < 0.25 * d_med and r.get("success") is not True)
        if aborted:
            flags.append(f"aborted recording ({active(r):.1f}s)"); score -= 60
        mostly_idle = r["idle_pct"] > 60 and not aborted
        if mostly_idle:
            flags.append(f"mostly idle ({r['idle_pct']:.0f}%)"); score -= 50
        if r["frame_drop_pct"] > 2:
            flags.append(f"{r['frame_drop_pct']:.0f}% frames dropped")
            score -= min(40, r["frame_drop_pct"] * 2)
        if r["jitter"] > jit_hi:
            flags.append("shaky actions"); score -= 25
        if r["longest_idle_s"] > idle_hi and not mostly_idle and not aborted:
            flags.append(f"idle {r['longest_idle_s']:.1f}s"); score -= 15
        if r.get("longest_freeze_s", 0) > 0.5:
            flags.append(f"sensor froze {r['longest_freeze_s']:.1f}s"); score -= 20
        if trk_hi is not None and r.get("tracking_err", 0) > trk_hi:
            flags.append("robot not following commands"); score -= 20
        z = (active(r) - d_med) / d_mad
        if z > 4:
            flags.append("unusually long"); score -= 10
        elif z < -4 and r.get("success") is not True and not aborted:
            flags.append("unusually short"); score -= 10
        # fixable, not a reason to review: dead time recorded after the task was done
        r["fixes"] = (f"trim last {r['trim_after_success_s']:.1f}s (task already done)"
                      if r.get("trim_after_success_s", 0) > 2 else "")
        r["score"] = max(0, round(score))
        r["flags"] = flags
        if r.get("success") is False or r["frame_drop_pct"] > 10 or aborted or mostly_idle:
            r["verdict"] = "reject"
        elif flags:
            r["verdict"] = "review"
        else:
            r["verdict"] = "keep"
    return {"jitter_limit": jit_hi, "idle_limit_s": idle_hi, "tracking_limit": trk_hi}

# ---------- report ----------

def sparkline(a, w=180, h=44):
    """Tiny SVG of the action trace (each action dimension a line)."""
    colors = ["#2a6fdb", "#e0782f", "#2f9e6e", "#9b59b6"]
    lines = []
    for j in range(min(a.shape[1], 4)):
        y = a[:, j]
        lo, hi = y.min(), y.max()
        y = (y - lo) / (hi - lo + 1e-9)
        xs = np.linspace(0, w, len(y))
        pts = " ".join(f"{x:.1f},{h - 2 - v * (h - 4):.1f}" for x, v in zip(xs, y))
        lines.append(f'<polyline fill="none" stroke="{colors[j]}" stroke-width="1.2" points="{pts}"/>')
    return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">{"".join(lines)}</svg>'


def thumbnails(root, ep_idx):
    """First and last frame of the episode video, if one exists for this episode."""
    try:
        import cv2
    except ImportError:
        return ""
    paths = glob.glob(os.path.join(root, "videos", "**", f"episode_{ep_idx:06d}.mp4"), recursive=True)
    if not paths:
        return ""
    cap = cv2.VideoCapture(paths[0])
    frames = []
    ok, f = cap.read()
    while ok:
        frames.append(f)
        ok, f = cap.read()
    cap.release()
    if not frames:
        return ""
    imgs = []
    for f in (frames[0], frames[-1]):
        f = cv2.resize(f, (72, 72), interpolation=cv2.INTER_NEAREST)
        _, buf = cv2.imencode(".png", f)
        imgs.append(f'<img src="data:image/png;base64,{base64.b64encode(buf).decode()}" width="72" height="72">')
    return " → ".join(imgs)


def write_report(path, root, info, rows, limits, truth=None):
    counts = pd.Series([r["verdict"] for r in rows]).value_counts()
    keep, review, reject = (int(counts.get(v, 0)) for v in ("keep", "review", "reject"))
    badge = {"keep": "#2f9e6e", "review": "#d99a1e", "reject": "#d64545"}
    body = []
    for r in sorted(rows, key=lambda r: r["score"]):
        truth_cell = f"<td>{truth.get(r['episode_index'], '')}</td>" if truth else ""
        body.append(
            f"<tr><td>{r['episode_index']}</td>"
            f"<td><span class='b' style='background:{badge[r['verdict']]}'>{r['verdict']}</span></td>"
            f"<td><b>{r['score']}</b></td>"
            f"<td>{'; '.join(r['flags']) or '—'}{('<br><span style=color:#5b6475>fix: ' + r['fixes'] + '</span>') if r.get('fixes') else ''}</td>"
            f"<td>{sparkline(r['_actions'])}</td>"
            f"<td>{thumbnails(root, r['episode_index'])}</td>"
            f"<td>{r['duration_s']:.1f}s</td><td>{r['jitter']:.2f}</td>"
            f"<td>{r['longest_idle_s']:.1f}s</td><td>{r['frame_drop_pct']:.0f}%</td>"
            f"{truth_cell}</tr>")
    truth_head = "<th>Actual operator</th>" if truth else ""
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Robot data quality report</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:32px;color:#1d2433;background:#fafbfc}}
h1{{margin:0 0 4px}} .sub{{color:#5b6475;margin-bottom:20px}}
.cards{{display:flex;gap:12px;margin:16px 0 24px}}
.card{{background:#fff;border:1px solid #e3e6eb;border-radius:10px;padding:12px 18px;min-width:110px}}
.card .n{{font-size:28px;font-weight:700}}
table{{border-collapse:collapse;background:#fff;border:1px solid #e3e6eb;font-size:13px}}
th,td{{padding:6px 10px;border-bottom:1px solid #eef0f3;text-align:left;vertical-align:middle}}
th{{background:#f3f5f8;font-weight:600}}
.b{{color:#fff;border-radius:10px;padding:2px 9px;font-size:12px}}
.note{{color:#5b6475;font-size:13px;max-width:900px;line-height:1.5}}
</style></head><body>
<h1>Robot data quality report</h1>
<div class="sub">{os.path.basename(os.path.abspath(root))} · robot: {info.get('robot_type','?')} · {len(rows)} episodes · {info.get('fps','?')} fps</div>
<div class="cards">
<div class="card"><div class="n" style="color:{badge['keep']}">{keep}</div>keep</div>
<div class="card"><div class="n" style="color:{badge['review']}">{review}</div>review</div>
<div class="card"><div class="n" style="color:{badge['reject']}">{reject}</div>reject</div>
<div class="card"><div class="n">{sum(1 for r in rows if r.get('fixes'))}</div>need trimming</div>
</div>
{''.join(f'<p class="note" style="color:#b25e00"><b>Dataset warning:</b> {w}</p>' for w in limits.get('warnings', []))}
<p class="note">Worst episodes first. <b>Action trace</b>: the robot's commanded position over time, one line per dimension.
Smooth curves are good; fuzz means shaky control; flat stretches mean the operator paused.
Shaky limit for this dataset: {limits['jitter_limit']:.2f}; idle limit: {limits['idle_limit_s']:.1f}s (both set from the dataset's own median and spread).</p>
<table><tr><th>Episode</th><th>Verdict</th><th>Score</th><th>Why</th><th>Action trace</th><th>Start → end</th>
<th>Length</th><th>Jitter</th><th>Longest idle</th><th>Dropped</th>{truth_head}</tr>
{''.join(body)}</table></body></html>"""
    open(path, "w").write(html)

# ---------- analysis, export, summary ----------

def analyze(root):
    """Load a dataset and score every episode. Returns (info, df, rows, limits)."""
    info, df = load_dataset(root)
    fps = info.get("fps", 30)
    all_a = stack(df["action"])
    span = np.maximum(all_a.max(0) - all_a.min(0), 1e-6)
    state_span, track_dims = None, None
    if "observation.state" in df:
        all_s = stack(df["observation.state"])
        state_span = np.maximum(all_s.max(0) - all_s.min(0), 1e-6)
        if all_s.shape[1] == all_a.shape[1]:
            # decide once for the whole dataset which joints can be compared, so every
            # episode is judged on the same joints
            track_dims = comparable_dims(all_s, all_a, state_span, span)
    rows = []
    for idx, ep in df.groupby("episode_index"):
        ep = ep.sort_values("frame_index") if "frame_index" in ep else ep
        r = measure_episode(ep, fps, span, state_span, track_dims)
        r["episode_index"] = int(idx)
        rows.append(r)
    warnings = []
    limits = score_all(rows, warnings)
    limits["warnings"] = warnings
    return info, df, rows, limits


def summarize(root, info, rows, limits):
    """Dataset-level numbers, for comparing many datasets."""
    def category(flag):
        for prefix, name in [("task failed", "task failed"), ("aborted", "aborted recording"),
                             ("mostly idle", "mostly idle"), ("shaky", "shaky actions"),
                             ("idle", "idle"), ("sensor froze", "sensor froze"),
                             ("robot not", "robot not following commands"),
                             ("unusually long", "unusually long"), ("unusually short", "unusually short")]:
            if flag.startswith(prefix):
                return name
        return "frames dropped" if "frames dropped" in flag else flag

    flags = {}
    for r in rows:
        for f in r["flags"]:
            flags[category(f)] = flags.get(category(f), 0) + 1
    verdicts = pd.Series([r["verdict"] for r in rows]).value_counts().to_dict()
    return {
        "dataset": os.path.basename(os.path.abspath(root)),
        "robot_type": info.get("robot_type"),
        "fps": info.get("fps"),
        "episodes": len(rows),
        "frames": int(sum(r["frames"] for r in rows)),
        "action_dims": int(rows[0]["_actions"].shape[1]) if rows else 0,
        "has_success_labels": any("success" in r for r in rows),
        "verdicts": {k: int(verdicts.get(k, 0)) for k in ("keep", "review", "reject")},
        "flag_counts": dict(sorted(flags.items(), key=lambda kv: -kv[1])),
        "episodes_needing_trim": sum(1 for r in rows if r.get("fixes")),
        "warnings": list(limits.get("warnings", [])),
        "limits": {k: (None if v is None else round(float(v), 3)) for k, v in limits.items()
                   if k != "warnings"},
    }


def export(root, out_dir, info, df, rows, include_review=False):
    """Write a cleaned copy: kept episodes only, dead time after success trimmed.
    Writes data and meta only (videos are not copied)."""
    ok = {"keep"} | ({"review"} if include_review else set())
    keep = {r["episode_index"]: r for r in rows if r["verdict"] in ok}
    parts = []
    for idx, ep in df[df.episode_index.isin(keep)].groupby("episode_index"):
        ep = ep.sort_values("frame_index") if "frame_index" in ep else ep
        if "next.success" in ep and ep["next.success"].any():
            first = int(np.argmax(ep["next.success"].to_numpy()))
            pad = int(round(0.5 * info.get("fps", 30)))      # keep half a second after success
            ep = ep.iloc[: first + pad + 1]
        parts.append(ep)
    os.makedirs(os.path.join(out_dir, "data", "chunk-000"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "meta"), exist_ok=True)
    clean = pd.concat(parts, ignore_index=True) if parts else df.iloc[:0]
    clean.to_parquet(os.path.join(out_dir, "data", "chunk-000", "file-000.parquet"))
    new_info = dict(info, total_episodes=len(keep), total_frames=int(len(clean)),
                    cleaned_from=os.path.basename(os.path.abspath(root)),
                    cleaning_note="data and meta only; videos not copied")
    json.dump(new_info, open(os.path.join(out_dir, "meta", "info.json"), "w"), indent=2)
    json.dump({"kept_episodes": sorted(keep), "dropped_episodes":
               sorted(r["episode_index"] for r in rows if r["episode_index"] not in keep)},
              open(os.path.join(out_dir, "meta", "cleaning.json"), "w"), indent=2)
    return len(keep), int(len(df) - len(clean))


# ---------- main ----------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--report", default="quality_report.html")
    p.add_argument("--csv", default="quality_scores.csv")
    p.add_argument("--json", help="write a dataset-level summary to this file")
    p.add_argument("--export", help="write a cleaned copy of the dataset to this folder")
    p.add_argument("--include-review", action="store_true", help="with --export, also keep 'review' episodes")
    p.add_argument("--truth", help="optional CSV with episode_index,operator_style to compare against")
    args = p.parse_args()

    info, df, rows, limits = analyze(args.dataset)

    truth = None
    if args.truth:
        t = pd.read_csv(args.truth)
        truth = dict(zip(t["episode_index"], t["operator_style"]))

    write_report(args.report, args.dataset, info, rows, limits, truth)
    out = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    out["flags"] = out["flags"].apply("; ".join)
    out.to_csv(args.csv, index=False)
    if args.json:
        json.dump(summarize(args.dataset, info, rows, limits), open(args.json, "w"), indent=2)
    if args.export:
        kept, dropped_frames = export(args.dataset, args.export, info, df, rows, args.include_review)
        print(f"Exported {kept} episodes to {args.export} ({dropped_frames} frames removed)")

    print(out["verdict"].value_counts().to_string())
    print(f"\nReport: {args.report}\nScores: {args.csv}")


if __name__ == "__main__":
    main()
