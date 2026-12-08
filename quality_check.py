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
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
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


def measure_episode(ep, fps, action_span):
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


def score_all(rows):
    jits = [r["jitter"] for r in rows]
    jit_hi = max(robust_upper(jits), 1.5 * float(np.median(jits)))  # floor: near-identical demos
    idle_hi = max(robust_upper([r["longest_idle_s"] for r in rows]), 1.0)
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
        if r["frame_drop_pct"] > 2:
            flags.append(f"{r['frame_drop_pct']:.0f}% frames dropped")
            score -= min(40, r["frame_drop_pct"] * 2)
        if r["jitter"] > jit_hi:
            flags.append("shaky actions"); score -= 25
        if r["longest_idle_s"] > idle_hi:
            flags.append(f"idle {r['longest_idle_s']:.1f}s"); score -= 15
        z = (active(r) - d_med) / d_mad
        if z > 4:
            flags.append("unusually long"); score -= 10
        elif z < -4 and r.get("success") is not True:
            flags.append("unusually short"); score -= 10
        # fixable, not a reason to review: dead time recorded after the task was done
        r["fixes"] = (f"trim last {r['trim_after_success_s']:.1f}s (task already done)"
                      if r.get("trim_after_success_s", 0) > 2 else "")
        r["score"] = max(0, round(score))
        r["flags"] = flags
        if r.get("success") is False or r["frame_drop_pct"] > 10:
            r["verdict"] = "reject"
        elif flags:
            r["verdict"] = "review"
        else:
            r["verdict"] = "keep"
    return {"jitter_limit": jit_hi, "idle_limit_s": idle_hi}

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
<p class="note">Worst episodes first. <b>Action trace</b>: the robot's commanded position over time, one line per dimension.
Smooth curves are good; fuzz means shaky control; flat stretches mean the operator paused.
Shaky limit for this dataset: {limits['jitter_limit']:.2f}; idle limit: {limits['idle_limit_s']:.1f}s (both set from the dataset's own median and spread).</p>
<table><tr><th>Episode</th><th>Verdict</th><th>Score</th><th>Why</th><th>Action trace</th><th>Start → end</th>
<th>Length</th><th>Jitter</th><th>Longest idle</th><th>Dropped</th>{truth_head}</tr>
{''.join(body)}</table></body></html>"""
    open(path, "w").write(html)

# ---------- main ----------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--report", default="quality_report.html")
    p.add_argument("--csv", default="quality_scores.csv")
    p.add_argument("--truth", help="optional CSV with episode_index,operator_style to compare against")
    args = p.parse_args()

    info, df = load_dataset(args.dataset)
    fps = info.get("fps", 30)
    all_a = stack(df["action"])
    span = np.maximum(all_a.max(0) - all_a.min(0), 1e-6)

    rows = []
    for idx, ep in df.groupby("episode_index"):
        ep = ep.sort_values("frame_index") if "frame_index" in ep else ep
        r = measure_episode(ep, fps, span)
        r["episode_index"] = int(idx)
        rows.append(r)
    limits = score_all(rows)

    truth = None
    if args.truth:
        t = pd.read_csv(args.truth)
        truth = dict(zip(t["episode_index"], t["operator_style"]))

    write_report(args.report, args.dataset, info, rows, limits, truth)
    out = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    out["flags"] = out["flags"].apply("; ".join)
    out.to_csv(args.csv, index=False)

    print(out["verdict"].value_counts().to_string())
    print(f"\nReport: {args.report}\nScores: {args.csv}")


if __name__ == "__main__":
    main()
