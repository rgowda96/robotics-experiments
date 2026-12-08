"""
Tests for the quality checker.

Each test builds a tiny LeRobot-style dataset with known problems planted in
it, runs the checker, and confirms it gives the right verdict for the right
reason. No simulator or GPU needed, so these run in a few seconds.
"""
import json, os, subprocess, sys
import numpy as np, pandas as pd, pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import quality_check as qc  # noqa: E402

FPS = 10


def smooth_episode(n=200, seed=0):
    """A clean demo: a smooth curve through the workspace, succeeding near the end."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    x = 100 + 300 * t + rng.normal(0, 0.3, n)
    y = 250 + 100 * np.sin(2 * np.pi * t * (1 + 0.02 * (seed % 10))) + rng.normal(0, 0.3, n)
    act = np.stack([x, y], 1).astype(np.float32)
    success = np.zeros(n, bool)
    success[int(n * 0.95):] = True
    return act, np.arange(n) / FPS, success


def write_dataset(root, episodes, per_episode_files=True):
    """episodes: list of (actions, timestamps, success) -> LeRobot-style folder."""
    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    os.makedirs(os.path.join(root, "meta"), exist_ok=True)
    frames = []
    for ep, (act, ts, succ) in enumerate(episodes):
        df = pd.DataFrame({
            "episode_index": ep, "frame_index": np.arange(len(act)), "timestamp": ts,
            "observation.state": list(act), "action": list(act), "next.success": succ,
        })
        frames.append(df)
    if per_episode_files:
        for ep, df in enumerate(frames):
            df.to_parquet(os.path.join(root, "data", f"episode_{ep:06d}.parquet"))
    else:  # newer LeRobot layout: many episodes per file, nested folder
        os.makedirs(os.path.join(root, "data", "chunk-000"), exist_ok=True)
        pd.concat(frames).to_parquet(os.path.join(root, "data", "chunk-000", "file-000.parquet"))
    json.dump({"fps": FPS, "robot_type": "test_arm"}, open(os.path.join(root, "meta", "info.json"), "w"))


def run_checker(root):
    info, df = qc.load_dataset(root)
    all_a = qc.stack(df["action"])
    span = np.maximum(all_a.max(0) - all_a.min(0), 1e-6)
    rows = []
    for idx, ep in df.groupby("episode_index"):
        r = qc.measure_episode(ep.sort_values("frame_index"), info["fps"], span)
        r["episode_index"] = int(idx)
        rows.append(r)
    qc.score_all(rows)
    return {r["episode_index"]: r for r in rows}


@pytest.fixture
def planted(tmp_path):
    """10 good demos + one of each problem, at known episode numbers."""
    eps = [smooth_episode(seed=i) for i in range(10)]

    act, ts, succ = smooth_episode(seed=20)                       # 10: failed
    eps.append((act, ts, np.zeros_like(succ)))

    act, ts, succ = smooth_episode(seed=21)                       # 11: shaky actions
    eps.append((act + np.random.default_rng(1).normal(0, 15, act.shape).astype(np.float32), ts, succ))

    act, ts, succ = smooth_episode(seed=22)                       # 12: long pause mid-task
    act = act.copy(); act[60:110] = act[60]
    eps.append((act, ts, succ))

    act, ts, succ = smooth_episode(seed=23)                       # 13: 25% of frames dropped
    keep = np.ones(len(act), bool); keep[40:90] = False
    eps.append((act[keep], ts[keep], succ[keep]))

    act, ts, succ = smooth_episode(seed=24)                       # 14: 8 s of dead time after success
    act = np.concatenate([act, np.repeat(act[-1:], 80, 0)])
    ts = np.arange(len(act)) / FPS
    succ = np.concatenate([succ, np.ones(80, bool)])
    eps.append((act, ts, succ))

    write_dataset(str(tmp_path), eps)
    return run_checker(str(tmp_path))


def test_good_demos_are_kept(planted):
    for ep in range(10):
        assert planted[ep]["verdict"] == "keep", (ep, planted[ep]["flags"])


def test_failed_demo_is_rejected(planted):
    assert planted[10]["verdict"] == "reject"
    assert "task failed" in planted[10]["flags"]


def test_shaky_demo_is_flagged(planted):
    assert planted[11]["verdict"] == "review"
    assert "shaky actions" in planted[11]["flags"]


def test_long_pause_is_flagged(planted):
    assert planted[12]["verdict"] == "review"
    assert any(f.startswith("idle") for f in planted[12]["flags"])


def test_dropped_frames_are_rejected(planted):
    assert planted[13]["verdict"] == "reject"
    assert planted[13]["frame_drop_pct"] > 20


def test_dead_time_after_success_is_a_fix_not_a_flag(planted):
    r = planted[14]
    assert r["verdict"] == "keep"
    assert r["fixes"].startswith("trim last 8.9s")


def test_many_episodes_per_file_layout(tmp_path):
    """Newer LeRobot datasets pack episodes into chunk files; results must not change."""
    eps = [smooth_episode(seed=i) for i in range(6)] + [(smooth_episode(seed=9)[0], smooth_episode(seed=9)[1], np.zeros(200, bool))]
    write_dataset(str(tmp_path), eps, per_episode_files=False)
    out = run_checker(str(tmp_path))
    assert [out[i]["verdict"] for i in range(6)] == ["keep"] * 6
    assert out[6]["verdict"] == "reject"


def test_command_line_writes_report_and_csv(tmp_path):
    data = tmp_path / "ds"
    write_dataset(str(data), [smooth_episode(seed=i) for i in range(5)])
    report, csv = tmp_path / "report.html", tmp_path / "scores.csv"
    subprocess.run([sys.executable, os.path.join(ROOT, "quality_check.py"), str(data),
                    "--report", str(report), "--csv", str(csv)], check=True, capture_output=True)
    assert "Robot data quality report" in report.read_text()
    assert len(pd.read_csv(csv)) == 5


def test_missing_data_folder_gives_clear_error(tmp_path):
    with pytest.raises(SystemExit, match="No parquet files"):
        qc.load_dataset(str(tmp_path))
