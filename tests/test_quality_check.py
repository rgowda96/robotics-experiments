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
    for ep, e in enumerate(episodes):
        act, ts, succ = e[:3]
        # the robot reaches each commanded position 2 frames later (normal control lag)
        state = e[3] if len(e) > 3 else np.vstack([np.repeat(act[:1], 2, 0), act[:-2]])[:len(act)]
        df = pd.DataFrame({
            "episode_index": ep, "frame_index": np.arange(len(act)), "timestamp": ts,
            "observation.state": list(state.astype(np.float32)), "action": list(act), "next.success": succ,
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
    _, _, rows, _ = qc.analyze(root)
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


# ---------- real-robot checks ----------

def lagged(act, lag=2):
    return np.vstack([np.repeat(act[:1], lag, 0), act[:-lag]])


@pytest.fixture
def robot(tmp_path):
    """10 good demos + a frozen sensor + a stalled arm + a bad one to drop on export."""
    eps = [smooth_episode(seed=i) for i in range(10)]

    act, ts, succ = smooth_episode(seed=30)                       # 10: sensor freezes 1.5 s
    state = lagged(act); state[80:95] = state[80]
    eps.append((act, ts, succ, state))

    act, ts, succ = smooth_episode(seed=31)                       # 11: arm stalls, stops following
    state = lagged(act); state[50:170] = state[50]
    state[50:170] += np.random.default_rng(3).normal(0, 0.01, state[50:170].shape)  # still noisy, not frozen
    eps.append((act, ts, succ, state))

    act, ts, succ = smooth_episode(seed=32)                       # 12: failed
    eps.append((act, ts, np.zeros_like(succ)))

    act, ts, succ = smooth_episode(seed=33)                       # 13: 8 s dead time after success
    act = np.concatenate([act, np.repeat(act[-1:], 80, 0)])
    eps.append((act, np.arange(len(act)) / FPS, np.concatenate([succ, np.ones(80, bool)])))

    write_dataset(str(tmp_path), eps)
    return str(tmp_path)


def test_good_robot_demos_track_their_commands(robot):
    out = run_checker(robot)
    for ep in range(10):
        assert out[ep]["verdict"] == "keep", (ep, out[ep]["flags"])
        assert out[ep]["tracking_err"] < 1.0


def test_frozen_sensor_is_flagged(robot):
    r = run_checker(robot)[10]
    assert r["verdict"] == "review"
    assert any(f.startswith("sensor froze 1.") for f in r["flags"]), r["flags"]


def test_stalled_arm_is_flagged(robot):
    r = run_checker(robot)[11]
    assert r["verdict"] == "review"
    assert "robot not following commands" in r["flags"]
    assert not any(f.startswith("sensor froze") for f in r["flags"])


def test_export_writes_clean_trimmed_dataset(robot, tmp_path):
    info, df, rows, _ = qc.analyze(robot)
    out = tmp_path / "clean"
    kept, removed = qc.export(robot, str(out), info, df, rows)
    clean_info, clean_df, clean_rows, _ = qc.analyze(str(out))
    assert kept == 11                                   # 10 good + the dead-time one; 3 dropped
    assert sorted(clean_df.episode_index.unique()) == list(range(10)) + [13]
    ep13 = clean_df[clean_df.episode_index == 13]
    assert len(ep13) == 190 + 5 + 1                     # trimmed to half a second after success
    assert all(r["verdict"] == "keep" for r in clean_rows)
    cleaning = json.load(open(out / "meta" / "cleaning.json"))
    assert cleaning["dropped_episodes"] == [10, 11, 12]


def test_summary_counts(robot):
    info, df, rows, limits = qc.analyze(robot)
    s = qc.summarize(robot, info, rows, limits)
    assert s["episodes"] == 14 and s["verdicts"] == {"keep": 11, "review": 2, "reject": 1}
    assert s["flag_counts"]["sensor froze"] == 1
    assert s["flag_counts"]["robot not following commands"] == 1
    assert s["episodes_needing_trim"] == 1


def test_only_needed_columns_are_loaded(tmp_path):
    write_dataset(str(tmp_path), [smooth_episode(seed=i) for i in range(3)])
    f = tmp_path / "data" / "episode_000000.parquet"
    df = pd.read_parquet(f)
    df["observation.images.cam"] = [b"x" * 1000] * len(df)   # a wide column we must not load
    df.to_parquet(f)
    _, loaded = qc.load_dataset(str(tmp_path))
    assert "observation.images.cam" not in loaded.columns


# ---------- lessons from real datasets ----------

def test_success_column_that_is_never_true_is_ignored(tmp_path):
    """lerobot/pusht: success threshold never reached, so every demo looked failed."""
    eps = [(a, ts, np.zeros_like(s)) for a, ts, s in (smooth_episode(seed=i) for i in range(8))]
    write_dataset(str(tmp_path), eps)
    _, _, rows, limits = qc.analyze(str(tmp_path))
    assert all(r["verdict"] == "keep" for r in rows), [r["flags"] for r in rows]
    assert any("never true" in w for w in limits["warnings"])


def test_aborted_recordings_are_rejected(tmp_path):
    """svla_so100_stacking: episodes of 1, 14 and 28 frames."""
    eps = [smooth_episode(seed=i) for i in range(10)]
    for n in (1, 14):
        act, ts, succ = smooth_episode(seed=40)
        eps.append((act[:n], ts[:n], np.zeros(n, bool)))
    write_dataset(str(tmp_path), [(a, t_, s) for a, t_, s in eps])
    out = run_checker(str(tmp_path))
    for ep in (10, 11):
        assert out[ep]["verdict"] == "reject"
        assert any(f.startswith("aborted recording") for f in out[ep]["flags"])


def test_mostly_idle_episode_is_rejected(tmp_path):
    """svla_so100_stacking ep 39: still for 13 of 14 seconds."""
    eps = [smooth_episode(seed=i) for i in range(10)]
    act, ts, succ = smooth_episode(seed=41)
    act = act.copy(); act[10:190] = act[10]
    eps.append((act, ts, succ))
    write_dataset(str(tmp_path), eps)
    r = run_checker(str(tmp_path))[10]
    assert r["verdict"] == "reject"
    assert any(f.startswith("mostly idle") for f in r["flags"]), r["flags"]


def test_tracking_ignores_joints_in_different_units(tmp_path):
    """ALOHA: gripper command and gripper reading use different scales."""
    eps = []
    for i in range(10):
        act, ts, succ = smooth_episode(seed=i)
        grip_cmd = (np.sin(np.linspace(0, 6, len(act))) > 0).astype(np.float32)   # 0..1
        act3 = np.column_stack([act, grip_cmd])
        state = lagged(act3).copy()
        state[:, 2] = state[:, 2] * 80 + 5                                           # 5..85 units
        eps.append((act3, ts, succ, state))
    write_dataset(str(tmp_path), eps)
    out = run_checker(str(tmp_path))
    for r in out.values():
        assert r["tracking_dims"] == 2
        assert r["tracking_err"] < 1.0
        assert r["verdict"] == "keep"


def test_quick_success_is_not_called_aborted(tmp_path):
    """A demo that finishes very fast (object started near the goal) is short but fine."""
    eps = [smooth_episode(seed=i) for i in range(10)]
    act, ts, succ = smooth_episode(seed=42)
    quick = np.zeros(200, bool); quick[15:] = True          # done after 1.5 s, then dead time
    eps.append((act, ts, quick))
    write_dataset(str(tmp_path), eps)
    r = run_checker(str(tmp_path))[10]
    assert r["verdict"] == "keep", r["flags"]
    assert r["fixes"].startswith("trim last")


def test_tracking_uses_the_same_joints_in_every_episode(tmp_path):
    """ALOHA sim: the gripper passed the units test in some episodes only, causing false alarms."""
    eps = []
    for i in range(12):
        act, ts, succ = smooth_episode(seed=i)
        grip_cmd = (np.sin(np.linspace(0, 6 + i, len(act))) > 0).astype(np.float32)
        act3 = np.column_stack([act, grip_cmd])
        state = lagged(act3).copy()
        # gripper reading: same units as the command in a few episodes, scaled in most
        state[:, 2] = state[:, 2] * (1.0 if i < 3 else 60.0)
        eps.append((act3, ts, succ, state))
    write_dataset(str(tmp_path), eps)
    out = run_checker(str(tmp_path))
    assert len({r["tracking_dims"] for r in out.values()}) == 1
    assert all(r["verdict"] == "keep" for r in out.values()), {k: r["flags"] for k, r in out.items()}
