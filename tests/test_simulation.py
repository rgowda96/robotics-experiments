"""
End-to-end test with the PushT simulator: record a few demos, check them,
and confirm the "lost" operator's demos are rejected. Skipped if gym-pusht
isn't installed. The policy-training script is checked if torch is present.
"""
import json, os, subprocess, sys
import pandas as pd, pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytest.importorskip("gym_pusht")


def run(*args):
    return subprocess.run([sys.executable, *args], check=True, capture_output=True, text=True, cwd=ROOT)


@pytest.fixture(scope="module")
def sim_dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("sim") / "ds"
    run("record_demos.py", str(out), "--good", "3", "--jittery", "0", "--hesitant", "0",
        "--laggy", "0", "--lost", "2", "--no-video")
    return out


def test_recorder_writes_lerobot_layout(sim_dataset):
    info = json.load(open(sim_dataset / "meta" / "info.json"))
    assert info["total_episodes"] == 5
    df = pd.read_parquet(sim_dataset / "data" / "episode_000000.parquet")
    for col in ["observation.state", "observation.environment_state", "action", "timestamp", "next.success"]:
        assert col in df.columns


def test_checker_rejects_lost_operator(sim_dataset, tmp_path):
    csv = tmp_path / "scores.csv"
    run("quality_check.py", str(sim_dataset), "--report", str(tmp_path / "r.html"), "--csv", str(csv))
    scores = pd.read_csv(csv).merge(pd.read_csv(sim_dataset / "ground_truth.csv"), on="episode_index")
    lost = scores[scores.operator_style == "lost"]
    assert (lost.verdict == "reject").all()


def test_training_script_runs(sim_dataset, tmp_path):
    torch = pytest.importorskip("torch")  # noqa: F841
    sys.path.insert(0, ROOT)
    import e2_train_eval as E
    eps = list(range(5))
    X, Y = E.load_episodes(str(sim_dataset), eps)
    assert X.shape[1] == 12 and Y.shape[1] == 2 * E.K
    net, loss = E.train(X, Y, seed=0, steps=50)
    res = E.evaluate(net, [9000], max_steps=20)
    assert len(res) == 1 and "success" in res[0]
