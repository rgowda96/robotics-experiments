"""Fast checks on real SO-101 data (the 20-episode sample shipped in this repo)."""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the package folder
from twinfit import CalibratedSO101, Params, Twin, episode_errors, fit, load_dataset, write_model

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "..", "..", "samples", "so101_pickplace")
pytestmark = pytest.mark.skipif(not os.path.exists(SAMPLE), reason="sample dataset not present")


@pytest.fixture(scope="module")
def ds():
    return load_dataset(SAMPLE, max_episodes=6)


def test_loads_real_episodes(ds):
    assert ds.units == "range_m100_100" and ds.fps == 30 and len(ds.episodes) == 6
    a, s = ds.episodes[0]
    assert a.shape == s.shape and a.shape[1] == 5


def test_units_round_trip():
    tw = Twin()
    u = np.array([-80.0, -20.0, 0.0, 35.0, 90.0])
    off = np.array([0.1, -0.05, 0.0, 0.02, 0.0])
    assert np.allclose(tw.to_units(tw.to_rad(u, "range_m100_100", off), "range_m100_100", off), u)


def test_stock_replay_is_sane(ds):
    e = episode_errors(Twin(), ds, Params(), [0, 1])
    assert np.all(np.isfinite(e)) and 0.3 < e.mean() < 10


def test_delay_alone_explains_much_of_the_gap(ds):
    tw = Twin()
    p = Params(); p.delay_s = 0.1
    assert episode_errors(tw, ds, p, [0, 1]).mean() < 0.6 * episode_errors(tw, ds, Params(), [0, 1]).mean()


def test_fit_generalises_and_exports(ds, tmp_path):
    tw = Twin()
    p = fit(tw, ds, [0, 1, 2, 3], sweeps=1, log=lambda *_: None)
    before, after = episode_errors(tw, ds, Params(), [4, 5]), episode_errors(tw, ds, p, [4, 5])
    assert after.mean() < 0.5 * before.mean()                       # held-out episodes
    xml = write_model(p, tmp_path, copy_meshes=False)
    import mujoco
    assert mujoco.MjModel.from_xml_path(xml).nu == 6
    arm = CalibratedSO101(os.path.join(tmp_path, "twinfit_params.json"), xml=xml)
    a, s = ds.episodes[4]
    arm.reset(s[0])
    sim = np.array([s[0]] + [arm.step(c) for c in a[:-1]])
    tw.apply(p)
    ref = tw.replay(a, s, ds.fps, ds.units, p)
    # helper reproduces the fitted replay (tiny XML round-off can be amplified by stick-slip friction)
    assert np.abs(sim - ref).mean() < 0.05 and np.abs(sim - ref).max() < 2.0


def test_studio_forks_start_from_reality(ds, tmp_path):
    import json
    from twinfit.studio import build
    tw = Twin()
    p = fit(tw, ds, [0, 1, 2], sweeps=1, log=lambda *_: None)
    from twinfit import write_model
    write_model(p, tmp_path, copy_meshes=False)
    path = build(SAMPLE, os.path.join(tmp_path, "twinfit_params.json"), os.path.join(tmp_path, "studio"),
                 episodes=[4], max_episodes=6)
    data = json.load(open(os.path.join(os.path.dirname(path), "data.json")))
    ep = data["episodes"][0]
    asis = ep["forks"]["0:asis"]
    assert np.allclose(asis["q"][0], ep["real_q"][0], atol=1e-2)       # forks start at the real state
    fast = np.array(ep["forks"]["0:fast"]["q"]); real = np.array(ep["real_q"][:len(fast)])
    assert np.abs(fast - real).mean() > np.abs(np.array(asis["q"]) - real[:len(asis["q"])]).mean()
    assert len(data["trust"]) == data["horizon"] + 1 and os.path.exists(path)


def test_preflight_matches_vendor_payload_rating_and_flags_load(ds):
    from twinfit.preflight import analyse, max_payload_full_extension, summarise
    assert 0.4 < max_payload_full_extension() < 0.6           # vendor: about 500 g at full extension
    tw = Twin()
    a, s = ds.episodes[0]
    rep = summarise(*analyse(tw, Params(), a, s[0], ds.fps, ds.units), ds.fps)
    assert rep["verdict"] in ("clear", "caution") and rep["payload_margin_kg_worst"] > 0
    stretched = tw.to_units(np.array([0.0, 1.3, -1.2, 0.0, 0.0]), ds.units, np.zeros(5))   # worst-case reach
    hold = np.tile(stretched, (len(a), 1))
    rep2 = summarise(*analyse(tw, Params(), hold, hold[0], ds.fps, ds.units), ds.fps)
    assert rep2["payload_margin_kg_worst"] < rep["payload_margin_kg_worst"]
