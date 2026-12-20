import json
import os

import pytest
import torch

from afteryou.evaluate import ending, rollout, summary
from afteryou.models import METHODS, SCENES, load_fleet, make_cfg
from afteryou.trainer import Agents, train


def test_every_method_and_scene_has_a_model():
    import afteryou
    names = json.load(open(os.path.join(os.path.dirname(afteryou.__file__), "models.json")))
    assert set(names) == {f"{m}_{s}" for m in METHODS for s in SCENES} | {"graduate"}


def test_conflict_endings():
    e = dict(collision=False, complete=True, pet=3.0, ttc_min=2.0, t_open=0.0, t_close=5.0)
    assert ending(e) == "clean"
    assert ending({**e, "pet": 1.0}) == "near_miss"
    assert ending({**e, "collision": True}) == "collision"
    assert ending({**e, "complete": False, "t_close": 40.0}) == "standoff"


@pytest.mark.parametrize("scene", SCENES)
def test_scene_drives(scene):
    sc, cars = SCENES[scene]
    cfg = make_cfg("shared-ppo", scene, 1)
    weights = Agents(cfg, 175).state_dict()  # untrained
    trips, events = rollout(cfg, weights, sc, cars, max_steps=15)
    assert "trips" in summary(trips, events)


def test_training_run_can_be_loaded(tmp_path):
    cfg = make_cfg("mappo-l", "crossing", 1, n_envs=1, rollout=16, epochs=1, total_agent_steps=200)
    assert train(cfg, str(tmp_path))
    back, w = load_fleet(str(tmp_path))
    assert back.critic == "central" and all(torch.isfinite(v).all() for v in w.values())
