"""Test a fleet in traffic, as in the paper: deterministic actions (policy mean), lights off, a fixed number of cars.

An episode keeps n cars on the road for 100 s (an arrived car is replaced at once, a failed one after 1 s) and then runs
until the last trip ends. A test has at least four episodes; every trip counts."""
import dataclasses

import numpy as np

OUTCOMES = ("arrive", "crash", "out", "wrong", "stuck")
ENDINGS = ("collision", "standoff", "left", "near_miss", "clean")


def outcome(i):
    return ("arrive" if i.get("arrive_dest") else "crash" if i.get("crash_vehicle") else "out" if i.get("out_of_road")
            else "wrong" if i.get("wrong_route") else "stuck")


def ending(e):
    """How a conflict between two cars ended (Section 4 of the paper)."""
    if e["collision"]:
        return "collision"
    if not e["complete"]:
        return "standoff" if e["t_close"] - e["t_open"] >= 39.9 else "left"
    near = (e["pet"] is not None and e["pet"] < 2) or (e["ttc_min"] is not None and e["ttc_min"] < 1.5)
    return "near_miss" if near else "clean"


def rollout(cfg, weights, scene, cars, seed=9001, episodes=0, on_frame=None, max_steps=None):
    """Drive one test; returns (trips, events). on_frame(env) is called after every 0.1 s step."""
    import torch

    from afteryou.env import CityEnv
    from afteryou.trainer import Agents, Cfg
    torch.set_num_threads(1)
    P, H = cfg.policies or cfg.num_agents, Cfg.horizon
    episodes = episodes or max(4, 32 // cars)
    env = CityEnv(dict(scene=scene, obs_preset=cfg.obs_preset, num_agents=cars, horizon=H, start_seed=seed,
                       num_scenarios=1, log_level=50, signals=False))
    trips, events, full, ep, total = [], [], 0, 0, 0
    try:
        obs, _ = env.reset()
        D = next(iter(obs.values())).shape[0]
        ag = Agents(dataclasses.replace(cfg, num_agents=P, policies=P), D)
        ag.load_state_dict(weights)
        ag.eval()
        rng = np.random.default_rng(seed)
        while full < episodes * H and ep < 50 * episodes and not (max_steps and total >= max_steps):
            if ep or cars == 1:
                if cars == 1:  # MetaDrive starts a lone car in the first spawn slot at every reset: vary it
                    rng.shuffle(env.engine.spawn_manager.available_agent_configs)
                obs, _ = env.reset()
            op = (np.arange(cars) + ep * cars) % P  # the network that drives each car slot
            step, done = 0, False
            while not done and not (max_steps and total >= max_steps):
                x = np.zeros((cars, D), np.float32)
                for vid, o in obs.items():
                    if vid in env.slot_of:
                        x[env.slot_of[vid]] = o
                with torch.no_grad():
                    mu = ag.dist(torch.as_tensor(np.repeat(x[:, None], P, 1))).mean.numpy()
                act = mu[np.arange(cars), op].clip(-1, 1)
                obs, _, tm, tc, info = env.step({v: act[s] for v, s in env.slot_of.items() if v in env.agents})
                step, total = step + 1, total + 1
                if on_frame:
                    on_frame(env)
                for vid, i in info.items():
                    if not i.get("new_life") and (tm.get(vid) or tc.get(vid)):
                        trips.append(dict(outcome=outcome(i), metres=float(env.odo.get(vid, 0.0))))
                events += env.events.pop_records()
                done = tm["__all__"] or tc["__all__"]
            env.events.step(0.1 * step, {}, {})  # close the conflicts still open
            env.events.merge_step(0.1 * step, {}, env._merge_defs())
            events += env.events.pop_records()
            full, ep = full + min(step, H), ep + 1
    finally:
        env.close()
    return trips, events


def summary(trips, events):
    n, km = max(len(trips), 1), sum(t["metres"] for t in trips) / 1000
    c = {k: sum(t["outcome"] == k for t in trips) for k in OUTCOMES}
    out = dict(trips=len(trips), **{f"{k}_pct": round(100 * v / n, 1) for k, v in c.items()},
               crashes_per_km=round(c["crash"] / km, 3) if km else None, conflicts=len(events))
    if events:
        ends = [ending(e) for e in events]
        out.update({f"conflict_{k}_pct": round(100 * ends.count(k) / len(ends), 1) for k in ENDINGS})
    return out


def test(folder, scene, cars=None, seed=9001, episodes=0):
    """Test the fleet in `folder` at a scene (paper name) and return the measures as a dict."""
    from afteryou.models import SCENES, load_fleet
    cfg, w = load_fleet(folder)
    return summary(*rollout(cfg, w, SCENES[scene][0], cars or SCENES[scene][1], seed, episodes))
