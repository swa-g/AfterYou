"""Observation presets (one per run). All egocentric; no agent id; compass only in the asymmetry probe.

Base = MetaDrive LidarStateObservation (ego 9 + navigation 10 + 72 lidar rays = 91 dims).
Extra blocks read the per-step context the env computes once per step (engine.afteryou_ctx).
"""
import math

import gymnasium as gym
import numpy as np

from metadrive.obs.observation_base import BaseObservation
from metadrive.obs.state_obs import LidarStateObservation

K = 4
KEEP = 12  # lane keeping 2, pending command 2, road preview 3, destination 2, lane guidance 2, speed limit 1
MOVES = ("left", "straight", "right")
SITES = ("cross", "t", "roundabout", "terminal")
SIGNALS = ("G", "Y", "R")
FULL = ("others", "bearing", "eta", "intent", "site", "signal")
PRESETS = {
    "O-lidar": (),
    "O-full": FULL,
    "O-noETA": tuple(b for b in FULL if b != "eta"),
    "O-noIntent": tuple(b for b in FULL if b != "intent"),
    "O-noBearing": tuple(b for b in FULL if b != "bearing"),
    "O-compass": FULL + ("compass", ),
}


def onehot(v, cats):
    return [1.0 if v == c else 0.0 for c in cats]


def bearing_class(h_ego, rel_pos_ego, h_other):
    """same / opposite / from-left / from-right, from ego's point of view (ego frame: +y = left)."""
    a = (h_other - h_ego + math.pi) % (2 * math.pi) - math.pi
    if abs(a) < math.pi / 4:
        return 0
    if abs(a) > 3 * math.pi / 4:
        return 1
    return 2 if rel_pos_ego[1] > 0 else 3


class ConventionObservation(BaseObservation):
    def __init__(self, config):
        super().__init__(config)
        self.base = LidarStateObservation(config)
        self.blocks = set(PRESETS[config["obs_preset"]])
        b = self.blocks
        self.per_other = (4 + 1 + 1 + 4 * ("bearing" in b) + 2 * ("eta" in b) + 3 * ("intent" in b)) if "others" in b else 0
        self.own = 2 * ("eta" in b) + 3 * ("intent" in b) + 4 * ("site" in b) + 3 * ("signal" in b) + \
            2 * ("compass" in b)
        self.dim = self.base.observation_space.shape[0] + KEEP + K * self.per_other + self.own
        self.noise = config.get("obs_noise", None) or {}
        self.rng = np.random.default_rng(config.get("start_seed", 0) + 7)

    @property
    def observation_space(self):
        return gym.spaces.Box(-1.0, 1.0, shape=(self.dim, ), dtype=np.float32)

    def observe(self, vehicle):
        lane = vehicle.lane
        lat = lane.local_coordinates(vehicle.position)[1]
        herr = (lane.heading_theta_at(max(0.0, lane.local_coordinates(vehicle.position)[0])) - vehicle.heading_theta
                + math.pi) % (2 * math.pi) - math.pi
        me = getattr(self.engine, "afteryou_ctx", {}).get(vehicle.name)
        cmd = me["cmd"] if me is not None else np.zeros(2)  # last command not yet actuated (latency awareness)
        preview = me["preview"] if me is not None else np.array([0.0, 0.0, 1.0])  # road ahead (env.road_preview)
        dest = me["dest"] if me is not None else np.array([1.0, 0.0])  # GPS: distance to destination zone, inside
        guide = me["guide"] if me is not None else np.array([0.0, 1.0])  # GPS lane guidance (env._guidance)
        limit = max(getattr(lane, "speed_limit", 50.0) or 50.0, 10.0) / 120.0  # posted limit (signs), as in the reward
        keep = np.array([lat / (lane.width / 2), herr / (math.pi / 4), *cmd, *preview, *dest, *guide, limit], np.float32)
        out = [self.base.observe(vehicle), keep]  # keep: every preset
        if self.dim > out[0].shape[0] + KEEP:
            out.append(self._extra(vehicle))
        return np.clip(np.concatenate(out), -1, 1).astype(np.float32)

    def _extra(self, vehicle):
        ctx = getattr(self.engine, "afteryou_ctx", {})
        me = ctx.get(vehicle.name)
        b, x = self.blocks, []
        h = vehicle.heading_theta
        c, s = math.cos(h), math.sin(h)
        if "others" in b:
            rows = []
            if me is not None:
                others = sorted((o for n, o in ctx.items() if n != vehicle.name and o["layer"] == me["layer"]),
                                key=lambda o: np.linalg.norm(o["pos"] - me["pos"]))[:K]
                for o in others:
                    nz = self.noise
                    dp = o["pos"] - me["pos"] + self.rng.normal(0, nz.get("pos", 0.0), 2)
                    dv = o["vel"] - me["vel"] + self.rng.normal(0, nz.get("vel", 0.0), 2)
                    rp = np.array([c * dp[0] + s * dp[1], -s * dp[0] + c * dp[1]])
                    rv = np.array([c * dv[0] + s * dv[1], -s * dv[0] + c * dv[1]])
                    if np.linalg.norm(rp) > 50:
                        continue
                    row = [*(rp / 50), *(rv / 20), 1.0, min(me["ttc"].get(o["name"], 5.0), 5.0) / 5.0]
                    if "bearing" in b:
                        row += onehot(bearing_class(h, rp, o["heading"]), range(4))
                    if "eta" in b:
                        row += [min(max(o["site_dist"] + self.rng.normal(0, self.noise.get("dist", 0.0)), 0), 100) / 100,
                                min(max(o["site_eta"] + self.rng.normal(0, self.noise.get("eta", 0.0)), 0), 20) / 20]
                    if "intent" in b:
                        row += onehot(o["move"], MOVES)
                    rows.append(row)
            rows += [[0.0] * self.per_other] * (K - len(rows))
            x += [v for r in rows for v in r]
        m = me or dict(site_dist=100, site_eta=20, move=None, site_kind=None, signal=None)
        if "eta" in b:
            x += [min(m["site_dist"], 100) / 100, min(m["site_eta"], 20) / 20]
        if "intent" in b:
            x += onehot(m["move"], MOVES)
        if "site" in b:
            x += onehot(m["site_kind"], SITES)
        if "signal" in b:
            x += onehot(m["signal"], SIGNALS)
        if "compass" in b:
            x += [c, s]
        return np.asarray(x, np.float32)
