"""Names of the paper's scenes and methods, and the trained fleets (downloaded from the GitHub release)."""
import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.request
import zipfile

RELEASE = "https://github.com/swa-g/AfterYou/releases/download/v1.0.0"
CACHE = os.environ.get("AFTERYOU_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "afteryou"))
# paper name -> (scene in the simulator, cars during training)
SCENES = {"straight-road": ("school_street", 8), "on-ramp": ("merge", 8), "diamond": ("site_diamond", 8),
          "t-junction": ("site_t", 8), "crossing": ("cross", 8), "roundabout": ("roundabout", 8),
          "street-grid": ("city@sw", 16)}
# paper name -> settings that differ between the methods; everything else is shared (trainer.Cfg)
METHODS = {
    "direct-ppo": dict(lagrangian="none", budget=0.00316),
    "penalty-1": dict(lagrangian="fixedlam", lam_init=1.0, budget=0.00079),
    "penalty-4": dict(lagrangian="fixedlam", lam_init=4.0, budget=0.00079),
    "ppo-lag-1-2": dict(lagrangian="ga", budget=0.00158),
    "ppo-lag-1-4": dict(lagrangian="ga", budget=0.00079),
    "ppo-lag-1-10": dict(lagrangian="ga", budget=0.000316),
    "shared-ppo": dict(lagrangian="none", budget=0.00316, shared=True),
    "mappo": dict(lagrangian="none", budget=0.00316, shared=True, critic="central", init_skip="vr."),
    "mappo-l": dict(lagrangian="ga", budget=0.00158, shared=True, critic="central", init_skip="vr."),
    "copo-style": dict(lagrangian="none", budget=0.00316, shared=True, coord=45.0),
}
SEEDS = (1, 2, 3, 4, 5)


def fleet_dir(method, scene, seed):
    """Folder with policy.pt and config.json of one trained fleet, downloaded on first use. method 'graduate' is the
    single-car starting policy (the same for every scene)."""
    if method != "graduate" and (method not in METHODS or scene not in SCENES):
        raise ValueError(f"unknown method or scene: {method}, {scene}")
    if seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}")
    asset = "graduate" if method == "graduate" else f"{method}_{scene}"
    out = os.path.join(CACHE, asset, f"seed{seed}")
    if not os.path.exists(os.path.join(out, "policy.pt")):
        _download(asset)
    return out


def _download(asset):
    sums = json.load(open(os.path.join(os.path.dirname(__file__), "models.json")))
    os.makedirs(CACHE, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=CACHE)
    try:
        path = os.path.join(tmp, "a.zip")
        base = os.environ.get("AFTERYOU_RELEASE", RELEASE)  # a file:// folder also works
        print(f"downloading {asset}.zip ({sums[asset]['bytes'] / 1e6:.0f} MB)", flush=True)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(f"{base}/{asset}.zip") as r, open(path, "wb") as f:
                    shutil.copyfileobj(r, f)
                break
            except OSError as e:  # includes HTTP errors: GitHub sometimes answers 404 or 5xx for a moment
                if attempt == 3:
                    raise RuntimeError(f"could not download {base}/{asset}.zip ({e}); check your connection") from e
                time.sleep(3 * (attempt + 1))
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if h != sums[asset]["sha256"]:
            raise RuntimeError(f"{asset}.zip is damaged (checksum differs); please try again")
        with zipfile.ZipFile(path) as z:
            z.extractall(os.path.join(tmp, "x"))
        dst = os.path.join(CACHE, asset)
        shutil.rmtree(dst, ignore_errors=True)
        os.replace(os.path.join(tmp, "x"), dst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def make_cfg(method, scene, seed, **kw):
    """The training configuration of the paper for one method, scene and seed."""
    from afteryou.trainer import Cfg
    sc, cars = SCENES[scene]
    return Cfg(**{**dict(run_id=f"{method}_{scene}_s{seed}", group=f"{method}_{scene}", scene=sc, num_agents=cars,
                         policies=8, n_envs=60, total_agent_steps=30_000_000, seed=seed, anneal_end=0.2,
                         anneal_from=0.00316, env_overrides=dict(signals=False)), **METHODS[method], **kw})


def load_fleet(folder):
    """(Cfg, weights) of a folder with policy.pt and config.json: a downloaded fleet or your own training run."""
    import torch

    from afteryou.trainer import Cfg
    d = json.load(open(os.path.join(folder, "config.json")))
    d = {k: tuple(v) if k in ("pid", "init_log_std", "min_log_std") else v for k, v in d.items()
         if k in Cfg.__dataclass_fields__}
    return Cfg(**d), torch.load(os.path.join(folder, "policy.pt"), weights_only=True, map_location="cpu")
