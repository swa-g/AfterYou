"""Command line: afteryou list | demo | test | train."""
import argparse
import json
import os


def main(argv=None):
    from afteryou.models import METHODS, SCENES, SEEDS, fleet_dir, make_cfg
    p = argparse.ArgumentParser(prog="afteryou", description="Learning cars at junctions without priority rules.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="scenes and methods")
    for name, text in (("demo", "save a video of a trained fleet"), ("test", "measure arrival, crashes and conflicts"),
                       ("train", "train a fleet with the paper's settings")):
        q = sub.add_parser(name, help=text)
        q.add_argument("--scene", choices=SCENES, default="roundabout")
        q.add_argument("--method", choices=[*METHODS] + ([] if name == "train" else ["graduate"]), default="mappo-l")
        q.add_argument("--seed", type=int, choices=SEEDS, default=1, help="which of the five trained fleets")
        if name == "train":
            q.add_argument("--steps", type=float, default=30e6, help="agent-steps (paper: 30M)")
            q.add_argument("--envs", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="parallel simulators (paper: 60)")
            q.add_argument("--from-scratch", action="store_true", help="do not start from the school graduate")
            q.add_argument("--out", default="runs")
        else:
            q.add_argument("--run", help="folder of your own training run, instead of a released fleet")
            q.add_argument("--cars", type=int, help="cars on the road (default: as in training)")
            q.add_argument("--env-seed", type=int, default=9001)
    sub.choices["demo"].add_argument("--out", default=None, help="video file, .mp4 or .gif")
    sub.choices["demo"].add_argument("--seconds", type=float, default=40, help="simulated seconds")
    sub.choices["test"].add_argument("--episodes", type=int, default=0, help="x 100 s of traffic (default: as in the paper)")
    a = p.parse_args(argv)
    if a.cmd == "list":
        print("scenes: ", ", ".join(SCENES), "\nmethods:", ", ".join(METHODS), "\nalso:    graduate (the starting policy)")
        return
    if a.cmd == "train":
        from afteryou.trainer import train
        start = "" if a.from_scratch else os.path.join(fleet_dir("graduate", a.scene, a.seed), "policy.pt")
        cfg = make_cfg(a.method, a.scene, a.seed, n_envs=a.envs, total_agent_steps=int(a.steps), init_from=start)
        out = os.path.join(a.out, cfg.run_id)
        train(cfg, out)
        print(f"saved to {out}")
        return
    folder = a.run or fleet_dir(a.method, a.scene, a.seed)
    if a.cmd == "demo":
        from afteryou.render import record
        print("saved", record(folder, a.scene, a.out or f"{a.method}_{a.scene}.mp4", a.cars, a.env_seed, a.seconds))
    else:
        from afteryou.evaluate import test
        print(json.dumps(test(folder, a.scene, a.cars, a.env_seed, a.episodes), indent=1))


if __name__ == "__main__":
    main()
