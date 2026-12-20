"""Independent per-agent PPO-Lagrangian on CityEnv.

N fleet slots, each with its OWN actor/critic/cost-critic weights (ensemble tensors [N, in, out]; one batched
forward, zero sharing) and its own multiplier lambda_i for E[cost/step]_i <= d.
Lagrangian modes: ga (projected gradient ascent), pid (Stooke et al. 2020), fixed (reward - beta*cost), none.
Advantage combination follows OmniSafe PPO-Lag: A = (norm(A_r) - lam * norm(A_c)) / (1 + lam).
"""
import json
import math
import multiprocessing as mp
import os
import signal
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn


@dataclass
class Cfg:
    run_id: str = "debug"
    group: str = "debug"
    scene: str = "cross"
    obs_preset: str = "O-full"
    num_agents: int = 8
    horizon: int = 1000
    n_envs: int = 8
    rollout: int = 64  # env steps per env per update
    total_agent_steps: int = 2_000_000
    seed: int = 0
    # PPO (CoPO hyper-parameters where applicable)
    lr: float = 1e-4  # both phases. 3e-4 with ~3-8k samples per update collapsed the driving school (clip fraction
    # 0.3-0.4); phase B fine-tunes a pretrained licensed driver and must not wipe its skills
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 8
    minibatch: int = 256  # per agent
    target_kl: float = 0.03  # early-stop epochs when mean KL exceeds this
    kl_check: str = "minibatch"  # minibatch: per-minibatch approx-KL stop, momentum zeroed (independent agents);
    # epoch: KL (mean log-ratio) checked between epochs, the driving school's rule (one shared network, so no agent
    # keeps moving after another stops); every licensed driver is trained with it
    ent_coef: float = 0.001
    min_log_std: tuple = (-3.9, -2.5)  # entropy floor: steering std 0.02 (+-0.6 deg; 0.08 put 44 % of sampled
    # highway trips off the road while the mean policy arrived 100 %), throttle std 0.08
    norm_reward: bool = True  # scale rewards by running std of discounted return (per agent)
    hidden: int = 256
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    init_log_std: tuple = (-2.3, -0.7)  # steering std 0.1 (+-2.8 deg), throttle std 0.5: early random steering
    # put cars into the kerb within seconds (std 0.2) and taught them to stand still
    shared: bool = False  # contrast: one policy shared by all slots
    # comparison baselines . critic=central: the two critics also see the mean observation
    # of the other cars in the scene and how many there are (centralised training, decentralised execution, as MAPPO;
    # with a budget: MAPPO-Lagrangian). coord: each car is trained on cos(coord) x own reward + sin(coord) x mean reward of
    # the other cars (degrees; CoPO's coordination with a fixed angle, without its learned angle)
    critic: str = "local"
    coord: float = 0.0
    policies: int = 0  # 0: one policy per car. P > 0: P independent policies ("operators"), car slot j driven by policy
    # j % P (num_agents must be a multiple of P); each operator's multiplier constrains its own cars' mean cost
    # safety
    lagrangian: str = "ga"  # ga | pid | fixed | fixedlam (lam_init for every agent, never updated: F6) | none
    budget: float = 0.05  # d: allowed expected cost per agent-step
    lam_init: float = 0.0
    lam_lr: float = 0.05
    lam_max: float = 100.0
    fleet_lam: bool = False  # one multiplier for the whole fleet (mean cost over agents), independent policies
    # Budget per metre driven instead of per step. The constraint cost / metres <= b is
    # cost - b x metres <= 0, so the cost critic learns c - b x (metres this step) and the multiplier compares each
    # agent's cost per metre (metres floored at 1 per rollout) with b: driving, not standing still, lowers it.
    budget_unit: str = "step"  # step | m
    # Budget schedule (fractions of total_agent_steps): no constraint until warmup (lam = 0, the fleet first learns to
    # drive), then the budget anneals geometrically from each agent's warm-up cost rate to the target by anneal_end.
    # Without it, early random driving spiked lam and the fleet froze before it could drive.
    warmup: float = 0.0
    anneal_end: float = 0.0
    anneal_from: float = 0.0  # fixed anneal start (cost/step, e.g. the unconstrained reference); 0 = warm-up cost
    pid: tuple = (0.2, 0.05, 0.1)  # Kp, Ki, Kd on relative violation
    beta: float = 1.0  # fixed-penalty coefficient
    env_overrides: dict = field(default_factory=dict)
    # telemetry
    replay_every: int = 10  # updates
    replay_len: int = 600  # steps
    ckpt_minutes: float = 15.0
    # curriculum: start from a previous stage's policy; end the stage once it is mastered
    init_from: str = ""  # path to a policy.pt; a shared (1-net) policy is copied into every agent
    init_full: bool = False  # traffic-curriculum stage: also copy the cost critic and continue the source run's
    # multipliers (the same agents moving to a new scene under the same budget), instead of a fresh cost critic
    init_skip: str = ""  # comma list of weight-name prefixes init_from does not copy ("vr." fresh reward critic,
    # "log_std" fresh exploration noise)
    promote_arrive: float = 0.0  # 0 = off; else finish when arrivals / trip ends >= this over the window ...
    promote_out: float = 1.0  # ... and road departures / trip ends <= this
    promote_window: int = 30  # iterations
    promote_min_ends: int = 300  # trip ends in the window (each scene needs max(30, this / n_scenes))


# ---------------------------------------------------------------- env worker
def env_scene(spec, k):
    """Scene of env k. 'a,b': envs alternate a, b. 'a,b|c,d' (curriculum rehearsal): every third env drives an earlier
    stage's scene c or d, the others a or b."""
    new, _, old = spec.partition("|")
    pool, i = (old.split(","), k // 3) if old and k % 3 == 2 else (new.split(","), k - (k + 1) // 3 if old else k)
    return pool[i % len(pool)]


def worker(remote, cfg: Cfg, seed, k=0):
    os.environ["OMP_NUM_THREADS"] = "1"
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from afteryou.env import DT, CityEnv
    from afteryou.local import frame
    env = CityEnv(dict(scene=env_scene(cfg.scene, k), obs_preset=cfg.obs_preset, num_agents=cfg.num_agents, horizon=cfg.horizon,
                       start_seed=seed, num_scenarios=1, log_level=50, **cfg.env_overrides))
    N = cfg.num_agents
    rec, rec_left, sent = None, 0, set()

    def reset():
        o, i = env.reset()
        obs = np.zeros((N, env.observation_space[next(iter(o))].shape[0]), np.float32)
        alive = np.zeros(N, bool)
        for vid, x in o.items():
            obs[i[vid]["slot"]], alive[i[vid]["slot"]] = x, True
        return obs, alive

    obs, alive = reset()
    remote.send((obs, alive))
    while True:
        cmd, data = remote.recv()
        if cmd == "close":
            env.close()
            remote.close()
            return
        act, want_rec = data
        if want_rec and rec is None:
            rec, rec_left, sent = dict(scene=cfg.scene, frames=[]), cfg.replay_len, set()
        actions = {vid: act[s] for vid, s in env.slot_of.items() if vid in env.agents}
        t_env0 = time.time()
        o, r, tm, tc, info = env.step(actions)
        t_env = time.time() - t_env0
        rew, cost, metres = np.zeros(N, np.float32), np.zeros(N, np.float32), np.zeros(N, np.float32)
        done, trunc = np.zeros(N, bool), np.zeros(N, bool)
        term_obs = np.zeros_like(obs)
        nxt, alive_n = obs.copy(), alive.copy()
        stats = dict(arrive=0, crash=0, out=0, wrong=0, timeout=0, inf_offside=0, inf_kerb=0, inf_red=0, inf_reroute=0, c_col=0.0, c_ttc=0.0, c_pet=0.0, c_road=0.0,
                     t_env=t_env)
        for vid in o:  # old lives first: transition of the agent that acted
            i = info[vid]
            if i.get("new_life"):
                continue
            s = i["slot"]
            rew[s], cost[s] = r[vid], i.get("cost", 0.0)
            if vid in env.agents:  # distance driven this step (budget_unit=m)
                metres[s] = float(env.agents[vid].speed) * DT
            stats["c_col"] += i.get("cost_collision", 0.0)
            stats["c_ttc"] += i.get("cost_ttc", 0.0)
            stats["c_pet"] += i.get("cost_pet", 0.0)
            stats["c_road"] += i.get("cost_road", 0.0)
            for k in ("inf_offside", "inf_kerb", "inf_red", "inf_reroute"):  # recoverable infractions (per step)
                stats[k] += bool(i.get(k))
            if tm[vid] or tc[vid]:
                done[s], alive_n[s] = True, False
                why = ("arrive" if i.get("arrive_dest") else "crash" if i.get("crash_vehicle") else
                       "out" if i.get("out_of_road") else "wrong" if i.get("wrong_route") else "timeout")
                stats[why] += 1
                if why == "timeout":
                    trunc[s], term_obs[s] = True, o[vid]
            else:
                nxt[s] = o[vid]
        for vid in o:  # then new lives (respawns) occupying freed slots
            if info[vid].get("new_life"):
                s = info[vid]["slot"]
                nxt[s], alive_n[s] = o[vid], True
        if rec is not None:
            rec["frames"].append(frame(env, sent))
            rec_left -= 1
        ep_over = tm["__all__"] or tc["__all__"]
        events = env.events.pop_records()
        blob = None
        if rec is not None and (rec_left <= 0 or ep_over):
            blob, rec = rec, None
        if ep_over:
            nxt, alive_n = reset()
        obs, alive = nxt, alive_n
        stats["metres"] = metres
        remote.send((rew, cost, done, trunc, term_obs, nxt, alive_n, stats, events, blob))


class VecEnv:
    def __init__(self, cfg: Cfg, segment):
        ctx = mp.get_context("spawn")  # MetaDrive engine is a per-process singleton
        self.remotes, self.procs = [], []
        for k in range(cfg.n_envs):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(b, cfg, cfg.seed * 10007 + segment * 1009 + k * 17, k), daemon=True)
            p.start()
            self.remotes.append(a)
            self.procs.append(p)
        first = [r.recv() for r in self.remotes]
        # operators: env k's car slots j = g * P + p become virtual env (k, g), agent p, so every per-agent quantity
        # (policy, critics, multiplier, KL stop) belongs to an operator and pools its cars
        self.P = cfg.policies or cfg.num_agents
        assert cfg.num_agents % self.P == 0, (cfg.num_agents, self.P)
        self.G = cfg.num_agents // self.P
        self.obs = np.concatenate([f[0].reshape(self.G, self.P, -1) for f in first])
        self.alive = np.concatenate([f[1].reshape(self.G, self.P) for f in first])

    def step(self, act, rec_env=-1):
        G, P = self.G, self.P
        for k, r in enumerate(self.remotes):
            r.send(("step", (act[k * G:(k + 1) * G].reshape(G * P, -1), k == rec_env // G if rec_env >= 0 else False)))
        out = []
        for r in self.remotes:
            rew, cost, done, trunc, tob, nxt, al, st, ev, bl = r.recv()
            for g in range(G):
                sl = slice(g * P, (g + 1) * P)
                sg = dict(st) if g == 0 else {k: 0 for k in st}  # env totals go with group 0 only
                sg["metres"] = st["metres"][sl]  # per car: split by group like rew and cost (16-car grid)
                out.append((rew[sl], cost[sl], done[sl], trunc[sl], tob[sl], nxt[sl], al[sl],
                            sg, ev if g == 0 else [], bl if g == 0 else None))
        return out

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()


# ---------------------------------------------------------------- networks
class Ensemble(nn.Module):
    """n independent MLPs evaluated together: x [B, n, in] -> [B, n, out]."""

    def __init__(self, n, sizes, out_gain=1.0):
        super().__init__()
        self.W = nn.ParameterList()
        self.b = nn.ParameterList()
        for k, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])):
            w = torch.empty(n, i, o)
            for j in range(n):
                nn.init.orthogonal_(w[j], gain=out_gain if k == len(sizes) - 2 else math.sqrt(2))
            self.W.append(nn.Parameter(w))
            self.b.append(nn.Parameter(torch.zeros(n, o)))

    def forward(self, x):
        for k, (w, b) in enumerate(zip(self.W, self.b)):
            x = torch.einsum("bni,nio->bno", x, w) + b
            if k < len(self.W) - 1:
                x = torch.tanh(x)
        return x


def critic_in(obs, alive):
    """Central critic input [..., N, 2D + 1]: own observation, mean observation of the other live cars of the scene,
    and their number / N. obs [..., N, D], alive [..., N] (numpy)."""
    w = np.asarray(alive, np.float32)[..., None]
    n = w.sum(-2, keepdims=True) - w
    others = ((obs * w).sum(-2, keepdims=True) - obs * w) / np.maximum(n, 1.0)
    return np.concatenate([obs, others, n / obs.shape[-2]], -1).astype(np.float32)


class Agents(nn.Module):
    def __init__(self, cfg: Cfg, obs_dim):
        super().__init__()
        self.N = cfg.policies or cfg.num_agents
        n = 1 if cfg.shared else self.N
        h = cfg.hidden
        self.central = cfg.critic == "central"
        dc = 2 * obs_dim + 1 if self.central else obs_dim
        self.pi = Ensemble(n, [obs_dim, h, h, 2], out_gain=0.01)
        self.vr = Ensemble(n, [dc, h, h, 1])
        self.vc = Ensemble(n, [dc, h, h, 1])
        self.log_std = nn.Parameter(torch.tensor(cfg.init_log_std, dtype=torch.float32).repeat(n, 1))
        self.shared = cfg.shared

    def _run(self, net, x):  # x [B, N, D]
        if self.shared:
            B, N, D = x.shape
            return net(x.reshape(B * N, 1, D)).reshape(B, N, -1)
        return net(x)

    def dist(self, x):
        mu = self._run(self.pi, x)
        std = self.log_std.exp().expand(mu.shape[1], 2) if self.shared else self.log_std.exp()
        return torch.distributions.Normal(mu, std)

    def values(self, x, alive=None):
        """x: observations [B, N, D]; a central critic also needs who is alive [B, N] (numpy or tensor)."""
        if self.central:
            x = torch.as_tensor(critic_in(np.asarray(x), np.asarray(alive)))
        return self._run(self.vr, x)[..., 0], self._run(self.vc, x)[..., 0]


# ---------------------------------------------------------------- multipliers
class Multipliers:
    def __init__(self, cfg: Cfg, n):
        self.cfg = cfg
        self.lam = np.full(n, cfg.lam_init if cfg.lagrangian in ("ga", "pid", "fixedlam") else 0.0)
        self.I = np.zeros(n)
        self.prev = np.zeros(n)
        self.c0 = np.zeros(n)  # warm-up cost rate per agent (annealing start)
        self.started = cfg.warmup <= 0

    def budget_at(self, frac):
        """Per-agent effective budget at training progress frac."""
        c = self.cfg
        if frac >= c.anneal_end or c.anneal_end <= c.warmup:
            return np.full_like(self.lam, c.budget)
        p = np.clip((frac - c.warmup) / (c.anneal_end - c.warmup), 0.0, 1.0)
        start = np.maximum(c.anneal_from if c.anneal_from > 0 else self.c0, c.budget)  # same schedule for every budget
        return np.exp((1 - p) * np.log(start) + p * np.log(c.budget))

    def update(self, jc, frac=1.0):
        """jc: per-agent mean cost per step this rollout (nan where no data).
        Error is the RELATIVE violation (Jc - d) / d, clipped to [-1, 1], so multiplier dynamics are identical across
        budgets and lam rises and falls at the same bounded rate (unclipped, a 10x violation added 10x lam_lr per step
        while recovery crawled)."""
        c, ok = self.cfg, ~np.isnan(jc)
        if frac < c.warmup:  # unconstrained phase: track each agent's cost rate as the annealing start point
            self.c0 = np.where(ok, 0.9 * self.c0 + 0.1 * np.nan_to_num(jc), self.c0) if self.c0.any() else np.nan_to_num(jc)
            self.lam[:] = 0.0
            return
        if c.warmup > 0 and not self.started:  # constraint switches on: lam starts from lam_init, as without warm-up
            self.lam[:] = c.lam_init if c.lagrangian in ("ga", "pid", "fixedlam") else 0.0
        self.started = True
        b = self.budget_at(frac)
        err = np.where(ok, np.clip((jc - b) / b, -1.0, 1.0), 0.0)
        if c.fleet_lam and ok.any():  # review round 2: independent policies, one fleet-level adaptive price
            bf = float(np.mean(b))
            err = np.full_like(err, float(np.clip((np.nanmean(jc[ok]) - bf) / bf, -1.0, 1.0)))
        if c.lagrangian == "ga":
            self.lam = np.clip(self.lam + c.lam_lr * err, 0, c.lam_max)
        elif c.lagrangian == "pid":
            kp, ki, kd = c.pid
            self.I = np.maximum(0.0, self.I + err)
            d = np.where(ok, np.clip((jc - self.prev) / b, 0.0, 1.0), 0.0)  # clipped like err: at budgets ~1e-4 cost
            # noise / b spiked lam
            self.prev = np.where(ok, jc, self.prev)
            self.lam = np.clip(kp * err + ki * self.I + kd * d, 0, c.lam_max)

    def state(self):
        return dict(lam=self.lam, I=self.I, prev=self.prev, c0=self.c0, started=self.started)

    def load(self, s):
        self.lam, self.I, self.prev = s["lam"], s["I"], s["prev"]
        self.c0 = s.get("c0", np.zeros_like(self.lam))
        self.started = s.get("started", self.cfg.warmup <= 0)


class ReturnScale:
    """Per-agent running std of the discounted return (reward scaling, as in SB3/CleanRL VecNormalize)."""

    def __init__(self, M, N, gamma):
        self.ret, self.gamma = np.zeros((M, N)), gamma
        self.n, self.mean, self.var = np.full(N, 1e-4), np.zeros(N), np.ones(N)

    def update(self, r, done, alive):  # r, done, alive: [T, M, N]
        for t in range(r.shape[0]):
            self.ret = self.ret * self.gamma + r[t]
            x, w = self.ret, alive[t]
            bn = w.sum(0)
            bm = (x * w).sum(0) / np.maximum(bn, 1)
            bv = (((x - bm) ** 2) * w).sum(0) / np.maximum(bn, 1)
            tot = self.n + bn
            delta = bm - self.mean
            self.mean = self.mean + delta * bn / tot
            self.var = (self.var * self.n + bv * bn + delta**2 * self.n * bn / tot) / tot
            self.n = tot
            self.ret = self.ret * (1 - done[t])

    def std(self):
        return np.sqrt(self.var) + 1e-8

    def state(self):
        return dict(n=self.n, mean=self.mean, var=self.var)

    def load(self, s):
        self.n, self.mean, self.var = s["n"], s["mean"], s["var"]


# ---------------------------------------------------------------- learner
def gae(r, v, v_last, done, alive, alive_last, gamma, lam):
    """r, v, done, alive: [T, M, N]. Slots may be empty (alive=0); done cuts bootstrapping."""
    T = r.shape[0]
    adv = np.zeros_like(r)
    last = np.zeros_like(r[0])
    nv = v_last * alive_last
    for t in reversed(range(T)):
        nonterm = 1.0 - done[t]
        delta = r[t] + gamma * nv * nonterm - v[t]
        last = (delta + gamma * lam * nonterm * last) * alive[t]
        adv[t] = last
        nv = v[t]
    return adv, adv + v


def load_init(agents, srcs, with_cost=False, skip=()):
    """Copy actor and reward-critic weights from previous curriculum stage(s). A shared policy (leading dim 1) is
    broadcast to every agent: all agents start from the same licensed driver and then learn independently. With several
    sources, agent k starts from srcs[k % len(srcs)] (heterogeneous-start ablation). The cost critic is not copied:
    driving-school cost (road departures only) means something else than traffic cost, so it starts fresh."""
    srcs = srcs if isinstance(srcs, list) else [srcs]
    own = agents.state_dict()
    for k in own:
        if (k.startswith("vc.") and not with_cost) or k.startswith(tuple(skip)) or k not in srcs[0]:
            continue
        rows = []
        for i in range(own[k].shape[0]):
            v = srcs[i % len(srcs)][k]
            rows.append(v[0] if v.shape[0] == 1 else v[i])
        own[k] = torch.stack(rows).clone()
    agents.load_state_dict(own)


def train(cfg: Cfg, workdir, minutes_limit=None):
    from afteryou.local import Store, dumps, pack, to_csv_bytes
    t_start = time.time()
    os.makedirs(workdir, exist_ok=True)
    upd_threads = max(1, int(os.environ.get("AFTERYOU_TORCH_THREADS", "8")))
    torch.set_num_threads(1)  # rollout: tiny forward passes; spinning OMP threads would starve the env workers
    store = Store(workdir)
    ck_path = os.path.join(workdir, "ckpt.pt")
    state = None
    if os.path.exists(ck_path):
        state = torch.load(ck_path, weights_only=False)
        if state.get("finished"):
            print(f"[{cfg.run_id}] already finished", flush=True)
            return True
    segment = state["segment"] + 1 if state else 0
    torch.manual_seed(cfg.seed * 7919 + segment)
    np.random.seed(cfg.seed * 7919 + segment)

    vec = VecEnv(cfg, segment)
    M, N, D = vec.obs.shape
    agents = Agents(cfg, D)
    opt_pi = torch.optim.Adam(list(agents.pi.parameters()) + [agents.log_std], lr=cfg.lr, eps=1e-5)
    opt_v = torch.optim.Adam(list(agents.vr.parameters()) + list(agents.vc.parameters()), lr=cfg.lr, eps=1e-5)
    mult = Multipliers(cfg, N)
    rscale = ReturnScale(M, N, cfg.gamma)
    it, steps = 0, 0
    if state:
        agents.load_state_dict(state["agents"])
        opt_pi.load_state_dict(state["opt_pi"])
        opt_v.load_state_dict(state["opt_v"])
        mult.load(state["mult"])
        if "rscale" in state:
            rscale.load(state["rscale"])
        it, steps = state["it"], state["steps"]
        print(f"[{cfg.run_id}] resumed at it={it} steps={steps} segment={segment}", flush=True)
    else:
        if cfg.init_from:  # one run id / path, or several separated by '+' (heterogeneous starts)
            srcs = []
            for k, src in enumerate(cfg.init_from.split("+")):
                srcs.append(torch.load(src, weights_only=True))
            load_init(agents, srcs, with_cost=cfg.init_full, skip=[x for x in cfg.init_skip.split(",") if x])
            if cfg.init_full:  # continue the source stage's multipliers
                ck = os.path.join(os.path.dirname(cfg.init_from), "ckpt.pt")
                if os.path.exists(ck):
                    src_mult = torch.load(ck, weights_only=False)["mult"]
                    mult.load(src_mult)
                    mult.c0[:] = 0.0
            print(f"[{cfg.run_id}] initialised from {cfg.init_from}" + (" (full: cost critic, multipliers)" if cfg.init_full else ""), flush=True)
        store.put(dumps(asdict(cfg)), "config.json")
    metrics_path = os.path.join(workdir, "metrics.jsonl")
    events, ev_part = [], 0
    last_ck = time.time()
    stop = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *a: stop.__setitem__("flag", True))
    signal.signal(signal.SIGTERM, lambda *a: stop.__setitem__("flag", True))

    def checkpoint(finished=False):
        torch.save(dict(agents=agents.state_dict(), opt_pi=opt_pi.state_dict(), opt_v=opt_v.state_dict(),
                        mult=mult.state(), rscale=rscale.state(), it=it, steps=steps, segment=segment, finished=finished, cfg=asdict(cfg)),
                   ck_path + ".tmp")
        os.replace(ck_path + ".tmp", ck_path)
        pol = os.path.join(workdir, "policy.pt")
        torch.save(agents.state_dict(), pol)

    T = cfg.rollout
    window, promoted = [], False
    scene_of = [env_scene(cfg.scene, k // vec.G) for k in range(M)]  # promotion is judged per scene (short trips must not hide
    # long ones: a stage whose street rehearsal trips met the bar was promoted with its highway cars barely moving)
    try:
        while steps < cfg.total_agent_steps and not stop["flag"]:
            t0 = time.time()
            B = dict(obs=np.zeros((T, M, N, D), np.float32), act=np.zeros((T, M, N, 2), np.float32),
                     logp=np.zeros((T, M, N), np.float32), vr=np.zeros((T, M, N), np.float32),
                     vc=np.zeros((T, M, N), np.float32), r=np.zeros((T, M, N), np.float32),
                     c=np.zeros((T, M, N), np.float32), done=np.zeros((T, M, N), np.float32),
                     rb=np.zeros((T, M, N), np.float32), cb=np.zeros((T, M, N), np.float32),  # truncation bootstraps
                     alive=np.zeros((T, M, N), np.float32), d=np.zeros((T, M, N), np.float32))
            per = {sc: np.zeros(3) for sc in scene_of}  # arrivals, road departures, trip ends
            tot = dict(arrive=0, crash=0, out=0, wrong=0, timeout=0, inf_offside=0, inf_kerb=0, inf_red=0, inf_reroute=0, c_col=0.0, c_ttc=0.0, c_pet=0.0, c_road=0.0, t_env=0.0)
            blob = None
            rec_env = 0 if it % cfg.replay_every == 0 else -1
            t_pol = t_env = 0.0
            for t in range(T):
                tp = time.time()
                with torch.no_grad():
                    x = torch.as_tensor(vec.obs)
                    dist = agents.dist(x)
                    a = dist.sample()
                    vr, vc = agents.values(x, vec.alive)
                B["obs"][t], B["act"][t], B["alive"][t] = vec.obs, a.numpy(), vec.alive
                B["logp"][t] = dist.log_prob(a).sum(-1).numpy()
                B["vr"][t], B["vc"][t] = vr.numpy(), vc.numpy()
                te = time.time()
                t_pol += te - tp
                res = vec.step(np.clip(a.numpy(), -1, 1), rec_env)
                t_env += time.time() - te
                trunc_obs, trunc_mask = np.zeros((M, N, D), np.float32), np.zeros((M, N), bool)
                for k, (rew, cost, done, trunc, tob, nxt, al, st, ev, bl) in enumerate(res):
                    B["r"][t, k], B["c"][t, k], B["done"][t, k] = rew, cost, done
                    B["d"][t, k] = st["metres"]
                    trunc_obs[k], trunc_mask[k] = tob, trunc
                    vec.obs[k], vec.alive[k] = nxt, al
                    for key in tot:
                        tot[key] += st[key]
                    per[scene_of[k]] += (st["arrive"], st["out"], sum(st[x] for x in ("arrive", "crash", "out", "wrong", "timeout")))
                    if ev:
                        for e in ev:  # policy = car slot % P (operators); env = the real environment
                            e.update(run_id=cfg.run_id, it=it, env=k // vec.G, a_pol=e["a_slot"] % vec.P, b_pol=e["b_slot"] % vec.P)
                        events += ev
                    if bl is not None:
                        blob = bl
                if trunc_mask.any():  # time limit: bootstrap V(s') - kept apart from r and c: V_r is in normalised
                    with torch.no_grad():  # reward units (added after normalisation) and must not enter cost rates
                        tvr, tvc = agents.values(torch.as_tensor(np.where(trunc_mask[..., None], trunc_obs, vec.obs)),
                                                 vec.alive | trunc_mask)  # central critic: the others as they are now
                    B["rb"][t] = cfg.gamma * tvr.numpy() * trunc_mask
                    B["cb"][t] = cfg.gamma * tvc.numpy() * trunc_mask
                if rec_env >= 0 and blob is not None:
                    rec_env = -1
            with torch.no_grad():
                lvr, lvc = agents.values(torch.as_tensor(vec.obs), vec.alive)
            t_roll = time.time() - t0
            alive = B["alive"]
            n_alive = alive.sum((0, 1))
            jc = np.where(n_alive > 0, (B["c"] * alive).sum((0, 1)) / np.maximum(n_alive, 1), np.nan)
            jc_step, metres = jc, (B["d"] * alive).sum((0, 1))
            c_train = B["c"]
            if cfg.budget_unit == "m":  # cost per metre for the multiplier; c - b x metres for the cost critic
                jc = np.where(n_alive > 0, (B["c"] * alive).sum((0, 1)) / np.maximum(metres, 1.0), np.nan)
                c_train = B["c"] - mult.budget_at(steps / cfg.total_agent_steps)[None, None, :] * B["d"]
            jr = np.where(n_alive > 0, (B["r"] * alive).sum((0, 1)) / np.maximum(n_alive, 1), np.nan)
            warm = steps / cfg.total_agent_steps < cfg.warmup  # same unconstrained warm-up for the fixed-penalty control
            r_train = B["r"] - (cfg.beta * B["c"] if cfg.lagrangian == "fixed" and not warm else 0.0)
            if cfg.coord:  # coordination baseline: part of the reward is the mean reward of the other cars in the scene
                n_o = alive.sum(-1, keepdims=True) - alive
                r_o = ((r_train * alive).sum(-1, keepdims=True) - r_train * alive) / np.maximum(n_o, 1.0)
                r_train = (math.cos(math.radians(cfg.coord)) * r_train + math.sin(math.radians(cfg.coord)) * r_o) * alive
            if cfg.norm_reward:
                rscale.update(r_train, B["done"], alive)
                r_train = r_train / rscale.std()
            r_train = r_train + B["rb"]
            adv_r, ret_r = gae(r_train, B["vr"], lvr.numpy(), B["done"], alive, vec.alive, cfg.gamma, cfg.gae_lambda)
            adv_c, ret_c = gae(c_train + B["cb"], B["vc"], lvc.numpy(), B["done"], alive, vec.alive, cfg.gamma,
                               cfg.gae_lambda)
            lam_used = mult.lam.copy()
            torch.set_num_threads(upd_threads)  # env workers are idle during the update
            stats = update(agents, opt_pi, opt_v, cfg, B, adv_r, ret_r, adv_c, ret_c, lam_used)
            torch.set_num_threads(1)
            mult.update(jc, steps / cfg.total_agent_steps)
            t_upd = time.time() - t0 - t_roll
            it += 1
            steps += int(alive.sum())
            # ---- logging
            ends = sum(tot[k] for k in ("arrive", "crash", "out", "wrong", "timeout"))
            m = dict(it=it, agent_steps=steps, reward_per_step=float(np.nanmean(jr)), cost_per_step=float(np.nanmean(jc_step)),
                     metres_per_step=float(metres.sum() / max(alive.sum(), 1)),
                     **({"cost_per_m": float(np.nanmean(jc))} if cfg.budget_unit == "m" else {}),
                     budget=cfg.budget, budget_eff=float(mult.budget_at(steps / cfg.total_agent_steps).mean()),
                     lam_mean=float(mult.lam.mean()), lam_max=float(mult.lam.max()),
                     cost_collision=tot["c_col"] / max(alive.sum(), 1), cost_ttc=tot["c_ttc"] / max(alive.sum(), 1),
                     cost_pet=tot["c_pet"] / max(alive.sum(), 1), cost_road=tot["c_road"] / max(alive.sum(), 1), ends=ends,
                     fps=float(alive.sum() / (time.time() - t0)), minutes=(time.time() - t_start) / 60,
                     t_rollout=t_roll, t_update=t_upd, t_policy=t_pol, t_env=t_env, **stats)
            for k in ("arrive", "crash", "out", "wrong", "timeout"):
                m[f"rate_{k}"] = tot[k] / max(ends, 1)
            for k in ("inf_offside", "inf_kerb", "inf_red", "inf_reroute"):  # per 1000 agent-steps
                m[f"{k}_per_k"] = 1000 * tot[k] / max(int(alive.sum()), 1)
            for i in range(N):
                m[f"lam/{i}"], m[f"jc/{i}"] = float(mult.lam[i]), float(jc[i])
            m["events"] = len(events)
            m = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in m.items()}
            with open(metrics_path, "a") as f:
                f.write(json.dumps(m) + "\n")
            store.put(dumps(dict(state="running", it=it, steps=steps, total=cfg.total_agent_steps, t=time.time(),
                                 last=m)), "status.json")
            if blob is not None:
                blob.update(it=it, steps=steps, lam=mult.lam.tolist(), jc=np.nan_to_num(jc).tolist())
                store.put(pack(blob), f"replays/{it:05d}.msgpack.zst")
            if len(events) >= 2000:
                store.put(to_csv_bytes(events), f"events/s{segment:02d}_{ev_part:04d}.csv")
                events, ev_part = [], ev_part + 1
            print(f"[{cfg.run_id}] it {it} steps {steps} r {m['reward_per_step']:.3f} c {m['cost_per_step']:.4f} "
                  f"lam {m['lam_mean']:.2f} arrive {m['rate_arrive']:.2f} crash {m['rate_crash']:.2f} out {m['rate_out']:.2f} "
                  f"reroute/k {m['inf_reroute_per_k']:.1f} fps {m['fps']:.0f} (roll {t_roll:.1f}s = env {t_env:.1f} + pol {t_pol:.1f}; upd {t_upd:.1f}s)", flush=True)
            if time.time() - last_ck > cfg.ckpt_minutes * 60:
                checkpoint()
                last_ck = time.time()
            if minutes_limit and (time.time() - t_start) / 60 > minutes_limit - 8:  # leave time for the final checkpoint
                break
            if cfg.promote_arrive > 0:  # curriculum stage: done once every scene is mastered over the window
                window.append(per)
                window[:] = window[-cfg.promote_window:]
                agg = {sc: sum(w[sc] for w in window) for sc in per}
                need = max(30, cfg.promote_min_ends // len(agg))  # trip ends per scene
                rates = " ".join(f"{sc} {a[0] / max(a[2], 1):.2f}/{a[1] / max(a[2], 1):.2f}/{int(a[2])}" for sc, a in agg.items())
                if it % 25 == 0:
                    print(f"[{cfg.run_id}] window arrive/out/trips: {rates}", flush=True)
                if len(window) == cfg.promote_window and all(
                        a[2] >= need and a[0] / a[2] >= cfg.promote_arrive and a[1] / a[2] <= cfg.promote_out for a in agg.values()):
                    promoted = True
                    print(f"[{cfg.run_id}] promoted at it {it}: {rates}", flush=True)
                    break
    finally:
        vec.close()
        finished = steps >= cfg.total_agent_steps or promoted
        if events:
            store.put(to_csv_bytes(events), f"events/s{segment:02d}_{ev_part:04d}.csv")
        checkpoint(finished=finished)
        if finished:
            store.put(dumps(dict(state="finished", it=it, steps=steps, t=time.time())), "status.json")
    return finished


def clip_per_agent(params, max_norm):
    """Gradient-norm clipping per agent (leading dim of every ensemble tensor), so one agent's large gradient never
    rescales another agent's update (a global norm couples the 'independent' policies)."""
    params = [p for p in params if p.grad is not None]
    n = params[0].shape[0]
    sq = sum(p.grad.detach().reshape(n, -1).pow(2).sum(1) for p in params)
    scale = torch.clamp(max_norm / (sq.sqrt() + 1e-6), max=1.0)
    for p in params:
        p.grad.mul_(scale.view(-1, *([1] * (p.grad.dim() - 1))))


def update(agents, opt_pi, opt_v, cfg, B, adv_r, ret_r, adv_c, ret_c, lam):
    T, M, N = adv_r.shape
    flat = lambda x: x.reshape(T * M, N, *x.shape[3:])  # noqa: E731
    obs, act, logp0 = flat(B["obs"]), flat(B["act"]), flat(B["logp"])
    cobs = critic_in(obs, flat(B["alive"])) if agents.central else None  # the others at the same step of the same scene
    ar, rr, ac, rc, alive = flat(adv_r), flat(ret_r), flat(adv_c), flat(ret_c), flat(B["alive"])
    # per-agent normalisation (OmniSafe defaults): A_r and A_c both standardised, so lam = 1 weighs reward and safety
    # equally. With A_c only centred (costs ~0.01/step) lam had to reach ~100 before cost mattered, which scaled the
    # reward signal down 100x and froze the fleet.
    for i in range(N):
        ok = alive[:, i] > 0
        if ok.sum() > 1:
            ar[ok, i] = (ar[ok, i] - ar[ok, i].mean()) / (ar[ok, i].std() + 1e-8)
            ac[ok, i] = (ac[ok, i] - ac[ok, i].mean()) / (ac[ok, i].std() + 1e-8)
    lam_t = torch.as_tensor(lam, dtype=torch.float32)
    valid = [np.nonzero(alive[:, i] > 0)[0] for i in range(N)]
    L = max(len(v) for v in valid)
    if L == 0:
        return {}
    stats = dict(pi_loss=0.0, v_loss=0.0, kl=0.0, entropy=0.0, clipfrac=0.0)
    n_mb = 0
    active = torch.ones(N)  # per-agent KL early stopping (a fleet-mean KL would stop every agent together)
    kl_sum = torch.zeros(N)

    def stop(i):
        """Agent i is done for this update. Its loss weight is 0 from now on, but Adam's momentum would keep moving
        its parameters (~10 more effective steps): zero its first-moment rows. In phase B this drift took the KL per
        update to 6x the target (0.17) and the calibration fleets collapsed (arrivals 0.45 -> 0.06)."""
        active[i] = 0.0
        for q in opt_pi.param_groups[0]["params"]:
            st = opt_pi.state.get(q, {})
            if "exp_avg" in st and q.shape[0] == N:
                st["exp_avg"][i].zero_()

    k1_sum = torch.zeros(N)
    for _ in range(cfg.epochs):
        if cfg.kl_check == "epoch" and n_mb:
            kl_now = (k1_sum / n_mb).mean().expand(N) if agents.shared else k1_sum / n_mb
            active = active * (kl_now <= cfg.target_kl).float()
        if active.sum() == 0:
            break
        idx = np.stack([np.resize(np.random.permutation(v), L) if len(v) else np.zeros(L, int) for v in valid], 1)
        has = torch.as_tensor(np.array([len(v) > 0 for v in valid], np.float32))
        for s in range(0, L, cfg.minibatch):
            mb = idx[s:s + cfg.minibatch]  # [b, N]
            cols = np.arange(N)[None, :]
            g = lambda x: torch.as_tensor(x[mb, cols])  # noqa: E731
            o, a, lp0 = g(obs), g(act), g(logp0)
            A = (g(ar) - lam_t * g(ac)) / (1 + lam_t)
            dist = agents.dist(o)
            lp = dist.log_prob(a).sum(-1)
            with torch.no_grad():  # per-minibatch KL check (an epoch of 15 minibatches alone overshot the target);
                lr_ = lp - lp0  # approx KL (r - 1) - log r >= 0 (Schulman): mean(lp0 - lp) can be ~0 or negative
                kl_mb = (lr_.exp() - 1 - lr_).mean(0)
                kl_mb = kl_mb.mean().expand(N) if agents.shared else kl_mb
                for i in (torch.nonzero(active * (kl_mb > 1.5 * cfg.target_kl)).flatten().tolist()
                          if cfg.kl_check == "minibatch" else []):
                    if agents.shared:
                        active[:] = 0.0
                    else:
                        stop(i)
            if active.sum() == 0:
                break
            ratio = (lp - lp0).exp()
            pl = -torch.min(ratio * A, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * A)
            ent = dist.entropy().sum(-1)
            w = has * active
            pi_loss = ((pl - cfg.ent_coef * ent) * w).sum() / (w.sum().clamp(min=1.0) * len(mb))
            opt_pi.zero_grad()
            pi_loss.backward()
            clip_per_agent(list(agents.pi.parameters()) + [agents.log_std], cfg.max_grad_norm)
            opt_pi.step()
            with torch.no_grad():
                agents.log_std.copy_(torch.maximum(agents.log_std, torch.tensor(cfg.min_log_std, dtype=torch.float32)))
            if agents.central:  # input built above: a minibatch mixes steps, so the scene context cannot be rebuilt here
                vr, vc = agents._run(agents.vr, g(cobs))[..., 0], agents._run(agents.vc, g(cobs))[..., 0]
            else:
                vr, vc = agents.values(o)
            v_loss = (((vr - g(rr))**2 + (vc - g(rc))**2) * has).sum() / (has.sum() * len(mb))
            opt_v.zero_grad()
            (cfg.vf_coef * v_loss).backward()
            clip_per_agent(list(agents.vr.parameters()) + list(agents.vc.parameters()), cfg.max_grad_norm)
            opt_v.step()
            with torch.no_grad():
                stats["pi_loss"] += pi_loss.item()
                stats["v_loss"] += v_loss.item()
                kl_k3 = ((lp - lp0).exp() - 1 - (lp - lp0))
                kl_sum += kl_k3.mean(0)
                k1_sum += (lp0 - lp).mean(0)
                stats["kl"] += kl_k3.mean().item()
                stats["entropy"] += dist.entropy().sum(-1).mean().item()
                stats["clipfrac"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
            n_mb += 1
    if not np.isfinite(stats["pi_loss"]):
        raise FloatingPointError("non-finite loss")
    return {k: v / max(n_mb, 1) for k, v in stats.items()}
