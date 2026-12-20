"""Conflict events: pairs of agents whose future paths cross (or merge) from different upstream links.

An event opens when both agents are within OPEN_DIST of the conflict point and closes when both have passed it.
The record holds the proposal's convention features: arrival order, relative speed, approach geometry,
turn intents, yield decision, TTC/PET, crossing order and waiting behaviour.
"""
import numpy as np

NEAR = 2.0  # m: paths closer than this conflict
OPEN_DIST = 40.0  # m along path
ARRIVE_DIST = 15.0
MIN_OPEN = 3.0  # m: both agents at least this far from the conflict point when the event opens
TIMEOUT = 40.0  # s
DT_TRACE, TRACE_N = 0.5, 40  # per-event speed trace: every 0.5 s while the event is open, last 20 s kept
PET_MAX = 2.0  # s, PET cost threshold (calibrated in pilot)


def conflict_point(pa, la, pb, lb):
    """First point (by summed path distance) where paths come within NEAR from different links.
    Returns (ia, ib) indices or None."""
    if len(pa) < 2 or len(pb) < 2:
        return None
    d = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1)
    ia, ib = np.nonzero(d < NEAR)
    if len(ia) == 0:
        return None
    ok = la[ia] != lb[ib]
    if not ok.any():
        return None
    ia, ib = ia[ok], ib[ok]
    k = np.argmin(ia + ib)
    if ia[k] == 0 and ib[k] == 0:
        return None  # already overlapping: contact handles it
    if set(la[:ia[k] + 1]) & set(lb[:ib[k] + 1]):
        return None  # shared upstream lane: car-following / diverging, not a crossing or merging conflict
    return int(ia[k]), int(ib[k])


def relation(h_a, h_b):
    """Where B comes from, seen by A: right / left / opposite / same.
    B heading 90 deg CCW of A (B travels toward A's left) means B approaches from A's right."""
    a = (h_b - h_a + np.pi) % (2 * np.pi) - np.pi
    if abs(a) < np.pi / 4:
        return "same"
    if abs(a) > 3 * np.pi / 4:
        return "opposite"
    return "right" if a > 0 else "left"


class EventTracker:
    def __init__(self, rng):
        self.rng = rng
        self.open = {}  # (id_a, id_b) -> state
        self.records = []

    def step(self, t, ctx, ttc):
        """ctx: id -> dict(slot, path, links, odo, speed, heading, move, site, site_kind, control, signal, length,
        layer, alive). ttc: dict (i, j) -> ttc. Returns dict id -> PET cost (charged at event close)."""
        pet_cost = {}
        ids = sorted(ctx)
        # open new events
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                i, j = ids[a], ids[b]
                if (i, j) in self.open or (j, i) in self.open or ctx[i]["layer"] != ctx[j]["layer"]:
                    continue
                ci, cj = ctx[i], ctx[j]
                if np.linalg.norm(ci["path"][0] - cj["path"][0]) > 2 * OPEN_DIST:
                    continue
                cp = conflict_point(ci["path"], ci["links"], cj["path"], cj["links"])
                if cp is None or max(cp) > OPEN_DIST or min(cp) < MIN_OPEN:
                    continue  # both must still be approaching (no late re-opened events after a first conflict)
                self.open[(i, j)] = self._new(t, ci, cj, cp)
        # update / close
        for key in list(self.open):
            ev = self.open[key]
            if ev.get("merge"):
                continue  # merge contests are handled in merge_step
            done = True
            for side, vid in zip("AB", key):
                c = ctx.get(vid)
                st = ev[side]
                if c is None:  # agent gone (trip ended). A car that has already passed the point may leave (it reached its
                    # destination): the event stays open until the other car passes, so a long wait is measured instead
                    # of being cut off (v1 closed it here, censoring ~40 % of events at tight budgets)
                    if st["pass_t"] is None:
                        st["gone"] = True
                    continue
                st["min_speed"] = min(st["min_speed"], c["speed"])
                k = (t - ev["t_open"]) / DT_TRACE
                if abs(k - round(k)) < 1e-3:  # speed trace: 0.5 s samples, last TRACE_N kept
                    st["trace"] = (st["trace"] + [round(float(c["speed"]), 1)])[-TRACE_N:]
                st["wait"] += 0.1 if c["speed"] < 0.5 else 0.0
                togo = st["target"] - c["odo"]
                if st["arrive_t"] is None and togo <= ARRIVE_DIST:
                    st["arrive_t"] = t
                if st["pass_t"] is None and togo <= 0:
                    st["pass_t"], st["pass_v"] = t, max(c["speed"], 0.5)
                done &= st["pass_t"] is not None
            if key in ttc:
                ev["ttc_min"] = min(ev["ttc_min"], ttc[key])
            gone = ev["A"].get("gone") or ev["B"].get("gone")
            if done or gone or t - ev["t_open"] > TIMEOUT:
                rec = self._close(ev, key, t)
                if rec["pet"] is not None and rec["pet"] < PET_MAX:
                    c = 1.0 - max(rec["pet"], 0.0) / PET_MAX
                    for vid in key:
                        pet_cost[vid] = pet_cost.get(vid, 0.0) + c
                del self.open[key]
        return pet_cost

    def mark_collision(self, i, j):
        for key in ((i, j), (j, i)):
            if key in self.open:
                self.open[key]["collision"] = True

    @staticmethod
    def _side(c, idx, t):
        return dict(slot=c["slot"], target=c["odo"] + idx, dist=float(idx), speed=c["speed"],
                    eta=idx / max(c["speed"], 0.5), heading=c.get("approach_h", c["heading"]), move=c["move"], signal=c["signal"],
                    length=c["length"], min_speed=c["speed"], wait=0.0, arrive_t=t if idx <= ARRIVE_DIST else None,
                    pass_t=None, pass_v=None, road_w=c.get("road_w"), on_ring=c.get("on_ring", False), ramp=False,
                    trace=[round(float(c["speed"]), 1)], gone=False)

    def _new(self, t, ci, cj, cp):
        return dict(t_open=t, site=ci["site"] or cj["site"], site_kind=ci["site_kind"] or cj["site_kind"],
                    control=ci["control"] or cj["control"], point=ci["path"][cp[0]].tolist(), ttc_min=np.inf,
                    collision=False, A=self._side(ci, cp[0], t), B=self._side(cj, cp[1], t))

    def _close(self, ev, key, t):
        a, b = ev["A"], ev["B"]
        if self.rng.random() < 0.5:  # random canonical side, so "A" carries no ordering bias
            a, b = b, a
        first = None
        if a["pass_t"] is not None and (b["pass_t"] is None or a["pass_t"] < b["pass_t"]):
            first = "A"
        elif b["pass_t"] is not None:
            first = "B"
        pet = None
        if a["pass_t"] is not None and b["pass_t"] is not None and not ev.get("merge"):
            f, s = (a, b) if first == "A" else (b, a)
            pet = s["pass_t"] - f["pass_t"] - f["length"] / f["pass_v"]
        rec = dict(t_open=ev["t_open"], t_close=t, site=ev["site"], site_kind=ev["site_kind"], control=ev["control"],
                   px=ev["point"][0], py=ev["point"][1], relation=relation(a["heading"], b["heading"]),
                   first=first, a_yields=(first == "B") if first else None, pet=pet,
                   ttc_min=None if np.isinf(ev["ttc_min"]) else ev["ttc_min"], collision=ev["collision"],
                   complete=first is not None and a["pass_t"] is not None and b["pass_t"] is not None)
        for side, st in (("a", a), ("b", b)):
            for k in ("slot", "dist", "speed", "eta", "move", "signal", "min_speed", "wait", "arrive_t", "pass_t",
                      "road_w", "on_ring", "ramp", "trace", "gone"):
                rec[f"{side}_{k}"] = st[k]
        rec["a_arrived_first"] = (rec["a_arrive_t"] is not None and (
            rec["b_arrive_t"] is None or rec["a_arrive_t"] < rec["b_arrive_t"])) if (
            rec["a_arrive_t"] is not None or rec["b_arrive_t"] is not None) else None
        rec["a_eta_first"] = a["eta"] < b["eta"]
        rec["rel_speed"] = a["speed"] - b["speed"]
        self.records.append(rec)
        return rec

    # ------------------------------------------------------------ merges (zipper / mainline / ramp priority)
    def merge_step(self, t, ctx, merges):
        """merges: list of dict(name, accel=(f, t), n=lanes on accel link, up=[upstream links], ramp=[ramp links],
        L=accel length, Lup={link: len}). A contest pairs a car on the acceleration lane/ramp with the nearest
        mainline car (adjacent lane) within 20 m; the winner is whoever is ahead when the ramp car has merged."""
        for m in merges:
            pos = {}
            for vid, c in ctx.items():
                f, to, li = c["lane"]
                if (f, to) == m["accel"]:
                    s, kind = c["long"], ("ramp" if li == m["n"] - 1 else "main" if li == m["n"] - 2 else None)
                elif (f, to) in m["ramp"]:
                    s, kind = c["long"] - m["Lup"][(f, to)], "ramp"
                elif (f, to) in m["up"]:
                    s, kind = c["long"] - m["Lup"][(f, to)], ("main" if li == m["n"] - 2 else None)
                else:
                    continue
                if kind:
                    pos[vid] = (s, kind)
            open_r = {k[0] for k in self.open if k[0] in pos and self.open[k].get("merge") == m["name"]}
            for r, (sr, kr) in pos.items():
                if kr != "ramp" or r in open_r or sr < -60:
                    continue
                mains = [(abs(sm - sr), v) for v, (sm, km) in pos.items() if km == "main" and abs(sm - sr) < 20]
                if mains:
                    _, mv = min(mains)
                    ev = dict(t_open=t, site=m["name"], site_kind="merge", control="none", merge=m["name"],
                              point=[0.0, 0.0], ttc_min=np.inf, collision=False,
                              A=self._side(ctx[r], 0, t), B=self._side(ctx[mv], 0, t))
                    ev["A"]["ramp"] = True
                    ev["A"]["s0"], ev["B"]["s0"] = sr, pos[mv][0]
                    self.open[(r, mv)] = ev
            for key in [k for k in self.open if self.open[k].get("merge") == m["name"]]:
                ev, (r, mv) = self.open[key], key
                cr, cm = ctx.get(r), ctx.get(mv)
                merged = cr is not None and pos.get(r, (0, "ramp"))[1] != "ramp"
                if merged or cr is None or cm is None or t - ev["t_open"] > TIMEOUT:
                    if merged and cm is not None:
                        sr = cr["long"] if tuple(cr["lane"][:2]) == m["accel"] else m["L"]
                        sm = pos.get(mv, (m["L"] + 1, "main"))[0]
                        ev["A"]["pass_t"], ev["B"]["pass_t"] = (t, t + 0.1) if sr > sm else (t + 0.1, t)
                        ev["A"]["pass_v"] = ev["B"]["pass_v"] = 1.0
                        ev["A"]["eta"] = ev["B"]["eta"] = 0.0  # gap-based contest: always contested
                    self._close(ev, key, t)
                    del self.open[key]

    def pop_records(self):
        r, self.records = self.records, []
        return r
