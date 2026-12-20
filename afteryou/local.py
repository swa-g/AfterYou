"""Files a training run writes, and the replay frame used for videos. Everything stays in the run's own folder."""
import csv
import io
import json
import os

import msgpack
import numpy as np
import zstandard


class Store:
    """Writes named files into one folder (atomically, so a reader never sees half a file)."""
    def __init__(self, folder):
        self.folder = folder

    def put(self, data, name):
        dst = os.path.join(self.folder, name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst + ".tmp", "wb") as f:
            f.write(data)
        os.replace(dst + ".tmp", dst)


def pack(obj):
    return zstandard.ZstdCompressor(level=10).compress(msgpack.packb(obj, use_bin_type=True))


def unpack(blob):
    return msgpack.unpackb(zstandard.ZstdDecompressor().decompress(blob), raw=False)


MOVE_CODE = {None: 0, "left": 1, "straight": 2, "right": 3}
SIG_CODE = {"G": 1, "Y": 2, "R": 3}


def frame(env, sent=None):
    """One compact replay frame (10 Hz).
    v: vehicles [slot, x, y, heading, speed, move, layer, cost, brake, collided]
    e: conflict events closed this step [x, y, first_slot, second_slot, pet]
    s: signal state per connector link
    r: planned route A->B (polyline, ~4 m spacing) for each car life not yet sent in this recording"""
    ctx = getattr(env.engine, "afteryou_ctx", {})
    veh, routes = [], {}
    for c in ctx.values():
        if sent is not None and c["vid"] not in sent:
            poly = env.route_polyline(c["vid"])
            if poly:
                routes[str(c["slot"])] = poly
                sent.add(c["vid"])
        v = env.agents.get(c["vid"])
        cost = env.cost.get(c["vid"], {})
        veh.append([c["slot"], round(float(c["pos"][0]), 2), round(float(c["pos"][1]), 2), round(float(c["heading"]), 3),
                    round(float(c["speed"]), 2), MOVE_CODE.get(c["move"], 0), c["layer"],
                    round(sum(cost.values()), 3) if cost else 0.0,
                    int(v is not None and v.throttle_brake < -0.05), int(cost.get("collision", 0) > 0)])
    ev = []
    for r in env.events.records:  # closed this step (worker pops after framing)
        if r["first"]:
            f, s2 = ("a", "b") if r["first"] == "A" else ("b", "a")
            ev.append([round(r["px"], 1), round(r["py"], 1), r[f"{f}_slot"], r[f"{s2}_slot"],
                       None if r["pet"] is None else round(r["pet"], 2)])
    sig = env.engine.managers.get("signal_manager")
    return dict(t=round(env.episode_step * 0.1, 1), v=veh, e=ev, r=routes,
                s={f"{a}>{b}": SIG_CODE[s] for (a, b), s in sig.state.items()} if sig else {})


def to_csv_bytes(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def dumps(obj):
    return json.dumps(jsonable(obj)).encode()
