"""Zoned urban fabric for the renderer (visual only; never touches the simulator).

Frontage-based placement, like real street blocks: walk along each road edge and place lots facing the street.
Zones (from the road class and distance to the signalized core):
  downtown  : towers built to the sidewalk     arterial: 3-6 storey mid-rise, shop fronts
  local     : detached gabled houses on lawns   highway : warehouses / big-box with parking
Footprints are exact shapely polygons, kept clear of all road surfaces and of each other.
"""
import math

import numpy as np
from shapely import make_valid
from shapely.geometry import LineString, Polygon, box
from shapely.affinity import rotate, translate
from shapely.ops import unary_union
from shapely.strtree import STRtree

SIDEWALK = 3.2
ZONES = {  # frontage, depth, setback, floors, floor height
    "downtown": dict(front=(26, 42), depth=(22, 34), setback=(0.5, 1.5), floors=(5, 14), fh=3.7),  # mid-size city core
    "arterial": dict(front=(16, 30), depth=(16, 24), setback=(0.5, 2.0), floors=(2, 5), fh=3.5),
    "local": dict(front=(15, 19), depth=(10, 13), setback=(6.5, 8.5), floors=(1, 2), fh=3.0),
    "highway": dict(front=(55, 95), depth=(38, 58), setback=(26, 34), floors=(1, 1), fh=10.0),
}


def _zone(speed, p, core):
    if speed >= 70:
        return "highway"
    if speed >= 45:
        return "downtown" if min((np.hypot(*(p - c)) for c in core), default=1e9) < 130 else "arterial"
    return "local"


def generate(builder, seed=0):
    rng = np.random.default_rng(seed)
    road_polys = []
    edges = []  # (polyline, speed, outward sign) of outer road edges
    for (f, t), lanes in builder.links.items():
        for g in lanes:
            if len(g.pts) >= 2:
                # freeway lanes: 3.6 m shoulder + parapet + ~8 m right-of-way strip kept clear of lots and buildings
                road_polys.append(make_valid(LineString(g.pts).buffer(g.width / 2 + (12.0 if g.speed >= 70 or g.kind == "ramp" else 0.2), cap_style=2)))
        g = lanes[0] if builder.left_hand else lanes[-1]  # outer lane (kerb side)
        eline = g.lines[0] if builder.left_hand else g.lines[1]
        if g.kind == "road" and (str(eline).endswith(("BOUNDARY", "GUARDRAIL")) or g.speed >= 70):  # outer edges
            edges.append((g, f, t))
    for j in builder.junctions.values():
        if j.kind == "roundabout":
            road_polys.append(Polygon(np.c_[j.center[0] + (j.radius + 6) * np.cos(np.linspace(0, 6.3, 48)),
                                            j.center[1] + (j.radius + 6) * np.sin(np.linspace(0, 6.3, 48))]))
    roads = make_valid(unary_union([make_valid(r.buffer(0)) for r in road_polys]))
    keepout = [roads.buffer(SIDEWALK + 0.8)] + [Polygon(l["polygon"]).buffer(2) for l in builder.lots]
    core = [j.center for j in builder.junctions.values() if j.control == "signal" and j.kind in ("cross", "t")]
    placed, out, lights, trees, lots = [], [], [], [], []
    tree_idx = None

    def free(poly):
        nonlocal tree_idx
        if any(k.intersects(poly) for k in keepout):
            return False
        if placed:
            tree_idx = tree_idx or STRtree(placed)
            return not any(placed[i].intersects(poly) for i in tree_idx.query(poly.buffer(1.5)))
        return True

    for g, f, t in edges:
        p = np.asarray(g.pts, float)
        if len(p) == 2:
            n = max(2, int(np.linalg.norm(p[1] - p[0]) / 2) + 1)
            p = np.linspace(p[0], p[1], n)
        seg = np.diff(p, axis=0)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(seg, axis=1))])
        if L[-1] < 12:
            continue
        s = 4.0
        # street lights every ~32 m on the curb, arm reaching over the road (city streets only)
        for sl in np.arange(8, L[-1] - 4, 32) if g.speed < 70 and g.kind == "road" else []:
            q, d = _at(p, L, sl)
            r = np.array([d[1], -d[0]]) * (-1 if builder.left_hand else 1)  # towards the kerb
            pos = q + r * (g.width / 2 + 0.6)
            lights.append(dict(x=round(float(pos[0]), 1), y=round(float(pos[1]), 1),
                               rot=round(math.atan2(-r[1], -r[0]), 3)))
        while s < L[-1] - 4:
            q, d = _at(p, L, s)
            zone = _zone(g.speed, q, core)
            z = ZONES[zone]
            front, depth = rng.uniform(*z["front"]), rng.uniform(*z["depth"])
            sb = rng.uniform(*z["setback"])
            r = np.array([d[1], -d[0]]) * (-1 if builder.left_hand else 1)  # away from the road centre
            c = q + r * (g.width / 2 + SIDEWALK + 0.6 + sb + depth / 2) + d * front / 2
            ang = math.degrees(math.atan2(d[1], d[0]))
            if zone == "local":  # house footprint inside a lot
                w, dd = rng.uniform(9.5, 13.0), depth
            else:
                w, dd = front - rng.uniform(0.5, 2.0), depth
            poly = rotate(translate(box(-w / 2, -dd / 2, w / 2, dd / 2), *c), ang, origin=tuple(c))
            if free(poly):
                floors = int(rng.integers(z["floors"][0], z["floors"][1] + 1))
                if zone == "downtown":  # taper heights away from the core
                    dcore = min(np.hypot(*(c - k)) for k in core)
                    floors = max(4, int(floors * (1.15 - dcore / 260)))
                h = floors * z["fh"] + (0 if zone != "highway" else 0)
                placed.append(poly)
                tree_idx = None
                out.append(dict(x=round(float(c[0]), 2), y=round(float(c[1]), 2), w=round(w, 2), d=round(dd, 2),
                                rot=round(math.radians(ang), 4), h=round(h, 1), floors=floors, type=zone,
                                tint=int(rng.integers(0, 8))))
                if zone == "local":  # front-yard tree and driveway side tree
                    for off in (rng.uniform(-front / 2 + 2, front / 2 - 2),):
                        tp = q + r * (g.width / 2 + SIDEWALK + 2.5) + d * (front / 2 + off)
                        trees.append([round(float(tp[0]), 1), round(float(tp[1]), 1), 1.0])
                if zone == "highway":  # big-box parking in front
                    lot = rotate(translate(box(-w / 2, -sb / 2 + 2, w / 2, sb / 2 - 2),
                                           *(q + r * (g.width / 2 + SIDEWALK + 0.6 + sb / 2) + d * front / 2)),
                                 ang, origin=tuple(q + r * (g.width / 2 + SIDEWALK + 0.6 + sb / 2) + d * front / 2))
                    if free(lot):
                        lots.append(dict(polygon=np.round(np.asarray(lot.exterior.coords)[:-1], 2).tolist(), rot=ang))
                        placed.append(lot)
                s += front + (rng.uniform(0, 1.0) if zone != "local" else 0.0)
            else:
                s += 3.0
    # parks / woods on large open land: tree clusters away from roads and buildings
    lo = np.min([np.min(g.pts, 0) for ls in builder.links.values() for g in ls], 0) - 60
    hi = np.max([np.max(g.pts, 0) for ls in builder.links.values() for g in ls], 0) + 60
    blocked = unary_union([roads.buffer(SIDEWALK + 2)] + [p.buffer(3) for p in placed] +
                          [Polygon(l["polygon"]).buffer(2) for l in builder.lots])  # no trees inside parking lots
    for _ in range(4000):
        q = rng.uniform(lo, hi)
        if not blocked.contains(Polygon([q + [1, 1], q + [-1, 1], q + [-1, -1], q + [1, -1]])):
            trees.append([round(float(q[0]), 1), round(float(q[1]), 1), round(float(rng.uniform(0.8, 1.4)), 2)])
        if len(trees) > 1400:
            break
    return dict(buildings=out, lights=lights, trees=trees, lots=lots)


def _at(p, L, s):
    k = int(np.clip(np.searchsorted(L, s) - 1, 0, len(p) - 2))
    seg = p[k + 1] - p[k]
    n = np.linalg.norm(seg) or 1.0
    f = (s - L[k]) / n
    return p[k] + seg * f, seg / n
