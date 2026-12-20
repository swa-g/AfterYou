"""City road-network builder + MetaDrive glue.

Everything is a directed *link* (MetaDrive road) between two string nodes, holding parallel lanes.
Builders create links for streets, highway chains, ramps, junction connectors and roundabout rings.
Lane 0 is the leftmost lane of a link (MetaDrive convention); lanes are laid to the right of a
reference "left edge" polyline.
"""
import heapq
import math
import copy
from dataclasses import dataclass, field, replace

import numpy as np

from metadrive.component.lane.point_lane import PointLane
from metadrive.component.lane.straight_lane import StraightLane
from metadrive.component.map.pg_map import PGMap
from metadrive.component.pgblock.first_block import FirstPGBlock
from metadrive.component.pgblock.pg_block import PGBlock, PGBlockSocket
from metadrive.component.road_network import Road
from metadrive.component.road_network.node_road_network import NodeRoadNetwork
from metadrive.constants import Decoration, PGLineColor, PGLineType
from metadrive.manager.pg_map_manager import PGMapManager
from metadrive.type import MetaDriveType

WHITE, YELLOW = PGLineColor.GREY, PGLineColor.YELLOW
NONE, BROKEN, SOLID, SIDE, RAIL = (PGLineType.NONE, PGLineType.BROKEN, PGLineType.CONTINUOUS, PGLineType.SIDE,
                                   PGLineType.GUARDRAIL)
CLASSES = {  # lane width, centre gap, speed km/h, centre line type, edge line type
    "local": dict(w=3.5, gap=0.3, speed=30, centre=SOLID, edge=SIDE),
    "arterial": dict(w=3.5, gap=3.5, speed=50, centre=SOLID, edge=SIDE),
    "highway": dict(w=3.5, gap=4.0, speed=100, centre=RAIL, edge=SOLID),  # outer edge painted: ramps join it
    # freeway ramp: painted edge lines with paved shoulders (AASHTO 0.6-2.4 m), no kerb at the lane edge; the car is
    # off the road 1 m beyond the line (env._on_road_surface), as on the highway's outer edge. A kerb at the lane edge
    # ended trips for a 0.1 m drift at 70 km/h.
    "ramp": dict(w=4.0, gap=0.0, speed=50, centre=SOLID, edge=SOLID),
    # parking-lot driveway, two-way: painted centre line (a kerb there stood inside the opposite lane), kerbed edges
    "drive": dict(w=4.0, gap=0.0, speed=20, centre=SOLID, edge=SIDE),
}


# ---------------------------------------------------------------- geometry
def unit(a):
    a = np.asarray(a, float)
    return a / np.linalg.norm(a)


def right_of(d):
    return np.array([d[1], -d[0]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def bezier(p0, h0, p3, h3, k=None, step=1.0):
    """Cubic Bezier from pose (p0, heading h0) to (p3, h3); handle length k (default ~ circular-arc fit)."""
    p0, p3 = np.asarray(p0, float), np.asarray(p3, float)
    d = np.linalg.norm(p3 - p0)
    if k is None:
        turn = abs(wrap(h3 - h0))
        k = d / 3 if turn < 0.1 else d * 0.39 * max(1.0, turn / (math.pi / 2)) ** 0.5
    p1 = p0 + k * np.array([math.cos(h0), math.sin(h0)])
    p2 = p3 - k * np.array([math.cos(h3), math.sin(h3)])
    t = np.linspace(0, 1, max(4, int(d / step) + 2))[:, None]
    return (1 - t)**3 * p0 + 3 * (1 - t)**2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3


def min_radius(pts):
    """Smallest circumradius over consecutive vertex triples of a polyline (inf if straight)."""
    p = np.asarray(pts, float)
    best = math.inf
    for a, b, c in zip(p[:-2], p[1:-1], p[2:]):
        area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        if area2 > 1e-9:
            best = min(best, np.linalg.norm(b - a) * np.linalg.norm(c - b) * np.linalg.norm(a - c) / (2 * area2))
    return best


def fillet(p0, h0, p3, h3, step=1.0):
    """Straight + circular arc + straight between two poses: the largest-radius arc tangent to both headings
    (how road designers lay out turns). None if the tangent lines do not meet ahead of both poses."""
    p0, p3 = np.asarray(p0, float), np.asarray(p3, float)
    u0, u3 = np.array([math.cos(h0), math.sin(h0)]), np.array([math.cos(h3), math.sin(h3)])
    turn = wrap(h3 - h0)
    det = u0[0] * u3[1] - u0[1] * u3[0]
    if abs(turn) < math.radians(10) or abs(det) < 1e-9:
        return None
    d = p3 - p0  # corner = p0 + a u0 = p3 - c u3  <=>  a u0 + c u3 = d
    a = (d[0] * u3[1] - d[1] * u3[0]) / det
    c = (u0[0] * d[1] - u0[1] * d[0]) / det
    if a <= 0 or c <= 0:
        return None
    T = min(a, c)
    R = T / math.tan(abs(turn) / 2)
    corner = p0 + a * u0
    A, B = corner - T * u0, corner + T * u3
    n0 = np.array([-u0[1], u0[0]]) * (1 if turn > 0 else -1)  # towards the turn centre
    ctr = A + R * n0
    a0 = math.atan2(A[1] - ctr[1], A[0] - ctr[0])
    pts = [p0 + u0 * s_ for s_ in np.arange(0, np.linalg.norm(A - p0), step)]
    pts += list(arc(ctr, R, a0, a0 + turn, step))
    pts += [B + u3 * s_ for s_ in np.arange(step, np.linalg.norm(p3 - B), step)]
    out = [p0]
    for q in pts[1:] + [p3]:  # drop near-duplicate vertices (an arc ending on p3 would leave a 0-length segment
        if np.linalg.norm(np.asarray(q) - out[-1]) > 0.2:  # whose direction corrupts the end heading)
            out.append(np.asarray(q, float))
    out[-1] = p3
    return np.asarray(out)


def turn_path(p0, h0, p3, h3, k=None):
    """Bezier unless it kinks: its curvature builds up gradually (like the spiral transitions of real roads and the
    paths drivers take), whereas an arc's curvature jumps at both ends and steering controllers cut its corner. Between
    unequal tangent legs the Bezier kinks (5.2 m at arterial corners, tighter than a car can follow); there the
    largest tangent arc is used instead."""
    bz = bezier(p0, h0, p3, h3, k)
    fl = fillet(p0, h0, p3, h3)
    return fl if fl is not None and min_radius(bz) < 0.85 * min_radius(fl) else bz


def advisory_kmh(pts, limit, f=0.35):
    """Posted limit capped by the curve's advisory speed: v = sqrt(f g R_min), f = side friction for low-speed urban
    turning (AASHTO: ~0.35 at 20 km/h). Rounded down to 5 km/h, at least 10 km/h."""
    r = min_radius(pts)
    if r == math.inf:
        return limit
    return float(max(10, min(limit, 5 * math.floor(math.sqrt(f * 9.81 * r) * 3.6 / 5))))


def arc(c, r, a0, a1, step=1.0):
    n = max(4, int(abs(a1 - a0) * r / step) + 2)
    a = np.linspace(a0, a1, n)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def offset(pts, d):
    """Offset polyline to its right by d (negative = left)."""
    pts = np.asarray(pts, float)
    tang = np.gradient(pts, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    return pts + d * np.stack([tang[:, 1], -tang[:, 0]], 1)


def heading_at(pts, end):
    p = np.asarray(pts)
    v = p[-1] - p[-2] if end else p[1] - p[0]
    return math.atan2(v[1], v[0])


def arclen(pts):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.asarray(pts, float), axis=0), axis=1))]


def cut(pts, s0, s1):
    """Sub-polyline between arclengths s0 < s1 (interpolated end points)."""
    p, s = np.asarray(pts, float), arclen(pts)
    at = lambda x: np.array([np.interp(x, s, p[:, 0]), np.interp(x, s, p[:, 1])])  # noqa: E731
    inner = p[(s > s0 + 1e-6) & (s < s1 - 1e-6)]
    return np.vstack([at(s0), *inner, at(s1)]) if len(inner) else np.array([at(s0), at(s1)])


def corner_path(pts, R, step=1.0):
    """Polyline through corner points with each interior corner rounded by a circular arc of radius R (how road
    designers lay out a street that turns: tangent - arc - tangent)."""
    p = [np.asarray(q, float) for q in pts]
    out = [p[0]]
    for a, c, e in zip(p[:-2], p[1:-1], p[2:]):
        u0, u1 = unit(c - a), unit(e - c)
        turn = math.atan2(u0[0] * u1[1] - u0[1] * u1[0], float(u0 @ u1))
        T = R * math.tan(abs(turn) / 2)
        A = c - u0 * T
        n0 = np.array([-u0[1], u0[0]]) * (1 if turn > 0 else -1)
        ctr = A + R * n0
        a0 = math.atan2(*(A - ctr)[::-1])
        out += list(arc(ctr, R, a0, a0 + turn, step))
    out.append(p[-1])
    keep = [out[0]]
    for q in out[1:]:
        if np.linalg.norm(q - keep[-1]) > 0.2:
            keep.append(q)
    return np.asarray(keep)


def s_curve(a, b, u, n=12):
    """Reverse-curve lateral shift from a to b along direction u (linear along u, cosine-eased across it): kerb
    transitions of curb extensions, lane-addition tapers. Tangent to u at both ends."""
    a, b, u = np.asarray(a, float), np.asarray(b, float), unit(u)
    r = right_of(u)
    along, lat = float((b - a) @ u), float((b - a) @ r)
    t = np.linspace(0, 1, n)
    return a + np.outer(t * along, u) + np.outer((1 - np.cos(math.pi * t)) / 2 * lat, r)


# ---------------------------------------------------------------- data
@dataclass
class LaneGeom:
    pts: np.ndarray  # centreline (N, 2)
    width: float
    lines: tuple = (NONE, NONE)
    colors: tuple = (WHITE, WHITE)
    kind: str = "road"  # road | connector | ring | ramp
    layer: int = 0
    speed: float = 30.0
    move: str = ""  # connector movement: left / straight / right
    taper: tuple = ()  # (where, metres): a lane gained ("start") or dropped ("end") over a taper of that length
    exit: bool = False  # the lane leaves the carriageway on an off-ramp at the link's end (deceleration lane)


@dataclass
class Junction:
    name: str
    center: np.ndarray
    kind: str  # cross | t | roundabout | terminal | boundary
    control: str = "none"  # none | signal
    setback: float = 12.0
    radius: float = 0.0  # roundabout ring centre-line radius
    arms: dict = field(default_factory=dict)  # arm name -> dict(bearing, in_link, out_link, bay)
    label: str = ""  # design type shown to people (e.g. "staggered T"), no effect on behaviour


PARK_W = 2.5  # m, kerbside parking lane (US parking lanes 2.4-2.7 m)
BULB = 10.0  # m: parking ends this far from a junction mouth (no parking within ~6 m of a crosswalk); the freed
# kerbside becomes a curb extension (bulb-out), so pedestrians cross only the travel lanes
BULB_T = 6.0  # m: curved kerb transition from the extension back to the parking line
SIDEWALK_W = 3.2  # m: kerb + footway behind the kerb line (viewer draws the same band along every kerbed edge)


class CityBuilder:
    def __init__(self, name="city", kerb_parking=False):
        self.name = name
        self.kerb_parking = kerb_parking  # parking lane along local streets: cars start parked (A) and park at B
        self.links = {}  # (frm, to) -> [LaneGeom]
        self.junctions = {}
        self.merges = []  # merge/diverge site metadata
        self.lots = []  # parking areas (frontend + spawn/sink)
        self.bulbs = []  # curb-extension polygons where parking lanes end before a junction
        self.spawn_links, self.sink_nodes = [], []
        self.spawn_lanes = {}  # link -> lane indices cars spawn on (default: all travel lanes)
        self.left_hand = False
        self.islands = []  # raised islands (roundabout splitters): polygons, kept off by the physics (no lane there)
        self.bulb_kerbs = []  # kerb lines of the curb extensions (polylines, asphalt on the travel-lane side)
        self.aisles = []  # (in_link, out_link) through a parking facility: drive in, park, drive out later
        self.zfn = None  # elevation (m) of a lane's points: zfn(link, pts) -> z; None = flat

    # --- primitives
    def add_lanes(self, frm, to, ref, n, w, cls, lines_fn, kind="road", layer=0, speed=None):
        """Lay n lanes to the right of reference polyline `ref` (left edge)."""
        assert (frm, to) not in self.links, (frm, to)
        speed = speed or CLASSES[cls]["speed"]
        lanes = []
        for i in range(n):
            lines, colors = lines_fn(i, n)
            pts = offset(ref, (i + 0.5) * w) if len(ref) > 2 else np.asarray(ref, float) + (i + 0.5) * w * right_of(
                unit(np.asarray(ref[1]) - ref[0]))
            lanes.append(LaneGeom(pts, w, lines, colors, kind, layer, speed))
        self.links[(frm, to)] = lanes
        return lanes

    @staticmethod
    def two_way_lines(cls, bay=False):
        c = CLASSES[cls]

        def fn(i, n):
            left = (c["centre"], YELLOW if c["centre"] == SOLID else WHITE) if i == 0 else (BROKEN, WHITE)
            right = (c["edge"], WHITE) if i == n - 1 else (BROKEN, WHITE)
            return (left[0], right[0]), (left[1], right[1])

        return fn

    def junction(self, name, center, kind="cross", control="none", setback=12.0, radius=0.0):
        self.junctions[name] = Junction(name, np.asarray(center, float), kind, control, setback, radius)
        return self.junctions[name]

    def boundary(self, name, center):
        return self.junction(name, center, kind="boundary", setback=0.0)

    def _arm(self, j, other, bearing):
        return self.junctions[j].arms.setdefault(other, dict(bearing=bearing, in_link=None, out_link=None, bay=False))

    # --- streets
    def street(self, a, b, fwd=1, bwd=1, cls="local", bay_a=0.0, bay_b=0.0, layer=0, via=(), R=100.0):
        """Two-way street between junctions a and b. bay_b: left-turn bay length on approach to b.
        via: corner points of a street that turns; each corner is a circular arc of radius R (no parking, no bays)."""
        if via:
            return self._curved_street(a, b, fwd, bwd, cls, layer, via, R)
        ja, jb = self.junctions[a], self.junctions[b]
        u = unit(jb.center - ja.center)
        p, q = ja.center + u * ja.setback, jb.center - u * jb.setback
        c = CLASSES[cls]
        for (s, e, n, bay, frm_j, to_j) in ((p, q, fwd, bay_b, a, b), (q, p, bwd, bay_a, b, a)):
            if n == 0:
                continue
            d = unit(e - s)
            ref = np.array([s, e]) + (c["gap"] / 2) * right_of(d)
            frm, to = f"{frm_j}:{to_j}:o", f"{to_j}:{frm_j}:i"
            lines = self.two_way_lines(cls)
            if bay > 0:
                mid = f"{to_j}:{frm_j}:bay"
                m = e - d * bay
                self.add_lanes(frm, mid, np.array([ref[0], m + (c["gap"] / 2) * right_of(d)]), n, c["w"], cls, lines,
                               layer=layer)
                # bay segment: one extra lane on the left, inside the painted median
                self.add_lanes(mid, to, np.array([m, e]) + (c["gap"] / 2 - c["w"]) * right_of(d), n + 1, c["w"], cls,
                               lines, layer=layer)
            else:
                lanes = self.add_lanes(frm, to, ref, n, c["w"], cls, lines, layer=layer)
                if self.kerb_parking and cls == "local" and np.linalg.norm(e - s) >= 2 * BULB + 15:  # short links (stagger): kerb only
                    lanes[-1].lines = (lanes[-1].lines[0], NONE)  # parking lane draws the separating solid line
                    pts = np.asarray(ref, float) + (n * c["w"] + PARK_W / 2) * right_of(d)
                    edge_in, edge_out = (n * c["w"]) * right_of(d), (n * c["w"] + PARK_W) * right_of(d)
                    for end, sgn, jj in ((0, 1, frm_j), (1, -1, to_j)):  # curb extensions at junction ends
                        if self.junctions[jj].kind != "boundary":
                            mouth = np.asarray(ref[end], float)
                            stop = mouth + sgn * BULB * d
                            pts[end] = pts[end] + sgn * BULB * d
                            # the kerb returns to the parking line through a reverse curve over BULB_T (NACTO curb
                            # extension; a square step is a kerb a turning wheel can strike), inside the bulb length
                            kerb = s_curve(stop - sgn * BULB_T * d + edge_in, stop + edge_out, sgn * d)
                            far = edge_out + SIDEWALK_W * right_of(d)  # the footway behind it, up to the mouth
                            self.bulbs.append(np.vstack([mouth + edge_in, kerb, stop + far, mouth + far]))
                            self.bulb_kerbs.append(np.vstack([mouth + edge_in, kerb]))
                    lanes.append(LaneGeom(pts, PARK_W, (SOLID, SIDE), (WHITE, WHITE), "parking", layer, c["speed"]))
            bearing_out = math.atan2(d[1], d[0])
            self._arm(frm_j, to_j, bearing_out)["out_link"] = (frm, mid if bay > 0 else to)
            arm_in = self._arm(to_j, frm_j, bearing_out + math.pi)
            arm_in["in_link"] = (mid, to) if bay > 0 else (frm, to)
            arm_in["bay"] = bay > 0

    def _curved_street(self, a, b, fwd, bwd, cls, layer, via, R):
        ja, jb = self.junctions[a], self.junctions[b]
        P = corner_path([ja.center, *via, jb.center], R)
        L = arclen(P)[-1]
        P = cut(P, ja.setback, L - jb.setback)
        c = CLASSES[cls]
        for path, n, frm_j, to_j in ((P, fwd, a, b), (P[::-1], bwd, b, a)):
            if n == 0:
                continue
            frm, to = f"{frm_j}:{to_j}:o", f"{to_j}:{frm_j}:i"
            self.add_lanes(frm, to, offset(path, c["gap"] / 2), n, c["w"], cls, self.two_way_lines(cls), layer=layer)
            self._arm(frm_j, to_j, heading_at(path, False))["out_link"] = (frm, to)
            arm_in = self._arm(to_j, frm_j, heading_at(path, True) + math.pi)
            arm_in["in_link"], arm_in["bay"] = (frm, to), False

    def chain(self, nodes, pts, lanes, cls="highway", extra=None, layer=0, exits=(), speeds=None, layers=None,
              adds=(), taper=60.0):
        """One-directional multi-segment road along points (e.g. a highway carriageway).
        nodes[i] -> nodes[i+1] uses lanes[i] lanes. Lanes share the same left edge so they line up across nodes.
        speeds / layers: per-segment posted limit (km/h) and layer. A lane dropped at the next node tapers into its
        neighbour over the last `taper` m, unless it leaves on an off-ramp there (nodes in `exits`); a lane added at a
        node in `adds` opens with the same taper (where no ramp feeds it: speed-change lane entry taper, lane gain)."""
        c = CLASSES[cls]
        for i in range(len(nodes) - 1):
            s, e = np.asarray(pts[i], float), np.asarray(pts[i + 1], float)
            u, L = unit(e - s), float(np.linalg.norm(e - s))
            ref = np.array([s, e]) + (c["gap"] / 2) * right_of(u)
            ls = self.add_lanes(nodes[i], nodes[i + 1], ref, lanes[i], c["w"], cls, self.two_way_lines(cls),
                                layer=layers[i] if layers else layer, speed=speeds[i] if speeds else None)
            nxt = lanes[i + 1] if i + 1 < len(lanes) and nodes[i + 1] not in exits else lanes[i]
            for k in range(nxt, lanes[i]):  # lane drop: taper into the neighbouring lane over the last 60 m
                # (not where the extra lane leaves on an off-ramp: nodes in `exits`)
                g = ls[k]
                end = g.pts[-1] - right_of(u) * (k - nxt + 1) * c["w"]
                g.pts = np.array([g.pts[0], g.pts[-1] - u * min(taper, L / 2), end])
                g.taper = ("end", min(taper, L / 2))
            if i + 1 < len(lanes) and nodes[i + 1] in exits:
                for g in ls[lanes[i + 1]:]:  # these lanes continue onto the off-ramp
                    g.exit = True
            prev = lanes[i - 1] if i > 0 and nodes[i] in adds else lanes[i]
            for k in range(prev, lanes[i]):  # lane gain: opens out of the neighbouring lane
                g = ls[k]
                start = g.pts[0] - right_of(u) * (k - prev + 1) * c["w"]
                g.pts = np.array([start, g.pts[0] + u * min(taper, L / 2), g.pts[-1]])
                g.taper = ("start", min(taper, L / 2))

    def lane_pose(self, link, lane, end):
        g = self.links[link][lane]
        return g.pts[-1 if end else 0], heading_at(g.pts, end)

    def ramp(self, frm, to, p0, h0, p3, h3, cls="ramp", k=None, layer=0):
        pts = turn_path(p0, h0, p3, h3, k)
        w = CLASSES[cls]["w"]

        def lines(i, n):  # painted on both sides: the gore side meets the highway (a kerb there ran into the highway
            # lane where the ramp converges), the outer side has a paved shoulder (CLASSES["ramp"])
            return (SOLID, CLASSES[cls]["edge"]), (WHITE, WHITE)

        self.add_lanes(frm, to, offset(pts, -w / 2), 1, w, cls, lines, kind="ramp", layer=layer,
                       speed=advisory_kmh(pts, CLASSES[cls]["speed"]))

    def ramp_arm(self, j, other, bearing, inbound):
        """Pose of a one-way ramp arm at junction j (arm axis-centred). Returns (node, pos, heading)."""
        jj = self.junctions[j]
        u = np.array([math.cos(bearing), math.sin(bearing)])
        pos = jj.center + u * jj.setback
        arm = self._arm(j, other, bearing)
        if inbound:
            node = f"{j}:{other}:i"
            return node, pos, bearing + math.pi, arm
        node = f"{j}:{other}:o"
        return node, pos, bearing, arm

    def ramp_into(self, frm, p0, h0, j, other, bearing, k=None, lanes=1, flare=40.0):
        """Ramp ending at junction j. lanes > 1: the ramp widens over its last `flare` m into a terminal approach of
        `lanes` lanes (diamond off-ramp: left-turn / through lane plus a right-turn lane that opens with a taper)."""
        node, pos, h, arm = self.ramp_arm(j, other, bearing, inbound=True)
        if lanes == 1:
            self.ramp(frm, node, p0, h0, pos, h, k=k)
            arm["in_link"] = (frm, node)
            return
        w, u = CLASSES["arterial"]["w"], np.array([math.cos(h), math.sin(h)])
        r = right_of(u)
        ref = np.array([pos - u * flare, pos]) - r * lanes * w / 2  # axis-centred approach lanes
        fnode = f"{j}:{other}:f"
        self.ramp(frm, fnode, p0, h0, ref[0] + r * w / 2, h, k=k)

        def lines(i, n):
            return ((SOLID if i == 0 else BROKEN), (SOLID if i == n - 1 else BROKEN)), (WHITE, WHITE)

        ls = self.add_lanes(fnode, node, ref, lanes, w, "ramp", lines, kind="ramp",
                            speed=self.links[(frm, fnode)][0].speed)
        for i in range(1, lanes):  # added lanes open out of lane 0 (1:8 taper, Caltrans bay taper ~ 60-90 ft)
            g = ls[i]
            g.pts = np.array([g.pts[0] - r * i * w, g.pts[0] + u * min(25.0, flare / 2), g.pts[-1]])
        arm["in_link"] = (fnode, node)

    def ramp_from(self, j, other, bearing, to, p3, h3, k=None):
        node, pos, h, arm = self.ramp_arm(j, other, bearing, inbound=False)
        self.ramp(node, to, pos, h, p3, h3, k=k)
        arm["out_link"] = (node, to)

    # --- junction interiors
    def build_junctions(self):
        for j in self.junctions.values():
            if j.kind == "roundabout":
                self._roundabout(j)
            elif j.kind != "boundary":
                self._connectors(j)

    def _connectors(self, j):
        for a_name, a in j.arms.items():
            if a["in_link"] is None:
                continue
            ins = [g for g in self.links[a["in_link"]] if g.kind != "parking"]  # turns use travel lanes only
            for b_name, b in j.arms.items():
                if b_name == a_name or b["out_link"] is None:
                    continue
                outs = [g for g in self.links[b["out_link"]] if g.kind != "parking"]
                h_in, h_out = heading_at(ins[0].pts, True), heading_at(outs[0].pts, False)
                turn = wrap(h_out - h_in)
                if abs(turn) > math.radians(150):
                    continue  # no U-turns
                move = "straight" if abs(turn) < math.radians(30) else ("left" if turn > 0 else "right")
                n_in, n_out = len(ins), len(outs)
                if move == "left":
                    pairs = [(0, 0)]
                elif move == "right":
                    pairs = [(n_in - 1, n_out - 1)]
                else:
                    src = list(range(1 if a["bay"] else 0, n_in))
                    pairs = [(s, min(k, n_out - 1)) for k, s in enumerate(src)]
                    pairs = list({d: (s, d) for s, d in pairs}.values())  # one source per target lane
                link = (a["in_link"][1], b["out_link"][0])
                for s, d in pairs:
                    p0, p3 = ins[s].pts[-1], outs[d].pts[0]
                    path = turn_path(p0, h_in, p3, h_out)
                    g = LaneGeom(path, ins[s].width, kind="connector", layer=ins[s].layer,
                                 speed=advisory_kmh(path, min(ins[s].speed, 30)), move=move)
                    self.links.setdefault(link, []).append(g)

    def _roundabout(self, j):
        """Single-lane CCW ring; entry after each arm, exit before it (NCHRP 672 / Caltrans HDM 405.10).
        Inscribed circle 2(r + w/2) = 45 m (Caltrans single-lane 32-46 m). Entries join the ring DE after the arm
        axis, exits leave DX before it; DX > DE gives exit paths a larger radius than entry paths (HDM 405.10(5)).
        Between them a raised teardrop splitter island (HDM 405.10(12): >= 15 m long, >= 1.8 m wide at the
        crosswalk; IRC Drg 62/63 shaping), built in splitter()."""
        r, w = j.radius, 5.0  # NCHRP 672 single-lane circulatory width 4.9-6.1 m
        DE, DX = math.radians(36), math.radians(40)
        SHIFT, LS = 3.0, 18.0  # approach lanes swing 3 m away from the centre line over 18 m around the splitter
        arms = sorted(j.arms.items(), key=lambda kv: kv[1]["bearing"] % (2 * math.pi))
        bear = [a["bearing"] % (2 * math.pi) for _, a in arms]
        ring = lambda a0, a1: arc(j.center, r, a0, a1)  # noqa: E731
        on = lambda ang: j.center + r * np.array([math.cos(ang), math.sin(ang)])  # noqa: E731
        tang = lambda ang: ang + math.pi / 2  # noqa: E731  CCW tangent heading
        for k, (name, a) in enumerate(arms):
            nxt = bear[(k + 1) % len(arms)] + (2 * math.pi if k + 1 == len(arms) else 0)
            e_k, x_n, x_k = f"{j.name}:E{k}", f"{j.name}:X{(k + 1) % len(arms)}", f"{j.name}:X{k}"
            self.links[(e_k, x_n)] = [LaneGeom(ring(bear[k] + DE, nxt - DX), w, (NONE, NONE), kind="ring", speed=25)]
            self.links[(x_k, e_k)] = [LaneGeom(ring(bear[k] - DX, bear[k] + DE), w, (NONE, NONE), kind="ring", speed=25)]
            ent = ext = None
            if a["in_link"]:  # enter / exit from the travel lane (never the kerb parking lane)
                ins = [g for g in self.links[a["in_link"]] if g.kind != "parking"][-1]
                h = heading_at(ins.pts, True)
                u = np.array([math.cos(h), math.sin(h)])
                p1 = ins.pts[-1] + u * LS + right_of(u) * SHIFT
                path = np.vstack([s_curve(ins.pts[-1], p1, u, 19),
                                  turn_path(p1, h, on(bear[k] + DE), tang(bear[k] + DE))[1:]])
                ent = LaneGeom(path, w, kind="connector", speed=advisory_kmh(path, 25), move="enter")
                self.links[(a["in_link"][1], e_k)] = [ent]
            if a["out_link"]:
                outs = [g for g in self.links[a["out_link"]] if g.kind != "parking"][-1]
                h = heading_at(outs.pts, False)
                u = np.array([math.cos(h), math.sin(h)])
                q1 = outs.pts[0] - u * LS + right_of(u) * SHIFT
                path = np.vstack([turn_path(on(bear[k] - DX), tang(bear[k] - DX), q1, h)[:-1],
                                  s_curve(q1, outs.pts[0], u, 19)])
                ext = LaneGeom(path, w, kind="connector", speed=advisory_kmh(path, 25), move="exit")
                self.links[(x_k, a["out_link"][0])] = [ext]
            if ent is not None and ext is not None:
                isl = splitter(j.center, r + w / 2, ent, ext)
                if isl is not None:
                    self.islands.append(isl)

    # --- sources / sinks
    def finalize(self, interior=False):
        """Build junctions; derive spawn links (leaving boundaries/lots) and sink nodes (entering them).
        interior=True also spawns/sinks on mid-block city street segments (kerbside), so trips can be short."""
        self.build_junctions()
        if interior:
            for (f, t), lanes in self.links.items():
                g = lanes[0]
                jf, jt = self.junctions.get(f.split(":")[0]), self.junctions.get(t.split(":")[0])
                park = [k for k, x in enumerate(lanes) if x.kind == "parking"]
                if self.kerb_parking and not park:
                    continue  # with kerb parking, trips start and end at the kerb only
                if (f.endswith(":o") and t.endswith(":i") and jf and jt and jf.kind != "boundary" and
                        jt.kind != "boundary" and g.kind == "road" and len(g.pts) == 2 and g.speed < 70 and
                        g.layer == 0 and np.linalg.norm(g.pts[1] - g.pts[0]) >= 45):
                    self.spawn_links.append((f, t))
                    self.sink_nodes.append(t)
                    if park:
                        self.spawn_lanes[(f, t)] = park
        for link in self.spawn_links:  # map-edge entries: cars arrive in travel lanes
            self.spawn_lanes.setdefault(link, [k for k, x in enumerate(self.links[link]) if x.kind != "parking"])
        for j in self.junctions.values():
            if j.kind == "boundary":
                for arm in j.arms.values():
                    if arm["out_link"]:
                        self.spawn_links.append(arm["out_link"])
                    if arm["in_link"]:
                        self.sink_nodes.append(arm["in_link"][1])
        return self


def mirror(b: CityBuilder) -> CityBuilder:
    """Right-hand -> left-hand traffic (UK, India): reflect x; reverse lane order so lane 0 stays leftmost; swap
    line sides and left/right turn labels. Roundabouts become clockwise; the turn across traffic becomes the right."""
    m = CityBuilder(b.name + "_lh")
    F, sw = np.array([-1.0, 1.0]), {"left": "right", "right": "left"}
    for k, lanes in b.links.items():
        m.links[k] = [replace(g, pts=g.pts * F, lines=tuple(g.lines[::-1]), colors=tuple(g.colors[::-1]),
                              move=sw.get(g.move, g.move)) for g in reversed(lanes)]
    for name, j in b.junctions.items():
        jj = copy.deepcopy(j)
        jj.center = j.center * F
        for arm in jj.arms.values():
            arm["bearing"] = math.pi - arm["bearing"]
        m.junctions[name] = jj
    m.merges = [dict(mm, center=[-mm["center"][0], mm["center"][1]]) for mm in b.merges]
    m.lots = [dict(l, polygon=[[-x, y] for x, y in l["polygon"]]) for l in b.lots]
    m.bulbs = [p * F for p in b.bulbs]
    m.bulb_kerbs = [p * F for p in b.bulb_kerbs]
    m.islands = [p * F for p in b.islands]
    m.aisles, m.zfn = list(b.aisles), b.zfn
    m.spawn_links, m.sink_nodes, m.left_hand = list(b.spawn_links), list(b.sink_nodes), True
    m.kerb_parking = b.kerb_parking
    m.spawn_lanes = {k: [len(b.links[k]) - 1 - i for i in v] for k, v in b.spawn_lanes.items()}
    return m


# ---------------------------------------------------------------- junction kerbs (one geometry for physics and the viewer)
def point_in_poly(p, poly):
    x, y = float(p[0]), float(p[1])
    inside, n = False, len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _arc_pts(ctr, R, a1, a2, step=1.0):
    da = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
    return [ctr + R * np.array([math.cos(a1 + da * f), math.sin(a1 + da * f)])
            for f in np.linspace(0, 1, max(4, int(abs(da) * R / step) + 2))]


def _junction_connectors(b, j):
    return [g for (f, t), ls in b.links.items() for g in ls
            if g.kind == "connector" and f.split(":")[0] == j.name]


def junction_outline(b, j, radii=(0.0, 1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5, 12.0), r_min=4.5):
    """Asphalt outline of a crossing / T / ramp terminal with curved kerb returns between adjacent approaches, and the
    kerb polylines (asphalt on their left, sidewalk on their right). Each corner gets the smallest standard radius
    >= r_min (US practice 4.5-9 m) that keeps the swept path of a car following every turning lane on the asphalt
    (half car width 0.93 m + 0.3 m margin either side of the lane centre); corners whose kerb lines leave less room
    get the largest radius that fits."""
    c, sb = np.asarray(j.center, float), j.setback
    arms = []
    for a in sorted(j.arms.values(), key=lambda a: a["bearing"] % (2 * math.pi)):
        u = np.array([math.cos(a["bearing"]), math.sin(a["bearing"])])
        r = np.array([u[1], -u[0]])
        lat = []
        for link, end in ((a["in_link"], -1), (a["out_link"], 0)):
            for g in (b.links[link] if link else []):
                e = np.asarray(g.pts[end], float)
                if float(np.dot(e - c, u)) > sb + 1.0:
                    continue  # ends before the mouth (parking lane: curb extension)
                l_ = float(np.dot(e - c, r))
                lat += [l_ - g.width / 2, l_ + g.width / 2]
        if lat:
            arms.append((u, r, min(lat), max(lat), a["bearing"] % (2 * math.pi)))
    probes = []  # swept-path edges of a car on each turning lane (ends excluded): must lie on the asphalt
    for g in _junction_connectors(b, j):
        p = np.asarray(g.pts, float)
        keep = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        keep = (keep > 1.5) & (keep < keep[-1] - 1.5)
        for e in (offset(p, -1.23), offset(p, 1.23)):
            probes += list(e[keep])
    corners = []  # per corner: (corner point P or None, u, u2, angle, room for the tangent length)
    for k, (u, r, lo, hi, th) in enumerate(arms):
        u2, r2, lo2, hi2, th2 = arms[(k + 1) % len(arms)]
        d = (th2 - th) % (2 * math.pi)
        P, room = None, 0.0
        if math.radians(5) < d < math.radians(170):
            a0, b0 = c + r * lo, c + r2 * hi2
            s_, t_ = np.linalg.solve(np.array([[u[0], -u2[0]], [u[1], -u2[1]]]), b0 - a0)
            if s_ < sb and t_ < sb:  # kerb lines meet inside the junction
                P, room = a0 + s_ * u, min(sb - s_, sb - t_)
        corners.append((P, u, u2, d, room))
    cap = [max([R for R in radii if P is not None and R / math.tan(d / 2) <= room] or [0.0])
           for P, u, u2, d, room in corners]

    def build(Rs):
        poly, kerbs = [], []
        for k, (u, r, lo, hi, th) in enumerate(arms):
            u2, r2, lo2, hi2, th2 = arms[(k + 1) % len(arms)]
            ml, mr2 = c + u * sb + r * lo, c + u2 * sb + r2 * hi2
            poly += [c + u * sb + r * hi, ml]
            corner = [ml]
            P, _, _, d, _ = corners[k]
            if P is not None:
                R = Rs[k]
                if R > 0:
                    T = R / math.tan(d / 2)
                    ctr = P + (u + u2) / np.linalg.norm(u + u2) * R / math.sin(d / 2)
                    t1, t2 = P + T * u, P + T * u2
                    corner += _arc_pts(ctr, R, math.atan2(*(t1 - ctr)[::-1]), math.atan2(*(t2 - ctr)[::-1]))
                else:
                    corner.append(P)
            corner.append(mr2)
            poly += corner[1:-1]
            kerbs.append(np.asarray(corner))
        return np.asarray(poly), kerbs

    def fits(Rs):
        poly = build(Rs)[0]
        return all(point_in_poly(q, poly) for q in probes)

    Rs = list(cap)
    if fits(Rs):  # shrink each corner to the smallest standard radius that still fits
        for k in range(len(Rs)):
            for R in sorted(x for x in radii if r_min <= x < Rs[k]):
                trial = Rs[:k] + [R] + Rs[k + 1:]
                if fits(trial):
                    Rs = trial
                    break
    poly, kerbs = build(Rs)
    return dict(outline=poly, kerbs=kerbs, kerb_radius=[float(x) for x, (P, *_ ) in zip(Rs, corners) if P is not None],
                fits=bool(fits(Rs)))


def round_corners(poly, R=1.0, n=6):
    """Fillet every vertex of a closed polygon whose turn exceeds ~25 deg with a circular arc of radius <= R
    (kerbed island ends: IRC Drg 62 nose radii 0.75-1.0 m)."""
    P = np.asarray(poly, float)
    out = []
    for i in range(len(P)):
        a, c, e = P[i - 1], P[i], P[(i + 1) % len(P)]
        u0, u1 = c - a, e - c
        l0, l1 = np.linalg.norm(u0), np.linalg.norm(u1)
        if l0 < 1e-6 or l1 < 1e-6:
            continue
        u0, u1 = u0 / l0, u1 / l1
        turn = math.atan2(u0[0] * u1[1] - u0[1] * u1[0], float(u0 @ u1))
        if abs(turn) < math.radians(25):
            out.append(c)
            continue
        T = min(R * math.tan(abs(turn) / 2), 0.45 * l0, 0.45 * l1)
        Rr = T / math.tan(abs(turn) / 2)
        A = c - u0 * T
        ctr = A + Rr * np.array([-u0[1], u0[0]]) * (1 if turn > 0 else -1)
        a0 = math.atan2(*(A - ctr)[::-1])
        out += list(arc(ctr, Rr, a0, a0 + turn, step=max(Rr * abs(turn) / n, 0.05)))
    return np.asarray(out)


def splitter(center, r_icd, ent, ext, clear=0.6, min_w=0.6, step=0.5):
    """Raised splitter island between a roundabout entry and exit path: bounded by the entry and exit lane edges
    (offset `clear` m, IRC 3.9: 0.3-0.6 m off the vehicle path), by the inscribed circle on the ring side (1.0 m
    back), pointed upstream where the two edges are min_w apart, ends rounded: a teardrop."""
    c = np.asarray(center, float)
    A = offset(resample(ent.pts, step), -(ent.width / 2 + clear))  # entry: island on the driver's left
    B = offset(resample(ext.pts, step), -(ext.width / 2 + clear))[::-1]  # exit, walked from the arm towards the ring
    rc = r_icd + 1.0
    A, B = A[np.hypot(*(A - c).T) > rc], B[np.hypot(*(B - c).T) > rc]
    if len(A) < 3 or len(B) < 3:
        return None
    # tail: first sample (from the arm end) where the entry edge is min_w to the right of the exit edge (near the
    # arm the two offset edges still cross over the centre line)
    tA = np.gradient(A, axis=0)
    sep = np.array([float((q - B[np.argmin(np.linalg.norm(B - q, axis=1))]) @ right_of(unit(t))) for q, t in zip(A, tA)])
    if not (sep > min_w).any():
        return None
    k = int(np.argmax(sep > min_w))
    A = A[k:]
    B = B[np.argmin(np.linalg.norm(B - A[0], axis=1)):]
    a1, a2 = math.atan2(*(A[-1] - c)[::-1]), math.atan2(*(B[-1] - c)[::-1])
    da = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
    face = [c + rc * np.array([math.cos(a1 + da * t), math.sin(a1 + da * t)]) for t in np.linspace(0, 1, 8)[1:-1]]
    poly = np.vstack([A, face, B[::-1]])
    return round_corners(poly, R=1.0)


def resample(pts, step):
    p, s = np.asarray(pts, float), arclen(pts)
    t = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1))
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def roundabout_kerbs(b, j, w=5.0):
    """Outer kerb of a roundabout: approach kerb -> entry flare -> circulatory ring -> next exit flare -> departure
    kerb (where a parking lane ends, the step in is a kerb extension). Asphalt on the left of each polyline."""
    c, R = np.asarray(j.center, float), j.radius + w / 2
    ring = next(lane for ls in b.links.values() for lane in ls if lane.kind == "ring")
    ang = np.unwrap([math.atan2(*(q - c)[::-1]) for q in np.asarray(ring.pts, float)])
    sgn = 1 if ang[-1] > ang[0] else -1  # +1: counter-clockwise (right-hand traffic)
    arms = sorted(j.arms.values(), key=lambda a: a["bearing"] % (2 * math.pi))

    def outer(g, axis_u):  # lane edge farther from the arm axis
        p = np.asarray(g.pts, float)
        e1, e2 = offset(p, -g.width / 2), offset(p, g.width / 2)
        dist = lambda e: np.mean(np.abs((e - c) @ np.array([axis_u[1], -axis_u[0]])))  # noqa: E731
        return e1 if dist(e1) > dist(e2) else e2

    def corner(a, link, end):  # mouth kerb corner of the in- or out-bound carriageway
        u = np.array([math.cos(a["bearing"]), math.sin(a["bearing"])])
        r = np.array([u[1], -u[0]])
        lat = [float(np.dot(np.asarray(g.pts[end], float) - c, r)) + sg * g.width / 2
               for g in b.links[link] for sg in (-1, 1)
               if float(np.dot(np.asarray(g.pts[end], float) - c, u)) <= j.setback + 1.0]
        l_ = max(lat, key=abs)
        return c + u * j.setback + r * l_, u

    kerbs = []
    for k, a in enumerate(arms):
        nxt = arms[(k + sgn) % len(arms)]
        if not (a["in_link"] and nxt["out_link"]):
            continue
        ent = next(g for (f, t), ls in b.links.items() for g in ls if f == a["in_link"][1] and g.kind == "connector")
        ext = next(g for (f, t), ls in b.links.items() for g in ls if t == nxt["out_link"][0] and g.kind == "connector")
        cin, u_in = corner(a, a["in_link"], -1)
        cout, u_out = corner(nxt, nxt["out_link"], 0)
        e_in, e_out = outer(ent, u_in), outer(ext, u_out)
        a1, a2 = math.atan2(*(e_in[-1] - c)[::-1]), math.atan2(*(e_out[0] - c)[::-1])
        if sgn > 0:
            a2 = a1 + (a2 - a1) % (2 * math.pi)
        else:
            a2 = a1 - (a1 - a2) % (2 * math.pi)
        arc = [c + R * np.array([math.cos(x), math.sin(x)]) for x in np.linspace(a1, a2, max(4, int(abs(a2 - a1) * R) + 2))]
        line = np.asarray([cin, *e_in, *arc, *e_out, cout])
        kerbs.append(line if sgn > 0 else line[::-1])
    return kerbs


def outlines(b):
    """Per-junction kerb geometry, computed once per builder."""
    if getattr(b, "_outlines", None) is None:
        b._outlines = {}
        for j in b.junctions.values():
            if j.kind == "roundabout":
                b._outlines[j.name] = dict(kerbs=roundabout_kerbs(b, j))
            elif j.kind != "boundary":
                b._outlines[j.name] = junction_outline(b, j)
    return b._outlines


# ---------------------------------------------------------------- freeway structures (viewer geometry)
def structures(b, step=2.0):
    """Freeway and ramp pavement as continuous polygons: carriageways, paved shoulders (freeway 3.0 m outside plus a
    0.6 m barrier, ramps 3.0 m right / 1.0 m left: AASHTO) and the gores between them, with elevations. One polygon
    per connected structure, so a deck or a guard rail never stops where one lane ends and the next begins.
    Returns (decks, gores): decks = [dict(ring=[[x, y, z, open]], holes=[...])], `open` marking boundary edges where
    the road continues at grade into a junction (no rail or fascia there); gores = painted gore triangles between a
    ramp and the carriageway it leaves or joins, up to the 4 m nose (IRC Drg 52/62 chevrons)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    fw_links = {k for k, ls in b.links.items() if any(RAIL in g.lines for g in ls)}
    outer = 0 if b.left_hand else 1  # side index of the outer (shoulder) edge: right in right-hand traffic
    fw_nodes = {n for k in fw_links for n in k}
    keep = [k for k, ls in b.links.items() if k in fw_links or ls[0].kind == "ramp"]
    polys, samples, open_ends = [], [], []
    for k in keep:
        ls, fw = b.links[k], k in fw_links
        for i, g in enumerate(ls):
            p = resample(g.pts, step)
            # extreme lanes carry the shoulders: outer 3.0 m + 0.6 m barrier (ramps too: AASHTO 1.8-3.0 m), so the outer
            # edge runs on unbroken where a ramp leaves or joins; inner = half the median gap (freeway) or 1.0 m (ramp)
            ext = lambda side: 3.6 if side == outer else (CLASSES["highway"]["gap"] / 2 if fw else 1.0)  # noqa: E731
            lo = -g.width / 2 - (ext(0) if i == 0 else 0.0)
            hi = g.width / 2 + (ext(1) if i == len(ls) - 1 else 0.0)
            polys.append(Polygon(np.vstack([offset(p, lo), offset(p, hi)[::-1]])).buffer(0))
            z = b.zfn(k, p) if b.zfn else np.zeros(len(p))
            samples.append(np.c_[p, z])  # one per strip, paired with polys
            for end, node in ((0, k[0]), (-1, k[1])):
                if node.endswith((":i", ":o")):  # meets an at-grade junction mouth
                    open_ends.append((p[end], unit(p[-1] - p[-2]) if end == -1 else unit(p[1] - p[0]), g.width / 2 + 1.5))
    if not polys:
        return [], []
    from shapely.geometry import Point
    from shapely.strtree import STRtree
    tree = STRtree(polys)

    def zs(pts):
        """Elevation of each point from the strip it lies on (or the nearest strip): a shoulder or gore vertex takes
        its own carriageway's height, never a neighbouring ramp's."""
        out = []
        for q in np.asarray(pts, float):
            pt = Point(q)
            cand = tree.query(pt.buffer(6.0))
            k = min(cand, key=lambda i: polys[i].distance(pt)) if len(cand) else int(np.argmin([pg.distance(pt) for pg in polys]))
            S = samples[k]
            out.append(S[np.argmin(np.linalg.norm(S[:, :2] - q, axis=1)), 2])
        return np.asarray(out)

    def ring(coords):
        c = np.asarray(coords, float)[:-1]
        z = zs(c)
        out = []
        for i in range(len(c)):
            a, e = c[i], c[(i + 1) % len(c)]
            seg = unit(e - a) if np.linalg.norm(e - a) > 1e-6 else np.array([1.0, 0.0])
            on_cut = lambda x: any(abs(float((x - q) @ u)) < 1.0 and abs(float((x - q) @ right_of(u))) < 16.0  # noqa: E731
                                   and abs(float(seg @ u)) < 0.5 for q, u, hw in open_ends)
            op = on_cut(a) and on_cut(e)
            out.append([round(float(a[0]), 2), round(float(a[1]), 2), round(float(z[i]), 2), bool(op)])
        return out

    # close slivers and steps where a lane widens or ends (1.5 m), then keep a vertex every <= 2 m: each vertex carries its own elevation, so the deck surface between
    # them follows the vertical curves (a simplified ring interpolated the summit away and the shoulders sagged)
    merged = unary_union(polys).buffer(1.5, join_style=1).buffer(-1.5, join_style=1).simplify(0.05).segmentize(2.0)
    decks = [dict(ring=ring(g.exterior.coords), holes=[ring(h.coords) for h in g.interiors])
             for g in getattr(merged, "geoms", [merged])]
    gores = []
    for k in keep:
        if k in fw_links:
            continue
        g = b.links[k][0]
        for node, fwd in ((k[0], True), (k[1], False)):
            if node not in fw_nodes:
                continue
            main = [m for m in fw_links if (m[0] == node if fwd else m[1] == node)]  # carriageway leaving / joining
            if not main:
                continue
            ls_main = b.links[main[0]]
            lane = ls_main[0] if b.left_hand else ls_main[-1]  # its outer lane, beside the ramp
            sg = -1 if b.left_hand else 1  # the gore lies between the ramp's inner edge and the carriageway's outer edge
            A = resample(offset(g.pts, -sg * g.width / 2), 0.5)
            B = resample(offset(lane.pts, sg * lane.width / 2), 0.5)
            if not fwd:
                A, B = A[::-1], B[::-1]
            n = min(len(A), len(B))
            sep = np.linalg.norm(A[:n] - B[:n], axis=1)
            m = int(np.argmax(sep >= 4.0)) if (sep >= 4.0).any() else 0
            if m > 4:
                z = zs(np.vstack([A[:m], B[:m]]))
                gores.append(dict(a=np.round(np.c_[A[:m], z[:m]], 2).tolist(), b=np.round(np.c_[B[:m], z[m:]], 2).tolist()))
    return decks, gores


# ---------------------------------------------------------------- network audit
def lane_graph(b, tol=0.6):
    """Directed lane-level graph of what a car may legally drive: lane end -> lane start of a following link where
    the two coincide (within tol m); lane changes across a broken line (either way) and between a travel lane and
    its kerbside parking lane (pull out / park); a parking facility's entry -> exit (park, leave later).
    Returns (nodes, edges): nodes = [(from, to, lane)], edges = [(i, j)]."""
    nodes = [(f, t, i) for (f, t), ls in b.links.items() for i in range(len(ls))]
    idx = {n: k for k, n in enumerate(nodes)}
    starts = {}
    for (f, t), ls in b.links.items():
        for i, g in enumerate(ls):
            starts.setdefault(f, []).append(((f, t, i), np.asarray(g.pts[0], float)))
    edges = []
    for (f, t), ls in b.links.items():
        for i, g in enumerate(ls):
            for key, p0 in starts.get(t, ()):
                if np.linalg.norm(p0 - g.pts[-1]) < tol:
                    edges.append((idx[(f, t, i)], idx[key]))
            if i + 1 < len(ls):
                a, c = g, ls[i + 1]
                if BROKEN in (a.lines[1], c.lines[0]) or "parking" in (a.kind, c.kind):
                    edges += [(idx[(f, t, i)], idx[(f, t, i + 1)]), (idx[(f, t, i + 1)], idx[(f, t, i)])]
    for lin, lout in b.aisles:
        for i in range(len(b.links[lin])):
            for k in range(len(b.links[lout])):
                edges.append((idx[(*lin, i)], idx[(*lout, k)]))
    return nodes, edges


def connectivity(b):
    """Strongly connected components of the lane graph. A closed city is one component: a car can drive from any
    lane to any other lane (and back) by legal moves."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    nodes, edges = lane_graph(b)
    e = np.asarray(edges, int).reshape(-1, 2)
    M = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(nodes), len(nodes)))
    n, lab = connected_components(M, directed=True, connection="strong")
    big = np.bincount(lab).argmax()
    out = sorted({(f, t) for (f, t, _), l in zip(nodes, lab) if l != big})
    return dict(lanes=len(nodes), components=int(n), largest=int((lab == big).sum()), outside=out)


def movements(b):
    """Per junction: every (approach arm -> departure arm) movement that has at least one connector, with its turn."""
    out = {}
    for j in b.junctions.values():
        if j.kind == "boundary":
            continue
        mv = []
        arm_of = {}
        for name, a in j.arms.items():
            if a["in_link"]:
                arm_of[("in", a["in_link"][1])] = name
            if a["out_link"]:
                arm_of[("out", a["out_link"][0])] = name
        if j.kind == "roundabout":  # through the ring: any entry reaches any exit (U-turn included)
            ins = [n for (k, _), n in arm_of.items() if k == "in"]
            outs = [n for (k, _), n in arm_of.items() if k == "out"]
            mv = [(x, y, "ring") for x in ins for y in outs]
        else:
            for (f, t), ls in b.links.items():
                if ls[0].kind == "connector" and ("in", f) in arm_of and ("out", t) in arm_of:
                    mv.append((arm_of[("in", f)], arm_of[("out", t)], ls[0].move))
        out[j.name] = sorted(set(mv))
    return out


# ---------------------------------------------------------------- routing
class CityRoadNetwork(NodeRoadNetwork):
    """Length-weighted Dijkstra with caching. Stock BFS has no visited set and explodes on looped graphs."""
    _cache = {}

    def shortest_path(self, start, goal):
        key = (id(self), start[0], start[1], goal)
        if key not in self._cache:
            self._cache[key] = self._dijkstra(start[1], goal, prefix=[start[0]])
        return list(self._cache[key])

    def _dijkstra(self, src, goal, prefix=()):
        dist, prev, pq = {src: 0.0}, {}, [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == goal:
                path = [u]
                while path[-1] in prev:
                    path.append(prev[path[-1]])
                return list(prefix) + path[::-1]
            if d > dist.get(u, math.inf):
                continue
            for v, lanes in self.graph.get(u, {}).items():
                nd = d + lanes[0].length
                if nd < dist.get(v, math.inf):
                    dist[v], prev[v] = nd, u
                    heapq.heappush(pq, (nd, v))
        return []


# ---------------------------------------------------------------- MetaDrive glue
class CityPointLane(PointLane):
    line_colors = (WHITE, WHITE)
    radius = 0  # PGBlock sidewalk code reads lane.radius


def make_lane(g: LaneGeom):
    pts = g.pts  # MetaDrive 2D frame: +lateral = math-right, same as our builder (right-hand traffic)
    mtype = MetaDriveType.LANE_SURFACE_STREET if g.kind in ("road", "ramp", "parking") else \
        MetaDriveType.LANE_SURFACE_UNSTRUCTURE
    if len(pts) == 2:
        lane = StraightLane(pts[0], pts[1], g.width, g.lines, speed_limit=g.speed, metadrive_type=mtype)
    else:
        lane = CityPointLane(pts, g.width, speed_limit=g.speed, metadrive_type=mtype)
        lane.line_types = g.lines
    lane.line_colors = list(g.colors)
    lane.layer, lane.kind, lane.move = g.layer, g.kind, g.move
    return lane


class CityBlock(FirstPGBlock):
    """Whole city as one block (bypasses PG's tree-only socket attachment)."""
    ID = "I"

    def __init__(self, builder, global_network, render_root_np, physics_world):
        self.builder = builder
        holder = PGBlockSocket(Road(Decoration.start, Decoration.end), Road(Decoration.start, Decoration.end))
        PGBlock.__init__(self, 0, holder, global_network, random_seed=0, ignore_intersection_checking=True)
        self._block_objects = []
        for (frm, to), lanes in builder.links.items():
            for g in lanes:
                self.block_network.add_lane(frm, to, make_lane(g))
        self._create_in_world()
        global_network.add(self.block_network)
        self.attach_to_world(render_root_np, physics_world)

    def _construct_lane_line_in_block(self, lane, construct_left_right=(True, True)):
        """As PGBlock's, but a SIDE line on the left builds its sidewalk on the left (needed for left-hand traffic)."""
        from metadrive.constants import PGDrivableAreaProperty
        for idx, line_type, line_color, need in zip([-1, 1], lane.line_types, lane.line_colors, construct_left_right):
            if not need or line_type == NONE:
                continue
            lateral = idx * lane.width / 2
            if line_type == BROKEN:
                self._construct_broken_line(lane, lateral, line_color, line_type)
                continue
            self._construct_continuous_line(lane.get_polyline(PGDrivableAreaProperty.LANE_SEGMENT_LENGTH, lateral),
                                            line_color, line_type)
            if getattr(lane, "layer", 0) == 1:  # the world is flat: kerbs and rails of an elevated road would stand on
                continue  # the road below it (the freeway's median barrier blocked Center Ave). Leaving an elevated
                # lane is still caught as leaving the road (env._is_out_of_road); only the physical body is omitted
            if line_type == SIDE:
                self._generate_sidewalk_from_line(lane, lateral_direction=idx)
            elif line_type == RAIL:
                self._generate_sidewalk_from_line(lane, sidewalk_height=PGDrivableAreaProperty.GUARDRAIL_HEIGHT,
                                                  lateral_direction=idx)

    def _construct_lane(self, lane, lane_index):
        """Curved lanes: one convex quad per segment (stock code takes the convex hull of the whole curve)."""
        if isinstance(lane, StraightLane):
            return super()._construct_lane(lane, lane_index)
        lane.index = lane_index
        poly = lane.polygon
        lane._polygon = None  # build pieces, then restore
        n = len(lane.get_polyline(2.0))
        s = np.linspace(0, lane.length, n)
        L = [lane.position(x, -lane.width / 2) for x in s]
        R = [lane.position(x, lane.width / 2) for x in s]
        for i in range(n - 1):
            lane._polygon = np.array([L[i], L[i + 1], R[i + 1], R[i]])
            super()._construct_lane(lane, lane_index)
        lane._polygon = poly


class CityMap(PGMap):
    builder = None  # set by CityMapManager

    def _generate(self):
        # keep road_network_type == NodeRoadNetwork (navigation asserts it) but use our Dijkstra routing
        self.road_network.__class__ = CityRoadNetwork
        block = CityBlock(self.builder, self.road_network, self.engine.worldNP, self.engine.physics_world)
        self.blocks.append(block)
        self.road_network.after_init()


class CityMapManager(PGMapManager):
    def __init__(self, builder):
        super().__init__()
        self.builder = builder

    def before_reset(self):
        """The city never changes: it stays in the world between episodes. Detaching and re-attaching it cost 2.6 s per
        reset in the v2 city (Bullet removes its 25k static bodies one by one), which made one-car city episodes
        (driving school) spend most of their time resetting."""
        pass

    def reset(self):
        # Built once and cached here: PGMapManager.spawn_object does not record maps in spawned_objects, so checking
        # that dict rebuilt the whole city every episode (+33 MB per reset, out of memory within an hour).
        if getattr(self, "_city", None) is None:
            CityMap.builder = self.builder
            self._city = self.spawn_object(CityMap, map_config=self.engine.global_config["map_config"], random_seed=None)
        if self.current_map is not self._city:
            self.load_map(self._city)
        self.current_map.spawn_roads = [Road(*k) for k in self.builder.spawn_links]

    def destroy(self):
        if getattr(self, "_city", None) is not None:
            self._city.detach_from_world()
            self._city.destroy()
            self._city = None
        super().destroy()


# ---------------------------------------------------------------- frontend export
LINE_NAME = {NONE: "none", BROKEN: "broken", SOLID: "solid", SIDE: "edge", RAIL: "rail"}


def median_gap(b, f, g):
    """Paved centre gap to the left of a two-way street's inner lane (0.3 m double-yellow strip on local streets, 3.5 m
    painted median on arterials); 0 for one-way roads. Same geometry the physics treats as pavement."""
    parts = f.split(":")
    if len(parts) != 3 or parts[2] not in ("o", "bay"):
        return 0.0
    x, y = parts[:2] if parts[2] == "o" else parts[1::-1]
    rev = next((ls[0] for (f2, t2), ls in b.links.items() if f2 == f"{y}:{x}:o"), None)
    if rev is None:
        return 0.0
    a0, a1 = np.asarray(g.pts[0], float), np.asarray(g.pts[-1], float)
    u = (a1 - a0) / np.linalg.norm(a1 - a0)
    m = np.asarray(rev.pts, float).mean(0) - a0
    gap = abs(u[0] * m[1] - u[1] * m[0]) - g.width / 2 - rev.width / 2
    return float(gap) if 0.5 < gap < 6.0 else 0.0


def export_map(b: CityBuilder, seed=0, signals=True):
    """JSON-able description of the scene for the Three.js renderer (visual coords, metres). signals=False: the
    training configuration (every junction unsignalised; designed signal locations kept as `control`)."""
    rng = np.random.default_rng(seed)
    lanes, allpts = [], []
    for (f, t), ls in b.links.items():
        for i, g in enumerate(ls):
            p = g.pts if len(g.pts) > 2 else np.linspace(g.pts[0], g.pts[1], max(2, int(np.linalg.norm(
                g.pts[1] - g.pts[0]) // 10) + 2))
            allpts.append(np.c_[p, np.full(len(p), g.width)])
            z = b.zfn((f, t), p) if b.zfn else None
            lanes.append(dict(link=f"{f}>{t}", i=i, pts=np.round(p, 2).tolist(), w=g.width, kind=g.kind, layer=g.layer,
                              z=np.round(z, 2).tolist() if z is not None and np.abs(z).max() > 0.01 else None,
                              lines=[LINE_NAME.get(x, "none") for x in g.lines],
                              colors=["yellow" if c == YELLOW else "white" for c in g.colors], move=g.move,
                              speed=g.speed, median=round(median_gap(b, f, g), 2) if i == 0 and g.kind == "road" else 0.0,
                              taper=list(g.taper), exit=g.exit))
    allpts = np.concatenate(allpts)
    lo, hi = allpts[:, :2].min(0) - 40, allpts[:, :2].max(0) + 40

    def width_of(link):
        return sum(g.width for g in b.links[link]) if link else 0.0

    junctions = []
    for j in b.junctions.values():
        arms = []
        for name, a in j.arms.items():
            u = np.array([math.cos(a["bearing"]), math.sin(a["bearing"])])
            arms.append(dict(name=name, bearing=a["bearing"], pos=np.round(j.center + u * j.setback, 2).tolist(),
                             w_in=width_of(a["in_link"]), w_out=width_of(a["out_link"]), bay=a["bay"],
                             in_link=">".join(a["in_link"]) if a["in_link"] else None,
                             out_link=">".join(a["out_link"]) if a["out_link"] else None))
        o = outlines(b).get(j.name, {})
        junctions.append(dict(name=j.name, center=j.center.tolist(), kind=j.kind, control=j.control, label=j.label,
                              setback=j.setback, radius=j.radius, arms=arms, kerb_radius=o.get("kerb_radius"),
                              outline=np.round(o["outline"], 2).tolist() if "outline" in o else None,
                              kerbs=[np.round(k_, 2).tolist() for k_ in o.get("kerbs", [])]))
    from afteryou.urban import generate
    urb = generate(b, seed)
    decks, gores = structures(b)
    return dict(name=b.name, left_hand=b.left_hand, bounds=[lo.tolist(), hi.tolist()], lanes=lanes, junctions=junctions, lots=b.lots,
                bulbs=[np.round(p, 2).tolist() for p in b.bulbs],
                bulb_kerbs=[np.round(p, 2).tolist() for p in b.bulb_kerbs],
                islands=[np.round(p, 2).tolist() for p in b.islands], signals=signals,
                movements={k: [list(m) for m in v] for k, v in movements(b).items()},
                decks=decks, gores=gores,
                connectivity={k: v for k, v in connectivity(b).items() if k != "outside"},
                merges=b.merges, buildings=urb["buildings"], trees=urb["trees"], lights=urb["lights"],
                commercial_lots=urb["lots"], spawns=[f"{f}>{t}" for f, t in b.spawn_links],
                sinks=b.sink_nodes)
