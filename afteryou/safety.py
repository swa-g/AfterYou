"""Symmetric interaction safety: collision partners (Bullet contacts) and path-based TTC (SSAM-style, 1.5 s).

TTC follows FHWA SSAM (FHWA-HRT-08-051): each vehicle is projected along its *future path* at current speed;
TTC is the first time the projected footprints overlap. Footprints are 3 discs along the body axis.
"""
import numpy as np
from panda3d.bullet import BulletWorld  # noqa: F401  (ensures panda3d import order)
from panda3d.core import PythonCallbackObject

from metadrive.constants import MetaDriveType
from metadrive.engine.core.collision_callback import collision_callback
from metadrive.utils.utils import get_object_from_node

TTC_MAX = 1.5  # s, SSAM default threshold
DT = 0.1
T_GRID = np.arange(0.0, TTC_MAX + 1e-6, DT)  # 16 samples incl. t=0
PAIR_RANGE = 45.0  # m, only check pairs this close


class ContactLog:
    """Wraps MetaDrive's contact callback and records vehicle-vehicle pairs (object names) added this step."""

    def __init__(self, engine):
        self.pairs = set()
        engine.physics_world.dynamic_world.setContactAddedCallback(PythonCallbackObject(self._cb))

    def _cb(self, contact):
        collision_callback(contact)
        n0, n1 = contact.getNode0(), contact.getNode1()
        if n0.getName() == MetaDriveType.VEHICLE and n1.getName() == MetaDriveType.VEHICLE:
            o0, o1 = get_object_from_node(n0), get_object_from_node(n1)
            if o0 is not None and o1 is not None and o0.name != o1.name:
                self.pairs.add(tuple(sorted((o0.name, o1.name))))

    def pop(self):
        p, self.pairs = self.pairs, set()
        return p


def lane_cache(lane):
    """Dense 1 m samples of a lane (points, headings, unit lateral vectors), computed once per lane."""
    c = getattr(lane, "_afteryou_cache", None)
    if c is None:
        s = np.append(np.arange(0.0, lane.length, 1.0), lane.length)
        p = np.array([lane.position(x, 0) for x in s])
        lat = np.array([lane.position(x, 1.0) for x in s]) - p
        c = lane._afteryou_cache = (s, p, np.array([lane.heading_theta_at(x) for x in s]), lat)
    return c


LINK_IDS = {}


def link_id(link):
    return LINK_IDS.setdefault(link, len(LINK_IDS))


def future_path(vehicle, route_links, net, horizon=60.0):
    """Points (K,2) at ~1 m spacing, headings (K,) and link ids (K,) of the next `horizon` metres along the route
    lanes. Current lateral offset decays to the lane centre over 10 m."""
    lane = vehicle.lane
    long, lat = lane.local_coordinates(vehicle.position)
    idx = route_links.index(lane.index[:2]) if lane.index[:2] in route_links else None
    P, H, L, todo, first = [], [], [], horizon, True
    while todo > 0:
        s, p, h, ld = lane_cache(lane)
        i0 = int(np.searchsorted(s, max(long, 0.0))) if first else 0
        i1 = min(len(s), i0 + int(todo) + 1)
        seg = p[i0:i1]
        if first:
            decay = np.clip(1 - (s[i0:i1] - long) / 10.0, 0, 1)[:, None]
            seg = seg + lat * decay * ld[i0:i1]
        P.append(seg)
        H.append(h[i0:i1])
        L.append(np.full(i1 - i0, link_id(lane.index[:2])))
        todo -= i1 - i0
        first = False
        if idx is None or idx + 1 >= len(route_links):
            break
        idx += 1
        end = p[-1]
        lane = min(net.graph[route_links[idx][0]][route_links[idx][1]], key=lambda c: np.linalg.norm(
            lane_cache(c)[1][0] - end))
    P, H, L = np.concatenate(P), np.concatenate(H), np.concatenate(L)
    if len(P) == 0:
        return np.asarray([vehicle.position], float), np.asarray([vehicle.heading_theta], float), np.zeros(1, int)
    return P, H, L


def predicted_discs(path, hds, speed, length, width):
    """Disc centres (T, 3, 2) and radius for constant-speed motion along path."""
    s = np.clip(speed * T_GRID, 0, len(path) - 1)
    i0 = np.floor(s).astype(int)
    i1 = np.minimum(i0 + 1, len(path) - 1)
    f = (s - i0)[:, None]
    c = path[i0] * (1 - f) + path[i1] * f
    h = hds[i0]
    u = np.stack([np.cos(h), np.sin(h)], 1)
    offs = np.array([-length / 3, 0.0, length / 3])
    discs = c[:, None, :] + offs[None, :, None] * u[:, None, :]
    r = np.hypot(length / 6, width / 2)
    return discs, r


def pairwise_ttc(states):
    """states: dict id -> dict(pos, discs, r, layer). Returns dict (i,j) -> TTC (only finite, i<j)."""
    ids = sorted(states)
    out = {}
    for a in range(len(ids)):
        si = states[ids[a]]
        for b in range(a + 1, len(ids)):
            sj = states[ids[b]]
            if si["layer"] != sj["layer"] or np.linalg.norm(si["pos"] - sj["pos"]) > PAIR_RANGE:
                continue
            d = np.linalg.norm(si["discs"][:, :, None, :] - sj["discs"][:, None, :, :], axis=-1)  # (T,3,3)
            hit = (d < si["r"] + sj["r"]).any(axis=(1, 2))
            if hit.any():
                out[(ids[a], ids[b])] = float(T_GRID[np.argmax(hit)])
    return out


def ttc_term(ttc):
    return max(0.0, 1.0 - ttc / TTC_MAX)
