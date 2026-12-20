"""CityEnv: MultiAgentMetaDrive on our city/unit scenes with symmetric safety cost and persistent fleet slots.

Reward = efficiency only (progress, speed, arrival, failure); collision penalty is 0.
Cost  = collision (per contact pair) + w_ttc * sum_j (1 - TTC_ij/1.5) + w_pet * PET term, identical for both agents.
"""
import copy
import heapq
import math
from collections import deque
from dataclasses import replace

import numpy as np

from panda3d.core import BitMask32

from metadrive.component.road_network import Road
from metadrive.constants import CollisionGroup, MetaDriveType, TerminationState
from metadrive.envs.marl_envs.multi_agent_metadrive import MultiAgentMetaDrive
from metadrive.manager.spawn_manager import SpawnManager
from metadrive.engine.engine_utils import get_engine
from metadrive.utils import Config
from metadrive.utils.pg.utils import rect_region_detection

import afteryou.vehicle  # noqa: F401  registers the calibrated 'afteryou_sedan'
from afteryou.city import CityMapManager, heading_at, outlines, point_in_poly, wrap
from afteryou.events import EventTracker
from afteryou.obs import ConventionObservation
from afteryou.safety import ContactLog, future_path, link_id, pairwise_ttc, predicted_discs, ttc_term
from afteryou.scenes import DISTRICTS, SCENES
from afteryou.signals import SignalManager

BRIDGE_GROUP = 12  # Bullet collision group for vehicles on layer-1 (overpass) lanes
DT = 0.1
_BUILDERS = {}


def get_builder(scene, signals=True):
    """signals=False: the same roads with every junction unsignalised (lights off), so right of way at the designed
    signal locations is negotiated like everywhere else. 'city@sw': the whole city map with trips that start and end
    in one district (scenes.DISTRICTS; traffic curriculum stage B2)."""
    key = (scene, bool(signals))
    if key not in _BUILDERS:
        base, _, region = scene.partition("@")
        if region:
            b = copy.copy(get_builder(base, signals))
            x0, y0, x1, y1 = DISTRICTS[region]
            inside = lambda q: x0 <= q[0] <= x1 and y0 <= q[1] <= y1  # noqa: E731
            mid = {k: np.asarray(ls[0].pts).mean(0) for k, ls in b.links.items()}
            end = {t: np.asarray(ls[0].pts[-1]) for (f, t), ls in b.links.items()}
            b.spawn_links = [k for k in b.spawn_links if inside(mid[k])]
            b.sink_nodes = [n for n in b.sink_nodes if inside(end[n])]
            b.spawn_lanes = {k: v for k, v in b.spawn_lanes.items() if k in b.spawn_links}
        else:
            b = SCENES[scene]() if signals else copy.copy(get_builder(scene, True))
        if not signals and not region:
            b.junctions = {k: replace(j, control="none") for k, j in b.junctions.items()}
            b._outlines = None
        _BUILDERS[key] = b
    return _BUILDERS[key]


AFTERYOU_CONFIG = dict(
    scene="cross",
    signals=True,  # False: traffic lights off (every junction negotiated); the city's training configuration
    obs_preset="O-full",
    num_agents=8,
    horizon=1000,
    delay_done=10,
    agent_observation=ConventionObservation,
    vehicle_config=dict(lidar=dict(num_lasers=72, distance=50, num_others=0, gaussian_noise=0.002, dropout_prob=0.01),
                        vehicle_model="afteryou_sedan", navigation_module=afteryou.vehicle.CityNavigation),
    # realism
    actuation_delay=1,  # control steps (100 ms) between command and actuation (drive-by-wire latency)
    steer_rate=0.143,  # max change of normalised steering per step = 40 deg/s at the road wheel
    pedal_rate=0.2,  # max change of throttle/brake per step (full brake -> full throttle in 1 s)
    dyn_jitter=0.10,  # per-car +-10% engine and brake force (fleet heterogeneity)
    obs_noise=dict(pos=0.3, vel=0.3, eta=0.2, dist=0.5),  # perception/V2X noise on other-agent features (m, m/s, s, m)
    map_config=dict(exit_length=200, lane_num=1),  # only satisfies the stock SpawnManager briefly built first
    # reward (efficiency only)
    progress_w=1.0, success_reward=10.0, fail_penalty=10.0,
    lane_w=1.0,  # per metre of lateral distance gained toward a lane that continues along the route (potential-based)
    edge_clear=0.6,  # m of body clearance to the carriageway edge for full progress credit (edge_factor); 0 = off
    overspeed_w=1.0,  # per step, x (excess / limit): 70 km/h in a 30 zone nets -0.5/step, 10 % over about -0.1
    time_w=0.05,  # per step: time is lost while stopped too (red lights, queues); standing still is no longer free.
    # Without it, fleets froze in a 'never move' optimum (reward ~0, most trips ended by the 30 s idle limit).
    crash_vehicle_penalty=0.0, crash_object_penalty=0.0, out_of_road_penalty=10.0,
    # symmetric safety cost
    collision_cost=1.0, ttc_w=0.1, pet_w=0.5,
    road_departure_cost=1.0,  # leaving the road (off the pavement, kerb strike at speed, 3 s wrong-way) is a crash with
    # the roadside: same cost as a collision. Without it, ending one's own trip early was a way to escape the per-step
    # cost constraint (pilot v3: tight budgets drove lambda to its cap and cars learned to leave the road).
    crash_vehicle_cost=0.0, crash_object_cost=0.0, out_of_road_cost=0.0,  # stock costs off; ours in cost_function
    # routes
    route_len=(80.0, 1200.0),
    wrong_route_steps=5,  # steps off the planned route before navigation re-plans (missed turn)
    # recoverable infractions: penalised and the trip continues, as in real driving (CARLA leaderboard style)
    offside_w=0.5, offside_steps=30,  # per step with the car centre off its carriageway (or driving along the
    # parking lane above kerb_kmh); terminal after 3 s off the carriageway
    kerb_w=0.5, kerb_kmh=15.0,  # kerb contact: penalised per step below 15 km/h, terminal (loss of control) above
    red_w=5.0,  # once per red-light entry
    reroute_w=1.0,  # once per missed turn (re-plan to the same destination, like a navigation system)
    idle_limit=300,
    on_continuous_line_done=False,  # line contact is tolerated; leaving the road is checked in _is_out_of_road  # steps stopped (<0.5 m/s) before truncation, recycles slots of stalled agents
)


def edge_factor(clear, edge_clear=0.6):
    """Progress multiplier for keeping clear of the carriageway edges (kerb, edge line, centre line): 1 with at least
    edge_clear of body clearance, falling linearly to 0 when touching (edge_clear <= 0: off). Unlike lane centring, it does not tax lane
    changes inside a multi-lane road (centring cost ~50 progress per lane change at 100 km/h, against +3.5 from lane
    guidance, and the driving school stopped taking exits: 88 % without it, 45-55 % with it)."""
    return 1.0 if edge_clear <= 0 else float(np.clip(clear / edge_clear, 0.0, 1.0))


PREVIEW_M, COMFORT_DECEL = 150.0, 2.5  # look-ahead (m); braking a driver plans for a curve (m/s^2)


def road_preview(hds, lims=None):
    """What a driver sees of the road ahead (route headings at ~1 m spacing, next PREVIEW_M; posted limits there in
    km/h): heading change over the next 15 m and 40 m (/ 90 deg), and the safe speed now (/120 km/h): the highest speed
    from which the car can still brake at COMFORT_DECEL to the advisory speed (0.35 g side friction) of every curve
    point ahead and to every posted limit ahead (speed-limit signs). With only the
    sharpest curve within 40 m, a highway exit ramp showed up 1.4 s ahead at 100 km/h and cars left it at 95 km/h.
    MetaDrive's own curvature features are zero on non-circular lanes."""
    h = np.unwrap(np.asarray(hds, float))
    if len(h) < 2:
        return np.array([0.0, 0.0, 1.0], np.float32)
    dh = lambda d: (h[min(d, len(h) - 1)] - h[0]) / (math.pi / 2)  # noqa: E731
    v = 120.0 / 3.6
    if lims is not None and len(lims):
        d = np.arange(len(lims), dtype=float)
        v = min(v, float(np.sqrt((np.asarray(lims, float) / 3.6) ** 2 + 2 * COMFORT_DECEL * d).min()))
    if len(h) > 3:
        kappa = np.abs(h[3:] - h[:-3]) / 3.0  # rad/m around point i + 1.5
        d = np.arange(len(kappa)) + 1.5
        bend = kappa > 1e-4
        if bend.any():
            v_adv2 = 0.35 * 9.81 / kappa[bend]
            v = min(v, float(np.sqrt(v_adv2 + 2 * COMFORT_DECEL * d[bend]).min()))
    return np.clip(np.array([dh(15), dh(40), v * 3.6 / 120.0], np.float32), -1, 1)


def _graph(builder):
    g = {}
    for (f, t), lanes in builder.links.items():
        g.setdefault(f, {})[t] = float(np.sum(np.linalg.norm(np.diff(lanes[0].pts, axis=0), axis=1)))
    return g


def _dijkstra(g, src):
    dist, prev, pq = {src: 0.0}, {}, [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in g.get(u, {}).items():
            if d + w < dist.get(v, math.inf):
                dist[v], prev[v] = d + w, u
                heapq.heappush(pq, (d + w, v))
    return dist, prev


class CitySpawnManager(SpawnManager):
    """Spawn slots on every lane of the scene's spawn links; destinations = sinks reached via >=1 conflict site."""

    def __init__(self, builder):
        self.builder = builder
        super().__init__()
        g = _graph(builder)
        lo, hi = self.engine.global_config["route_len"]
        has_sites = any(j.kind != "boundary" for j in builder.junctions.values())  # driving-school scenes have none
        self.dests = {}
        for f, t in builder.spawn_links:
            dist, prev = _dijkstra(g, t)
            ok, near = [], []
            for sink in builder.sink_nodes:
                if sink not in dist or dist[sink] + g[f][t] < lo:
                    continue
                node, sites = sink, 0
                while True:  # walk back to the source (inclusive) counting junctions actually crossed: the sink's own
                    # junction is not crossed (the trip parks on the block before it), so a trip ending on its own
                    # spawn block has 0 sites and is excluded (it used to 'arrive' at once without driving)
                    j = builder.junctions.get(node.split(":")[0])
                    sites += bool(node != sink and node.endswith(":i") and j is not None and j.kind != "boundary")
                    if node not in prev:
                        break
                    node = prev[node]
                if sites or not has_sites:
                    (ok if dist[sink] + g[f][t] <= hi else near).append((dist[sink], sink))
            if not ok:  # e.g. highway entries: take the nearest destinations that still cross a conflict site
                ok = sorted(near)[:3]
            assert ok, f"no destination for spawn link {(f, t)}"
            ok = [s_ for _, s_ in ok]
            self.dests[(f, t)] = ok

    def _auto_fill_spawn_roads_randomly(self, spawn_roads):
        agent_configs, safe = [], []
        same_street = not any(j.kind != "boundary" for j in self.builder.junctions.values())  # driving school
        for f, t in self.builder.spawn_links:
            lanes = self.builder.links[(f, t)]
            for li in self.builder.spawn_lanes.get((f, t), range(len(lanes))):
                length = np.linalg.norm(lanes[li].pts[-1] - lanes[li].pts[0])  # parking lanes end before junctions
                if lanes[li].kind == "parking":  # kerb spots along the block, clear of both junctions
                    longs = np.arange(10.0, length - 10.0, self.RESPAWN_REGION_LONGITUDE)
                    if same_street:  # the trip parks >= 40 m further along this lane: leave room to pull in (slots
                        longs = longs[longs <= length - 70.0]  # near the end made 17 % of A1 trips impossible)
                else:  # map-edge entry: first slots of the travel lane
                    longs = self.RESPAWN_REGION_LONGITUDE * (np.arange(int(min(5, (length - 6) // 8))) + 0.5)
                for j, lon in enumerate(longs):
                    cfg = Config(dict(identifier=f"{f}|{t}|{li}|{j}", config=dict(
                        spawn_lane_index=(f, t, li), spawn_longitude=float(lon), spawn_lateral=0)),
                        unchangeable=True)
                    agent_configs.append(cfg)
                    safe.append(Config(cfg.get_dict()))  # respawn anywhere free on spawn links
        return agent_configs, safe

    def get_available_respawn_places(self, map, randomize=False):
        """A slot is free only if no vehicle is in its own box. MetaDrive tests every slot at 4 m along the lane
        whatever its spawn_longitude, so slots further along were 'free' with a car standing on them: respawns were
        dropped onto parked or stopped cars (54 of 55 crashes in a test were at spawn, at standstill).
        Travel-lane entries also need the 16 m behind the slot clear, so no car is dropped in front of a moving one."""
        engine, ret = get_engine(), {}
        for bid, bp in self.safe_spawn_places.items():
            if bid in self.spawn_places_used:
                continue
            if not bp.get("spawn_point_position", False):
                c = bp["config"]
                lane = map.road_network.get_lane(c["spawn_lane_index"])
                s, back = c["spawn_longitude"], 0.0 if getattr(lane, "kind", "") == "parking" else 16.0
                centre = lane.position(s - back / 2, c.get("spawn_lateral", 0.0))
                bp.force_update(dict(spawn_point_position=(centre[0], centre[1]), spawn_box_length=self.RESPAWN_REGION_LONGITUDE + back,
                                     spawn_point_heading=np.rad2deg(lane.heading_theta_at(max(s - back / 2, 0.0)))))
            hit = rect_region_detection(engine, bp["spawn_point_position"], bp["spawn_point_heading"],
                                        bp["spawn_box_length"], self.RESPAWN_REGION_LATERAL, CollisionGroup.Vehicle)
            if not hit.hasHit() or hit.node.getName() != MetaDriveType.VEHICLE:
                ret[bid] = copy.deepcopy(bp).get_dict()
                self.spawn_places_used.append(bid)
        return ret

    def update_destination_for(self, agent_id, vehicle_config):
        link = tuple(vehicle_config["spawn_lane_index"][:2])
        vehicle_config["destination"] = self.np_random.choice(self.dests[link])
        return vehicle_config


class CityEnv(MultiAgentMetaDrive):
    @classmethod
    def default_config(cls):
        return MultiAgentMetaDrive.default_config().update(AFTERYOU_CONFIG, allow_add_new_key=True)

    def _post_process_config(self, config):
        b = get_builder(config["scene"], config["signals"])
        config["spawn_roads"] = [Road(*k) for k in b.spawn_links]
        if config["scene"].startswith("city") and tuple(config["route_len"]) == AFTERYOU_CONFIG["route_len"]:
            config["route_len"] = (100.0, 450.0)  # city: short trips crossing 1-2 conflict sites
        return super()._post_process_config(config)

    # ---------------------------------------------------------------- engine
    def setup_engine(self):
        super().setup_engine()
        self.builder = get_builder(self.config["scene"], self.config["signals"])
        self.engine.update_manager("map_manager", CityMapManager(self.builder))
        # The city map stays attached between episodes (CityMapManager.before_reset), so MetaDrive's pre-reset check
        # that the physics world and scene graph are empty must skip the map; every other check still runs.
        eng, full_check = self.engine, self.engine._object_clean_check

        def clean_check():
            if eng.managers["map_manager"].current_map is None:
                return full_check()
            from metadrive.component.static_object.traffic_object import TrafficObject
            from metadrive.component.vehicle.base_vehicle import BaseVehicle
            assert all(len(m.spawned_objects) == 0 for m in eng._managers.values())
            assert not eng.get_objects(filter=lambda o: isinstance(o, (BaseVehicle, TrafficObject)))
        self.engine._object_clean_check = clean_check
        self.engine.update_manager("spawn_manager", CitySpawnManager(self.builder))
        if any(j.control == "signal" for j in self.builder.junctions.values()):
            self.engine.register_manager("signal_manager", SignalManager(self.builder))
        self.contacts = ContactLog(self.engine)
        w = self.engine.physics_world.dynamic_world
        veh = int(math.log2(CollisionGroup.Vehicle.getWord()))
        for g in range(32):
            w.setGroupCollisionFlag(BRIDGE_GROUP, g, w.getGroupCollisionFlag(veh, g))
        w.setGroupCollisionFlag(BRIDGE_GROUP, veh, False)
        w.setGroupCollisionFlag(BRIDGE_GROUP, BRIDGE_GROUP, True)
        # nor bump into the kerbs of the street below (the overpass has no kerb bodies of its own: city.py); kerb
        # *detection* ignores them too (_kerb). Before both, every car crossing the overpass ended off-road there
        w.setGroupCollisionFlag(BRIDGE_GROUP, int(math.log2(CollisionGroup.Sidewalk.getWord())), False)
        self.events = EventTracker(np.random.default_rng(self.config["start_seed"]))
        self._routes = {}
        # If every car finishes in the same step (e.g. a stalled fleet hitting the idle limit together), all of them
        # sit out delay_done and MetaDrive asserts on an empty fleet. Step an empty world instead: the episode then
        # ends (all done) and the trainer resets it.
        am = self.engine.agent_manager
        each = am.for_each_active_agents
        am.for_each_active_agents = lambda func, *a, **k: each(func, *a, **k) if am.active_agents else {}

    # ---------------------------------------------------------------- fleet slots
    def reset(self, *args, **kwargs):
        self.slot_of, self.free_slots = {}, deque()
        self.odo, self.wrong, self.cost, self.idle, self.red_prev = {}, {}, {}, {}, {}
        self.route_s, self.left, self.left_prev = {}, {}, {}  # route position; remaining distance to the destination
        self.guide, self.glat_prev = {}, {}  # lane guidance (GPS 'keep right'), see _route; last offset (m)
        self.left_kerb = {}  # vid -> has driven in a travel lane this life (parking counts only after pulling out)
        self.contacts.pairs.clear() if hasattr(self, "contacts") else None
        self._pending, self._applied = {}, {}
        for attempt in range(10):
            try:
                o, i = super().reset(*args, **kwargs)
                break
            except AssertionError:  # a spawn navigation cannot place even off the seam (CityNavigation): draw a new
                if attempt == 9:  # set of spawns; once in ~10^4 district resets it killed a 51-minute job
                    raise
                am = self.engine.agent_manager  # MetaDrive removed the dying vehicles but clears its list only later
                am._dying_objects = {k: v for k, v in am._dying_objects.items() if k in am._object_to_agent}
        for v in self.agents.values():
            self._jitter(v)
        self.slot_of = {vid: k for k, vid in enumerate(sorted(o, key=lambda s: int(s[5:])))}
        for vid in i:
            i[vid]["slot"] = self.slot_of[vid]
        return o, i

    def step(self, actions):
        """Every returned agent carries info['slot']. A slot may hold a terminal transition (old life) and the first
        obs of a new life in the same step (respawn after success is immediate) - like vec-env auto-reset."""
        o, r, tm, tc, i = super().step(self._actuate(actions))
        for vid in list(self.slot_of):
            if vid in o:
                i[vid]["slot"] = self.slot_of[vid]
                if tm.get(vid) or tc.get(vid):
                    self.free_slots.append(self.slot_of.pop(vid))
        for vid in o:
            if "slot" not in i[vid]:
                self.slot_of[vid] = s = self.free_slots.popleft()
                i[vid]["slot"], i[vid]["new_life"] = s, True
                if vid in self.agents:
                    self._jitter(self.agents[vid])
        return o, r, tm, tc, i

    def route_polyline(self, vid, step=4.0):
        """Planned route of a car (spawn A -> destination B) as an xy polyline, for visualisation."""
        v = self.agents.get(vid)
        if v is None:
            return None
        net = self.current_map.road_network
        pts = []
        for f, t in self._route(v.navigation.checkpoints)["links"]:
            lanes = net.graph[f][t]
            lane = lanes[min(len(lanes) - 1, len(lanes) // 2)]
            for x in np.arange(0.0, lane.length, step):
                p = lane.position(x, 0)
                pts.append([round(float(p[0]), 1), round(float(p[1]), 1)])
        end = lane.position(lane.length, 0) if pts else None
        if end is not None:
            pts.append([round(float(end[0]), 1), round(float(end[1]), 1)])
        return pts

    # ---------------------------------------------------------------- realism: actuation + fleet heterogeneity
    def _actuate(self, actions):
        """Commands reach the actuators after `actuation_delay` steps and are rate-limited (steering, pedals)."""
        rate = np.array([self.config["steer_rate"], self.config["pedal_rate"]])
        out = {}
        for vid, a in actions.items():
            q = self._pending.setdefault(vid, deque([np.zeros(2)] * self.config["actuation_delay"]))
            q.append(np.clip(np.asarray(a, float), -1, 1))
            target = q.popleft()
            cur = self._applied.get(vid, np.zeros(2))
            cur = cur + np.clip(target - cur, -rate, rate)
            self._applied[vid] = out[vid] = cur
        return out

    def _jitter(self, v):
        j = self.config["dyn_jitter"]
        if j > 0:
            rng = self.engine.np_random if hasattr(self.engine, "np_random") else np.random
            v.config.update(dict(max_engine_force=1055 * rng.uniform(1 - j, 1 + j),
                                 max_brake_force=45 * rng.uniform(1 - j, 1 + j)), allow_add_new_key=True)

    # ---------------------------------------------------------------- per-step context (paths, TTC, events, costs)
    def _route(self, cp):
        key = tuple(cp)
        if key not in self._routes:
            net = self.current_map.road_network
            links = list(zip(cp[:-1], cp[1:]))
            lens = [net.graph[f][t][0].length for f, t in links]
            cum = np.concatenate([[0.0], np.cumsum(lens)])
            sites = []
            for k, (f, t) in enumerate(links):
                parts = t.split(":")
                j = self.builder.junctions.get(parts[0])
                if j is None or j.kind == "boundary" or parts[-1] != "i" or k + 1 >= len(links):
                    continue
                exit_k = next((m for m in range(k + 1, len(links)) if net.graph[links[m][0]][links[m][1]][0].kind
                               in ("road", "ramp")), None)
                move = None
                if exit_k is not None:
                    h_in = net.graph[f][t][0].heading_theta_at(net.graph[f][t][0].length)
                    h_out = net.graph[links[exit_k][0]][links[exit_k][1]][0].heading_theta_at(0)
                    turn = wrap(h_out - h_in)  # CCW (+) = left turn
                    move = "straight" if abs(turn) < math.radians(30) else ("left" if turn > 0 else "right")
                in_lane = net.graph[f][t][0]
                sites.append(dict(s=cum[k + 1], s_exit=cum[exit_k] if exit_k else cum[-1], j=j, move=move,
                                  conn=links[k + 1], h_in=in_lane.heading_theta_at(in_lane.length),
                                  road_w=sum(l.width for l in net.graph[f][t])))
            # Lane guidance (GPS "keep right for the exit"): per link, the lanes that continue along the route without
            # a lane change at a link boundary, walking back from the destination. A lane addition (deceleration lane)
            # has no predecessor, so the nearest lane leads to it. Without this an exit trip looked like a straight one
            # until the last 160 m of deceleration lane, and the driving school learned to ignore exits.
            lanes_of = [net.graph[f][t] for f, t in links]
            valid = [set(range(len(lanes_of[-1])))]
            for k in range(len(links) - 2, -1, -1):
                starts = [np.asarray(lanes_of[k + 1][j].position(0, 0)) for j in valid[0]]
                gap = [np.inf if getattr(l, "kind", "road") == "parking" else
                       min(np.linalg.norm(np.asarray(l.position(l.length, 0)) - s) for s in starts) for l in lanes_of[k]]
                valid.insert(0, {i for i, g in enumerate(gap) if g < 1.0} or {int(np.argmin(gap))})
            lim = {link_id(l): float(getattr(net.graph[l[0]][l[1]][0], "speed_limit", 50.0) or 50.0) for l in links}
            self._routes[key] = dict(links=links, cum=cum, sites=sites, valid=valid, lim=lim)
        return self._routes[key]

    def _build_ctx(self):
        net = self.current_map.road_network
        sig = self.engine.managers.get("signal_manager")
        ctx, states = {}, {}
        for vid, v in self.agents.items():
            route = self._route(v.navigation.checkpoints)
            lane = v.lane
            layer = getattr(lane, "layer", 0)
            if getattr(v, "_afteryou_layer", 0) != layer:  # overpass: layers never collide physically
                v._body.setIntoCollideMask(CollisionGroup.Vehicle if layer == 0 else BitMask32.bit(BRIDGE_GROUP))
                v._afteryou_layer = layer
            path, hds, lids = future_path(v, route["links"], net)
            _, hp, lp = future_path(v, route["links"], net, horizon=PREVIEW_M)
            preview = road_preview(hp, [route["lim"].get(x, 120.0) for x in lp])
            discs, r = predicted_discs(path, hds, v.speed, v.top_down_length, v.top_down_width)
            self.odo[vid] = self.odo.get(vid, 0.0) + v.speed * DT
            li = lane.index[:2]
            if li in route["links"]:
                k = route["links"].index(li)  # along the link's reference lane (parking lanes start later)
                ref = net.graph[li[0]][li[1]][0]
                self.route_s[vid] = route["cum"][k] + ref.local_coordinates(v.position)[0]
                self.left[vid] = max(0.0, self._dest_zone(v, route) - self.route_s[vid])
                self.guide[vid] = self._guidance(v, lane, route["valid"][k], net.graph[li[0]][li[1]],
                                                 ref.length - ref.local_coordinates(v.position)[0])
            s_now, dest_left = self.route_s.get(vid, 0.0), self.left.get(vid, 300.0)  # off the route: frozen
            site = next((st for st in route["sites"] if st["s_exit"] > s_now), None)
            dist = max(0.0, site["s"] - s_now) if site else 1e3
            signal = None
            if site and site["j"].control == "signal" and sig is not None:
                signal = sig.state.get(site["conn"])
            ctx[v.name] = dict(name=v.name, vid=vid, slot=self.slot_of.get(vid, -1), pos=np.asarray(v.position),
                               heading=v.heading_theta, vel=np.asarray(v.velocity), speed=v.speed, layer=layer,
                               path=path, links=lids, odo=self.odo[vid], length=v.top_down_length,
                               site=site["j"].name if site else None, site_kind=site["j"].kind if site else None,
                               control=site["j"].control if site else None, move=site["move"] if site else None,
                               signal=signal, site_dist=dist, site_eta=dist / max(v.speed, 0.5), ttc={},
                               approach_h=site["h_in"] if site else v.heading_theta,
                               road_w=site["road_w"] if site else None, on_ring=getattr(lane, "kind", "") == "ring",
                               lane=lane.index, long=lane.local_coordinates(v.position)[0],
                               cmd=self._pending[vid][-1] if vid in getattr(self, "_pending", {}) and
                               self._pending[vid] else np.zeros(2),
                               on_route=li in route["links"], preview=preview,
                               dest=np.array([min(dest_left, 300.0) / 300.0, float(dest_left <= 0.0)], np.float32),
                               guide=self.guide.get(vid, np.array([0.0, 1.0], np.float32)))
            states[v.name] = dict(pos=ctx[v.name]["pos"], discs=discs, r=r, layer=layer)
        ttc = pairwise_ttc(states)
        for (a, b), t in ttc.items():
            ctx[a]["ttc"][b] = ctx[b]["ttc"][a] = t
        self.engine.afteryou_ctx = ctx
        return ctx, ttc

    def _merge_defs(self):
        if not hasattr(self, "_mdefs"):
            g = self.current_map.road_network.graph
            self._mdefs = []
            for m in self.builder.merges:
                f, t = m["accel"]
                into = [(a, f) for a in g if f in g[a]]
                lanes = g[f][t]
                ramp = [k for k in into if len(g[k[0]][k[1]]) == 1 and len(lanes) > 1 and
                        getattr(g[k[0]][k[1]][0], "kind", "") == "ramp"]
                up = [k for k in into if k not in ramp]
                self._mdefs.append(dict(name=m["name"], accel=(f, t), n=len(lanes), ramp=ramp, up=up,
                                        L=lanes[0].length, Lup={k: g[k[0]][k[1]][0].length for k in into}))
        return self._mdefs

    def _get_reset_return(self, reset_info):
        self._build_ctx()
        return super()._get_reset_return(reset_info)

    def _get_step_return(self, actions, engine_info):
        ctx, ttc = self._build_ctx()
        name2vid = {c["name"]: c["vid"] for c in ctx.values()}
        cost = {vid: dict(collision=0.0, ttc=0.0, pet=0.0) for vid in self.agents}
        for a, b in self.contacts.pop():
            self.events.mark_collision(a, b)
            for n in (a, b):
                if n in name2vid:
                    cost[name2vid[n]]["collision"] += self.config["collision_cost"]
        for (a, b), t in ttc.items():
            for n in (a, b):
                cost[name2vid[n]]["ttc"] += self.config["ttc_w"] * ttc_term(t)
        pet = self.events.step(self.episode_step * DT, ctx, ttc)
        self.events.merge_step(self.episode_step * DT, ctx, self._merge_defs())
        for n, c in pet.items():
            if n in name2vid:
                cost[name2vid[n]]["pet"] += self.config["pet_w"] * c
        self.cost = cost
        for vid, v in self.agents.items():
            self.wrong[vid] = 0 if ctx[v.name]["on_route"] else self.wrong.get(vid, 0) + 1
            v._afteryou_rerouted = v._afteryou_noroute = False
            if self.wrong[vid] >= self.config["wrong_route_steps"]:
                v._afteryou_rerouted = self._reroute(v)
                v._afteryou_noroute = not v._afteryou_rerouted
                self.wrong[vid] = 0
            v._afteryou_offside = getattr(v, "_afteryou_offside", 0) + 1 if self._offside(v) else 0
            in_park = getattr(v.lane, "kind", "") == "parking"
            self.left_kerb[vid] = self.left_kerb.get(vid, False) or not in_park
            v._afteryou_parklane = in_park and v.speed_km_h > self.config["kerb_kmh"]  # driving along the parking lane
            red = bool(v.red_light)
            v._afteryou_red_new, self.red_prev[vid] = red and not self.red_prev.get(vid, False), red
        return super()._get_step_return(actions, engine_info)

    @staticmethod
    def _guidance(v, lane, ok, lanes, link_left):
        """(lateral offset to the nearest lane that continues along the route / 10 m, distance left on this link to
        get there / 1000 m); (0, 1) when the current lane already continues. Signed like lane lateral coordinates."""
        if len(lane.index) < 3 or lane.index[2] in ok:
            return np.array([0.0, 1.0], np.float32)
        lat = lambda j: lane.local_coordinates(lanes[j].position(lanes[j].local_coordinates(v.position)[0], 0))[1]  # noqa: E731
        d = lat(min(ok, key=lambda j: abs(lat(j))))
        return np.array([np.clip(d / 10.0, -1.0, 1.0), min(max(link_left, 0.0), 1000.0) / 1000.0], np.float32)

    def _dest_zone(self, v, route):
        """Route distance (m) at which the destination zone starts: for kerb destinations, 8 m into the parking lane of
        the last link (and >= 40 m beyond the spawn on a same-street trip); otherwise 5 m before the route end. Given to
        the driver as GPS-style 'distance to destination' (it otherwise only sees the next route nodes)."""
        last, cum = route["links"][-1], route["cum"]
        lanes = self.builder.links.get(last)
        park = next((g for g in lanes if g.kind == "parking"), None) if lanes else None
        if park is None:
            return float(cum[-1]) - 5.0
        a0, a1 = np.asarray(lanes[0].pts[0], float), np.asarray(lanes[0].pts[-1], float)
        off = float(np.dot(np.asarray(park.pts[0], float) - a0, (a1 - a0) / np.linalg.norm(a1 - a0)))
        zone = float(cum[-2]) + off + 8.0
        if tuple(v.config["spawn_lane_index"][:2]) == last:
            zone = max(zone, float(cum[-2]) + off + v.config["spawn_longitude"] + 40.0)
        return zone

    def _reroute(self, v):
        """Missed turn: re-plan from the current link to the same destination link (kept, so kerb arrival is
        unchanged). False if the destination is unreachable from here."""
        nav, net = v.navigation, self.current_map.road_network
        a, b = nav.checkpoints[-2], nav.checkpoints[-1]
        path = net.shortest_path(v.lane.index, a)
        if not path:
            return False
        net.shortest_path = lambda *_: path + [b]  # set_route() asks the network; answer with our plan once
        try:
            nav.set_route(v.lane.index, b)
        finally:
            del net.shortest_path
        return True

    def _is_out_of_road(self, v):
        """Terminal only for what ends a real trip: off the pavement, a kerb strike at speed, or 3 s on the wrong
        side. Brief excursions are penalised in reward_function and the driver can steer back."""
        off_pavement = not v.on_lane and not self._on_road_surface(v)
        return (off_pavement or (self._kerb(v) and v.speed_km_h > self.config["kerb_kmh"]) or
                getattr(v, "_afteryou_offside", 0) >= self.config["offside_steps"])

    @staticmethod
    def _kerb(v):
        """Kerb contact. MetaDrive finds it with an area test against every sidewalk body whatever the collision groups,
        so on the overpass it found the kerbs of the street below (the world is flat; the overpass has no kerbs of its
        own): it does not count on a layer-1 lane."""
        return bool(v.crash_sidewalk) and getattr(v.lane, "layer", 0) != 1

    def _on_road_surface(self, v, tol=1.0):
        """Off the ray-tested lane surfaces but still on the road: junction interior, paved centre gap, or within tol of
        some lane (seams between lane polygons: roundabout exit flares, bend wedges). Beyond 1 m from every lane edge
        the whole car is off the carriageway."""
        if self._in_junction_box(v.position) or self._in_paved_median(v):
            return True
        if not hasattr(self, "_all_lanes"):
            g = self.current_map.road_network.graph
            self._all_lanes = [l for a in g for b in g[a] for l in g[a][b]]
        p = np.asarray(v.position[:2], float)
        for l in self._all_lanes:
            s, r = l.local_coordinates(p)
            if abs(r) - l.width / 2 <= tol and -tol <= s <= l.length + tol:
                return True
        return False

    def _in_paved_median(self, v):
        """Between the two directions of a two-way street: the 0.3 m double-yellow strip (local) or the 3.5 m painted
        median (arterial) is asphalt but has no lane surface. Being there is wrong-side driving (offside), not leaving
        the road. Highways have a barrier there instead (excluded). Works for both traffic sides."""
        lane = v.lane
        if lane is None or getattr(lane, "kind", "") not in ("road", "parking") or (getattr(lane, "speed_limit", 0) or 0) >= 70:
            return False
        a, b = lane.index[:2]
        g = self.current_map.road_network.graph
        if not hasattr(self, "_medians"):
            self._medians = {}
        if (a, b) not in self._medians:  # (side sign, gap width) of the centre gap relative to the inner lane
            self._medians[(a, b)] = None
            parts = a.split(":")  # street links: "X:Y:o" -> ("Y:X:bay" ->) "Y:X:i"; reverse starts at "Y:X:o"
            if len(parts) == 3 and parts[2] in ("o", "bay"):
                x, y = parts[:2] if parts[2] == "o" else parts[1::-1]
                rev = g.get(f"{y}:{x}:o", {})
                if rev:
                    l0, r0 = g[a][b][0], next(iter(rev.values()))[0]
                    lat_r = l0.local_coordinates(r0.position(r0.length / 2, 0))[1]
                    self._medians[(a, b)] = (1.0 if lat_r > 0 else -1.0, abs(lat_r) - l0.width / 2 - r0.width / 2)
        if self._medians[(a, b)] is None:
            return False  # one-way road, ramp or highway: no paved centre gap
        sgn, gap = self._medians[(a, b)]
        l0 = g[a][b][0]
        long, lat = l0.local_coordinates(v.position)
        return 0 <= long <= l0.length and l0.width / 2 - 0.01 <= sgn * lat <= l0.width / 2 + gap + 0.2

    def _in_junction_box(self, pos):
        """The whole junction interior is paved, but lane surfaces only cover the turning paths, so MetaDrive's
        on_lane ray misses the gaps between them. Junction = its asphalt outline with curved kerb returns (the same
        geometry the viewer draws, city.junction_outline); roundabout = circulatory ring."""
        if not hasattr(self, "_boxes"):
            ol = outlines(self.builder)
            self._boxes = [(j.center, j.kind == "roundabout", j.radius, j.setback, ol.get(j.name, {}).get("outline"))
                           for j in self.builder.junctions.values() if j.kind != "boundary"]
        p = np.asarray(pos[:2], float)
        for c, ring, r, setback, poly in self._boxes:
            d = float(np.hypot(*(p - c)))
            if ring:
                if abs(d - r) <= 2.5 + 0.5:  # 5 m circulatory width + 0.5 m apron
                    return True
            elif d <= setback * 1.5 and point_in_poly(p, poly):
                return True
        return False

    def _offside(self, v):
        """Vehicle centre outside every same-direction lane of its road (oncoming lanes or verge). Junction
        interiors allow corner cutting on pavement."""
        if not v.on_lane:
            return self._in_paved_median(v)
        lane = v.lane
        lat = lane.local_coordinates(v.position)[1]
        tol = 1.5 if getattr(lane, "kind", "road") in ("connector", "ring") else 0.25
        if abs(lat) <= lane.width / 2 + tol:
            return False
        road = self.current_map.road_network.graph[lane.index[0]][lane.index[1]]
        return not any(abs(l.local_coordinates(v.position)[1]) <= l.width / 2 for l in road)

    # ---------------------------------------------------------------- reward / cost / done
    def reward_function(self, vid):
        v = self.agents[vid]
        nav = v.navigation
        left = self.left.get(vid)  # None until the car has been seen on its route (no progress before that)
        prev = self.left_prev.get(vid, left)
        if left is not None:
            self.left_prev[vid] = left
        lim = max(getattr(v.lane, "speed_limit", 50.0) or 50.0, 10.0)
        kmh = v.speed_km_h
        # Potential-based progress: credit = reduction of the remaining route distance to the destination zone. Over a
        # trip it sums to at most the route length, so driving past a kerb destination earns nothing and a detour is
        # charged when its longer re-plan appears. (Credit for distance driven made the reward positive while driving
        # on: with gamma 0.99 continuing was worth ~100 vs +10 for parking, so cars drove past their spot.)
        # Capped at the speed-limit distance: speeding never pays (with the over-limit penalty).
        # Keeping clear of the road edges (edge_factor; on roads and ramps, not in kerb parking lanes or junction
        # connectors). Without it, a street habit of driving 0.3-0.8 m right of centre clipped curve kerbs.
        dp = 0.0 if left is None or prev is None else min(prev - left, lim / 3.6 * DT)
        f = 1.0
        if dp > 0 and getattr(v.lane, "kind", "road") in ("road", "ramp"):
            f = edge_factor(min(v._dist_to_route_left_right()) - v.top_down_width / 2, self.config["edge_clear"])
        r = self.config["progress_w"] * dp * f  # gains only: a detour's charge (dp < 0) is never scaled
        # Same idea sideways: credit for closing the gap to a lane that continues along the route (GPS lane guidance,
        # capped at 10 m). Potential-based (Ng et al. 1999): it sums to a constant over a trip, so it only moves credit
        # forward in time. Without it, exits paid off 20+ s after the lane changes they need and the driving school
        # settled on never taking them (all exit trips missed, all straight trips arrived).
        glat = abs(float(self.guide.get(vid, (0.0, 1.0))[0])) * 10.0
        r += self.config["lane_w"] * (self.glat_prev.get(vid, glat) - glat)
        self.glat_prev[vid] = glat
        r -= self.config["overspeed_w"] * max(0.0, kmh - lim) / lim + self.config["time_w"]
        info = dict(step_reward=r, route_completion=nav.route_completion)
        if self._is_arrive_destination(v):
            r = self.config["success_reward"]
        elif self._is_out_of_road(v) or getattr(v, "_afteryou_noroute", False):
            r = -self.config["fail_penalty"]
        else:
            off = getattr(v, "_afteryou_offside", 0) > 0 or getattr(v, "_afteryou_parklane", False)
            kerb = self._kerb(v)
            red, rer = getattr(v, "_afteryou_red_new", False), getattr(v, "_afteryou_rerouted", False)
            r -= (self.config["offside_w"] * off + self.config["kerb_w"] * kerb + self.config["red_w"] * red +
                  self.config["reroute_w"] * rer)
            info.update(inf_offside=off, inf_kerb=kerb, inf_red=red, inf_reroute=rer)
        return r, info

    def cost_function(self, vid):
        c = self.cost.get(vid, dict(collision=0.0, ttc=0.0, pet=0.0))
        road = self.config["road_departure_cost"] * bool(self._is_out_of_road(self.agents[vid]))
        total = c["collision"] + c["ttc"] + c["pet"] + road
        return total, dict(cost=total, cost_collision=c["collision"], cost_ttc=c["ttc"], cost_pet=c["pet"], cost_road=road)

    def _is_arrive_destination(self, v):
        """Kerb destinations (link with a parking lane): arrive by pulling into the parking lane of the destination
        block (at least 8 m in). Other destinations: MetaDrive's end-of-route check."""
        cp = v.navigation.checkpoints
        last = (cp[-2], cp[-1]) if len(cp) >= 2 else None
        lanes = self.builder.links.get(last) if last else None
        if lanes and any(g.kind == "parking" for g in lanes):
            lane = v.lane
            vid = next((k for k, x in self.agents.items() if x is v), None)
            ok = (lane.index[:2] == last and getattr(lane, "kind", "") == "parking" and
                  lane.local_coordinates(v.position)[0] > 8.0 and self.left_kerb.get(vid, False))
            if ok and tuple(v.config["spawn_lane_index"][:2]) == last:  # same-street trip (driving school): park
                ok = lane.local_coordinates(v.position)[0] > v.config["spawn_longitude"] + 40.0  # >= 40 m further on
            return ok
        return super()._is_arrive_destination(v)

    def done_function(self, vid):
        done, info = super().done_function(vid)
        v = self.agents[vid]
        if info.get(TerminationState.OUT_OF_ROAD):
            info["out_cause"] = ("off_pavement" if not v.on_lane and not self._on_road_surface(v) else
                                 "kerb_fast" if self._kerb(v) else "offside")
        info["wrong_route"] = getattr(v, "_afteryou_noroute", False)  # missed turn with no way back to the destination
        if info["wrong_route"]:
            done = True
        self.idle[vid] = self.idle.get(vid, 0) + 1 if v.speed < 0.5 else 0
        if self.idle[vid] >= self.config["idle_limit"] and not done:
            done, info[TerminationState.MAX_STEP] = True, True  # truncation (bootstrapped), not failure
        return done, info
