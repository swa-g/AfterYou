"""Fixed-time traffic signals on connector lanes of signalized junctions (NEMA-style, protected lefts at bays)."""
import math

from metadrive.component.traffic_light.base_traffic_light import BaseTrafficLight
from metadrive.manager.base_manager import BaseManager

GREEN, YELLOW, RED = "G", "Y", "R"
T_LEFT, T_THROUGH, T_YELLOW, T_ALLRED = 12.0, 22.0, 3.5, 2.0  # ITE change interval at 50 km/h: yellow
# 1 + v/(2a) = 3.3 s; all-red (W + L)/v ~ 2.7 s for these junctions, capped at the common 2 s practice


def phase_plan(junction, links, left_hand=False):
    """List of phases; each phase is a list of connector links (in_node, out_node) that get green."""
    axes = {}
    for arm in junction.arms.values():
        if arm["in_link"] is None:
            continue
        axis = round((arm["bearing"] % math.pi) / (math.pi / 2)) % 2  # 0: E-W, 1: N-S
        axes.setdefault(axis, []).append(arm)
    phases = []
    for axis in sorted(axes):
        arms = axes[axis]
        lefts, rest = [], []
        for arm in arms:
            frm = arm["in_link"][1]
            for (f, t), lanes in links.items():
                if f == frm and lanes[0].kind == "connector":
                    protected = lanes[0].move == ("right" if left_hand else "left") and arm["bay"]  # turn across traffic
                    (lefts if protected else rest).append((f, t))
        if lefts:
            phases.append((T_LEFT, lefts))
        phases.append((T_THROUGH, rest))
    return phases


class SignalManager(BaseManager):
    PRIORITY = 2

    def __init__(self, builder):
        super().__init__()
        self.plans = {j.name: phase_plan(j, builder.links, builder.left_hand) for j in builder.junctions.values() if j.control == "signal"}
        self.lights = {}  # connector link -> [lights]
        self.state = {}  # connector link -> G/Y/R
        self.offsets = {}

    def reset(self):
        self.lights, self.state = {}, {}
        net = self.engine.current_map.road_network
        for name, phases in self.plans.items():
            cycle = sum(d + T_YELLOW + T_ALLRED for d, _ in phases)
            self.offsets[name] = self.np_random.uniform(0, cycle)  # no timing pattern leaks across episodes
            for _, links in phases:
                for link in links:
                    self.lights[link] = [self.spawn_object(BaseTrafficLight, lane=lane, position=lane.position(0.5, 0),
                                                           show_model=False) for lane in net.graph[link[0]][link[1]]]
        self._update()

    def after_step(self, *args, **kwargs):
        self._update()
        return {}

    def _update(self):
        t = self.engine.episode_step * self.engine.global_config["physics_world_step_size"] * \
            self.engine.global_config["decision_repeat"]
        for name, phases in self.plans.items():
            cycle = sum(d + T_YELLOW + T_ALLRED for d, _ in phases)
            tc = (t + self.offsets[name]) % cycle
            for dur, links in phases:
                span = dur + T_YELLOW + T_ALLRED
                if 0 <= tc < dur:
                    s = GREEN
                elif dur <= tc < dur + T_YELLOW:
                    s = YELLOW
                else:
                    s = RED
                tc -= span
                for link in links:
                    if self.state.get(link) == s:
                        continue
                    self.state[link] = s
                    for light in self.lights[link]:
                        {GREEN: light.set_green, YELLOW: light.set_yellow, RED: light.set_red}[s]()
