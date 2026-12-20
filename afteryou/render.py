"""Top-down video of a fleet driving: the scene's real lanes and kerbs, one colour per car, a red ring at contact."""
import math

import numpy as np

SS = 2  # supersampling
GROUND, ROAD, LINE, KERB = (236, 238, 232), (84, 89, 96), (215, 218, 222), (170, 174, 170)
CARS = [(86, 180, 233), (230, 159, 0), (0, 158, 115), (240, 228, 66), (204, 121, 167), (255, 255, 255), (0, 114, 178),
        (213, 94, 0)]
# scene: (metres shown left to right, output width, output height)
VIEW = {"cross": (96, 720, 720), "site_t": (96, 720, 720), "roundabout": (110, 720, 720), "merge": (190, 1280, 480),
        "school_street": (328, 1280, 320), "site_diamond": (330, 1280, 960)}
CENTRE = {"merge": (-60.0, -30.0)}


class Painter:
    def __init__(self, scene):
        from PIL import Image, ImageDraw
        from shapely.geometry import LineString, Polygon
        from shapely.ops import unary_union

        from afteryou.city import export_map
        from afteryou.env import get_builder
        self.Image, self.Draw = Image, ImageDraw
        b = get_builder(scene, False)
        m = export_map(b, signals=False)
        if "@" in scene:  # a district of the city: the streets where trips start
            p = np.concatenate([np.asarray(b.links[k][0].pts) for k in b.spawn_links])
            span, self.w, self.h = float((p.max(0) - p.min(0)).max() + 30), 960, 960
        else:
            p = np.concatenate([np.asarray(x["pts"]) for x in m["lanes"]])
            span, self.w, self.h = VIEW[scene]
        self.c = (p.min(0) + p.max(0)) / 2
        if scene in ("cross", "site_t", "roundabout"):
            self.c = np.asarray(m["junctions"][0]["center"], float)
        self.c = np.asarray(CENTRE.get(scene, self.c), float)
        self.s = self.w * SS / span
        self.base = Image.new("RGB", (self.w * SS, self.h * SS), GROUND)
        d = ImageDraw.Draw(self.base)
        for layer in (0, 1):  # ground, then bridges
            parts = [LineString(x["pts"]).buffer(x["w"] / 2 + 0.2, cap_style=2) for x in m["lanes"] if x["layer"] == layer]
            if layer == 0:
                parts += [Polygon(j["outline"]).buffer(0) for j in m["junctions"] if j["outline"]]
            if parts:
                road = unary_union(parts).buffer(0.4).buffer(-0.4)
                self.fill(d, road.buffer(0.5), KERB)
                self.fill(d, road, ROAD)
        for x in m["islands"]:
            d.polygon([self.xy(q) for q in x], fill=KERB)
        for x in m["lanes"]:  # lane borders on the approaches, not inside junctions
            if x["kind"] in ("road", "ramp"):
                p = np.asarray(x["pts"])
                t = np.gradient(p, axis=0)
                n = np.c_[-t[:, 1], t[:, 0]] / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
                d.line([self.xy(q) for q in p + n * x["w"] / 2], fill=LINE, width=SS)

    def xy(self, q):
        return (self.w * SS / 2 + (q[0] - self.c[0]) * self.s, self.h * SS / 2 - (q[1] - self.c[1]) * self.s)

    def fill(self, d, shape, col):
        for g in getattr(shape, "geoms", [shape]):
            d.polygon([self.xy(q) for q in g.exterior.coords], fill=col)
        for g in getattr(shape, "geoms", [shape]):
            for hole in g.interiors:
                d.polygon([self.xy(q) for q in hole.coords], fill=GROUND)

    def frame(self, env):
        im = self.base.copy()
        d = self.Draw.Draw(im)
        for vid, v in env.agents.items():
            k, (x, y), h = env.slot_of.get(vid, 0), v.position, v.heading_theta
            c, s = math.cos(h), math.sin(h)
            box = lambda a, b, w: [self.xy((x + c * i - s * j, y + s * i + c * j)) for i, j in  # noqa: E731
                                   ((a, w), (b, w), (b, -w), (a, -w))]
            d.polygon(box(-2.26, 2.26, 0.93), fill=CARS[k % len(CARS)], outline=(30, 32, 36))
            d.polygon(box(0.35, 1.05, 0.75), fill=(50, 58, 70))
            if env.cost.get(vid, {}).get("collision", 0) > 0:
                (u, w), r = self.xy((x, y)), 4.5 * self.s
                d.ellipse([u - r, w - r, u + r, w + r], outline=(220, 40, 40), width=2 * SS)
        return np.asarray(im.resize((self.w, self.h), self.Image.LANCZOS))


def record(folder, scene, path, cars=None, seed=9001, seconds=40, speed=2):
    """Drive the fleet in `folder` for some seconds and save an .mp4 or .gif."""
    import imageio.v2 as imageio

    from afteryou.evaluate import rollout
    from afteryou.models import SCENES, load_fleet
    cfg, w = load_fleet(folder)
    sc, n = SCENES[scene]
    painter, k = Painter(sc), [0]
    with imageio.get_writer(path, fps=10 * speed) as out:
        def grab(env):
            k[0] += 1
            out.append_data(painter.frame(env))
        rollout(cfg, w, sc, cars or n, seed, on_frame=grab, max_steps=int(seconds * 10))
    return path
