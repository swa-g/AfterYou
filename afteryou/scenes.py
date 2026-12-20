"""Road layouts: the full city and the pilot unit scenes (same primitives, so geometry is identical).

Coordinates in metres, right-hand traffic. Highway runs W-E along y=0 (EB carriageway south, WB north).
"""
import math

import numpy as np

from afteryou.city import CityBuilder, arclen, mirror, resample

E, N, W, S = 0.0, math.pi / 2, math.pi, -math.pi / 2


def scene_cross(arm=110.0):
    """Pilot: isolated symmetric 4-way unsignalized crossing of two 1+1 local streets."""
    b = CityBuilder("cross")
    b.junction("X1", (0, 0), "cross", setback=12)
    for name, (dx, dy) in dict(BE=(1, 0), BN=(0, 1), BW=(-1, 0), BS=(0, -1)).items():
        b.boundary(name, (dx * arm, dy * arm))
        b.street("X1", name)
    return b.finalize()


def scene_roundabout(arm=130.0):
    """Pilot: isolated single-lane roundabout, four symmetric 1+1 arms."""
    b = CityBuilder("roundabout")
    b.junction("O1", (0, 0), "roundabout", setback=50, radius=20)
    for name, (dx, dy) in dict(BE=(1, 0), BN=(0, 1), BW=(-1, 0), BS=(0, -1)).items():
        b.boundary(name, (dx * arm, dy * arm))
        b.street("O1", name)
    return b.finalize()


def scene_merge():
    """Pilot: 2-lane carriageway with an on-ramp + 90 m acceleration lane."""
    b = CityBuilder("merge")
    xs = [-260.0, -40.0, 160.0, 300.0]  # acceleration lane 200 m incl. 60 m taper (AASHTO ~180-250 m at 100 km/h)
    b.chain(["HW0", "HM1", "HM2", "HW3"], [(x, 0) for x in xs], [2, 3, 2])
    p3, h3 = b.lane_pose(("HM1", "HM2"), 2, end=False)
    b.chain(["RP0", "RP1"], [(-260.0, -60.0), (-170.0, -60.0)], [1], cls="ramp")
    p0, h0 = b.lane_pose(("RP0", "RP1"), 0, end=True)
    b.ramp("RP1", "HM1", p0, h0, p3, h3)
    b.finalize()
    b.spawn_links += [("HW0", "HM1"), ("RP0", "RP1")]
    b.sink_nodes += ["HW3"]
    b.merges.append(dict(name="M1", accel=("HM1", "HM2"), center=[5.0, -8.0], radius=60.0))
    return b


FW_Z, FW_G = 6.6, 0.02  # freeway deck crest (5.0 m clearance + 1.5 m structure + margin), 2 % grades (IRC Drg 51)


def freeway_z(x):
    """Elevated freeway over Center Ave (IRC Drg 51 'NH flyover'): 300 m crest vertical curve between +-2 % grades,
    95 m sag curves back to grade. 6.6 m crest -> >= 5.0 m vertical clearance under a 1.5 m deck (IRC 5.4;
    Caltrans 16.5 ft = 5.03 m)."""
    x = np.abs(np.asarray(x, float))
    x1 = 150.0 + (FW_Z - 1.5) / FW_G  # where the -2 % tangent meets grade
    z = np.where(x <= 150.0, FW_Z - FW_G * x ** 2 / 300.0, FW_Z - 1.5 - FW_G * (x - 150.0))
    sag = (x > x1 - 47.5) & (x < x1 + 47.5)
    z = np.where(sag, FW_G / 190.0 * (x1 + 47.5 - x) ** 2, z)
    return np.where(x >= x1 + 47.5, 0.0, z)


def scene_city():
    """Closed city (env v2): every lane can be reached from every lane (city.connectivity). A ring arterial
    encloses a street grid on both sides of a freeway; the freeway ends at T-junctions on the ring and has one
    diamond interchange at Center Ave, over which it is elevated. No map-edge sources or sinks: trips start and end
    at kerbside parking or in the parking lot."""
    b = CityBuilder("city", kerb_parking=True)
    J = b.junction
    X, YN, YS = 600.0, 300.0, -560.0  # ring road
    art = dict(cls="arterial", fwd=2, bwd=2)

    # ---------------- freeway: 3+3 lanes, 100 km/h; speed-change lanes AASHTO / IRC Drg 52 (160 m deceleration incl.
    # taper, 180 m acceleration incl. 60 m taper); termini: lane drop and 80 -> 60 km/h zones before the T
    J("WT", (-X, 0), "t", setback=20)
    J("ET", (X, 0), "t", setback=20)
    lanes, speeds, layers = [2, 3, 4, 3, 4, 3, 2], [60, 80, 100, 100, 100, 80, 60], [0, 0, 0, 1, 0, 0, 0]
    eb = ["WT:FW:o", "EB0", "EB1", "EB2", "EB3", "EB4", "EB5", "ET:FW:i"]
    b.chain(eb, [(x, 0) for x in [-X + 20, -470, -330, -170, 170, 350, 470, X - 20]], lanes, exits=("EB2",),
            adds=("EB0", "EB1"), speeds=speeds, layers=layers)
    wb = ["ET:FW:o", "WB0", "WB1", "WB2", "WB3", "WB4", "WB5", "WT:FW:i"]
    b.chain(wb, [(x, 0) for x in [X - 20, 470, 330, 170, -170, -350, -470, -X + 20]], lanes, exits=("WB2",),
            adds=("WB0", "WB1"), speeds=speeds, layers=layers)
    for jn, bearing, out, inn in (("WT", E, ("WT:FW:o", "EB0"), ("WB5", "WT:FW:i")),
                                  ("ET", W, ("ET:FW:o", "WB0"), ("EB5", "ET:FW:i"))):
        arm = b._arm(jn, "FW", bearing)
        arm["out_link"], arm["in_link"] = out, inn

    # ---------------- diamond interchange (Caltrans HDM 403.3 / 403.6(2), Fig. 406B): ramp terminals at 90 deg to
    # the crossroad, 90 m apart, at grade under the elevated freeway; off-ramps widen to a left/through lane and a
    # right-turn lane; every movement is made at a terminal (no free right turns: HDM 405.3(3))
    J("DS", (0, -45), "terminal", control="signal", setback=16)
    J("DN", (0, 45), "terminal", setback=16)
    b.street("DS", "DN", **art)
    p, h = b.lane_pose(("EB1", "EB2"), 3, end=True)
    b.ramp_into("EB2", p, h, "DS", "EBoff", W, lanes=2)
    p, h = b.lane_pose(("EB3", "EB4"), 3, end=False)
    b.ramp_from("DS", "EBon", E, "EB3", p, h)
    p, h = b.lane_pose(("WB1", "WB2"), 3, end=True)
    b.ramp_into("WB2", p, h, "DN", "WBoff", E, lanes=2)
    p, h = b.lane_pose(("WB3", "WB4"), 3, end=False)
    b.ramp_from("DN", "WBon", W, "WB3", p, h)

    # ---------------- ring arterial (2+2, 100 m corner radii: AASHTO low-speed urban 50 km/h)
    ring = dict(RWN=(-X, 150), RW1=(-X, -160), RW2=(-X, -280), RSW=(-420, YS), RS1=(-240, YS), RS2=(0, YS),
                RE3=(X, -400), RE2=(X, -280), RE1=(X, -160), REN=(X, 150), RN3=(340, YN), RN2=(0, YN),
                RN1=(-260, YN))  # RN1, RN3: stems from N Ave rise at 75 deg (skewed T)
    for name, pos in ring.items():
        J(name, pos, "t", setback=18 if name in ("RW1", "RE1") else 14)
    for a_, c_, via in [("RWN", "WT", ()), ("WT", "RW1", ()), ("RW1", "RW2", ()),
                        ("RW2", "RSW", [(-X, YS)]), ("RSW", "RS1", ()), ("RS1", "RS2", ()),
                        ("RS2", "RE3", [(X, YS)]), ("RE3", "RE2", ()), ("RE2", "RE1", ()), ("RE1", "ET", ()),
                        ("ET", "REN", ()), ("REN", "RN3", [(X, YN)]), ("RN3", "RN2", ()), ("RN2", "RN1", ()),
                        ("RN1", "RWN", [(-X, YN)])]:
        b.street(a_, c_, via=via, R=100.0, **art)

    # ---------------- street grid south of the freeway: the junction types of a real town (AASHTO):
    # 4-leg crossings (primary study sites), T-junctions, a right-left staggered pair (IRC Drg 13/14: fewer conflict
    # points than a crossing), skewed T ("Y") junctions at 75 deg (Caltrans HDM 403.3 minimum) and two roundabouts
    for name, pos, kind, sb in [("MW", (-420, -160), "t", 16), ("MA", (-240, -160), "t", 14),
                                ("S2", (-120, -160), "t", 16), ("S1", (0, -160), "cross", 18),
                                ("MC", (150, -160), "t", 14), ("ME", (420, -160), "t", 16),
                                ("X1", (-240, -280), "cross", 12), ("X2", (-120, -280), "t", 12),
                                ("X2S", (-70, -280), "t", 12), ("C2", (0, -280), "cross", 14),
                                ("XE2", (420, -280), "cross", 12), ("XW3", (-420, -400), "t", 12),
                                ("X3", (-240, -400), "cross", 12), ("T2", (-70, -400), "t", 12),
                                ("C3", (0, -400), "cross", 14), ("T1", (150, -400), "t", 12),
                                ("XE3", (420, -400), "t", 12)]:
        J(name, pos, kind, control="signal" if name in ("S1", "S2") else "none", setback=sb)
    J("O1", (150, -280), "roundabout", setback=50, radius=20)
    J("O2", (-420, -280), "roundabout", setback=50, radius=20)
    for name, label in [("X2", "staggered T (right-left), west"), ("X2S", "staggered T (right-left), east"),
                        ("WT", "freeway terminus"), ("ET", "freeway terminus")]:
        b.junctions[name].label = label
    # Main St (arterial, left-turn bays at the downtown crossings)
    b.street("RW1", "MW", **art)
    b.street("MW", "MA", **art)
    b.street("MA", "S2", **art)
    b.street("S2", "S1", bay_a=40, bay_b=40, **art)
    b.street("S1", "MC", bay_a=40, **art)
    b.street("MC", "ME", **art)
    b.street("ME", "RE1", **art)
    # Center Ave (arterial)
    b.street("DS", "S1", bay_b=40, **art)
    b.street("S1", "C2", bay_a=40, **art)
    b.street("C2", "C3", **art)
    b.street("C3", "RS2", **art)
    # local streets (1+1, kerb parking)
    for a_, c_ in [("MW", "O2"), ("O2", "XW3"), ("XW3", "RSW"), ("MA", "X1"), ("X1", "X3"), ("X3", "RS1"),
                   ("S2", "X2"), ("X2S", "T2"), ("MC", "O1"), ("O1", "T1"), ("ME", "XE2"), ("XE2", "XE3"),
                   ("RW2", "O2"), ("O2", "X1"), ("X1", "X2"), ("X2", "X2S"), ("X2S", "C2"), ("C2", "O1"),
                   ("O1", "XE2"), ("XE2", "RE2"), ("XW3", "X3"), ("X3", "T2"), ("T2", "C3"),
                   ("C3", "T1"), ("T1", "XE3"), ("XE3", "RE3")]:
        b.street(a_, c_)

    # ---------------- north of the freeway: N Ave, two local streets to the ring, parking lot P1
    for name, pos, kind in [("NW1", (-300, 150), "t"), ("N1", (0, 150), "cross"), ("NE1", (300, 150), "t"),
                            ("PL", (440, 150), "t")]:
        J(name, pos, kind, setback=14 if name in ("N1", "NW1", "NE1") else 12)  # NW1, NE1: 75 deg skewed stems
    for name in ("NW1", "NE1", "RN1", "RN3"):
        b.junctions[name].label = "skewed T, 75 deg (Y)"
    b.street("DN", "N1", **art)
    for a_, c_ in [("RWN", "NW1"), ("NW1", "N1"), ("N1", "NE1"), ("NE1", "PL"), ("PL", "REN"), ("NW1", "RN1"),
                   ("N1", "RN2"), ("NE1", "RN3")]:
        b.street(a_, c_)
    b.boundary("LG", (440, 192))  # lot gate: cars drive in and park (sink) or leave the lot (spawn)
    b.street("PL", "LG", cls="drive")
    b.aisles.append((("PL:LG:o", "LG:PL:i"), ("LG:PL:o", "PL:LG:i")))
    b.lots.append(dict(name="P1", polygon=[[360, 192], [520, 192], [520, 282], [360, 282]]))  # edge at the gate: the driveway opens into the lot

    b.finalize(interior=True)
    for name, accel in [("M_EB", ("EB3", "EB4")), ("M_WB", ("WB3", "WB4"))]:
        pts = np.concatenate([g.pts for g in b.links[accel]])
        b.merges.append(dict(name=name, accel=accel, center=pts.mean(0).tolist(), radius=50.0))
    fw = {(eb[i], eb[i + 1]) for i in range(len(eb) - 1)} | {(wb[i], wb[i + 1]) for i in range(len(wb) - 1)}
    # Ramp vertical profile: a ramp shares the freeway's grade while it runs beside it (speed-change lane, taper, gore)
    # and only leaves it once its pavement has separated from the carriageway's (lane centres > 8.5 m apart: shoulders
    # 3.6 m + 1.0 m and half lanes); from there it grades linearly to the terminal, reaching grade 15 m before the
    # stop line (AASHTO: ramp grades up to 6-8 % at 50 km/h; flat terminal approach). Off-ramps include their flare.
    SEP = 10.75 + 8.5  # |y| of a ramp centre clear of the outer lane (y = +-10.75) of the 3-lane carriageway
    paths = {}  # link -> (path points of the whole ramp from the freeway, slice of this link, off-ramp?)
    for main, flare, off in ((("EB2", "DS:EBoff:f"), ("DS:EBoff:f", "DS:EBoff:i"), True), (("DS:EBon:o", "EB3"), None, False),
                             (("WB2", "DN:WBoff:f"), ("DN:WBoff:f", "DN:WBoff:i"), True), (("DN:WBon:o", "WB3"), None, False)):
        P = np.asarray(b.links[main][0].pts, float)
        if flare:
            F = resample(b.links[flare][0].pts, 1.0)
            paths[main], paths[flare] = (P, F, True, "main"), (P, F, True, "flare")
        else:
            paths[main] = (P, None, False, "main")

    def ramp_z(P, F, off):
        Q = np.vstack([P, F[1:]]) if F is not None else P
        s = arclen(Q)
        if not off:  # walk from the freeway end
            Q, s = Q[::-1], s[-1] - s[::-1]
        z = freeway_z(Q[:, 0])
        k = int(np.argmax(np.abs(Q[:, 1]) > SEP))  # first point clear of the carriageway
        s_end = s[-1] - 15.0
        t = np.clip((s - s[k]) / max(s_end - s[k], 1.0), 0.0, 1.0)
        z = np.where(np.arange(len(Q)) < k, z, z[k] * (1 - t))
        return (z if off else z[::-1]), len(P)

    def zfn(link, pts):
        pts = np.asarray(pts, float)
        if link in fw:
            return freeway_z(pts[:, 0])
        if link in paths:
            P, F, off, part = paths[link]
            z, nP = ramp_z(P, F, off)
            Q = np.vstack([P, F[1:]]) if F is not None else P
            seg = Q[:nP] if part == "main" else Q[nP - 1:]
            zz = z[:nP] if part == "main" else z[nP - 1:]
            sq = arclen(seg)  # pts may be the link's own (export) sampling: interpolate by arclength
            return np.interp(arclen(pts) * sq[-1] / max(arclen(pts)[-1], 1e-9), sq, zz)
        return np.zeros(len(pts))

    b.zfn = zfn
    return b


# ---------------------------------------------------------------- driving school (curriculum phase A, one car per env)
def school_signal(arm=110.0):
    """A5: a signalised 4-way crossing driven alone (red-light compliance learned once, identically for all conditions)."""
    b = CityBuilder("school_signal")
    b.junction("X1", (0, 0), "cross", control="signal", setback=12)
    for name, (dx, dy) in dict(BE=(1, 0), BN=(0, 1), BW=(-1, 0), BS=(0, -1)).items():
        b.boundary(name, (dx * arm, dy * arm))
        b.street("X1", name)
    return b.finalize()


def school_street(length=320.0):
    """A1: pull out of a kerb space, drive down a local street and park at a kerb space further along."""
    b = CityBuilder("school_street", kerb_parking=True)
    b.boundary("SW", (-length / 2, 0))
    b.boundary("SE", (length / 2, 0))
    b.street("SW", "SE")
    b.finalize()
    for link, lanes in b.links.items():  # trips start parked at the kerb
        b.spawn_lanes[link] = [k for k, g in enumerate(lanes) if g.kind == "parking"]
    return b


def school_highway(length=1200.0):
    """A2: straight 3-lane carriageway at highway speed."""
    b = CityBuilder("school_highway")
    b.chain(["H0", "H1"], [(-length / 2, 0), (length / 2, 0)], [3])
    b.finalize()
    b.spawn_links += [("H0", "H1")]
    b.sink_nodes += ["H1"]
    return b


def school_lanechange():
    """A3: 3-lane carriageway with a 160 m deceleration lane and an off-ramp; half of the trips leave by the ramp, so
    cars must change lanes to the right in time."""
    b = CityBuilder("school_lanechange")
    b.chain(["H0", "H1", "H2", "H3"], [(-600.0, 0), (60.0, 0), (220.0, 0), (600.0, 0)], [3, 4, 3], exits=("H2",))
    p, h = b.lane_pose(("H1", "H2"), 3, end=True)
    b.chain(["R1", "R2"], [(330.0, -80.0), (330.0, -260.0)], [1], cls="ramp")
    q, g = b.lane_pose(("R1", "R2"), 0, end=False)
    b.ramp("H2", "R1", p, h, q, g)
    b.finalize()
    b.spawn_links += [("H0", "H1")]
    b.sink_nodes += ["H3", "R2"]
    return b


def school_curves():
    """A4: a winding road; curve radii from ~40 to ~200 m with advisory speeds from curvature."""
    b = CityBuilder("school_curves")
    pts = [(-500.0, 0.0), (-380.0, 60.0), (-250.0, 0.0), (-170.0, 90.0), (-60.0, 40.0), (40.0, 140.0), (170.0, 60.0),
           (260.0, 150.0), (400.0, 90.0), (520.0, 120.0)]
    hd = [0.0, 0.0, -0.6, 1.1, -0.5, 1.0, -0.8, 1.0, -0.4, 0.2]
    nodes = [f"C{k}" for k in range(len(pts))]
    for k in range(len(pts) - 1):
        b.ramp(nodes[k], nodes[k + 1], pts[k], hd[k], pts[k + 1], hd[k + 1], cls="arterial")
    b.finalize()
    b.spawn_links += [(nodes[0], nodes[1])]
    b.sink_nodes += [nodes[-1]]
    return b


# ---------------------------------------------------------------- junction sites (traffic curriculum stage B1)
# Each site is one junction design of the v2 city, built with the same primitives and dimensions, with 110 m arms to
# map-edge entries: 8 cars learn to share that one junction. Lights are off everywhere.
ARM = 110.0


def _arms(b, j, bearings, cls="local", **kw):
    for k, h in enumerate(bearings):
        name = f"B{k}"
        b.boundary(name, b.junctions[j].center + ARM * np.array([math.cos(h), math.sin(h)]))
        b.street(j, name, cls=cls, **kw) if cls == "local" else b.street(j, name, cls=cls, fwd=2, bwd=2, **kw)


def site_t():
    """Local T-junction (3 legs at 90 deg)."""
    b = CityBuilder("site_t")
    b.junction("T1", (0, 0), "t", setback=12)
    _arms(b, "T1", (E, W, S))
    return b.finalize()


def site_skew():
    """Skewed T ('Y'): the stem meets the through road at 75 deg (Caltrans HDM 403.3 minimum), as NW1/NE1 in the city."""
    b = CityBuilder("site_skew")
    b.junction("Y1", (0, 0), "t", setback=14)
    _arms(b, "Y1", (E, W, math.radians(75)))
    return b.finalize()


def site_stagger():
    """Right-left staggered pair: two T-junctions 50 m apart on a through road, stems on opposite sides (IRC Drg 13/14;
    fewer conflict points than one crossing), as X2/X2S in the city."""
    b = CityBuilder("site_stagger")
    b.junction("TA", (-25, 0), "t", setback=12)
    b.junction("TB", (25, 0), "t", setback=12)
    b.street("TA", "TB")
    for name, pos, j in (("BW", (-25 - ARM, 0), "TA"), ("BN", (-25, ARM), "TA"), ("BE", (25 + ARM, 0), "TB"), ("BS", (25, -ARM), "TB")):
        b.boundary(name, pos)
        b.street(j, name)
    return b.finalize()


def site_arterial():
    """Arterial crossing: 2+2 lanes, painted median, 40 m left-turn bays on all approaches (as S1 in the city, lights off)."""
    b = CityBuilder("site_arterial")
    b.junction("A1", (0, 0), "cross", setback=18)
    for k, h in enumerate((E, N, W, S)):
        name = f"B{k}"
        b.boundary(name, ARM * np.array([math.cos(h), math.sin(h)]))
        b.street(name, "A1", cls="arterial", fwd=2, bwd=2, bay_b=40)
    return b.finalize()


def site_diamond():
    """The interchange, 'under the bridge': both freeway carriageways (elevated over the crossroad, layer 1) with their
    off- and on-ramps, the two ramp terminals and the crossroad (Center Ave) between and beyond them. Freeway cars
    enter and leave at the map edges; terminal traffic turns onto and off the ramps. Same dimensions as the city."""
    b = CityBuilder("site_diamond")
    xs, lanes, layers = [-450, -330, -170, 170, 350, 450], [3, 4, 3, 4, 3], [0, 0, 1, 0, 0]
    b.chain(["HEw", "EB1", "EB2", "EB3", "EB4", "HEe"], [(x, 0) for x in xs], lanes, exits=("EB2",), adds=("EB1",), layers=layers)
    b.chain(["HWe", "WB1", "WB2", "WB3", "WB4", "HWw"], [(-x, 0) for x in xs], lanes, exits=("WB2",), adds=("WB1",), layers=layers)
    b.junction("DS", (0, -45), "terminal", setback=16)
    b.junction("DN", (0, 45), "terminal", setback=16)
    art = dict(cls="arterial", fwd=2, bwd=2)
    b.street("DS", "DN", **art)
    p, h = b.lane_pose(("EB1", "EB2"), 3, end=True)
    b.ramp_into("EB2", p, h, "DS", "EBoff", W, lanes=2)
    p, h = b.lane_pose(("EB3", "EB4"), 3, end=False)
    b.ramp_from("DS", "EBon", E, "EB3", p, h)
    p, h = b.lane_pose(("WB1", "WB2"), 3, end=True)
    b.ramp_into("WB2", p, h, "DN", "WBoff", E, lanes=2)
    p, h = b.lane_pose(("WB3", "WB4"), 3, end=False)
    b.ramp_from("DN", "WBon", W, "WB3", p, h)
    b.boundary("BS", (0, -45 - ARM - 40))
    b.boundary("BN", (0, 45 + ARM + 40))
    b.street("DS", "BS", **art)
    b.street("DN", "BN", **art)
    b.finalize()
    b.spawn_links += [("HEw", "EB1"), ("HWe", "WB1")]
    b.sink_nodes += ["HEe", "HWw"]
    for name, accel in [("M_EB", ("EB3", "EB4")), ("M_WB", ("WB3", "WB4"))]:
        pts = np.concatenate([g.pts for g in b.links[accel]])
        b.merges.append(dict(name=name, accel=accel, center=pts.mean(0).tolist(), radius=50.0))
    return b


def site_terminus():
    """Freeway end: the 3-lane freeway drops a lane and steps down 80 -> 60 km/h, then ends at a T-junction on the
    2+2 ring arterial (as WT/ET in the city); the outbound carriageway starts at the T and gains a lane."""
    b = CityBuilder("site_terminus")
    b.junction("WT", (0, 0), "t", setback=20)
    b.chain(["WT:FW:o", "EB0", "HEe"], [(20, 0), (130, 0), (480, 0)], [2, 3], adds=("EB0",), speeds=[60, 80])
    b.chain(["HWe", "WB5", "WT:FW:i"], [(480, 0), (130, 0), (20, 0)], [3, 2], speeds=[80, 60])
    arm = b._arm("WT", "FW", E)
    arm["out_link"], arm["in_link"] = ("WT:FW:o", "EB0"), ("WB5", "WT:FW:i")
    for name, h in (("BN", N), ("BS", S)):
        b.boundary(name, ARM * np.array([math.cos(h), math.sin(h)]))
        b.street("WT", name, cls="arterial", fwd=2, bwd=2)
    b.finalize()
    b.spawn_links += [("HWe", "WB5")]
    b.sink_nodes += ["HEe"]
    return b


SITES = dict(site_t=site_t, site_skew=site_skew, site_stagger=site_stagger, site_arterial=site_arterial,
             site_diamond=site_diamond, site_terminus=site_terminus)
# city districts (traffic curriculum stage B2): the whole city map, trips restricted to start and end in one district
DISTRICTS = dict(sw=(-600, -560, -90, -100), se=(90, -560, 600, -100), centre=(-200, -450, 200, 260),
                 north=(-600, 100, 600, 300))


SCHOOL = dict(school_street=school_street, school_highway=school_highway, school_lanechange=school_lanechange,
              school_curves=school_curves, school_signal=school_signal)
SCENES = dict(cross=scene_cross, roundabout=scene_roundabout, merge=scene_merge, city=scene_city, **SCHOOL, **SITES)
SCENES.update({f"{k}_lh": (lambda f=f: mirror(f())) for k, f in list(SCENES.items())})  # left-hand traffic (UK/India)
