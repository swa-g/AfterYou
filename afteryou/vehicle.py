"""Calibrated passenger car ("afteryou_sedan"), registered into MetaDrive's vehicle registry (no MetaDrive edits).

MetaDrive's default car brakes at ~1.4 g (50->0 km/h in 6.9 m) and turns on a 3.8 m radius. Both are unrealistic
and matter for a near-miss study. Targets (dry asphalt, mid-size sedan): max braking ~0.85 g (50->0 in ~11.5 m),
minimum turning radius ~5.5 m, 0-50 km/h ~4-5 s. Measured:
Mass 1450 kg. 0-100 km/h 10.4 s, braking 100->0 in 45 m, turning radius 5.1 m at the centre (body: MetaDrive default).
"""
import math

from metadrive.component.pg_space import ConstantSpace, ParameterSpace
from metadrive.component.navigation_module.node_network_navigation import NodeNetworkNavigation
from metadrive.component.vehicle import vehicle_type as vt

SEDAN = dict(
    wheel_friction=ConstantSpace(0.9),
    max_engine_force=ConstantSpace(ENGINE := 1055),  # 800 x 1450/1100: same acceleration at real sedan mass
    max_brake_force=ConstantSpace(BRAKE := 45),
    max_steering=ConstantSpace(STEER := 28),
    max_speed_km_h=ConstantSpace(120),
)


BRAKE_DECEL = 8.8  # m/s^2 at full pedal (0.9 g: average car on dry asphalt with ABS, 100->0 km/h in ~44 m)
HOLD_SPEED = 0.3  # m/s: below this a static brake holds the car (no creeping / reversing)
POWER = 100e3  # W: engine power cap (typical mid-size sedan); MetaDrive's force is constant at every speed, which
# gave 80->120 km/h in 3.9 s (sports-car level). Above ~85 km/h acceleration is now power-limited.
RHO, CDA = 1.2, 0.65  # air density kg/m^3; drag area m^2 (Cd 0.29 x 2.2 m^2). MetaDrive has no air drag.
CRR, ENGINE_BRAKE = 0.012, 0.15  # rolling-resistance coefficient; m/s^2 of engine braking with the pedal released
# (automatic in gear). Explicit because Bullet applies its wheel rolling friction only when the engine force is 0.


A_LAT = 1.2 * 9.81  # steering authority: a full command asks for 1.2 g (kinematic); the tyres then cap it at their
# 0.9 g grip (ramp steer: 0.90 g at 50 km/h, 0.91 at 80). Uncapped, Bullet cornered at 1.42 g at
# 50 km/h; capped at 0.9 g kinematic, slip angles left the car at 0.80-0.82 g.


def steer_scale(speed, wheelbase, max_steer_deg=STEER):
    """Fraction of full lock that a full steering command gives at `speed` (m/s): tan(delta) = L a / v^2, capped at 1
    (speed-adapted steering, as a driver's steering gain or a variable-ratio rack). Full lock below ~27 km/h (parking,
    junction turns); about 2.2 deg at 100 km/h."""
    return min(1.0, wheelbase * A_LAT / (max(speed, 0.1) ** 2 * math.tan(math.radians(max_steer_deg))))


class SedanVehicle(vt.DefaultVehicle):
    """Braking is a force through Bullet's friction-limited wheel model, not Bullet's brake impulse. The stock
    impulse is capped by the brake value instead of tyre friction (1.9 g at small steps) and depends on the
    physics step; a force converges with the step size and cannot exceed friction."""
    PARAMETER_SPACE = ParameterSpace(SEDAN)
    MASS = 1450  # kg, mid-size sedan curb mass (MetaDrive default 1100)

    def _set_action(self, action):
        """Speed-adapted steering authority (steer_scale). With a fixed 28 deg range the exploration noise alone (std
        0.06 = 1.7 deg) asked for ~0.8 g at 100 km/h, and highway lane changes ended off the road at 30-45 deg.
        Set steer_scale to 1 for MetaDrive's IDM, whose steering PID is tuned for the stock range."""
        if action is not None:
            wheelbase = getattr(self, "FRONT_WHEELBASE", 1.05) + getattr(self, "REAR_WHEELBASE", 1.42)
            action = [action[0] * steer_scale(self.speed, wheelbase, self.max_steering), action[1]]
        super()._set_action(action)

    def _apply_throttle_brake(self, throttle_brake):
        v_fwd = self.velocity[0] * self.heading[0] + self.velocity[1] * self.heading[1]
        drag = 0.5 * RHO * CDA * v_fwd * abs(v_fwd) / 4  # per wheel, opposes motion
        if throttle_brake >= 0:
            engine = self.config["max_engine_force"]  # per wheel (MetaDrive drives all four)
            drive = min(engine * throttle_brake, POWER * engine / ENGINE / (4 * max(v_fwd, 1.0)))
            if self.speed_km_h > self.max_speed_km_h:
                drive = 0.0
            resist = 0.0
            if v_fwd > HOLD_SPEED:
                resist = (CRR * 9.81 + (ENGINE_BRAKE if throttle_brake < 0.05 else 0.0)) * self.MASS / 4
            for w in range(4):
                self.system.setBrake(2.0, w)  # acts (as a hold) only when the net force below is exactly 0
                self.system.applyEngineForce(drive - drag - resist, w)
            return
        scale = self.config["max_brake_force"] / BRAKE  # per-car heterogeneity (dyn_jitter) scales braking
        per_wheel = self.MASS * BRAKE_DECEL * scale * abs(throttle_brake) / 4
        for w in range(4):
            if v_fwd < HOLD_SPEED:
                self.system.applyEngineForce(0.0, w)
                self.system.setBrake(20.0, w)
            else:
                self.system.setBrake(0.0, w)
                self.system.applyEngineForce(-per_wheel - drag, w)


    def _dist_to_route_left_right(self, navigation=None):
        """Distances to the left/right edge of the current road from the actual lane widths. MetaDrive uses lane
        count x first lane's width, which put the kerb 1 m too far on streets with a 2.5 m parking lane."""
        nav = navigation or self.navigation
        if nav is None or nav.current_ref_lanes is None:
            return 0, 0
        lanes = nav.current_ref_lanes
        left = lanes[0].local_coordinates(self.position)[1] + lanes[0].width / 2
        return left, sum(l.width for l in lanes) - left


class CityNavigation(NodeNetworkNavigation):
    """A vertical ray exactly on a seam between the triangles of a lane surface can miss it (Bullet precision; about
    1 in 300 city resets). MetaDrive then asserts at spawn and the whole job dies. Retry 5 cm off the seam, which
    leaves the car where it is."""

    def reset(self, vehicle, dest=None, random_seed=None):
        try:
            return super().reset(vehicle, dest, random_seed)
        except AssertionError:
            place = vehicle.spawn_place
            vehicle.spawn_place = (place[0] + 0.05, place[1] + 0.03)
            try:
                return super().reset(vehicle, dest, random_seed)
            finally:
                vehicle.spawn_place = place


vt.vehicle_type["afteryou_sedan"] = SedanVehicle
vt.vehicle_class_to_type[SedanVehicle] = "afteryou_sedan"
