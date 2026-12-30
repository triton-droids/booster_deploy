"""Walk to the ball, line up, kick it toward the goal: a controller around the
blind kick (blind_kick.py). No network of its own.

k (keyboard) or Y (remote) starts it and stops it; any stick or key velocity
takes over at once. The goal direction is the robot's heading when k is
pressed, plus goal_deg: face the goal, then press. With goal_m the goal is a
point that far away, and the ball is kicked at it from wherever it lies.

Input: controller.tracked_ball(), the ball in the robot's heading frame
(x ahead, y left of the trunk, std, seconds since it was last seen). The robot
has no position of its own (root_pos_w is 0 on the K1), so the legs' kinematics
and the IMU give the displacement (LegOdometry), and the ball is remembered
in that frame (BallMemory): a camera that no longer sees a ball at the feet, or
a slow detector, is bridged by dead reckoning.

Phases:
  search    no ball: stand, then turn on the spot until one is seen
  approach  to the stage, stage_back m behind the strike pose, around the ball
            if the robot is on its wrong side
  look      stand at the stage until look_detections fresh detections came in
  final     straight in; stops stop_lead m early, the walk rolls out the rest
  check     stand; feet staggered: a short step in place (shuffle). Kick only
            if the ball lies in the box the kick is good for, else one timed
            step (nudge, ball a little too far) or back to the stage. What the stop missed the
            strike pose by corrects the next final (trim): stopping drifts and
            turns the robot by much the same amount every time
  kick      the blind kick, its aim set to cancel the heading error left over

The numbers come from MuJoCo (robocup-simulations booster/chase_sim.py):
  - The walk does not step for a small command (from standing under about 0.25
    m/s ahead, 0.3 m/s sideways, 0.3 rad/s), so it cannot creep: every move
    uses at least the min_* speeds and ends by stopping early. From 0.35 m/s
    it stops with the feet level; from 0.4 or more half the stops are 3-11 cm
    staggered.
  - The kick sends the ball kick_dir_deg from the heading, within 2 deg,
    while the ball lies up to 0.09 m ahead and 0.06 m left of the clip's
    nominal spot; outside, the direction swings by 5 deg per cm. strike_offset
    is the middle of that patch, box_* what is accepted.
"""

from __future__ import annotations

import math

import torch

from booster_deploy.utils.isaaclab import math as lab_math
from booster_deploy.utils.isaaclab.configclass import configclass

from .blind_kick import K1BlindKickPolicy, K1BlindKickPolicyCfg


def _wrap(a: float) -> float:
    return math.remainder(a, 2.0 * math.pi)


def _rot(yaw: float, x: float, y: float) -> tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return c * x - s * y, s * x + c * y


def _clip(v: float, limit: float) -> float:
    return min(max(v, -limit), limit)


class LegOdometry:
    """Trunk displacement (m, in the IMU's yaw frame) from the soles' corners:
    those on the floor in two successive steps stand still. In MuJoCo within
    2 % of the way ahead, 4-8 % sideways and backward."""

    CORNERS = torch.tensor([[x, y, -0.038] for x in (0.116, -0.064) for y in (0.035, -0.035)])  # ankle frame, m
    SOFT_M = 0.001  # a corner this much higher counts 1/e as much

    def __init__(self) -> None:
        self.xy = [0.0, 0.0]
        self._last = None

    def update(self, quat: torch.Tensor, feet: list) -> None:
        """feet: (position, rotation) of each ankle in the trunk frame."""
        world = lab_math.matrix_from_quat(quat)
        now = torch.cat([(pos + self.CORNERS @ rot.T) @ world.T for pos, rot in feet])
        if self._last is not None:
            high = torch.maximum(now[:, 2], self._last[:, 2])
            w = torch.softmax(-high / self.SOFT_M, dim=0)
            d = w @ (self._last - now)[:, :2]
            self.xy = [self.xy[0] + float(d[0]), self.xy[1] + float(d[1])]
        self._last = now


class BallMemory:
    """The ball lying still in the odometry frame, one variance for x and y."""

    def __init__(self, cfg: K1ChaseKickPolicyCfg) -> None:
        self.cfg = cfg
        self.clear()

    def clear(self) -> None:
        self.xy: list[float] | None = None
        self.var = 0.0
        self.seen_t = -math.inf  # when the last detection used was taken
        self.count = 0
        self._outliers = 0

    def moved(self, distance: float) -> None:
        """The robot moved: its odometry adds error."""
        self.var += (self.cfg.odom_error * distance) ** 2 + 2e-7

    def detect(self, xy: tuple[float, float], distance: float, taken: float) -> None:
        c = self.cfg
        r = (c.detection_std + c.detection_std_per_m * distance) ** 2
        if self.xy is not None:
            dx, dy = xy[0] - self.xy[0], xy[1] - self.xy[1]
            if math.hypot(dx, dy) > c.ball_moved_m + 3.0 * math.sqrt(self.var + r):
                self._outliers += 1
                if self._outliers < 2:  # one stray detection is not a moved ball
                    return
                self.xy = None
            else:
                k = self.var / (self.var + r)
                self.xy = [self.xy[0] + k * dx, self.xy[1] + k * dy]
                self.var *= 1.0 - k
        if self.xy is None:
            self.xy, self.var = list(xy), r
        self._outliers = 0
        self.seen_t = taken
        self.count += 1


class K1ChaseKickPolicy(K1BlindKickPolicy):
    """The blind kick, and a controller that brings the robot to the ball."""

    cfg: K1ChaseKickPolicyCfg

    def reset(self) -> None:
        super().reset()
        self.phase = "off"  # off | search | approach | look | final | check | kick
        self.phase_t = 0.0
        self.goal_yaw = 0.0  # where the ball is to go (IMU yaw)
        self.goal_xy: tuple[float, float] | None = None  # the goal in the odometry frame (goal_m)
        self.auto_cmd = [0.0, 0.0, 0.0]
        self.odom = LegOdometry()
        self.ball = BallMemory(self.cfg)
        self.attempts = 0
        self.kicks_left = 0
        self.believed_offset = (0.0, 0.0)  # of the ball at the last kick (for the simulation's report)
        self._odom_last = [0.0, 0.0]
        self._unseen_last = math.inf
        self._looks = 0
        self._shuffles = 0
        self._nudge = False
        self.trim = list(self.cfg.trim_start)  # m, m, rad: added to the pose error in the final
        self._search_sign = 1.0

    # --- measurements ------------------------------------------------------

    def _heading(self) -> float:
        w, x, y, z = (float(v) for v in self.robot.data.root_quat_w)
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def _sense(self) -> None:
        self.odom.update(self.robot.data.root_quat_w.float().cpu(), self.feet_poses_b())
        x, y = self.odom.xy
        self.ball.moved(math.hypot(x - self._odom_last[0], y - self._odom_last[1]))
        self._odom_last = [x, y]
        read = getattr(self.controller, "tracked_ball", None)
        seen = read() if read is not None else None
        if seen is None:
            self._unseen_last = math.inf
            return
        bx, by, _, unseen = seen
        # The tracker repeats and carries its estimate between detections; only
        # a new detection (the age fell) carries news.
        fresh = unseen < self._unseen_last - 1e-6 or unseen < self.controller.cfg.policy_dt
        self._unseen_last = unseen
        # Next to the feet the camera sees part of the ball and reads it short:
        # there the memory and the odometry are better (ball_chase freezes it too).
        fresh = fresh and self._use_images() and unseen <= self.cfg.max_detection_age_s
        if fresh and math.hypot(bx, by) > self.cfg.near_m:
            dx, dy = _rot(self._heading(), bx, by)
            before = self.ball.count
            self.ball.detect((x + dx, y + dy), math.hypot(bx, by), self.time - unseen)
            self._looks += self.ball.count > before and self.time - unseen > self._look_from

    def _use_images(self) -> bool:
        return self.state != "kick"  # the ball is about to leave

    def ball_b(self) -> tuple[float, float]:
        """The remembered ball from the trunk (m ahead, m left), heading frame."""
        return _rot(-self._heading(), self.ball.xy[0] - self.odom.xy[0], self.ball.xy[1] - self.odom.xy[1])

    def ball_offset(self) -> tuple[float, float]:
        """The remembered ball, from the kick's nominal spot (m ahead, m left), heading frame."""
        bx, by = self.ball_b()
        n = self.nominal_ball_b()
        return bx - float(n[0]), by - float(n[1])

    # --- phases ------------------------------------------------------------

    _look_from = 0.0

    def _enter(self, phase: str, why: str = "") -> None:
        if phase != self.phase:
            self._say(f"{phase}" + (f": {why}" if why else ""))
        self.phase, self.phase_t = phase, 0.0
        if phase == "look":
            self._looks, self._look_from = 0, self.time

    def _stop_chase(self, why: str) -> None:
        self.auto_cmd = [0.0, 0.0, 0.0]
        self._enter("off", why)

    def _strike_heading(self) -> float:
        if self.goal_xy is not None and self.ball.xy is not None:
            self.goal_yaw = math.atan2(self.goal_xy[1] - self.ball.xy[1], self.goal_xy[0] - self.ball.xy[0])
        return self.goal_yaw - math.radians(self.cfg.kick_dir_deg)

    def _pose_error(self, back: float) -> tuple[float, float, float]:
        """From the robot to the strike pose moved back m away from the ball:
        (m ahead, m left, rad), robot heading frame."""
        want = self._strike_heading()
        n, o = self.nominal_ball_b(), self.cfg.strike_offset
        sx, sy = _rot(want, float(n[0]) + o[0] + back, float(n[1]) + o[1])
        yaw = self._heading()
        ex, ey = _rot(-yaw, self.ball.xy[0] - sx - self.odom.xy[0], self.ball.xy[1] - sy - self.odom.xy[1])
        return ex, ey, _wrap(want - yaw)

    def _steer(self, vx: float, vy: float, wz: float) -> list[float]:
        c = self.cfg
        b = getattr(self.controller.cfg, "booster", None)
        caps = [getattr(b, k, math.inf) for k in ("remote_max_vx", "remote_max_vy", "remote_max_vyaw")]
        want = [min(max(vx, -c.max_back), c.max_vx), _clip(vy, c.max_vy), _clip(wz, c.max_wz)]
        want = [_clip(v, cap) for v, cap in zip(want, caps)]
        dt = self.controller.cfg.policy_dt
        for i, accel in enumerate(c.accel):
            self.auto_cmd[i] += _clip(want[i] - self.auto_cmd[i], accel * dt)
        return self.auto_cmd

    def _go(self, ex: float, ey: float, heading_err: float) -> None:
        """Walk toward (ex, ey) while turning by heading_err, never slower than the walk steps."""
        c, d = self.cfg, math.hypot(ex, ey)
        speed = min(max(c.gain_pos * d, c.min_speed), c.max_vx)
        vx, vy = (speed * ex / d, speed * ey / d) if d > 1e-6 else (0.0, 0.0)
        if abs(vy) > c.max_vy:  # keep the direction when the sideways limit cuts
            vx, vy = vx * c.max_vy / abs(vy), math.copysign(c.max_vy, vy)
        wz = c.gain_yaw * heading_err
        if d < c.stage_tol and abs(wz) < c.min_wz:
            wz = math.copysign(c.min_wz, heading_err)
        self._steer(vx, vy, wz)

    def _approach(self) -> None:
        c = self.cfg
        ex, ey, eyaw = self._pose_error(c.stage_back)
        if math.hypot(ex, ey) < c.stage_tol and abs(eyaw) < c.stage_tol_yaw:
            self.auto_cmd = [0.0, 0.0, 0.0]
            self._enter("look")
            return
        # Where the robot is around the ball; the stage is behind it (pi).
        rx, ry = self.odom.xy[0] - self.ball.xy[0], self.odom.xy[1] - self.ball.xy[1]
        dist, around = math.hypot(rx, ry), math.atan2(ry, rx)
        left = _wrap(self._strike_heading() + math.pi - around)
        yaw = self._heading()
        if abs(left) > c.orbit_step:  # the wrong side: next point on a circle around the ball
            a = around + math.copysign(c.orbit_step, left)
            gx = self.ball.xy[0] + c.orbit_radius * math.cos(a) - self.odom.xy[0]
            gy = self.ball.xy[1] + c.orbit_radius * math.sin(a) - self.odom.xy[1]
            ex, ey = _rot(-yaw, gx, gy)
            eyaw = _wrap(math.atan2(-ry, -rx) - yaw)  # face the ball
        d = math.hypot(ex, ey)
        if dist > c.far_m and d > c.far_m / 2:  # far: walk ahead, turned the way it goes
            bearing = math.atan2(ey, ex)
            ahead = max(0.0, math.cos(bearing)) if abs(bearing) < 0.8 else 0.0
            wz = c.gain_yaw * bearing
            if ahead == 0.0:
                wz = math.copysign(max(abs(wz), c.min_wz), bearing)
            self._steer(ahead * c.max_vx, 0.0, wz)
        else:
            self._go(ex, ey, eyaw)

    def _final(self) -> None:
        c = self.cfg
        ex, ey, eyaw = (e + t for e, t in zip(self._pose_error(0.0), self.trim))
        if ex <= c.stop_lead or self.phase_t > c.final_timeout_s:
            self.auto_cmd = [0.0, 0.0, 0.0]
            self._shuffles, self._nudge = 0, False
            self._enter("check")
            return
        self._steer(c.final_vx, c.gain_final_y * ey, c.gain_yaw * eyaw)

    def _check(self) -> None:
        c = self.cfg
        if self._nudge and self.phase_t < c.nudge_s:
            self.auto_cmd = [c.nudge_vx, 0.0, 0.0]
            return
        if self._shuffles and self.phase_t < c.shuffle_s:
            self.auto_cmd = [c.shuffle_vx, 0.0, 0.0]
            return
        self.auto_cmd = [0.0, 0.0, 0.0]
        gyro = self.robot.data.root_ang_vel_b
        still = float(torch.linalg.norm(gyro)) < c.still_gyro
        stance = self.stance_error() + self.clip_stance_dx
        if self.phase_t < c.check_s:
            return
        if not still and self.phase_t < c.check_max_s:
            return
        if abs(stance) > c.stance_ok and self._shuffles < c.max_shuffles:
            self._shuffles += 1
            self._nudge = False
            self.phase_t = 0.0
            return
        if not self._nudge:  # a nudge says nothing about how a final stops
            for i, (e, limit) in enumerate(zip(self._pose_error(0.0), c.trim_max)):
                self.trim[i] = _clip(self.trim[i] + c.trim_gain * e, limit)
        ox, oy = self.ball_offset()
        off = _wrap(self._strike_heading() - self._heading())
        text = (f"ball {ox:+.3f} m ahead, {oy:+.3f} m left of the nominal spot, "
                f"heading {math.degrees(-off):+.0f} deg, stance {stance:+.3f} m")
        # A robot that always stops a little staggered must kick in the end.
        stance_max = min(c.stance_max + c.stance_relax * self.attempts, c.stance_max_last)
        in_box = c.box_x[0] <= ox <= c.box_x[1] and c.box_y[0] <= oy <= c.box_y[1]
        if in_box and abs(off) <= math.radians(c.box_yaw_deg) and abs(stance) <= stance_max:
            aim = _clip(math.degrees(off) / c.aim_gain, 15.0)
            self.aim = math.radians(aim)
            self._say(f"{text}: kick, aim {aim:+.0f} deg")
            self.believed_offset = (ox, oy)
            self._enter("kick")
            self._start_kick()
            self.ball.clear()  # it is about to leave
            return
        self.attempts += 1
        step_fits = (c.box_x[1] < ox < c.box_x[1] + c.nudge_m and c.box_y[0] <= oy <= c.box_y[1]
                     and abs(off) < math.radians(c.box_yaw_deg))
        if step_fits:
            self._shuffles, self._nudge, self.phase_t = 0, True, 0.0
            self._say(f"one step more, {text}")
        else:
            self._enter("approach", f"not yet, {text}")

    def _update(self) -> None:
        self._sense()
        dt = self.controller.cfg.policy_dt
        self.time += dt
        self.phase_t += dt
        self.kick_started = False
        requested = self._kick_requested()
        read = getattr(self.controller, "stack_stop", None)
        stopped = read()[0] if read is not None else ""
        if self.state == "kick":  # blind_kick.inference ends it; a kick is not cut short
            return
        manual = any(abs(v) > 1e-6 for v in self._operator_command())
        if self.phase == "off":
            if requested and not manual and not stopped:
                self.goal_yaw = self._heading() + math.radians(self.cfg.goal_deg)
                self.goal_xy = None
                if self.cfg.goal_m > 0:
                    gx, gy = _rot(self.goal_yaw, self.cfg.goal_m, 0.0)
                    self.goal_xy = (self.odom.xy[0] + gx, self.odom.xy[1] + gy)
                self.kicks_left = self.cfg.kicks_per_press
                self.attempts = 0
                self._enter("search", "goal straight ahead" if not self.cfg.goal_deg else
                            f"goal {self.cfg.goal_deg:+.0f} deg from the heading")
            elif requested:
                self._say(f"not started: {stopped or 'release the stick first'}")
            return
        if manual or requested or stopped:
            self._stop_chase(stopped or ("the operator took over" if manual else "stopped with k"))
            return
        if self.phase == "kick":  # the kick is over
            self.kicks_left -= 1
            if self.kicks_left == 0:
                self._stop_chase("kicked")
                return
            self.attempts = 0
            self._enter("search", "kicked, next ball")
        c = self.cfg
        if self.ball.xy is not None and self.phase in ("approach", "look", "play"):
            bx, by = self.ball_b()
            # In front of the camera and still not seen: it is not there any more.
            in_view = math.hypot(bx, by) > 2 * c.near_m and abs(math.atan2(by, bx)) < c.view_rad
            if self.time - self.ball.seen_t > (c.forget_in_view_s if in_view else c.forget_s):
                self.ball.clear()
        if self.ball.xy is None:
            if self.phase != "search":
                self._enter("search", "the ball is lost")
            if self.phase_t < c.search_after_s:
                self.auto_cmd = [0.0, 0.0, 0.0]
            else:
                self._steer(0.0, 0.0, self._search_sign * c.search_wz)
            return
        if self.phase == "search":
            self._enter("approach", "ball found")
        self._to_the_ball()

    def _to_the_ball(self) -> None:
        """The phases with a ball: approach, look, final, check."""
        c = self.cfg
        if self.phase == "look":
            self.auto_cmd = [0.0, 0.0, 0.0]
            if self.phase_t >= c.look_s and (self._looks >= c.look_detections or self.phase_t >= c.look_max_s):
                ex, ey, eyaw = self._pose_error(c.stage_back)
                ok = math.hypot(ex, ey) < 1.6 * c.stage_tol and abs(eyaw) < 1.6 * c.stage_tol_yaw
                self._enter("final" if ok else "approach")
        if self.phase == "approach":
            self._approach()
        elif self.phase == "final":
            self._final()
        elif self.phase == "check":
            self._check()

    def compute_observation(self) -> torch.Tensor:
        obs = super().compute_observation()
        if self.phase != "off" and self.state != "kick":
            obs[6:9] = torch.tensor(self.auto_cmd, dtype=obs.dtype, device=obs.device)
        return obs


@configclass
class K1ChaseKickPolicyCfg(K1BlindKickPolicyCfg):
    constructor = K1ChaseKickPolicy
    goal_deg: float = 0.0  # the goal, from the heading when k is pressed (+ left)
    goal_m: float = 0.0  # m to the goal; 0: only its direction counts
    kicks_per_press: int = 1  # 0: keep playing until k or the stick
    # The kick (measured in MuJoCo; measure again on the robot).
    kick_dir_deg: float = 25.0  # where the ball goes at aim 0, from the heading
    aim_gain: float = 0.67  # deg of ball direction per deg of aim
    strike_offset: tuple = (0.045, 0.032)  # m ahead, left of the nominal ball spot
    box_x: tuple = (-0.005, 0.095)
    box_y: tuple = (0.0, 0.065)
    box_yaw_deg: float = 10.0
    stance_ok: float = 0.03  # m front/back between the feet; more: shuffle
    stance_max: float = 0.045  # m, to kick at the first try; + stance_relax per retry
    stance_relax: float = 0.015
    stance_max_last: float = 0.08
    # Walking.
    max_vx: float = 0.6
    max_back: float = 0.35
    max_vy: float = 0.3
    max_wz: float = 0.8
    accel: tuple = (2.0, 2.0, 4.0)
    min_speed: float = 0.35
    min_wz: float = 0.5
    gain_pos: float = 0.9
    gain_yaw: float = 1.8
    far_m: float = 1.2
    # Around the ball, to the stage.
    stage_back: float = 0.45
    stage_tol: float = 0.12
    stage_tol_yaw: float = 0.2
    orbit_radius: float = 0.7
    orbit_step: float = 0.8
    look_s: float = 0.6
    look_detections: int = 2
    look_max_s: float = 4.0
    # The last steps.
    final_vx: float = 0.35
    gain_final_y: float = 2.5
    stop_lead: float = 0.10
    final_timeout_s: float = 4.0
    check_s: float = 0.8
    check_max_s: float = 2.0
    still_gyro: float = 0.25
    shuffle_vx: float = 0.5
    shuffle_s: float = 0.2
    max_shuffles: int = 2
    nudge_vx: float = 0.5  # with nudge_s: a step of nudge_m
    nudge_s: float = 0.4
    nudge_m: float = 0.08
    trim_start: tuple = (0.0, 0.0, 0.05)  # the usual drift of a stop in MuJoCo
    trim_gain: float = 0.6
    trim_max: tuple = (0.08, 0.08, 0.2)
    # The ball memory.
    detection_std: float = 0.015  # m, at the feet
    detection_std_per_m: float = 0.03
    odom_error: float = 0.04  # m of error per m walked
    ball_moved_m: float = 0.12
    max_detection_age_s: float = 1.5
    near_m: float = 0.45
    forget_s: float = 8.0
    forget_in_view_s: float = 3.0
    view_rad: float = 0.7
    search_after_s: float = 1.5
    search_wz: float = 0.5
