"""Chase the ball, then kick it once: bhuman_chase.py and bhuman_kick.py in one policy.

Y (keyboard 'k') starts the chase. The kick network takes over once the
controller's tracked_ball() (the ball chase's tracker on the robot) is near,
ahead, and sure enough (the trigger_* fields). From there B-Human's network
walks up to the ball and kicks it by itself, fed the tracked ball at every
call (the tracker itself carries an unseen ball for 2 s). The ball is to go
where the robot-to-ball line pointed when the kick started.

One Y, one kick: after it the chase is off and she stands. The kick ends when
the ball has left or the tracker lost it, after kick_s, or at once with Y,
any stick or key velocity, or whatever switches chasing off (bhuman_chase.py:
the stack's emergency stop, a silent safety node). deploy.py's --max-speed
does not limit the kick network's steps.

With kick_from_stack (k1_bhuman_soccer_bt) the soccer stack's behavior tree
decides when to kick: its request (the controller's stack_kick()) starts the
kick if the ball passes the trigger_* checks at that moment; otherwise it is
dropped. After such a kick chasing stays on, so one Y plays on until Y, a
stick or a stop ends it.
"""

from __future__ import annotations

import math
import time

import torch
from booster_deploy.utils.isaaclab.configclass import configclass

from .bhuman_chase import BHumanChasePolicy, BHumanChasePolicyCfg
from .bhuman_kick import BHumanKickPolicy, BHumanKickPolicyCfg


class BHumanSoccerPolicy(BHumanChasePolicy, BHumanKickPolicy):
    """Head on the ball, walk to it, one kick, stand."""

    cfg: BHumanSoccerPolicyCfg

    def reset(self) -> None:
        super().reset()
        self._next_note = 0.0
        self._seen_at = 0.0  # when the tracker last had the ball
        self.kick_heading = 0.0  # world yaw (IMU) the ball is kicked to
        self._hold_yaw = 0.0  # world yaw (IMU) the robot had when the kick started
        self._hold_until = None  # until then the walk turns her back to _hold_yaw
        self._kick_t0 = self._trace_at = 0.0  # the log's times (kick_trace_s)
        self._after_until = None
        self._held = None  # (request or None, deadline): a still ball's kick waiting for the step
        self.ball_vel = torch.zeros(2, dtype=torch.float32)
        self.kick_speed = float(self.cfg.target_speed)
        self.kick_strong = bool(self.cfg.strong)

    def _yaw(self) -> float:
        w, x, y, z = (float(v) for v in self.robot.data.root_quat_w)
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def _kick_direction(self) -> float:
        return self.kick_heading - self._yaw()

    def _ball_velocity(self) -> torch.Tensor:
        return getattr(self, "ball_vel", torch.zeros(2, dtype=torch.float32))

    def _kick_strong(self) -> bool:
        return bool(getattr(self, "kick_strong", self.cfg.strong))

    def _kick_target_speed(self) -> float:
        return float(getattr(self, "kick_speed", self.cfg.target_speed))

    def _tracked(self) -> tuple[float, float, float, float] | None:
        read = getattr(self.controller, "tracked_ball", None)
        return read() if read is not None else None

    def _tracked_velocity(self) -> tuple[float, float]:
        read = getattr(self.controller, "tracked_ball_velocity", None)
        if read is None:
            return (0.0, 0.0)
        vx, vy = read()
        if not (math.isfinite(vx) and math.isfinite(vy)):
            return (0.0, 0.0)
        return float(vx), float(vy)

    def _poll_stack_kick(self) -> tuple[int, float, float] | None:
        read_req = getattr(self.controller, "stack_kick_request", None)
        if read_req is not None:
            return read_req()
        read = getattr(self.controller, "stack_kick", None)
        return (1, 0.0, 0.0) if (read is not None and read()) else None

    def _end_kick(self, why: str, stop: bool = False) -> None:
        self._kick_until = None
        why = f"{why}, after {self.time - self._kick_t0:.2f} s, turned {self._turned():+.0f} deg"
        if self.cfg.kick_trace_s > 0:
            self._after_until, self._trace_at = self.time + 4.0, self.time + 0.5
        if self.cfg.heading_hold_s > 0 and not stop:
            self._hold_until = self.time + self.cfg.heading_hold_s
        self.ball_vel = torch.zeros(2, dtype=torch.float32)
        self.kick_speed = float(self.cfg.target_speed)
        self.kick_strong = bool(self.cfg.strong)
        if self.cfg.kick_from_stack and not stop:
            print(f"[kick] over, {why}", flush=True)
        else:
            self._set_chasing(False, f"kick over, {why}")

    def _ball(self) -> torch.Tensor | None:
        cfg, seen = self.cfg, self._tracked()
        req = self._poll_stack_kick()  # read at every call: an old request never kicks
        # A held kick is kept for this call only; it is held again below, or it is dropped.
        held, self._held = getattr(self, "_held", None), None
        if req is None and held is not None and self.time < held[1]:
            req = held[0]
        asked = req is not None
        stopped = self._stack_stop()[0]
        if stopped:
            if self._kick_until is not None:
                self._end_kick(stopped, stop=True)
            return None
        if self._kick_until is None:
            if not self.chasing or (cfg.kick_from_stack and not asked):
                return None
            if seen is None:
                if asked:
                    print("[kick] not yet: no tracked ball", flush=True)
                return None
            x, y, std, unseen = seen
            vx, vy = self._tracked_velocity()
            dist = math.hypot(x, y)
            max_dist = cfg.trigger_distance
            if cfg.rolling_trigger_distance > max_dist and dist > 1e-6:
                closing = -(x * vx + y * vy) / dist
                if closing >= cfg.rolling_approach_speed:
                    max_dist = cfg.rolling_trigger_distance
            far = dist > max_dist or dist < cfg.trigger_min_distance
            if any(self._stick()) or (far and not cfg.kick_from_stack):
                return None
            if (far or abs(math.atan2(y, x)) > cfg.trigger_bearing or std > cfg.trigger_std
                    or unseen > cfg.trigger_unseen_s):
                if self.time >= self._next_note:
                    self._next_note = self.time + 1.0
                    print(f"[kick] not yet: ball at x={x:.2f} m, y={y:+.2f} m, std {std:.2f} m, "
                          f"seen {unseen:.1f} s ago", flush=True)
                return None
            still = dist <= cfg.trigger_distance and math.hypot(vx, vy) < cfg.rolling_approach_speed
            lo, hi = cfg.still_avoid_phase
            if still and lo < hi and self.walking and lo <= self.t_base < hi:
                until = held[1] if held is not None else self.time + cfg.still_wait_s
                if self.time < until:
                    if held is None:
                        print(f"[kick] waits for the step: phase {self.t_base:.2f}", flush=True)
                    self._held = (req, until)
                    return None
            self._kick_until = self.time + (cfg.kick_s_near if (cfg.kick_s_near > 0 and still) else cfg.kick_s)
            self._hold_yaw, self._hold_until = self._yaw(), None
            self._kick_t0, self._trace_at, self._after_until = self.time, self.time + cfg.kick_trace_s, None
            self._seen_at, self._left_at = self.time, None
            if req is not None and (req[0] == 2 or abs(req[1]) > 1e-6) and math.isfinite(req[1]):
                rel_dir = float(req[1])
            else:
                rel_dir = math.atan2(y, x)
            self.kick_heading = self._yaw() + rel_dir
            if req is not None and req[2] > 0.0 and math.isfinite(req[2]):
                self.kick_speed = min(max(float(req[2]), cfg.min_target_speed), cfg.max_target_speed)
            else:
                self.kick_speed = float(cfg.target_speed)
            self.kick_strong = False if (req is not None and req[0] == 2) else bool(cfg.strong)
            if cfg.dribble:  # the dribble's own speed, below the kick's range; never strong
                self.kick_speed, self.kick_strong = float(cfg.target_speed), False
            self.kicks += 1
            print(f"[kick] #{self.kicks}{' (dribble)' if cfg.dribble else ''}: ball at x={x:.2f} m, y={y:+.2f} m, "
                  f"vel=({vx:+.2f}, {vy:+.2f}) m/s, dir={math.degrees(rel_dir):+.0f} deg, "
                  f"speed={self.kick_speed:.2f} m/s, phase={self.t_base:.2f}, at {time.strftime('%H:%M:%S')}", flush=True)
            self.ball = torch.tensor([x, y], dtype=torch.float32)
            self.ball_vel = torch.tensor([vx, vy], dtype=torch.float32)
            return self.ball
        poll = getattr(self.controller, "kick_requested", None)
        if any(self._stick()) or (poll is not None and poll()):
            self._end_kick("stopped by hand", stop=True)
        elif self.time >= self._kick_until - 1e-9:
            self._end_kick("time is up")
        elif self._ball_left(seen):
            self._end_kick("the ball left")
        elif self._turned_too_far(seen):
            self._end_kick("turned too far")
        elif self.time - self._seen_at > cfg.lost_s:
            self._end_kick("the ball is lost")
        elif cfg.unseen_s > 0 and seen is not None and seen[3] > cfg.unseen_s:
            self._end_kick(f"the ball was not seen for {seen[3]:.1f} s")
        else:
            if seen is not None:
                self._seen_at = self.time
                self.ball = torch.tensor(seen[:2], dtype=torch.float32)
                vx, vy = self._tracked_velocity()
                self.ball_vel = torch.tensor([vx, vy], dtype=torch.float32)
            if cfg.kick_trace_s > 0 and self.time >= self._trace_at:
                self._trace_at = self.time + cfg.kick_trace_s
                where = "none" if seen is None else f"x={seen[0]:.2f} m, y={seen[1]:+.2f} m, seen {seen[3]:.1f} s ago"
                print(f"[kick] t={self.time - self._kick_t0:.1f} s: tracked ball {where}; turned {self._turned():+.0f} deg",
                      flush=True)
            return self.ball
        return None

    def _ball_left(self, seen: tuple[float, float, float, float] | None) -> bool:
        """Two detections in a row beyond ball_left_distance. One may be wrong, or the tracker has carried
        the ball there: it ended a kick after 0.02 s (K1, 2026-12-31, kick 7)."""
        if seen is None:
            return False
        if math.hypot(seen[0], seen[1]) <= self.cfg.ball_left_distance:
            self._left_at = None
            return False
        detected = self.time - seen[3]
        if self._left_at is None:
            self._left_at = detected
        return detected - self._left_at > 0.1  # detections are 0.2 s apart

    def _turned_too_far(self, seen: tuple[float, float, float, float] | None) -> bool:
        """Turned beyond both the heading at the start and the kick's direction: it hunts the ball."""
        cfg = self.cfg
        unseen = math.inf if seen is None else seen[3]
        limit = cfg.max_turn_unseen if cfg.max_turn_unseen > 0 and unseen > cfg.turn_unseen_s else cfg.max_turn
        if limit <= 0:
            return False
        turned = math.remainder(self._yaw() - self._hold_yaw, math.tau)
        aim = math.remainder(self.kick_heading - self._hold_yaw, math.tau)
        return not min(0.0, aim) - limit <= turned <= max(0.0, aim) + limit

    def _turned(self) -> float:
        """Degrees turned since the kick started (IMU yaw), left positive."""
        return math.degrees(math.remainder(self._yaw() - self._hold_yaw, math.tau))

    def _command(self) -> tuple[float, float, float]:
        cmd = super()._command()  # Y, the sticks and the stack's stop, as before
        if self._after_until is not None and self.time >= self._trace_at:
            self._trace_at = self.time + 0.5
            print(f"[kick] {self.time - self._kick_t0:.1f} s after its start: turned {self._turned():+.0f} deg, "
                  f"command ({cmd[0]:+.2f}, {cmd[1]:+.2f}, {cmd[2]:+.2f})", flush=True)
            if self.time >= self._after_until:
                self._after_until = None
        if self._hold_until is None:
            return cmd
        err = math.remainder(self._hold_yaw - self._yaw(), math.tau)
        if (any(self._stick()) or self._stack_stop()[0] or self._kick_until is not None
                or self.time >= self._hold_until or abs(err) < self.cfg.heading_hold_tol):
            self._hold_until = None
            return cmd
        gain, most = self.cfg.heading_hold_gain, self.cfg.heading_hold_max
        return (0.0, 0.0, min(max(gain * err, -most), most))

    def _stick(self) -> tuple[float, float, float]:
        c = self.controller.vel_command
        return (0.0, 0.0, 0.0) if c is None else (c.lin_vel_x, c.lin_vel_y, c.ang_vel_yaw)


@configclass
class BHumanSoccerPolicyCfg(BHumanChasePolicyCfg, BHumanKickPolicyCfg):
    constructor = BHumanSoccerPolicy
    kick_from_stack: bool = False  # kick when the behavior tree asks, not by the ball's place alone
    kick_s: float = 5.0  # the longest a kick may take, its last steps to the ball included
    trigger_distance: float = 0.7  # m; the chase itself stops about 0.5 m from the ball
    trigger_bearing: float = 0.35  # rad
    # On the K1 a detection is 0.9 s old when it arrives, and up to 2 s before the next one. The
    # tracker's std grows with that age (0.35-0.75 m for a ball lying still, whose place moves
    # by 1 cm), so these only refuse what the tracker is about to drop.
    trigger_std: float = 0.9  # m
    trigger_unseen_s: float = 2.0  # keep it below unseen_s, or a kick may end as it starts
    trigger_min_distance: float = 0.0  # m; nearer than this the ball would be under the robot. 0: off
    ball_left_distance: float = 1.2  # m
    lost_s: float = 1.5  # without a tracked ball: long enough to finish the kick at its last place
    # A soft kick; k1_bhuman_kick's is strong=True, target_speed=3.4.
    strong: bool = False
    target_speed: float = 1.5  # m/s
    min_target_speed: float = 0.5  # m/s (K1_kick_inner / K1_kick_rolling_v1 trained range)
    max_target_speed: float = 3.4  # m/s
    # For rolling-ball kick networks: trigger earlier when a passed ball rolls toward the robot.
    rolling_trigger_distance: float = 0.0  # m; 0 disables the wider rolling-ball trigger
    rolling_approach_speed: float = 0.3  # m/s radial closing speed toward the robot
    # A ball that lay still within trigger_distance is hit 0.6-1.0 s after the kick starts (MuJoCo, both
    # networks). After kick_s_near the walk takes over, so the kick network does not hunt the ball the
    # tracker still reports at its old place. 0: kick_s as before.
    kick_s_near: float = 0.0  # s
    # A still ball's kick does not start while the walk's phase (t_base) is in this range: it waits,
    # walking on, for still_wait_s at most. lo >= hi: off.
    still_avoid_phase: tuple = (0.0, 0.0)
    still_wait_s: float = 0.3  # s
    # End a kick once the last detection is this old. The tracker itself carries an unseen ball for
    # about 2 s, so lost_s only counts from there. 0: off.
    unseen_s: float = 0.0  # s
    # End a kick once it has turned this far past its start and its direction (0: off): the network turns
    # after the place the tracker still reports. The second limit counts once the ball is unseen for turn_unseen_s.
    max_turn: float = 0.0  # rad
    max_turn_unseen: float = 0.0  # rad
    turn_unseen_s: float = 0.6  # s
    kick_trace_s: float = 0.2  # s between the log's lines during a kick; 0: none
    # After a kick that ended by itself: turn back to the heading at its start, then stand or chase on.
    heading_hold_s: float = 0.0  # s at most; 0: off
    heading_hold_gain: float = 1.5  # rad/s per rad
    heading_hold_max: float = 0.5  # rad/s
    heading_hold_tol: float = 0.05  # rad
