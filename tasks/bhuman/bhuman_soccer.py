"""Chase the ball, then kick it once: bhuman_chase.py and bhuman_kick.py in one policy.

Y (keyboard 'k') starts the chase. The kick network takes over once the
controller's tracked_ball() (the ball chase's tracker on the robot) is near,
ahead, and sure enough (the trigger_* fields). From there B-Human's network
walks up to the ball and kicks it by itself, fed the tracked ball at every
call (the tracker itself carries an unseen ball for 2 s). The ball is to go
where the robot-to-ball line pointed when the kick started.

One Y, one kick: after it the chase is off and she stands. The kick ends when
the ball has left, is no longer in front of her feet or the tracker lost it,
after kick_s, or at once with Y,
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

    def _yaw(self) -> float:
        w, x, y, z = (float(v) for v in self.robot.data.root_quat_w)
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def _kick_direction(self) -> float:
        return self.kick_heading - self._yaw()

    def _tracked(self) -> tuple[float, float, float, float] | None:
        read = getattr(self.controller, "tracked_ball", None)
        return read() if read is not None else None

    def _end_kick(self, why: str, stop: bool = False) -> None:
        self._kick_until = None
        if self.cfg.kick_from_stack and not stop:
            print(f"[kick] over, {why}", flush=True)
        else:
            self._set_chasing(False, f"kick over, {why}")

    def _ball(self) -> torch.Tensor | None:
        cfg, seen = self.cfg, self._tracked()
        read = getattr(self.controller, "stack_kick", None)
        asked = read is not None and read()  # read at every call: an old request never kicks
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
            far = math.hypot(x, y) > cfg.trigger_distance
            if any(self._stick()) or (far and not cfg.kick_from_stack):
                return None
            if (far or abs(math.atan2(y, x)) > cfg.trigger_bearing or std > cfg.trigger_std
                    or unseen > cfg.trigger_unseen_s):
                if self.time >= self._next_note:
                    self._next_note = self.time + 1.0
                    print(f"[kick] not yet: ball at x={x:.2f} m, y={y:+.2f} m, std {std:.2f} m, "
                          f"seen {unseen:.1f} s ago", flush=True)
                return None
            self._kick_until = self.time + cfg.kick_s
            self._seen_at = self.time
            self.kick_heading = self._yaw() + math.atan2(y, x)
            self.kicks += 1
            print(f"[kick] #{self.kicks}: ball at x={x:.2f} m, y={y:+.2f} m", flush=True)
            self.ball = torch.tensor([x, y], dtype=torch.float32)
            return self.ball
        poll = getattr(self.controller, "kick_requested", None)
        if any(self._stick()) or (poll is not None and poll()):
            self._end_kick("stopped by hand", stop=True)
        elif self.time >= self._kick_until - 1e-9:
            self._end_kick("time is up")
        elif seen is not None and math.hypot(seen[0], seen[1]) > cfg.ball_left_distance:
            self._end_kick("the ball left")
        elif seen is not None and seen[0] < cfg.ball_passed_x:
            self._end_kick("the ball is not in front any more")
        elif self.time - self._seen_at > cfg.lost_s:
            self._end_kick("the ball is lost")
        else:
            if seen is not None:
                self._seen_at = self.time
                self.ball = torch.tensor(seen[:2], dtype=torch.float32)
            return self.ball
        return None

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
    trigger_unseen_s: float = 2.0
    ball_left_distance: float = 1.2  # m
    # The camera shows about 0.5 s late that the ball is gone. Until then the tracker leaves it
    # where it lay, she runs past that place, and the network turns after it (80-110 deg on the
    # K1). Nearer than this it would be inside her foot (toes 0.09 m ahead, ball radius 0.10 m).
    ball_passed_x: float = 0.13  # m ahead
    lost_s: float = 1.5  # without a tracked ball: long enough to finish the kick at its last place
    # A soft kick; k1_bhuman_kick's is strong=True, target_speed=3.4.
    strong: bool = False
    target_speed: float = 1.5  # m/s
