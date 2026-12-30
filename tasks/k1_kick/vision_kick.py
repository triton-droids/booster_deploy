"""Walk to the ball and kick it with one network that sees the ball.

chase_kick.py's controller places the blind kick with velocity commands. Here
the network (robocup-simulations Booster-K1-Chase, booster/k1_mjlab/chase.py)
does the last play_m itself: it is told where the ball is and where it is to
go, at every step, walks around the ball and corrects the kick to where the
ball really lies. The controller only measures, brings the robot near and
says when to kick.

From chase_kick.py: k or Y starts and stops it, any stick takes over, the goal
direction, the ball's tracker, memory and odometry, the search. Phases:
  search    no ball: stand, then turn on the spot until one is seen
  approach  farther than play_m: walk straight to the ball (the network
            trained with balls up to 1.5 m away)
  play      velocity command 0, ball inputs on: the network walks. The kick
            starts by itself when the remembered ball lies in the window the
            network trained with
  kick      the clip (2.8 s) with the ball inputs still on; no image is used,
            only the memory and the legs' odometry, as in training
After a kick the ball inputs are 0 and the robot stands; for rest_s no image
is used, so that it does not run after the ball it has just kicked.

The network's input is blind_kick.py's with 6 ball inputs after the walk
history (ball_inputs): 690 + 6 | 129 | 2. The numbers in the cfg are the
training's (booster/k1_mjlab/chase.py); booster/tests/test_vision_kick.py
compares them.
"""

from __future__ import annotations

import math

import torch

from booster_deploy.utils.isaaclab.configclass import configclass

from .chase_kick import K1ChaseKickPolicy, K1ChaseKickPolicyCfg, _clip, _wrap


class K1VisionKickPolicy(K1ChaseKickPolicy):
    """The chase, its last steps and the kick by a network that sees the ball."""

    cfg: K1VisionKickPolicyCfg

    def reset(self) -> None:
        super().reset()
        self._rest_until = -math.inf

    # --- measurements ------------------------------------------------------

    def _use_images(self) -> bool:
        if self.state == "kick":
            self._rest_until = self.time + self.cfg.rest_s
        return self.time >= self._rest_until

    def _sense(self) -> None:
        if self.phase == "kick" and self.state != "kick":
            self.ball.clear()  # kicked away
        super()._sense()

    def _goal(self) -> float:
        """Where the ball is to go, from the heading (rad)."""
        self._strike_heading()  # with goal_m: from where the ball lies
        return _wrap(self.goal_yaw - self._heading())

    def ball_inputs(self) -> torch.Tensor:
        """The network's 6 ball inputs (k1_mjlab/chase.py ball_obs); 0 but in play and in its kick."""
        if self.phase not in ("play", "kick") or self.ball.xy is None:
            return torch.zeros(6)
        c, goal = self.cfg, self._goal()
        bx, by = self.ball_b()
        age = min(max(self.time - self.ball.seen_t, 0.0) / c.age_max_s, 1.0)
        return torch.tensor([_clip(bx, c.ball_clip_m), _clip(by, c.ball_clip_m), age,
                             math.sin(goal), math.cos(goal), 1.0])

    def in_window(self) -> bool:
        """The remembered ball lies where the network's kick can start."""
        c = self.cfg
        ox, oy = self.ball_offset()
        x, y = ox - c.strike_offset[0], oy - c.strike_offset[1]
        turn = _wrap(self._goal() - math.radians(c.kick_dir_deg))
        return (c.window_x[0] <= x <= c.window_x[1] and c.window_y[0] <= y <= c.window_y[1]
                and abs(turn) <= math.radians(c.window_yaw_deg))

    # --- phases ------------------------------------------------------------

    def _to_the_ball(self) -> None:
        c = self.cfg
        bx, by = self.ball_b()
        distance = math.hypot(bx, by)
        if self.phase == "approach" and distance <= c.play_m:
            self._enter("play")
        elif self.phase == "play" and distance > c.play_max_m:
            self._enter("approach", "the ball is far")
        if self.phase == "approach":
            bearing = math.atan2(by, bx)
            ahead = max(0.0, math.cos(bearing)) if abs(bearing) < 0.8 else 0.0
            wz = c.gain_yaw * bearing
            if ahead == 0.0:
                wz = math.copysign(max(abs(wz), c.min_wz), bearing)
            self._steer(ahead * c.max_vx, 0.0, wz)
            return
        self.auto_cmd = [0.0, 0.0, 0.0]
        if self.in_window():
            self._start_play_kick()
        elif self.phase_t > c.play_timeout_s:
            self._stop_chase(f"no kick within {c.play_timeout_s:.0f} s")

    def _start_play_kick(self) -> None:
        turn = math.degrees(_wrap(self._goal() - math.radians(self.cfg.kick_dir_deg)))
        aim = _clip(turn, 15.0)
        self.aim = math.radians(aim)
        self.believed_offset = self.ball_offset()
        self._say(f"ball {self.believed_offset[0]:+.3f} m ahead, {self.believed_offset[1]:+.3f} m left of the "
                  f"nominal spot, last seen {self.time - self.ball.seen_t:.1f} s ago: kick, aim {aim:+.0f} deg")
        self._enter("kick")
        self._start_kick()
        self._clip_t = 0  # this network's kicks showed it the clip from frame 0

    def _forward_model(self, obs_history: torch.Tensor) -> torch.Tensor:
        kicking = self.state == "kick"
        kick = self.kick_observation(self._clip_t) if kicking else torch.zeros(self._kick_dim)
        mode = torch.tensor([0.0, 1.0] if kicking else [1.0, 0.0])
        x = torch.cat([obs_history.flatten().cpu(), self.ball_inputs(), kick, mode])
        return self._kick_model(x.to(self.device)).reshape(-1)


@configclass
class K1VisionKickPolicyCfg(K1ChaseKickPolicyCfg):
    constructor = K1VisionKickPolicy
    play_m: float = 1.3  # the network takes over this near to the ball
    play_max_m: float = 1.8  # and gives it back beyond
    play_timeout_s: float = 20.0
    rest_s: float = 1.0
    # As trained.
    ball_clip_m: float = 2.0
    age_max_s: float = 2.0
    window_x: tuple = (-0.06, 0.10)  # m from strike_offset
    window_y: tuple = (-0.07, 0.07)
    window_yaw_deg: float = 15.0
