"""B-Human's K1 kick (RoboCup 2026) as a booster_deploy policy, for a ball
placed by hand: no perception.

B-Human's walk (bhuman_walk.py) stands and walks as k1_bhuman_walk. A kick
request (keyboard 'k', or Y on the remote) while the robot stands still runs
their kick network (robots/k1/models/K1_kick_inner.onnx) for kick_s seconds,
told the ball lies still at ball_xy in the robot frame (m; default 0.25 m
ahead, 0.05 m right, in front of the right foot) and is to be kicked straight
ahead. The ball input is not updated while the robot moves: in MuJoCo
(robocup-simulations booster/bhuman_k1.py) that frozen input hits as the true
one does, because the kick reaches the ball within 0.2-0.6 s. Then the ball
is dropped and the walk stands the robot again (their 1 s of walking in place
first). A request while walking, or with a non-zero command, is ignored.

Their kick input (59 numbers, WalkingEngine.cpp), in order: gravity; gyro;
ball (m * 0.1); direction / pi; cos and sin of the phase; leg angles -
offset; leg velocities * 0.1; last targets - offset; raw frequency; flags
[strong, 0, imprecise]; ball velocity (m/s * 0.1, here 0); sin and cos of the
direction; target ball speed (m/s * 0.1); the previous call's ball (m * 0.1).
"""

from __future__ import annotations

import math
import os
from dataclasses import MISSING

import torch
from booster_deploy.controllers.base_controller import BaseController
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.policy_runner import create_policy_runner

from .bhuman_walk import BHumanWalkPolicy, BHumanWalkPolicyCfg


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


class BHumanKickPolicy(BHumanWalkPolicy):
    """B-Human's walk, and on request their kick at a ball placed by hand."""

    def __init__(self, cfg: BHumanKickPolicyCfg, controller: BaseController):
        super().__init__(cfg, controller)
        self.cfg = cfg
        path = cfg.kick_checkpoint_path
        if not os.path.isabs(path):
            path = os.path.join(self.task_path, path)
        self._kick_model = create_policy_runner(path, self.device)
        self.ball = torch.tensor(cfg.ball_xy, dtype=torch.float32)

    def reset(self) -> None:
        super().reset()
        self._kick_pending = False
        self._kick_until: float | None = None
        self.kicks = 0

    def request_kick(self) -> None:
        """Kick at the next call (the remote and keyboard call this too)."""
        self._kick_pending = True

    def _poll_remote(self) -> None:
        # On the robot this policy runs in booster_deploy's inference process;
        # BoosterRobotController.kick_requested reads the request the main
        # process forwards from its remote service. Other controllers have none.
        poll = getattr(self.controller, "kick_requested", None)
        if poll is not None and poll():
            self._kick_pending = True

    def _ball(self) -> torch.Tensor | None:
        self._poll_remote()
        if self._kick_until is not None:
            if self.time < self._kick_until - 1e-9:
                self._kick_pending = False  # a press during the kick does not queue another
                return self.ball
            self._kick_until = None
            print("[kick] done; standing again")
        if self._kick_pending:
            self._kick_pending = False
            if self.walking or any(self._command()):
                print("[kick] ignored: release the stick and let the robot stand still first")
                return None
            self._kick_until = self.time + self.cfg.kick_s
            self.kicks += 1
            x, y = self.cfg.ball_xy
            print(f"[kick] #{self.kicks}: ball at x={x:.2f} m, y={y:+.2f} m, for {self.cfg.kick_s:.1f} s")
            return self.ball
        return None

    def _kick_direction(self) -> float:
        """Where the ball goes, relative to the robot's heading (rad)."""
        return self.cfg.kick_direction

    def _ball_velocity(self) -> torch.Tensor:
        """The ball's velocity in the robot frame (vx, vy in m/s). Zero for a ball at rest."""
        return torch.zeros(2, dtype=torch.float32)

    def _kick_strong(self) -> bool:
        return bool(self.cfg.strong)

    def _kick_target_speed(self) -> float:
        return float(self.cfg.target_speed)

    def _kick_dribble(self) -> bool:
        """Input 49, which B-Human's kick never sets: 1 asks our dribble networks (k1_mjlab bkick,
        Dribble) to keep the ball rolling in the kick direction at the target speed."""
        return bool(self.cfg.dribble)

    def _kick_net(self, obs: torch.Tensor) -> torch.Tensor:
        return self._kick_model(obs)

    def _kick_obs(self, gravity: torch.Tensor, ball_pos: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        q, qd = self._legs()
        gyro = self.robot.data.root_ang_vel_b.float().cpu()
        phase = 2 * math.pi * self.t_base  # the kick only runs while walking
        d = _wrap(self._kick_direction())
        bv = self._ball_velocity().float().cpu()
        bv_norm = float(torch.linalg.norm(bv))
        if bv_norm > cfg.ball_vel_clip:
            bv = bv * (cfg.ball_vel_clip / bv_norm)
        return torch.cat([
            gravity, gyro,
            ball_pos * cfg.ball_factor, torch.tensor([d / math.pi]),
            torch.tensor([math.cos(phase), math.sin(phase)]),
            q - self.offset, qd * cfg.vel_factor, self.last_target[self.leg] - self.offset,
            torch.tensor([self.raw_freq]),
            torch.tensor([float(self._kick_strong()), float(self._kick_dribble()), float(cfg.imprecise)]),
            torch.tensor([float(bv[0]) * cfg.ball_factor, float(bv[1]) * cfg.ball_factor, 0.0]),
            torch.tensor([math.sin(d), math.cos(d)]),
            torch.tensor([self._kick_target_speed() * cfg.ball_factor]),
            self.old_ball * cfg.ball_factor,
        ]).float()


@configclass
class BHumanKickPolicyCfg(BHumanWalkPolicyCfg):
    constructor = BHumanKickPolicy
    kick_checkpoint_path: str = MISSING  # type: ignore
    # Where the ball is placed (robot frame: ahead, left; m) and where it goes (rad, 0 = ahead).
    ball_xy: tuple = (0.25, -0.05)
    kick_direction: float = 0.0
    kick_s: float = 1.0  # how long the kick network runs per request
    # K1_kick_inner: rlKickStrong, so the target speed is the top of its range (0.5-3.4 m/s).
    strong: bool = True
    imprecise: bool = False
    dribble: bool = False  # only for a network trained with it (K1_kick_dribble_*)
    target_speed: float = 3.4
    ball_factor: float = 0.1  # ballFactor, ballVelFactor, kickRangeFactor
    ball_vel_clip: float = 2.0  # m/s: matches bhuman_k1.BALL_VEL_CLIP and bkick.BALL_CLIP
