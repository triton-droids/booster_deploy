"""B-Human's K1 walk (RoboCup 2026) as a booster_deploy policy.

Their network (robots/k1/models/K1_walk.onnx) is fed as their
WalkingEngine.cpp (bhuman/BHumanCodeRelease 8ab2b6e) feeds it:

- One call every 20 ms. The network drives the 12 leg joints only.
  Target = clip(output, +-2) + offset; no action scale, no filter.
- Output 13 is a step-frequency offset: f = 1.5 + clip(out, +-0.5) Hz. While
  walking, the gait phase advances 0.02 f per call.
- Input (344 numbers):
  - 10 history frames, oldest first, each [gravity 3, gyro 3,
    leg angles - offset 12, last targets - offset 12, 0, 0];
  - the command (m/s, m/s, rad/s);
  - cos and sin of the phase;
  - leg velocities * 0.1;
  - the raw frequency output;
  - 6 zeros (the kick's fields).
- A zero command stands only after 1 s of slow commands. While standing, the
  ankle pitch stiffness swings between 60 % and 80 % with a 0.5 s period.

Not ported: their arm swing (it needs the feet's forward kinematics; the
arms hold their stand pose, which changes the walk by < 0.02 m/s in MuJoCo).

The kick network runs on the same engine: a subclass returns a ball from
_ball() (robot frame, m) and inference() then feeds their walk-to-ball
command and, within their switch distance, the kick network's 59 inputs
(bhuman_kick.py). With no ball (_ball() returns None) this is the walk alone.

triton-droids/robocup-simulations booster/bhuman_k1.py is the MuJoCo
reference; its tests check this port against it step by step.
"""

from __future__ import annotations

from collections import deque
from dataclasses import MISSING
import math
import os

import torch

from booster_deploy.controllers.base_controller import BaseController, Policy
from booster_deploy.controllers.controller_cfg import PolicyCfg
from booster_deploy.utils.isaaclab import math as lab_math
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.policy_runner import create_policy_runner

_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")
LEG_JOINTS = [f"{side}_{j}_joint" for side in ("left", "right") for j in _LEG]
ARMS = slice(2, 10)  # the arm joints in the robot's order
LEG_OFFSET = [-0.2, 0.0, 0.0, 0.4, -0.25, 0.0] * 2
# The legs' joint ranges (K1_22dof.xml); their measured angles are clipped to them.
LEG_LIMITS = [
    (-2.958, 2.226), (-0.375, 1.536), (-1.012, 1.012), (0.0, 2.321), (-0.87, 0.345), (-0.345, 0.345),
    (-2.958, 2.226), (-1.536, 0.375), (-1.012, 1.012), (0.0, 2.321), (-0.87, 0.345), (-0.345, 0.345),
]


class BHumanWalkPolicy(Policy):
    """B-Human's walking engine around K1_walk.onnx, walk only."""

    def __init__(self, cfg: BHumanWalkPolicyCfg, controller: BaseController):
        super().__init__(cfg, controller)
        self.cfg = cfg
        self.robot = controller.robot
        self.device = torch.device(cfg.device)
        path = cfg.checkpoint_path
        if not os.path.isabs(path):
            path = os.path.join(self.task_path, path)
        self._model = create_policy_runner(path, self.device)

        names = self.robot.cfg.joint_names
        self.leg = torch.tensor([names.index(n) for n in LEG_JOINTS], dtype=torch.long)
        self.offset = torch.tensor(LEG_OFFSET, dtype=torch.float32)
        limits = torch.tensor(LEG_LIMITS, dtype=torch.float32)
        self.q_lo, self.q_hi = limits[:, 0], limits[:, 1]
        self.stand_pose = self.robot.default_joint_pos.clone()
        self.ankle = torch.tensor([names.index("left_ankle_pitch_joint"),
                                   names.index("right_ankle_pitch_joint")], dtype=torch.long)
        self.base_kp = self.robot.joint_stiffness.clone()
        self.base_kd = self.robot.joint_damping.clone()
        self.reset()

    def reset(self, request: torch.Tensor | None = None) -> None:
        """request: the joint targets of the motion before (bhuman_getup.py). The
        walk then starts from them as theirs does after another motion: it steps
        for low_speed_stand_s before it may stand, and the arms move to their
        pose over arm_blend_s. None: from rest."""
        self.request = None if request is None else request.float().cpu().clone()
        self.history: deque | None = None  # newest first, as their ring buffer
        self.last_target = self.stand_pose.clone()
        self.t_base = 0.0
        self.raw_freq = self.freq = self.cfg.freq_base  # WalkPhase starts both at the base
        self.walking = False
        # From rest a zero command stands at once.
        self.slow_walk_start = -self.cfg.low_speed_stand_s if request is None else 0.0
        self.time = 0.0
        self.kicking = False  # the last call ran the kick network
        self.last_ball_dist = 0.0
        self.old_ball = torch.zeros(2)
        self.robot.joint_stiffness.copy_(self.base_kp)
        self.robot.joint_damping.copy_(self.base_kd)

    def _gravity(self) -> torch.Tensor:
        gravity_w = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32)
        return lab_math.quat_apply_inverse(self.robot.data.root_quat_w.float().cpu(), gravity_w)

    def _legs(self) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.robot.data
        q = data.joint_pos.float().cpu()[self.leg].clamp(self.q_lo, self.q_hi)
        return q, data.joint_vel.float().cpu()[self.leg]

    def _push(self, gravity: torch.Tensor, init: bool) -> None:
        q, _ = self._legs()
        gyro = torch.zeros(3) if init else self.robot.data.root_ang_vel_b.float().cpu()
        self.history.appendleft(torch.cat([
            gravity, gyro, q - self.offset, self.last_target[self.leg] - self.offset, torch.zeros(2)]))

    def _command(self) -> tuple[float, float, float]:
        c = self.controller.vel_command
        if c is None:
            return 0.0, 0.0, 0.0
        return float(c.lin_vel_x), float(c.lin_vel_y), float(c.ang_vel_yaw)

    def _ball(self) -> torch.Tensor | None:
        """The ball in the robot frame (x, y in m) for this call, or None: walk only."""
        return None

    def _kick_net(self, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("a ball needs a kick network (bhuman_kick.py)")

    def _kick_obs(self, gravity: torch.Tensor, ball_pos: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("a ball needs a kick network (bhuman_kick.py)")

    def inference(self) -> torch.Tensor:
        cfg = self.cfg
        gravity = self._gravity()
        if cfg.enable_safety_fallback and gravity[2] > -0.5:
            print("\nFalling detected, stopping policy for safety. You can disable safety fallback "
                  f"by setting {cfg.__class__.__name__}.enable_safety_fallback to False.")
            self.controller.safety_stop()

        ball = self._ball()
        if ball is not None:  # beyond the kick's range: walk to the ball (bhuman_k1.py's stand-in)
            bx, by = float(ball[0]), float(ball[1])
            cmd = [min(max(0.8 * bx, -0.5), 1.0), min(max(0.8 * by, -0.5), 0.5),
                   min(max(1.5 * math.atan2(by, bx), -2.0), 2.0)]
        else:
            cmd = list(self._command())
        should_stop = ball is None and not any(cmd)
        if self.history is None:  # their resetHistoryData: last targets = the measured angles
            self.last_target = (self.robot.data.joint_pos.float().cpu().clone() if self.request is None
                                else self.request.clone())
            self.history = deque(maxlen=cfg.history)
            for _ in range(cfg.history):
                self._push(gravity, init=True)

        slow = all(abs(c) < s for c, s in zip(cmd, cfg.slow_step))
        if self.kicking or not slow:
            self.slow_walk_start = self.time
        walking = not should_stop
        if should_stop and self.time - self.slow_walk_start < cfg.low_speed_stand_s - 1e-6:
            walking, cmd = True, [1e-6, 0.0, 0.0]  # their Pose2f(0.001 mm, 0)
        if walking and not self.walking:  # from standing: the first step's leg
            self.t_base = 0.5 if cmd[1] < 0 or (cmd[1] == 0 and cmd[2] < 0) else 0.0
        if not walking:
            self.t_base = 0.0

        self._push(gravity, init=False)
        dist = float(torch.linalg.norm(ball)) if ball is not None else math.inf
        ball_pos = None
        if ball is not None:  # their ball inputs: clipped at 2 m; the previous ball resets on a jump
            ball_pos = ball.float() * min(1.0, cfg.ball_clip / max(dist, 1e-9))
            if float(torch.linalg.norm(ball_pos - self.old_ball)) > cfg.old_ball_jump:
                self.old_ball = ball_pos.clone()
        threshold = cfg.policy_switch + (
            cfg.hysteresis if self.last_ball_dist < cfg.policy_switch else -cfg.hysteresis)
        self.kicking = ball is not None and walking and dist <= threshold
        if self.kicking:
            self.last_ball_dist = dist - cfg.hysteresis
            with torch.no_grad():
                out = self._kick_net(self._kick_obs(gravity, ball_pos)).reshape(-1).float().cpu()
        else:
            self.last_ball_dist = dist + cfg.hysteresis
            _, qd = self._legs()
            phase = 2 * math.pi * self.t_base
            obs = torch.cat([
                torch.cat(list(reversed(self.history))),
                torch.tensor(cmd if walking else [0.0, 0.0, 0.0], dtype=torch.float32),
                torch.tensor([math.cos(phase), math.sin(phase)] if walking else [0.0, 0.0]),
                qd * cfg.vel_factor,
                torch.tensor([self.raw_freq]),
                torch.zeros(6),
            ]).float()
            with torch.no_grad():
                out = self._model(obs).reshape(-1).float().cpu()
        if ball_pos is not None:
            self.old_ball = ball_pos.clone()
        if out.numel() != 13:
            raise RuntimeError(f"policy returned {out.numel()} outputs; expected 13")
        self.raw_freq = float(out[12].clamp(-cfg.freq_clip, cfg.freq_clip))
        self.freq = cfg.freq_base + self.raw_freq

        target = self.stand_pose.clone()
        target[self.leg] = out[:12].clamp(-cfg.action_clip, cfg.action_clip) + self.offset
        if self.request is not None:  # their two linear blends in one
            ratio = min(self.time / cfg.arm_blend_s, 1.0) ** 2
            target[ARMS] = self.request[ARMS] + ratio * (target[ARMS] - self.request[ARMS])
        self.last_target = target.clone()

        kp, kd = self.base_kp.clone(), self.base_kd.clone()
        if not walking:
            ratio = (math.sin(2 * math.pi * self.time / 0.5) + 1) / 2
            lo, hi = cfg.stand_ankle_stiffness
            stiffness = lo * ratio + hi * (1 - ratio)
            kp[self.ankle] *= stiffness
            kd[self.ankle] *= stiffness
        self.robot.joint_stiffness.copy_(kp)
        self.robot.joint_damping.copy_(kd)

        self.walking = walking
        self.t_base = (self.t_base + self.controller.cfg.policy_dt * self.freq * walking) % 1.0
        self.time += self.controller.cfg.policy_dt
        return target.to(self.robot.default_joint_pos.device)


@configclass
class BHumanWalkPolicyCfg(PolicyCfg):
    constructor = BHumanWalkPolicy
    checkpoint_path: str = MISSING  # type: ignore
    history: int = 10
    action_clip: float = 2.0
    freq_base: float = 1.5
    freq_clip: float = 0.5
    vel_factor: float = 0.1
    # A command under all three is slow (slowWalkStepSpeed): m/s, m/s, rad/s.
    slow_step: tuple = (0.075, 0.030, math.radians(10.0))
    low_speed_stand_s: float = 1.0
    arm_blend_s: float = 1.0  # armInterpolationTime
    stand_ankle_stiffness: tuple = (0.6, 0.8)
    # The kick's switch (WalkingEngine.cpp): the kick network runs for a ball
    # within policy_switch +- hysteresis m; balls past ball_clip m are fed at it.
    policy_switch: float = 1.5
    hysteresis: float = 0.3
    ball_clip: float = 2.0
    old_ball_jump: float = 0.2
