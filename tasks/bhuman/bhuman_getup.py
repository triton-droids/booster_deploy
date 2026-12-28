"""B-Human's slow K1 get-up (RoboCup 2026) as a booster_deploy policy, then
their walk.

The robot lies on the floor. One network (robots/k1/models/K1_getup.onnx)
gets it up from face down and face up, fed and sequenced as their
GetUpEngine.cpp (bhuman/BHumanCodeRelease 8ab2b6e) does with its slow policy:

- "prepare": 1 s to a pose that suits how the robot lies.
- "stand_up": one call every 20 ms, all 22 joints, position control with the
  walk's gains, ankle pitch at 50 % stiffness. Target = clip(output, +-3) +
  offset. Input (73): gravity; gyro; phase; angles - offset; velocities * 0.1;
  last targets - offset. The phase runs 1.5x: 3.5 s from face down, 4 s from
  face up.
- A try is given up when the trunk angle leaves the range expected at that
  time: the robot goes limp.
- Up: k1_bhuman_walk's engine takes over from the last targets. It steps in
  place for 1 s, then stands; the remote drives it.

What is ours:
- One try (max_tries): after a failed one the run ends in damping mode, the
  robot limp. Theirs tries three times, 2 s apart; max_tries = 3 does that.
- Up needs the whole phase, a trunk within 20 deg, turning under 50 deg/s, and
  hips over 0.35 m above the lower sole (from the leg angles). Theirs uses the
  centre of mass. Not up 1 s after the phase ended: the try failed.
- It starts only when the trunk is tilted over 45 deg.
- The remote's speed counts only after it was zero once since the robot got up.
- Their fast get-up is left out: it needs torque control and pushes off with
  the head.

The walk's fall protection is off during the get-up and on again after it.

triton-droids/robocup-simulations booster/bhuman_getup.py is the MuJoCo
reference; its tests check this port against it step by step.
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

N = 22
# The ranges of the head and arm joints (K1_22dof.xml); the legs' are LEG_LIMITS.
UPPER_LIMITS = [
    (-1.012, 1.012), (-0.314, 0.794),
    (-2.932, 1.196), (-1.642, 1.629), (-1.885, 1.885), (-2.242, 0.816),
    (-2.932, 1.196), (-1.642, 1.629), (-1.885, 1.885), (-0.816, 2.242),
]
LIMP_KD = [0.0] * 2 + [0.5] * 8 + [1.0] * 12  # motorParameters.cfg, dDamping

# getUpEngine.cfg: phase time (s), then the trunk angle's min/max about x and y (deg).
FRONT = [(1.0, -40, 40, 70, 130), (2.0, -40, 40, 70, 140), (2.5, -40, 40, 70, 120), (3.5, -40, 40, 50, 110),
         (4.0, -30, 30, 20, 70), (4.25, -20, 20, 0, 60), (5.25, -20, 20, -30, 45)]
BACK = [(1.0, -40, 40, -110, -70), (2.5, -40, 40, -110, -70), (3.0, -40, 40, -110, -70),
        (3.5, -40, 40, -150, -90), (4.25, -40, 40, -150, -100), (5.0, -30, 30, -120, -50),
        (6.0, -20, 20, -30, 30)]


def _pose(head_pitch: float, shoulder_roll: float, left_leg: tuple, right_leg: tuple) -> torch.Tensor:
    """A prepare pose (deg); legs as (hip pitch, hip roll, knee)."""
    q = torch.zeros(N)
    q[1], q[3], q[7] = head_pitch, -shoulder_roll, shoulder_roll
    q[[10, 11, 13]] = torch.tensor(left_leg, dtype=torch.float32)
    q[[16, 17, 19]] = torch.tensor(right_leg, dtype=torch.float32)
    return torch.deg2rad(q)


# (pose, seconds); signs as in getUpEngine.cfg, its odd right hip pitch included.
ON_SIDE_FRONT = [(_pose(-20, 40, (-50, 20, 0), (50, -20, 0)), 0.5), (_pose(-20, 83, (-40, 10, 20), (-40, -10, 20)), 0.5)]
ON_SIDE_BACK = [(_pose(20, 40, (-60, 20, 0), (60, -20, 0)), 0.5), (_pose(20, 83, (-40, 10, 20), (40, -10, 20)), 0.5)]
FLAT = [(_pose(0, 83, (0, 0, 0), (0, 0, 0)), 1.0)]


def _rot(axis: int, angle: float) -> torch.Tensor:
    c, s = math.cos(angle), math.sin(angle)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = torch.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


# A leg's chain from the hip axis (K1_22dof.xml): (offset to the joint in m, axis).
# The hips' and ankles' sideways offsets do not matter for the height and are left out.
_CHAIN = [((0.0, 0.0, 0.0), 1), ((0.0, 0.0, -0.026), 0), ((0.012, 0.0, -0.0485), 2),
          ((-0.014, 0.0, -0.117), 1), ((0.000197, 0.0, -0.24519), 1), ((0.0, 0.0, 0.0), 0)]
HIP_Y, FOOT_HEIGHT = 0.096, 0.038


def hip_height(q_legs: torch.Tensor, gravity: torch.Tensor) -> float:
    """The hip axes' midpoint above the lower sole (m), from the 12 leg angles
    (left, right) and gravity in the trunk frame."""
    heights = []
    for side, q in ((1.0, q_legs[:6]), (-1.0, q_legs[6:])):
        p, r = torch.tensor([0.0, side * HIP_Y, 0.0]), torch.eye(3)
        for (offset, axis), angle in zip(_CHAIN, q.tolist()):
            p = p + r @ torch.tensor(offset)
            r = r @ _rot(axis, angle)
        p = p + r @ torch.tensor([0.0, 0.0, -FOOT_HEIGHT])
        heights.append(float(p @ gravity))
    return max(heights)


def tilt(gravity: torch.Tensor) -> tuple[float, float]:
    """The trunk's rotation without yaw as an axis angle's x and y (deg):
    y = +90 face down, -90 face up."""
    x, y, z = (-gravity).tolist()
    side = math.hypot(x, y)
    if side < 1e-9:
        return 0.0, 0.0
    angle = math.degrees(math.atan2(side, z)) / side
    return angle * y, -angle * x


class BHumanGetUpPolicy(BHumanWalkPolicy):
    """B-Human's slow get-up once, then B-Human's walk."""

    def __init__(self, cfg: BHumanGetUpPolicyCfg, controller: BaseController):
        path = cfg.getup_checkpoint_path
        super().__init__(cfg, controller)  # ends in reset()
        self.cfg = cfg
        if not os.path.isabs(path):
            path = os.path.join(self.task_path, path)
        self._getup_model = create_policy_runner(path, self.device)
        self.getup_offset = torch.zeros(N)
        self.getup_offset[self.leg] = self.offset
        limits = torch.tensor(UPPER_LIMITS, dtype=torch.float32)
        self.lo = torch.cat([limits[:, 0], self.q_lo])
        self.hi = torch.cat([limits[:, 1], self.q_hi])

    def reset(self, request: torch.Tensor | None = None) -> None:
        super().reset(request)
        self.state = "start"
        self.clock = 0.0
        self.tries = 0
        self.targets: torch.Tensor | None = None
        self._remote_released = False

    # --- the sequence --------------------------------------------------------

    def _enter(self, state: str, note: str = "") -> None:
        self.state, self.since = state, self.clock
        print(f"[getup] {state}{': ' + note if note else ''}", flush=True)

    def _prepare(self, x: float, y: float) -> None:
        self.motion = FLAT if abs(x) < 40 else ON_SIDE_BACK if y < 30 else ON_SIDE_FRONT
        self.part = 0
        self.part_from = self._q().clone()
        self._enter("prepare", f"trunk {x:+.0f} deg sideways, {y:+.0f} deg forward")

    def _failed(self, why: str) -> None:
        self._enter("limp" if self.tries < self.cfg.max_tries else "gave up", why)

    def _q(self) -> torch.Tensor:
        return self.robot.data.joint_pos.float().cpu()

    @property
    def _phase_time(self) -> float:
        return (self.clock - self.since) * self.cfg.getup_speed

    def _update(self, gravity: torch.Tensor) -> None:
        cfg = self.cfg
        x, y = tilt(gravity)
        if self.state == "start":
            if max(abs(x), abs(y)) < cfg.start_tilt_deg:
                self._enter("gave up", f"the robot is not lying down (trunk {x:+.0f}, {y:+.0f} deg)")
            else:
                self._prepare(x, y)
        elif self.state == "limp" and self.clock - self.since >= cfg.limp_s - 1e-9:
            self._prepare(x, y)
        elif self.state == "prepare" and self.clock - self.since >= self.motion[self.part][1] - 1e-9:
            self.part_from = self.motion[self.part][0]
            self.part += 1
            self.since = self.clock
            if self.part == len(self.motion):
                self.tries += 1
                self.table = FRONT if y > 0 else BACK
                self._enter("stand_up", f"face {'down' if y > 0 else 'up'}, try {self.tries}")
        elif self.state == "stand_up":
            self._check(x, y, gravity)

    def _check(self, x: float, y: float, gravity: torch.Tensor) -> None:
        cfg, t, end = self.cfg, self._phase_time, self.table[-1][0]
        if t > self.table[0][0]:
            i = next((i for i, row in enumerate(self.table) if row[0] >= t), len(self.table) - 1)
            a, b = self.table[max(i - 1, 0)], self.table[i]
            ratio = min(max((t - a[0]) / (b[0] - a[0]), 0.0), 1.0)
            x0, x1, y0, y1 = (a[k] + ratio * (b[k] - a[k]) for k in range(1, 5))
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                self._failed(f"trunk at {x:+.0f}, {y:+.0f} deg, {t / cfg.getup_speed:.1f} s into the try")
                return
        if t < end - 1e-6:
            return
        gyro = self.robot.data.root_ang_vel_b.float().cpu()
        height = hip_height(self._q()[self.leg], gravity)
        if (max(abs(x), abs(y)) < cfg.up_tilt_deg and float(gyro[:2].abs().max()) < cfg.up_gyro
                and height > cfg.up_hip_height):
            self._enter("up", f"hips at {height:.2f} m, trunk {x:+.0f}, {y:+.0f} deg; B-Human's walk takes over")
            super().reset(request=self.targets)
        elif t > end + cfg.settle_s * cfg.getup_speed:
            self._failed(f"not standing: hips at {height:.2f} m, trunk {x:+.0f}, {y:+.0f} deg")

    def _command(self) -> tuple[float, float, float]:
        command = super()._command()
        if not self._remote_released:
            if any(command):
                return 0.0, 0.0, 0.0
            self._remote_released = True
        return command

    # --- one call --------------------------------------------------------------

    def _set_gains(self, kp: torch.Tensor, kd: torch.Tensor) -> None:
        self.robot.joint_stiffness.copy_(kp)
        self.robot.joint_damping.copy_(kd)

    def inference(self) -> torch.Tensor:
        gravity = self._gravity()
        if self.state != "up":
            self._update(gravity)
        if self.state == "up":
            return super().inference()  # its fall protection included
        if self.state in ("limp", "gave up"):
            self.targets = self._q().clone()
            self._set_gains(torch.zeros(N), torch.tensor(LIMP_KD))
            if self.state == "gave up":
                self.controller.safety_stop()
        elif self.state == "prepare":
            pose, seconds = self.motion[self.part]
            ratio = min((self.clock + self.controller.cfg.policy_dt - self.since) / seconds, 1.0)
            self.targets = self.part_from + ratio * (pose - self.part_from)
            self._set_gains(self.base_kp, self.base_kd)
        else:
            self.targets = self._stand_up(gravity)
        self.clock += self.controller.cfg.policy_dt
        return self.targets.to(self.robot.default_joint_pos.device)

    def _stand_up(self, gravity: torch.Tensor) -> torch.Tensor:
        data, cfg = self.robot.data, self.cfg
        q = torch.minimum(torch.maximum(self._q(), self.lo), self.hi)
        obs = torch.cat([
            gravity, data.root_ang_vel_b.float().cpu(),
            torch.tensor([min(self._phase_time / self.table[-1][0], 1.0)]),
            q - self.getup_offset, data.joint_vel.float().cpu() * cfg.vel_factor,
            self.targets - self.getup_offset,
        ]).float()
        with torch.no_grad():
            out = self._getup_model(obs).reshape(-1).float().cpu()
        if out.numel() != N or not bool(torch.isfinite(out).all()):
            raise RuntimeError(f"get-up network: expected {N} finite outputs, got {out}")
        kp, kd = self.base_kp.clone(), self.base_kd.clone()
        kp[self.ankle] *= cfg.getup_ankle_stiffness
        kd[self.ankle] *= cfg.getup_ankle_stiffness
        self._set_gains(kp, kd)
        return out.clamp(-cfg.getup_clip, cfg.getup_clip) + self.getup_offset


@configclass
class BHumanGetUpPolicyCfg(BHumanWalkPolicyCfg):
    constructor = BHumanGetUpPolicy
    getup_checkpoint_path: str = MISSING  # type: ignore
    max_tries: int = 1
    getup_clip: float = 3.0
    getup_speed: float = 1.5  # speedFactor; trained for 1.5 to 2
    getup_ankle_stiffness: float = 0.5
    limp_s: float = 2.0
    start_tilt_deg: float = 45.0
    up_tilt_deg: float = 20.0
    up_gyro: float = math.radians(50.0)
    up_hip_height: float = 0.35  # m; standing 0.47, at the end of the get-up 0.40-0.43
    settle_s: float = 1.0
