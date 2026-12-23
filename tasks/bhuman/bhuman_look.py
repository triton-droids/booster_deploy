"""B-Human's K1 walk with the head following a gaze target.

The legs are B-Human's walk (bhuman_walk.py), whose network neither reads nor
drives the head. The two head joints go to the angles the perception stack
asks for: the controller's gaze_target() (platform_interfaces/GazeTarget on
the robot; yaw + left, pitch + down, the joints' own signs), clipped to
yaw_range and pitch_range and limited to max_yaw_speed and max_pitch_speed.

In Custom mode the firmware does not move the head (RotateHead), so this
policy must. A gaze older than gaze_timeout_s is not followed: the head holds
where it is, and after center_after_s without a gaze it returns to straight
ahead. Falling, lost /low_state and the remote work as in the walk.
"""

from __future__ import annotations

import torch
from booster_deploy.controllers.base_controller import BaseController
from booster_deploy.utils.isaaclab.configclass import configclass

from .bhuman_walk import BHumanWalkPolicy, BHumanWalkPolicyCfg

HEAD_JOINTS = ("aahead_yaw_joint", "aahead_pitch_joint")


class BHumanLookPolicy(BHumanWalkPolicy):
    """B-Human's walk, and a head that looks where it is told."""

    def __init__(self, cfg: BHumanLookPolicyCfg, controller: BaseController):
        super().__init__(cfg, controller)
        self.cfg = cfg
        self.head = [self.robot.cfg.joint_names.index(n) for n in HEAD_JOINTS]

    def reset(self) -> None:
        super().reset()
        self.head_target: list[float] | None = None  # the first call starts at the measured angles
        self.no_gaze_s = 0.0

    def _gaze(self) -> tuple[float, float, float] | None:
        # Only BoosterRobotController (and a test) has a gaze; without one the head stays ahead.
        read = getattr(self.controller, "gaze_target", None)
        return read() if read is not None else None

    def _look(self) -> list[float]:
        """The head joints' targets (yaw, pitch) for this call."""
        cfg, dt = self.cfg, self.controller.cfg.policy_dt
        if self.head_target is None:
            self.head_target = [float(self.robot.data.joint_pos[j]) for j in self.head]
        gaze = self._gaze()
        if gaze is not None and gaze[2] <= cfg.gaze_timeout_s:
            self.no_gaze_s = 0.0
            goal = gaze[:2]
        else:
            self.no_gaze_s += dt
            goal = self.head_target if self.no_gaze_s < cfg.center_after_s else (0.0, 0.0)
        for i, (lo, hi), speed in ((0, cfg.yaw_range, cfg.max_yaw_speed),
                                   (1, cfg.pitch_range, cfg.max_pitch_speed)):
            step = min(max(goal[i], lo), hi) - self.head_target[i]
            self.head_target[i] += min(max(step, -speed * dt), speed * dt)
        return self.head_target

    def inference(self) -> torch.Tensor:
        target = super().inference()
        target[self.head] = torch.tensor(self._look(), dtype=target.dtype, device=target.device)
        return target


@configclass
class BHumanLookPolicyCfg(BHumanWalkPolicyCfg):
    constructor = BHumanLookPolicy
    # 0.1 rad inside the joints' ranges (K1_22dof.xml: yaw +-1.012, pitch -0.314 to 0.794).
    yaw_range: tuple = (-0.9, 0.9)
    pitch_range: tuple = (-0.2, 0.69)
    max_yaw_speed: float = 0.6  # rad/s
    max_pitch_speed: float = 0.4
    gaze_timeout_s: float = 0.5
    center_after_s: float = 3.0
