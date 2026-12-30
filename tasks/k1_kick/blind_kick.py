"""Our blind kick (robocup-simulations, Booster-K1-Kick-Blind-Aim) on
Booster's K1 walk, for a ball placed by hand: no perception.

Walking is Booster's k1_walk.pt, unchanged: the same observation history,
gains and target shaping as k1_walk (locomotion.py, K1LocomotionPolicyCfg).
A kick request (keyboard 'k', remote Y) runs, in order:

1. settle: the walk command must have been zero for settle_s; the robot
   stands with a zero command until then. A request while the operator
   commands a velocity is ignored.
2. stance gate: the kick was trained from the clip's first stance. After a
   walk the feet often stand staggered front/back, and a fast swing from a
   staggered stance falls. The stance (left foot minus right foot along the
   heading, from the joint angles by forward kinematics) is compared with
   the clip's. Off by more than stance_tol: re-step (walk restep_vx for
   restep_s, slow down over restep_ramp_s, stand restep_settle_s) and check
   again, up to max_resteps. Each re-step moves the robot about 0.4 m
   forward, so with wait_after_restep (default) the robot then stands and
   waits: place the ball again and press k to kick. After max_resteps the
   next k kicks whatever the stance. On a gantry the feet hang and the
   stance means nothing: set stance_gate False there (deploy.py / deploy_sim
   --set stance_gate=False).
3. kick: the clip (kick_R_p000_t01_swing15, 2.8 s) is laid onto the robot's
   heading and played one frame per step. The network gets the walk history
   with a zero command, the 129 kick inputs and the mode [0, 1]; its ball
   input is the clip's nominal ball spot seen from the clip's reference root
   (blind_ball_pos_b in the npz), never a measured ball: the policy was
   trained blind. Then back to the walk, standing.

With walk_with_kick_model (task k1_kick_blind_stance), walking is not
k1_walk.pt but the kick network's walk mode (the same 821 inputs, the kick
inputs 0, the mode [1, 0]): that policy was trained, walk included, to step
back into the default stance whenever it stands (robocup-simulations
booster/k1_mjlab/stop_stance.py). Its kick needs no stance gate and ends ready
for the next kick: stance_gate is False and settle_s 0.2 s, the shortest stop
it trained with before a kick.

The ball goes where the clip kicks, kick_bearing (+20 deg, to the robot's
left) from the robot's heading, plus aim_deg (trained within +-15 deg). Put
it at the spot nominal_ball_b() prints, in the robot frame (about 0.26 m
ahead of the trunk, 0.05 m to the right, in front of the right foot); it
was trained up to 0.10 m off that spot.

The npz and the actor come from robocup-simulations booster/k1_export.py,
which checks both against the training environment.
"""

from __future__ import annotations

import math
import os
from dataclasses import MISSING

import numpy as np
import torch

from booster_deploy.controllers.base_controller import BaseController
from booster_deploy.utils.isaaclab import math as lab_math
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.policy_runner import create_policy_runner

from ..locomotion.locomotion import K1LocomotionPolicyCfg, LocomotionPolicy

AIM_REF = math.radians(45.0)  # an aim of 45 deg reads as 1.0 (training)


def _yaw(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _yaw_quat(q: torch.Tensor) -> torch.Tensor:
    half = 0.5 * _yaw(q)
    return torch.stack([torch.cos(half), 0 * half, 0 * half, torch.sin(half)])


def _axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    x, y, z = axis
    zero = torch.zeros(())
    k = torch.stack([torch.stack([zero, -z, y]), torch.stack([z, zero, -x]), torch.stack([-y, x, zero])])
    return torch.eye(3) + torch.sin(angle) * k + (1 - torch.cos(angle)) * (k @ k)


class K1BlindKickPolicy(LocomotionPolicy):
    """Booster's K1 walk, and on request our blind kick at a ball placed by hand."""

    def __init__(self, cfg: K1BlindKickPolicyCfg, controller: BaseController):
        super().__init__(cfg, controller)
        self.cfg = cfg
        path = lambda p: p if os.path.isabs(p) else os.path.join(self.task_path, p)  # noqa: E731
        self._kick_model = create_policy_runner(path(cfg.kick_checkpoint_path), self.device)
        d = np.load(path(cfg.clip_path))
        t = lambda k: torch.as_tensor(np.asarray(d[k]), dtype=torch.float32)  # noqa: E731
        if [str(n) for n in d["policy_joint_names"]] != list(cfg.policy_joint_names):
            raise ValueError(f"{cfg.clip_path}: policy joints differ from the walk's")
        if "blind_ball_pos_b" not in d:
            raise ValueError(f"{cfg.clip_path}: no blind_ball_pos_b; export a blind policy")
        names = list(controller.robot.cfg.joint_names)
        if [str(n) for n in d["joint_names"]] != names:
            raise ValueError(f"{cfg.clip_path}: joint order differs from the robot's")
        ids = torch.tensor([names.index(n) for n in cfg.policy_joint_names])
        self.num_frames = int(d["joint_pos"].shape[0])
        self.future = [int(k) for k in d["future_frames"]]
        self.ref_joint_pos = t("joint_pos")[:, ids] - t("default_joint_pos")[ids]
        self.ref_joint_vel = t("joint_vel")[:, ids] * cfg.obs_dof_vel_scale
        root = [str(b) for b in d["body_names"]].index("trunk")
        self.ref_root_pos = t("body_pos_w")[:, root]
        self.ref_root_quat = t("body_quat_w")[:, root]
        self.blind_ball = t("blind_ball_pos_b")
        self.clip_ball = t("ball_pos_w")
        self.ball_radius = float(d["ball_radius"])
        self.clip_stance_dx = float(d["stance_dx"])
        self.kick_bearing = float(d["kick_bearing"])
        self.fk = {side: (t(f"fk_{side}_pos"), t(f"fk_{side}_axis"), [int(j) for j in d[f"fk_{side}_joint"]])
                   for side in ("left", "right")}
        self.aim = math.radians(cfg.aim_deg)
        self._kick_dim = 129  # kick_observation's width (k1_mjlab/kick.py KICK_ACTOR_DIM)
        if abs(cfg.aim_deg) > 15.0:
            print(f"[kick] aim {cfg.aim_deg:+.0f} deg is outside the trained +-15 deg", flush=True)
        x, y, _ = self.nominal_ball_b()
        print(f"[kick] place the ball {x:.2f} m ahead of the trunk, {-y:.2f} m to its right "
              f"(size radius {self.ball_radius:.3f} m); it goes "
              f"{math.degrees(self.kick_bearing + self.aim):+.0f} deg from the heading", flush=True)

    # --- state ---------------------------------------------------------------

    def reset(self) -> None:
        super().reset()
        self.state = "walk"  # walk | settle | restep | kick
        self.time = 0.0
        self._still_since = 0.0  # time since when the operator's command has been zero
        self._restep_t = 0.0
        self.resteps = 0
        self._forced = False  # max_resteps used up: the next k kicks whatever the stance
        self.kicks = 0
        self.kick_started = False  # True on the step a kick starts (deploy_sim places a ball)
        self.kick_ball_w: torch.Tensor | None = None
        self._clip_t = 0
        self._align_quat = torch.tensor([1.0, 0.0, 0.0, 0.0])

    def _operator_command(self) -> tuple[float, float, float]:
        c = self.controller.vel_command
        return (0.0, 0.0, 0.0) if c is None else (c.lin_vel_x, c.lin_vel_y, c.ang_vel_yaw)

    def _kick_requested(self) -> bool:
        poll = getattr(self.controller, "kick_requested", None)
        return poll is not None and poll()

    def _say(self, text: str) -> None:
        print(f"[kick] {text}", flush=True)

    # --- geometry ------------------------------------------------------------

    def feet_poses_b(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """(origin, rotation matrix) of the left and right foot (ankle) in the
        trunk frame, by forward kinematics."""
        q = self.robot.data.joint_pos.float().cpu()
        out = []
        for side in ("left", "right"):
            pos, axis, joints = self.fk[side]
            rot, p = torch.eye(3), torch.zeros(3)
            for i, j in enumerate(joints):
                p = p + rot @ pos[i]
                rot = rot @ _axis_angle(axis[i], q[j])
            out.append((p, rot))
        return out

    def feet_b(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Left and right foot (ankle) origins in the trunk frame."""
        left, right = self.feet_poses_b()
        return left[0], right[0]

    def stance_error(self) -> float:
        """(left - right) foot along the heading, minus the clip's first stance (m)."""
        quat = self.robot.data.root_quat_w.float().cpu()
        left, right = (lab_math.quat_apply(quat, f) for f in self.feet_b())
        yaw = _yaw(quat)
        d = left[:2] - right[:2]
        return float(torch.cos(yaw) * d[0] + torch.sin(yaw) * d[1]) - self.clip_stance_dx

    def nominal_ball_b(self) -> torch.Tensor:
        """Where the ball goes, in the robot's heading frame from the trunk (m)."""
        yaw0 = _yaw_quat(self.ref_root_quat[0])
        b = lab_math.quat_apply_inverse(yaw0, self.clip_ball - self.ref_root_pos[0])
        b[2] = self.ball_radius - self.ref_root_pos[0, 2]
        return b

    def _restep_vx(self, t: float) -> float:
        c = self.cfg
        if t < c.restep_s:
            return c.restep_vx
        return max(c.restep_vx * (1.0 - (t - c.restep_s) / c.restep_ramp_s), 0.0)

    # --- the sequence --------------------------------------------------------

    def _start_kick(self) -> None:
        quat = self.robot.data.root_quat_w.float().cpu()
        self._align_quat = lab_math.quat_mul(_yaw_quat(quat), lab_math.quat_inv(_yaw_quat(self.ref_root_quat[0])))
        # Where the ball should lie, in this controller's world (deploy_sim places it there).
        root_pos = self.robot.data.root_pos_w.float().cpu()
        align_pos = root_pos - lab_math.quat_apply(self._align_quat, self.ref_root_pos[0])
        ball = lab_math.quat_apply(self._align_quat, self.clip_ball) + align_pos
        ball[2] = self.ball_radius
        self.kick_ball_w = ball
        # Training lays the clip on and advances it in the same step: the
        # first kick step sees frame 1 (k1_mjlab/kick.py).
        self._clip_t = 1
        self.state = "kick"
        self.kick_started = True
        self.kicks += 1
        self.resteps, self._forced = 0, False
        self._say(f"#{self.kicks}: kicking ({self.num_frames / 50:.1f} s)")

    def _check_stance(self) -> None:
        if not self.cfg.stance_gate:
            self._start_kick()
            return
        err = self.stance_error()
        if abs(err) <= self.cfg.stance_tol or self._forced:
            if self.resteps and self.cfg.wait_after_restep and not self._forced:
                self.state = "walk"
                self._say(f"stance ok ({err:+.3f} m) after {self.resteps} re-step(s): "
                          "place the ball again, then k to kick")
                self.resteps = 0
                return
            self._start_kick()
        elif self.resteps >= self.cfg.max_resteps:
            self.state, self._forced = "walk", True
            self._say(f"stance still {err:+.3f} m off after {self.resteps} re-steps: "
                      "the next k kicks anyway")
        else:
            self.resteps += 1
            self.state, self._restep_t = "restep", 0.0
            self._say(f"stance {err:+.3f} m off (tolerance {self.cfg.stance_tol:.2f}): "
                      f"re-step {self.resteps}, the robot walks about 0.4 m forward")

    def _update(self) -> None:
        dt = self.controller.cfg.policy_dt
        self.time += dt
        self.kick_started = False
        moving = any(abs(v) > 1e-6 for v in self._operator_command())
        if moving:
            self._still_since = self.time
        requested = self._kick_requested()

        if self.state == "kick":
            if requested:
                self._say("ignored: already kicking")
            return
        if self.state in ("settle", "restep") and moving:
            self.state = "walk"
            self._say("the operator took over: no kick")
            return
        if self.state == "walk" and requested:
            if moving:
                self._say("ignored: release the stick and let the robot stand first")
                return
            self.state = "settle"
        if self.state == "settle" and self.time - self._still_since >= self.cfg.settle_s:
            self._check_stance()
        elif self.state == "restep":
            self._restep_t += dt
            total = self.cfg.restep_s + self.cfg.restep_ramp_s + self.cfg.restep_settle_s
            if self._restep_t >= total:
                self._check_stance()

    # --- observation and network -------------------------------------------

    def compute_observation(self) -> torch.Tensor:
        obs = super().compute_observation()
        if self.state == "restep":
            obs[6:9] = torch.tensor([self._restep_vx(self._restep_t), 0.0, 0.0], device=obs.device)
        elif self.state != "walk":  # settle and kick: the walk sees a zero command
            obs[6:9] = 0.0
        return obs

    def kick_observation(self, t: int) -> torch.Tensor:
        """The 129 kick inputs at clip frame t (k1_mjlab/kick.py kick_value, blind)."""
        f = lambda k: min(max(t + k, 0), self.num_frames - 1)  # noqa: E731
        inv = lab_math.quat_inv(self.robot.data.root_quat_w.float().cpu())
        ref_pos = [self.ref_joint_pos[f(k)] for k in self.future]
        ref_ori = [
            lab_math.matrix_from_quat(
                lab_math.quat_mul(inv, lab_math.quat_mul(self._align_quat, self.ref_root_quat[f(k)]))
            )[:, :2].reshape(6)
            for k in self.future
        ]
        aim = torch.tensor([self.aim / AIM_REF, 0.0])
        return torch.cat([*ref_pos, *ref_ori, self.ref_joint_vel[f(0)], self.blind_ball[f(0)], aim])

    def _forward_model(self, obs_history: torch.Tensor) -> torch.Tensor:
        if self.state != "kick":
            if not self.cfg.walk_with_kick_model:
                return super()._forward_model(obs_history)  # k1_walk.pt itself
            # The kick network's walk mode: kick inputs 0, mode [1, 0].
            x = torch.cat([obs_history.flatten().cpu(), torch.zeros(self._kick_dim), torch.tensor([1.0, 0.0])])
            return self._kick_model(x.to(self.device)).reshape(-1)
        x = torch.cat([obs_history.flatten().cpu(), self.kick_observation(self._clip_t), torch.tensor([0.0, 1.0])])
        return self._kick_model(x.to(self.device)).reshape(-1)

    def inference(self) -> torch.Tensor:
        self._update()
        targets = super().inference()
        if self.state == "kick":
            self._clip_t += 1
            if self._clip_t >= self.num_frames:
                self.state = "walk"
                self._still_since = self.time
                self._say("done; standing")
        return targets


@configclass
class K1BlindKickPolicyCfg(K1LocomotionPolicyCfg):
    constructor = K1BlindKickPolicy
    kick_checkpoint_path: str = MISSING  # type: ignore
    clip_path: str = MISSING  # type: ignore
    aim_deg: float = 0.0  # added to the clip's +20 deg; trained within +-15
    settle_s: float = 1.0
    # The stance gate (robocup-simulations booster/k1_mjlab/stance_gate.py).
    stance_gate: bool = True  # False on a gantry: kick without measuring the stance
    stance_tol: float = 0.07
    restep_vx: float = 0.4
    restep_s: float = 0.6
    restep_ramp_s: float = 1.0
    restep_settle_s: float = 1.0
    max_resteps: int = 4
    wait_after_restep: bool = True
    # Walk with the kick network's walk mode instead of k1_walk.pt (a policy
    # trained to stop into the default stance; k1_kick_blind_stance).
    walk_with_kick_model: bool = False
