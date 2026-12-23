"""System-identification excitation for the K1. FOR A HANGING ROBOT ONLY.

The robot hangs on a gantry with its feet off the ground and someone at the
emergency stop. This is not a standing or walking task: on the ground the
leg excitation knocks the robot over.

No network. The policy holds the stand pose (k1_bhuman_walk's) and plays a
scripted schedule, one joint at a time (the two sides of a pitch joint move
together and in phase, which keeps the legs apart), in the order head, arms,
legs. Each excitation is, around the stand pose:

- a 1 s ramp in (amplitude 0 -> A at the start frequency);
- a log chirp from min_freq to max_freq over chirp_s;
- a 1 s ramp out (amplitude A -> 0 at the end frequency) and a 1 s hold;
- position steps of +step, 0, -step, 0, step_s each.

A per joint: 0.15 rad hip pitch, knee, ankle pitch; 0.08 hip roll, hip yaw,
ankle roll; 0.2 arms; 0.1 head; times amplitude_scale, and reduced where
stand +- A would leave the joint range minus range_margin.

Safety:
- the schedule starts and ends exactly at the stand pose; before it, the
  target moves from the measured pose to the stand pose at approach_rate,
  then holds settle_s;
- every target change is rate limited to max_rate and every target is
  clipped to the joint range (K1_22dof.xml) minus range_margin;
- after the schedule the stand pose is held until the operator stops the
  controller (Ctrl+C); the task does not exit by itself.

The targets go out on the normal command path (serial joint targets, the
controller's LowCmd), with the task's kp/kd. The total length is printed
when the policy is built.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from booster_deploy.controllers.base_controller import BaseController, Policy
from booster_deploy.controllers.controller_cfg import PolicyCfg
from booster_deploy.utils.isaaclab import math as lab_math
from booster_deploy.utils.isaaclab.configclass import configclass

# Joint ranges from K1_22dof.xml (booster_assets), K1_CFG.joint_names order.
# robocup-simulations' booster/tests/test_sysid_chirp.py checks them against the file.
JOINT_RANGES = {
    "aahead_yaw_joint": (-1.012, 1.012),
    "aahead_pitch_joint": (-0.314, 0.794),
    "aaleft_shoulder_pitch_joint": (-2.932, 1.196),
    "left_shoulder_roll_joint": (-1.642, 1.629),
    "left_elbow_pitch_joint": (-1.885, 1.885),
    "left_elbow_yaw_joint": (-2.242, 0.816),
    "aaright_shoulder_pitch_joint": (-2.932, 1.196),
    "right_shoulder_roll_joint": (-1.642, 1.629),
    "right_elbow_pitch_joint": (-1.885, 1.885),
    "right_elbow_yaw_joint": (-0.816, 2.242),
    "left_hip_pitch_joint": (-2.958, 2.226),
    "left_hip_roll_joint": (-0.375, 1.536),
    "left_hip_yaw_joint": (-1.012, 1.012),
    "left_knee_pitch_joint": (0.0, 2.321),
    "left_ankle_pitch_joint": (-0.87, 0.345),
    "left_ankle_roll_joint": (-0.345, 0.345),
    "right_hip_pitch_joint": (-2.958, 2.226),
    "right_hip_roll_joint": (-1.536, 0.375),
    "right_hip_yaw_joint": (-1.012, 1.012),
    "right_knee_pitch_joint": (0.0, 2.321),
    "right_ankle_pitch_joint": (-0.87, 0.345),
    "right_ankle_roll_joint": (-0.345, 0.345),
}


def _pair(joint: str) -> list[str]:
    return [f"aaleft_{joint}", f"aaright_{joint}"] if joint == "shoulder_pitch_joint" else \
        [f"left_{joint}", f"right_{joint}"]


# The excitations in order: (group, [[joints moved together], ...]). A pitch
# joint's two sides move together; roll and yaw joints one side at a time
# (hip roll on both sides at once would bring the legs together).
def _units(pair_pitch: bool) -> list[tuple[str, list[str]]]:
    def side(joint: str, paired: bool) -> list[list[str]]:
        both = _pair(joint)
        return [both] if paired and pair_pitch else [[j] for j in both]

    head = [["aahead_yaw_joint"], ["aahead_pitch_joint"]]
    arms = (side("shoulder_pitch_joint", True) + side("shoulder_roll_joint", False)
            + side("elbow_pitch_joint", True) + side("elbow_yaw_joint", False))
    legs = (side("hip_pitch_joint", True) + side("hip_roll_joint", False)
            + side("hip_yaw_joint", False) + side("knee_pitch_joint", True)
            + side("ankle_pitch_joint", True) + side("ankle_roll_joint", False))
    return [("head", u) for u in head] + [("arms", u) for u in arms] + [("legs", u) for u in legs]


def nominal_amplitude(joint: str) -> float:
    """The chirp amplitude at amplitude_scale 1, rad."""
    if "head" in joint:
        return 0.1
    if "shoulder" in joint or "elbow" in joint:
        return 0.2
    if any(k in joint for k in ("hip_pitch", "knee", "ankle_pitch")):
        return 0.15
    return 0.08  # hip roll, hip yaw, ankle roll


def _selected(cfg: SysIdChirpPolicyCfg) -> set[str]:
    entries = cfg.joints.split(",") if isinstance(cfg.joints, str) else list(cfg.joints)
    entries = [e.strip() for e in entries if e.strip()]
    groups = {g: {j for gg, unit in _units(True) if gg == g for j in unit}
              for g in ("head", "arms", "legs")}
    chosen: set[str] = set()
    for e in entries:
        if e in groups:
            chosen |= groups[e]
        elif e in JOINT_RANGES:
            chosen.add(e)
        else:
            raise ValueError(f"joints: {e!r} is neither a group (head, arms, legs) nor a K1 joint")
    if not chosen:
        raise ValueError("joints: nothing selected")
    return chosen


def build_schedule(cfg: SysIdChirpPolicyCfg, joint_names: list[str], stand: np.ndarray,
                   dt: float) -> tuple[np.ndarray, list[dict]]:
    """The whole schedule: targets [steps, joints] at dt, and its segments
    [{"t0", "t1", "group", "joints", "amplitude", "kind"}] (seconds from the
    schedule's start; kind "settle", "chirp" or "steps")."""
    if not 0.0 < cfg.amplitude_scale <= 1.0:
        raise ValueError(f"amplitude_scale must be in (0, 1], got {cfg.amplitude_scale}")
    if not 0.0 < cfg.min_freq < cfg.max_freq:
        raise ValueError(f"need 0 < min_freq < max_freq, got {cfg.min_freq}, {cfg.max_freq}")
    if cfg.max_freq > 0.25 / dt:
        raise ValueError(f"max_freq {cfg.max_freq} Hz is above a quarter of the "
                         f"{1 / dt:.0f} Hz command rate")
    stand = np.asarray(stand, dtype=np.float64)
    lo, hi = _clip_ranges(joint_names, cfg.range_margin)
    if np.any(stand < lo - 1e-9) or np.any(stand > hi + 1e-9):
        bad = [n for n, s, a, b in zip(joint_names, stand, lo, hi) if not a <= s <= b]
        raise ValueError(f"stand pose outside the joint ranges minus the margin: {bad}")
    n = lambda s: int(round(s / dt))  # noqa: E731
    n_ramp, n_chirp, n_hold, n_step = n(cfg.ramp_s), n(cfg.chirp_s), n(cfg.hold_s), n(cfg.step_s)
    if n_ramp < 1 or n_chirp < 1:
        raise ValueError("ramp_s and chirp_s must each be at least one command step")

    # One excitation's offset, unit amplitude: ramp in, chirp, ramp out, hold.
    f0, f1, T, R = cfg.min_freq, cfg.max_freq, n_chirp * dt, n_ramp * dt
    k = f1 / f0
    t_in = np.arange(n_ramp) * dt
    t_ch = np.arange(n_chirp) * dt
    t_out = np.arange(n_ramp) * dt
    phase_end = 2 * math.pi * f0 * T / math.log(k) * (k - 1.0)
    chirp = np.concatenate([
        (0.5 - 0.5 * np.cos(math.pi * t_in / R)) * np.sin(2 * math.pi * f0 * (t_in - R)),
        np.sin(2 * math.pi * f0 * T / math.log(k) * (k ** (t_ch / T) - 1.0)),
        (0.5 + 0.5 * np.cos(math.pi * t_out / R)) * np.sin(phase_end + 2 * math.pi * f1 * t_out),
        np.zeros(n_hold),
    ])
    steps = [float(s) * cfg.amplitude_scale for s in cfg.steps]

    chosen = _selected(cfg)
    index = {name: i for i, name in enumerate(joint_names)}
    rows = [np.repeat(stand[None], n(cfg.settle_s), axis=0)]
    segments = [{"t0": 0.0, "t1": n(cfg.settle_s) * dt, "group": "", "joints": [],
                 "amplitude": [], "kind": "settle"}]
    t = n(cfg.settle_s)
    for group, unit in _units(cfg.pair_pitch):
        unit = [j for j in unit if j in chosen]
        if not unit:
            continue
        idx = [index[j] for j in unit]
        amp = np.array([min(nominal_amplitude(j) * cfg.amplitude_scale,
                            hi[i] - stand[i], stand[i] - lo[i]) for j, i in zip(unit, idx)])
        block = np.repeat(stand[None], len(chirp), axis=0)
        block[:, idx] += chirp[:, None] * amp[None]
        rows.append(block)
        segments.append({"t0": t * dt, "t1": (t + len(chirp)) * dt, "group": group,
                         "joints": unit, "amplitude": amp.tolist(), "kind": "chirp"})
        t += len(chirp)
        if steps and n_step > 0:
            block = np.repeat(stand[None], n_step * len(steps), axis=0)
            for s_i, s in enumerate(steps):
                rows_s = slice(s_i * n_step, (s_i + 1) * n_step)
                block[rows_s, idx] = np.clip(stand[idx] + s, lo[idx], hi[idx])
            rows.append(block)
            segments.append({"t0": t * dt, "t1": (t + len(block)) * dt, "group": group,
                             "joints": unit, "amplitude": steps, "kind": "steps"})
            t += len(block)
    targets = np.concatenate(rows, axis=0)
    targets[-1] = stand  # every excitation already ends there; exact by construction
    return np.clip(targets, lo, hi).astype(np.float32), segments


def _clip_ranges(joint_names: list[str], margin: float) -> tuple[np.ndarray, np.ndarray]:
    r = np.array([JOINT_RANGES[n] for n in joint_names], dtype=np.float64)
    return r[:, 0] + margin, r[:, 1] - margin


def describe(segments: list[dict], cfg: SysIdChirpPolicyCfg) -> str:
    chirps = [s for s in segments if s["kind"] == "chirp"]
    total = segments[-1]["t1"]
    groups = [g for g in ("head", "arms", "legs") if any(s["group"] == g for s in chirps)]
    lines = [
        "[sysid] FOR A ROBOT HANGING ON A GANTRY (feet off the ground, someone at the e-stop).",
        f"[sysid] amplitude x{cfg.amplitude_scale:g}, log chirp "
        f"{cfg.min_freq:g}-{cfg.max_freq:g} Hz over {cfg.chirp_s:g} s, steps "
        f"{', '.join(f'{s:+g}' for s in cfg.steps)} rad x{cfg.amplitude_scale:g}; "
        f"groups: {', '.join(groups)}",
        f"[sysid] {len(chirps)} excitations, schedule {total:.1f} s ({int(total // 60)} min "
        f"{total % 60:.0f} s); then the stand pose is held until Ctrl+C.",
    ]
    for s in chirps:
        amps = ", ".join(f"{a:.3f}" for a in s["amplitude"])
        lines.append(f"[sysid]   t={s['t0']:6.1f} s  {' + '.join(s['joints'])}  A={amps} rad")
    return "\n".join(lines)


class SysIdChirpPolicy(Policy):
    """Scripted joint excitation for a hanging K1 (see the module docstring)."""

    def __init__(self, cfg: SysIdChirpPolicyCfg, controller: BaseController):
        super().__init__(cfg, controller)
        self.cfg = cfg
        self.robot = controller.robot
        self.dt = controller.cfg.policy_dt
        names = list(self.robot.cfg.joint_names)
        self.stand = self.robot.default_joint_pos.float().cpu().clone()
        targets, self.segments = build_schedule(cfg, names, self.stand.numpy(), self.dt)
        self.targets = torch.from_numpy(targets)
        lo, hi = _clip_ranges(names, cfg.range_margin)
        self.q_lo = torch.tensor(lo, dtype=torch.float32)
        self.q_hi = torch.tensor(hi, dtype=torch.float32)
        self.duration_s = len(self.targets) * self.dt
        rate = float((self.targets[1:] - self.targets[:-1]).abs().max()) / self.dt
        print(describe(self.segments, cfg))
        if rate > cfg.max_rate * 1.001:
            print(f"[sysid] WARNING: the schedule asks for {rate:.1f} rad/s; "
                  f"max_rate {cfg.max_rate:g} rad/s will distort it.")
        self.reset()

    def reset(self) -> None:
        self.target: torch.Tensor | None = None
        self.step = -1  # schedule step; -1 while approaching the stand pose
        self.phase = "approach"
        self._announced = -1

    def _segment(self, t: float) -> int:
        for i, s in enumerate(self.segments):
            if s["t0"] <= t < s["t1"]:
                return i
        return len(self.segments)

    def inference(self) -> torch.Tensor:
        cfg = self.cfg
        if cfg.enable_safety_fallback:
            gravity = lab_math.quat_apply_inverse(
                self.robot.data.root_quat_w.float().cpu(), torch.tensor([0.0, 0.0, -1.0]))
            if gravity[2] > -0.5:
                print("\n[sysid] Trunk tilted over 60 deg, stopping for safety.")
                self.controller.safety_stop()
        if self.target is None:  # first call: start from the measured pose
            q = self.robot.data.joint_pos.float().cpu()
            self.target = torch.minimum(torch.maximum(q, self.q_lo), self.q_hi)

        if self.step < 0:  # approach the stand pose, then the schedule starts
            desired = self.stand
            step_limit = cfg.approach_rate * self.dt
            if float((self.stand - self.target).abs().max()) <= step_limit:
                self.step = 0
                print(f"[sysid] at the stand pose; schedule starts ({self.duration_s:.1f} s)")
        if self.step >= 0:
            step_limit = cfg.max_rate * self.dt
            if self.step < len(self.targets):
                desired = self.targets[self.step]
                i = self._segment(self.step * self.dt)
                if i != self._announced and i < len(self.segments):
                    s = self.segments[i]
                    self.phase = f"{s['kind']} {'+'.join(s['joints'])}".strip()
                    if s["kind"] == "chirp":
                        print(f"[sysid] t={s['t0']:6.1f} s  {' + '.join(s['joints'])}")
                    self._announced = i
            else:
                desired = self.stand
                if self.phase != "done":
                    self.phase = "done"
                    print("[sysid] schedule done; holding the stand pose. Ctrl+C to stop.")
            self.step += 1

        delta = (desired - self.target).clamp(-step_limit, step_limit)
        self.target = torch.minimum(torch.maximum(self.target + delta, self.q_lo), self.q_hi)
        return self.target.clone().to(self.robot.default_joint_pos.device)


@configclass
class SysIdChirpPolicyCfg(PolicyCfg):
    constructor = SysIdChirpPolicy
    checkpoint_path: str = ""  # no network
    amplitude_scale: float = 1.0  # times the nominal amplitudes; (0, 1]
    # Groups ("head", "arms", "legs") and/or joint names; a comma-separated string works too.
    joints: tuple = ("head", "arms", "legs")
    min_freq: float = 0.3  # Hz
    max_freq: float = 6.0  # Hz
    chirp_s: float = 10.0
    ramp_s: float = 1.0
    hold_s: float = 1.0
    steps: tuple = (0.1, 0.0, -0.1, 0.0)  # rad offsets from the stand pose, x amplitude_scale
    step_s: float = 1.0
    settle_s: float = 1.0  # hold at the stand pose before the first excitation
    pair_pitch: bool = True  # both sides of a pitch joint at once
    max_rate: float = 10.0  # rad/s, any target change
    approach_rate: float = 0.5  # rad/s, measured pose -> stand pose before the schedule
    range_margin: float = 0.1  # rad inside the MJCF joint ranges
