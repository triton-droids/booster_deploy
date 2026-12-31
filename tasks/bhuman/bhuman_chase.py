"""B-Human's K1 walk following a requested body velocity, with the head on its gaze target.

The head is bhuman_look.py's. The body starts standing and under the remote,
as in the walk. Y on the remote (keyboard 'k') switches chasing on and off:
while it is on, the walk's command is the velocity the soccer stack asks for,
the controller's action_velocity() (platform_interfaces/HighLevelAction on
the robot), clipped to chase_max and to deploy.py's --max-speed / --max-yaw,
and changing by at most chase_accel.

She stops (zero command; B-Human's walk then stands after 1 s of stepping):
when chasing is switched off, when the request is older than
action_timeout_s, and when the stack asks for zero (no ball, at the ball, its
emergency stop). Any stick or key velocity switches chasing off and takes
over. There is no obstacle avoidance here.

The stack's emergency stop (the controller's stack_stop()) switches chasing
off and zeroes the sticks too; she stands. Without a clear "off" from a live
safety node chasing is off as well, but the sticks work. Afterwards Y starts
chasing again; nothing resumes by itself.
"""

from __future__ import annotations

from booster_deploy.utils.isaaclab.configclass import configclass

from .bhuman_look import BHumanLookPolicy, BHumanLookPolicyCfg


class BHumanChasePolicy(BHumanLookPolicy):
    """B-Human's walk, a head that looks at the ball, and a body that goes to it."""

    cfg: BHumanChasePolicyCfg

    def reset(self) -> None:
        super().reset()
        self.chasing = False
        self.chase_cmd = [0.0, 0.0, 0.0]

    def _set_chasing(self, on: bool, why: str) -> None:
        if on != self.chasing:
            print(f"[chase] {'ON' if on else 'OFF'}: {why}", flush=True)
        self.chasing = on
        self.chase_cmd = [0.0, 0.0, 0.0]

    def _stack_stop(self) -> tuple[str, bool]:
        # Only BoosterRobotController (and a test) has a stack that can stop her.
        read = getattr(self.controller, "stack_stop", None)
        return read() if read is not None else ("", False)

    def _requested(self) -> tuple[float, ...]:
        read = getattr(self.controller, "action_velocity", None)
        action = read() if read is not None else None
        if action is None or action[3] > self.cfg.action_timeout_s:
            return (0.0, 0.0, 0.0)
        b = self.controller.cfg.booster
        limits = zip(self.cfg.chase_max, (b.remote_max_vx, b.remote_max_vy, b.remote_max_vyaw))
        scale = (self.cfg.chase_scale, self.cfg.chase_scale, 1.0)  # the walk's speed, not the turn's
        return tuple(min(max(v * s, -min(m)), min(m)) for v, s, m in zip(action[:3], scale, limits))

    def _command(self) -> tuple[float, float, float]:
        # Called once per inference(): there is no ball in this policy.
        manual = super()._command()
        poll = getattr(self.controller, "kick_requested", None)
        pressed = poll is not None and poll()
        why, estop = self._stack_stop()
        if why:
            if self.chasing:
                self._set_chasing(False, why)
            elif pressed:
                print(f"[chase] not started: {why}", flush=True)
            return (0.0, 0.0, 0.0) if estop else manual
        if any(manual):
            if self.chasing:
                self._set_chasing(False, "the remote took over")
            return manual
        if pressed:
            self._set_chasing(not self.chasing, "Y pressed")
        if not self.chasing:
            return manual
        want = self._requested()
        if not any(want):  # stop at once
            self.chase_cmd = [0.0, 0.0, 0.0]
        else:
            for i, accel in enumerate(self.cfg.chase_accel):
                step = accel * self.controller.cfg.policy_dt
                self.chase_cmd[i] += min(max(want[i] - self.chase_cmd[i], -step), step)
        return tuple(self.chase_cmd)


@configclass
class BHumanChasePolicyCfg(BHumanLookPolicyCfg):
    constructor = BHumanChasePolicy
    chase_max: tuple = (0.2, 0.1, 0.4)  # m/s, m/s, rad/s, both signs
    chase_scale: float = 1.0  # times the stack's forward and sideways speed, before chase_max
    chase_accel: tuple = (0.3, 0.3, 0.8)  # m/s^2, m/s^2, rad/s^2
    action_timeout_s: float = 0.5
