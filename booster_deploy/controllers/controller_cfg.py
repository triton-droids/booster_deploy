from typing import Callable, List, Optional
from dataclasses import MISSING
import torch

from ..utils.isaaclab.configclass import configclass


@configclass
class PrepareStateCfg:
    stiffness: List[float] = MISSING
    damping: List[float] = MISSING
    joint_pos: List[float] = MISSING


@configclass
class MujocoControllerCfg:
    init_pos: List[float] = [0.0, 0.0, 0.6]
    init_quat: List[float] = [1.0, 0.0, 0.0, 0.0]
    decimation: int = 10
    # physics_dt will automatically be set by ControllerCfg
    physics_dt: float = None  # type: ignore
    log_states: Optional[str] = None
    log_joint_torque_csv: Optional[str] = None
    log_joint_velocity_csv: Optional[str] = None
    log_joint_position_csv: Optional[str] = None
    visualize_reference_ghost: bool = False
    ghost_rgba: List[float] = [0.2, 0.8, 0.2, 0.25]
    show_left_ui: bool = False
    show_right_ui: bool = False


@configclass
class BoosterRobotControllerCfg:
    metrics_max_events: int = 2000
    # Mode to enter after Custom control exits. Supported values: "walking", "damping", "prepare",
    # "auto" (by the IMU: PREP if she is upright and not falling, else damping).
    exit_mode: str = "walking"
    # Remote and keyboard speed at full stick (m/s for vx and vy, rad/s for vyaw). The task's
    # own velocity limits still apply on top. Lower them for first runs on a robot.
    remote_max_vx: float = 1.0
    remote_max_vy: float = 1.0
    remote_max_vyaw: float = 1.0
    # Stop into damping when no /low_state arrived for this long (s). A Python subscriber on
    # our K1 saw gaps up to 0.65 s in 71 min of runs (2026-12-22/23): measure before lowering
    # it, a false trip drops a walking robot.
    # /low_state with a NaN or infinite posture or joint angle counts as not arrived.
    low_state_timeout_s: float = 1.0
    # Chasing and kicking already end after this long without it (s); she keeps standing or stepping.
    low_state_pause_s: float = 0.3
    # Stop into damping when the policy process sent no command for this long (s): it hangs, and the
    # motors hold its last one. A step took up to 0.46 s in runs on our K1 that went well.
    step_timeout_s: float = 1.0
    # Chasing and kicking end, and do not start, from this leg motor temperature (C) until below
    # motor_cool_c, or while any motor reports an error. She keeps standing: limp, she would fall; someone
    # has to sit her down. None: off. Joints as in the 22 of LowState.motor_state_parallel.
    motor_hot_c: Optional[float] = None
    motor_cool_c: float = 45.0
    motor_hot_joints: tuple = tuple(range(10, 22))
    # A platform_interfaces/GazeTarget topic with head angles, for task policies that move the
    # head (k1_bhuman_look). None: no subscription, and platform_interfaces is not needed.
    gaze_topic: Optional[str] = None
    # A platform_interfaces/HighLevelAction topic with a body velocity, for task policies that
    # follow it (k1_bhuman_chase). k1_bhuman_soccer_bt also uses its kick requests; its gaze and
    # mode requests are not used.
    action_topic: Optional[str] = None
    # The ball chase's status (std_msgs/String, JSON) with the tracked ball in the robot frame,
    # for task policies that kick a ball they see (k1_bhuman_soccer).
    ball_topic: Optional[str] = None
    # The soccer stack's software emergency stop (std_msgs/Bool, latched). While it is on, the
    # tasks that follow the stack stand still, the remote's sticks included; without a clear
    # "off" they do not chase or kick. It never damps: a stop also trips on late IMU data.
    estop_topic: Optional[str] = None
    # The safety node's status (diagnostic_msgs/DiagnosticArray, 1 Hz). /safety/estop is only sent
    # on a change, so a dead safety node shows here: no healthy report for this long (s) counts
    # as no "off".
    safety_status_topic: Optional[str] = None
    safety_status_timeout_s: float = 3.5


@configclass
class RobotCfg:
    name: str = MISSING
    # Preparation entered after pressing X. Supported values: "walking", "standing".
    prepare_mode: str = "walking"

    joint_names: list[str] = MISSING
    body_names: list[str] = MISSING

    sim_joint_names: list[str] = MISSING
    sim_body_names: list[str] = MISSING

    joint_stiffness: List[float] = MISSING
    joint_damping: List[float] = MISSING

    default_joint_pos: List[float] = MISSING
    effort_limit: List[float] = MISSING

    mjcf_path: str = MISSING

    prepare_state: PrepareStateCfg = MISSING

    def __post_init__(self):
        assert (
            len(self.joint_names)
            == len(self.joint_stiffness)
            == len(self.joint_damping)
            == len(self.default_joint_pos)
            == len(self.effort_limit)
        )


@configclass
class VelocityCommandCfg:
    vx_max: float = 1.0
    # Direction-specific forward velocity limits.  Keeping these at the
    # default value preserves the historical symmetric +/-vx_max behavior.
    vx_forward_max: Optional[float] = None
    vx_backward_max: Optional[float] = None
    vy_max: float = 1.0
    vyaw_max: float = 1.0


@configclass
class PolicyCfg:
    constructor: Callable = MISSING
    checkpoint_path: str = MISSING
    enable_safety_fallback: bool = True
    device: str | torch.device = "cpu"


@configclass
class EvaluatorCfg:
    constructor: Callable = MISSING
    # Rendering
    render: bool = True


@configclass
class ControllerCfg:
    """Controller configuration class.
    """

    policy_dt: float = 0.02
    robot: RobotCfg = MISSING
    vel_command: Optional[VelocityCommandCfg] = None
    policy: PolicyCfg = MISSING

    mujoco: MujocoControllerCfg = MujocoControllerCfg()
    booster: BoosterRobotControllerCfg = BoosterRobotControllerCfg()
    evaluator: Optional[EvaluatorCfg] = None

    def __post_init__(self):
        self.mujoco.physics_dt = self.policy_dt / self.mujoco.decimation
