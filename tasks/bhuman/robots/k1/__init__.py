"""k1_bhuman_walk: B-Human's K1 walk with their gains and stand pose.
k1_bhuman_kick: the same walk, and their kick at a ball placed by hand
(keyboard 'k' or remote Y while standing; bhuman_kick.py).
k1_bhuman_look: the same walk, with the head following /platform/gaze_target
(bhuman_look.py).
k1_bhuman_chase: k1_bhuman_look, and on Y (or keyboard 'k') the body follows
the velocity in /platform/high_level_action (bhuman_chase.py).
k1_bhuman_soccer: k1_bhuman_chase, and at the ball one B-Human kick
(bhuman_soccer.py).
k1_bhuman_soccer_bt: the same, but the soccer stack's behavior tree decides
when to kick, and one Y plays on until it is stopped. It goes with the launch
profile booster_k1_rl_soccer.
k1_walk_rough_v1: k1_bhuman_walk's engine, gains and limits with a walk network
of ours (models/K1_walk_rough_v1.onnx and .txt: trained from theirs in
triton-droids/robocup-simulations k1_mjlab, with pushes, noise and rough ground).
k1_soccer_bt_kick_v1: k1_bhuman_soccer_bt with a kick network of ours
(models/K1_kick_rolling_v1.onnx and .txt: trained from theirs, also on balls
that roll in) and their walk.
k1_soccer_bt_ours_v1: the same with our walk too (K1_walk_rough_v1.onnx): both
networks ours, B-Human's engine around them.
k1_rolling_kick_v1: one-shot safe pass-receive/kick test (one Y, one kick) with
B-Human's walk and K1_kick_rolling_v1.onnx, triggering up to 1.2 m on incoming
passes without requiring the behavior tree to fire kick_type.
k1_bhuman_getup: for a robot lying on the floor, B-Human's slow get-up and
then the same walk (bhuman_getup.py). Prepared differently: see its class.

With prepare_mode "walking" (K1_CFG's), Booster's k1_walk stands the robot
up first; A (or r) hands over to this policy while standing.
"""

import math

from booster_deploy.controllers.controller_cfg import ControllerCfg, PrepareStateCfg, VelocityCommandCfg
from booster_deploy.robots.k1 import K1_CFG
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task

from ...bhuman_chase import BHumanChasePolicyCfg
from ...bhuman_getup import BHumanGetUpPolicyCfg
from ...bhuman_kick import BHumanKickPolicyCfg
from ...bhuman_look import BHumanLookPolicyCfg
from ...bhuman_soccer import BHumanSoccerPolicyCfg
from ...bhuman_walk import BHumanWalkPolicyCfg

_ARM_ROLL, _ELBOW_YAW = math.radians(78.0), math.radians(30.0)


@configclass
class K1BHumanWalkControllerCfg(ControllerCfg):
    robot = K1_CFG.replace(  # type: ignore
        # Their stand: legs at the network's offsets, arms at calcArmJoints'
        # pose with the feet under the trunk, head straight.
        default_joint_pos=[
            0.0, 0.0,
            0.0, -_ARM_ROLL, 0.0, -_ELBOW_YAW,
            0.0, _ARM_ROLL, 0.0, _ELBOW_YAW,
            -0.2, 0.0, 0.0, 0.4, -0.25, 0.0,
            -0.2, 0.0, 0.0, 0.4, -0.25, 0.0,
        ],
        # motorParameters.cfg, "regular", stiffness 100 %.
        joint_stiffness=[
            10.0, 10.0,
            40.0, 40.0, 40.0, 40.0,
            40.0, 40.0, 40.0, 40.0,
            80.0, 80.0, 80.0, 80.0, 50.0, 25.0,
            80.0, 80.0, 80.0, 80.0, 50.0, 25.0,
        ],
        joint_damping=[
            1.2, 1.2,
            1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0,
            4.0, 4.0, 4.0, 4.0, 2.0, 2.0,
            4.0, 4.0, 4.0, 4.0, 2.0, 2.0,
        ],
        # Only MuJoCo clips to these (the K1_22dof.xml forceranges); on the
        # robot the motors' own limits apply, as in B-Human's position mode.
        effort_limit=[
            6.0, 6.0,
            14.0, 14.0, 14.0, 14.0,
            14.0, 14.0, 14.0, 14.0,
            68.0, 43.0, 38.3, 112.0, 38.3, 38.3,
            68.0, 43.0, 38.3, 112.0, 38.3, 38.3,
        ],
    )
    # walkingEngine.cfg (K1): 1.0 m/s forward, 0.5 back and sideways, 120 deg/s.
    vel_command: VelocityCommandCfg = VelocityCommandCfg(
        vx_forward_max=1.0,
        vx_backward_max=0.5,
        vy_max=0.5,
        vyaw_max=math.radians(120.0),
    )
    policy: BHumanWalkPolicyCfg = BHumanWalkPolicyCfg()


@configclass
class K1BHumanWalkTaskCfg(K1BHumanWalkControllerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.policy.checkpoint_path = "robots/k1/models/K1_walk.onnx"


register_task("k1_bhuman_walk", K1BHumanWalkTaskCfg())


@configclass
class K1WalkRoughV1TaskCfg(K1BHumanWalkControllerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.policy.checkpoint_path = "robots/k1/models/K1_walk_rough_v1.onnx"


register_task("k1_walk_rough_v1", K1WalkRoughV1TaskCfg())


@configclass
class K1BHumanKickTaskCfg(K1BHumanWalkControllerCfg):
    policy: BHumanKickPolicyCfg = BHumanKickPolicyCfg()

    def __post_init__(self):
        super().__post_init__()
        self.policy.checkpoint_path = "robots/k1/models/K1_walk.onnx"
        self.policy.kick_checkpoint_path = "robots/k1/models/K1_kick_inner.onnx"


register_task("k1_bhuman_kick", K1BHumanKickTaskCfg())


@configclass
class K1BHumanLookTaskCfg(K1BHumanWalkControllerCfg):
    policy: BHumanLookPolicyCfg = BHumanLookPolicyCfg()

    def __post_init__(self):
        super().__post_init__()
        self.policy.checkpoint_path = "robots/k1/models/K1_walk.onnx"
        self.booster.gaze_topic = "/platform/gaze_target"


register_task("k1_bhuman_look", K1BHumanLookTaskCfg())


@configclass
class K1BHumanChaseTaskCfg(K1BHumanWalkControllerCfg):
    policy: BHumanChasePolicyCfg = BHumanChasePolicyCfg()

    def __post_init__(self):
        super().__post_init__()
        self.policy.checkpoint_path = "robots/k1/models/K1_walk.onnx"
        self.booster.gaze_topic = "/platform/gaze_target"
        self.booster.action_topic = "/platform/high_level_action"
        self.booster.estop_topic = "/safety/estop"
        self.booster.safety_status_topic = "/safety/status"


register_task("k1_bhuman_chase", K1BHumanChaseTaskCfg())


@configclass
class K1BHumanSoccerTaskCfg(K1BHumanWalkControllerCfg):
    policy: BHumanSoccerPolicyCfg = BHumanSoccerPolicyCfg()

    def __post_init__(self):
        super().__post_init__()
        self.policy.checkpoint_path = "robots/k1/models/K1_walk.onnx"
        self.policy.kick_checkpoint_path = "robots/k1/models/K1_kick_inner.onnx"
        self.booster.gaze_topic = "/platform/gaze_target"
        self.booster.action_topic = "/platform/high_level_action"
        self.booster.estop_topic = "/safety/estop"
        self.booster.safety_status_topic = "/safety/status"
        self.booster.ball_topic = "/ball_chase/status"
        # K1, 2026-12-31: fell standing, the left hip roll motor too hot. k1_motor_guard.py warns from 50 C too.
        self.booster.motor_hot_c = 50.0


register_task("k1_bhuman_soccer", K1BHumanSoccerTaskCfg())


@configclass
class K1BHumanSoccerBTTaskCfg(K1BHumanSoccerTaskCfg):
    """k1_bhuman_soccer, kicking when the soccer stack's behavior tree asks for it."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.kick_from_stack = True
        # The tree asks at 0.65 m and 0.30 rad (its walk_in_* parameters), a few 0.1 s earlier.
        self.policy.trigger_distance = 0.8
        self.policy.trigger_bearing = 0.45


register_task("k1_bhuman_soccer_bt", K1BHumanSoccerBTTaskCfg())


@configclass
class K1SoccerBTKickV1TaskCfg(K1BHumanSoccerBTTaskCfg):
    """k1_bhuman_soccer_bt with our rolling-ball kick network."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.kick_checkpoint_path = "robots/k1/models/K1_kick_rolling_v1.onnx"
        self.policy.rolling_trigger_distance = 1.2


register_task("k1_soccer_bt_kick_v1", K1SoccerBTKickV1TaskCfg())


def _steady(policy) -> None:
    policy.kick_s_near = 1.2
    policy.heading_hold_s = 3.0
    # 12 cm steps instead of 7: the stack's 0.20 m/s becomes 0.35. Run with --max-speed 0.35 or more.
    policy.chase_max = (0.35, 0.1, 0.4)
    policy.chase_scale = 1.75


@configclass
class K1BHumanSoccerBTSteadyTaskCfg(K1BHumanSoccerBTTaskCfg):
    """k1_bhuman_soccer_bt; after a still ball's kick the walk takes over at 1.2 s and holds the heading."""

    def __post_init__(self):
        super().__post_init__()
        _steady(self.policy)


register_task("k1_bhuman_soccer_bt_steady", K1BHumanSoccerBTSteadyTaskCfg())


@configclass
class K1SoccerBTKickV1SteadyTaskCfg(K1SoccerBTKickV1TaskCfg):
    """k1_soccer_bt_kick_v1; after a still ball's kick the walk takes over at 1.2 s and holds the heading."""

    def __post_init__(self):
        super().__post_init__()
        _steady(self.policy)


register_task("k1_soccer_bt_kick_v1_steady", K1SoccerBTKickV1SteadyTaskCfg())


@configclass
class K1SoccerBTOursV1TaskCfg(K1SoccerBTKickV1TaskCfg):
    """k1_bhuman_soccer_bt with our rolling-ball kick and rough-ground walk networks."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.checkpoint_path = "robots/k1/models/K1_walk_rough_v1.onnx"
        # The ball leaves 1.0-1.4 s after a kick starts (K1, 3 kicks); the tracker may miss that, and the
        # kick network then turned her 80 deg looking for it. Hand over to the walk and turn back.
        self.policy.kick_s_near = 1.6
        self.policy.kick_s = 2.2  # a ball rolling in: asked for from 1.15 m, touched after 1.0-1.7 s (3 kicks)
        # K1, 2026-12-31: 4 of 4 kicks at a still ball that started 0.13-0.19 s after the right foot took
        # the weight swung at the first step, short of the ball; 0.20-0.28 s after it, 5 of 5 hit. MuJoCo
        # does not show it (20 of 20 hit, 2 of them in this range), so this is a guess to be tried on the robot.
        self.policy.still_avoid_phase = (0.15, 0.27)
        self.policy.unseen_s = 1.0  # it turned about 180 deg after a ball it no longer saw
        # K1, 2026-12-31: kick 8 started 1.2 s after the last detection with the ball 0.06 m ahead, and ended at
        # once; kick 4 turned 113 deg. Of 31 kicks before, 9 in 10 started within 0.6 s of a detection.
        self.policy.trigger_unseen_s = 0.85
        self.policy.trigger_min_distance = 0.15
        self.policy.max_turn = math.radians(45.0)
        self.policy.max_turn_unseen = math.radians(25.0)
        self.policy.heading_hold_s = 3.0


register_task("k1_soccer_bt_ours_v1", K1SoccerBTOursV1TaskCfg())


@configclass
class K1RollingKickV1TaskCfg(K1BHumanSoccerTaskCfg):
    """One-shot pass-receive & kick task (one Y, one kick) with K1_kick_rolling_v1.onnx."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.kick_checkpoint_path = "robots/k1/models/K1_kick_rolling_v1.onnx"
        self.policy.trigger_distance = 0.8
        self.policy.trigger_bearing = 0.45
        self.policy.rolling_trigger_distance = 1.2


register_task("k1_rolling_kick_v1", K1RollingKickV1TaskCfg())


@configclass
class K1DribbleV0TaskCfg(K1BHumanSoccerTaskCfg):
    """One Y, one dribble: walk to the tracked ball, then K1_kick_dribble_v0.onnx (our bkick dribble,
    B-Human's walk around it) pushes the ball along the line robot-to-ball had at the start and
    follows it, for kick_s at most. It ends as a kick does: time is up, the ball left (beyond
    ball_left_distance), the ball is lost, or by hand (Y, a stick, a stop). In MuJoCo the ball
    moves at 0.4-0.5 m/s whatever speed is asked (0.3-1.0)."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.kick_checkpoint_path = "robots/k1/models/K1_kick_dribble_v0.onnx"
        self.policy.dribble = True
        self.policy.strong = False
        self.policy.target_speed = 0.5
        self.policy.kick_s = 20.0
        self.policy.lost_s = 3.0  # the ball is under the camera when it is at the feet
        self.policy.trigger_distance = 0.8
        self.policy.trigger_bearing = 0.45


register_task("k1_dribble_v0", K1DribbleV0TaskCfg())


@configclass
class K1BHumanGetUpTaskCfg(K1BHumanWalkControllerCfg):
    """For a robot lying on the floor. X moves it in 1 s to the pose B-Human's
    get-up starts from (legs straight, arms at the sides, the walk's gains; the "walking"
    preparation refuses a robot that is not upright). A starts the get-up."""

    policy: BHumanGetUpPolicyCfg = BHumanGetUpPolicyCfg()

    def __post_init__(self):
        super().__post_init__()
        self.policy.checkpoint_path = "robots/k1/models/K1_walk.onnx"
        self.policy.getup_checkpoint_path = "robots/k1/models/K1_getup.onnx"
        self.booster.exit_mode = "damping"
        roll = math.radians(83.0)
        self.robot = self.robot.replace(
            prepare_mode="standing",
            prepare_state=PrepareStateCfg(
                stiffness=list(self.robot.joint_stiffness),
                damping=list(self.robot.joint_damping),
                joint_pos=[0.0, 0.0, 0.0, -roll, 0.0, 0.0, 0.0, roll, 0.0, 0.0] + [0.0] * 12,
            ),
        )


register_task("k1_bhuman_getup", K1BHumanGetUpTaskCfg())
