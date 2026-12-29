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
    """k1_bhuman_soccer_bt with our kick network."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.kick_checkpoint_path = "robots/k1/models/K1_kick_rolling_v1.onnx"


register_task("k1_soccer_bt_kick_v1", K1SoccerBTKickV1TaskCfg())


@configclass
class K1SoccerBTOursV1TaskCfg(K1SoccerBTKickV1TaskCfg):
    """k1_bhuman_soccer_bt with our kick and our walk networks."""

    def __post_init__(self):
        super().__post_init__()
        self.policy.checkpoint_path = "robots/k1/models/K1_walk_rough_v1.onnx"


register_task("k1_soccer_bt_ours_v1", K1SoccerBTOursV1TaskCfg())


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
