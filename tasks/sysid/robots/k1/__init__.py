"""k1_sysid_chirp: joint excitation for a K1 HANGING ON A GANTRY, feet off the ground.

Never run it with the robot standing: the leg excitation knocks it over.
Someone stays at the emergency stop for the whole run.

Gains and stand pose are k1_bhuman_walk's; torque limits are K1_22dof.xml's
forceranges (only MuJoCo clips to them). prepare_mode is "standing", not
K1_CFG's "walking": X moves the hanging robot to the stand pose over 1 s at
the task's own gains (Booster's walk would run with its feet in the air), A
starts the schedule. exit_mode is "damping": after Ctrl+C the robot goes
limp on the gantry instead of entering Booster's walking mode.

k1_sysid_chirp_legs_0p3x is the first run on the robot: legs only, 0.3x
amplitude. Other choices: change the fields of SysIdChirpPolicyCfg
(amplitude_scale, joints, max_freq, ...) in a task of your own here.
"""

from booster_deploy.controllers.controller_cfg import ControllerCfg, PrepareStateCfg
from booster_deploy.robots.k1 import K1_CFG
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task

from ....bhuman.robots.k1 import K1BHumanWalkControllerCfg
from ...sysid_chirp import SysIdChirpPolicyCfg

_BHUMAN = K1BHumanWalkControllerCfg().robot


@configclass
class K1SysIdChirpControllerCfg(ControllerCfg):
    robot = K1_CFG.replace(  # type: ignore
        prepare_mode="standing",
        default_joint_pos=list(_BHUMAN.default_joint_pos),
        # Hips/knees 80/4, ankle pitch 50/2, ankle roll 25/2, arms 40/1, head 10/1.2.
        joint_stiffness=list(_BHUMAN.joint_stiffness),
        joint_damping=list(_BHUMAN.joint_damping),
        effort_limit=list(_BHUMAN.effort_limit),  # K1_22dof.xml forceranges
        prepare_state=PrepareStateCfg(
            stiffness=list(_BHUMAN.joint_stiffness),
            damping=list(_BHUMAN.joint_damping),
            joint_pos=list(_BHUMAN.default_joint_pos),
        ),
    )
    policy: SysIdChirpPolicyCfg = SysIdChirpPolicyCfg()

    def __post_init__(self):
        super().__post_init__()
        self.booster.exit_mode = "damping"


@configclass
class K1SysIdChirpLegsGentleCfg(K1SysIdChirpControllerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.policy.joints = ("legs",)
        self.policy.amplitude_scale = 0.3


register_task("k1_sysid_chirp", K1SysIdChirpControllerCfg())
register_task("k1_sysid_chirp_legs_0p3x", K1SysIdChirpLegsGentleCfg())
