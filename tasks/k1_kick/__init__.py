"""k1_kick_blind: Booster's K1 walk (k1_walk) and our blind kick at a ball
placed by hand (blind_kick.py). Keyboard 'k' or remote Y while standing
kicks; the walk takes the remote's sticks (or w/s/a/d/q/e, space to stop)
as k1_walk does.

Same gains, default pose and walk as k1_walk: the kick was trained on top of
k1_walk.pt with booster_deploy's walk setup (robocup-simulations
booster/k1_contract.py). models/ holds what robocup-simulations
booster/k1_export.py writes from booster/policies/k1_Kick_Blind_Aim_Sim2real.pt:
the TorchScript actor (821 inputs: walk 690, kick 129, mode 2) and the clip
with the kick's references, its blind ball input and the legs' kinematics.

k1_kick_blind_stance: the same with booster/policies/k1_Kick_Blind_Stance.pt,
whose walk was trained on to stop into the default stance: the robot walks
with that network's walk mode (not k1_walk.pt), there is no stance gate, and
k kicks 0.2 s after the stick is released. Its gains, default pose and
observation layout are k1_walk's, as above.

k1_kick_chase: the controller of chase_kick.py on top of
k1_kick_blind_stance: k walks to the tracked ball, lines up and kicks it
toward where the robot faced when k was pressed.

k1_kick_vision: booster/policies/k1_Kick_Chase.pt, a network that sees the
ball (827 inputs: 6 more after the walk's), with vision_kick.py: k walks to
the tracked ball and kicks it, as k1_kick_chase, but the network does the
last 1.3 m and the kick by itself.

With prepare_mode "walking" (K1_CFG's), Booster's k1_walk stands the robot
up first; A (or r) hands over to this policy while standing.
"""

from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task

from ..locomotion.robots.k1 import K1WalkControllerCfg
from .blind_kick import K1BlindKickPolicy, K1BlindKickPolicyCfg
from .chase_kick import K1ChaseKickPolicy, K1ChaseKickPolicyCfg
from .vision_kick import K1VisionKickPolicy, K1VisionKickPolicyCfg


@configclass
class K1BlindKickTaskCfg(K1WalkControllerCfg):
    policy: K1BlindKickPolicyCfg = K1BlindKickPolicyCfg(
        policy_joint_names=K1WalkControllerCfg().policy.policy_joint_names,
    )

    def __post_init__(self):
        super().__post_init__()
        self.policy.checkpoint_path = "../locomotion/robots/k1/models/k1_walk.pt"
        self.policy.kick_checkpoint_path = "models/k1_Kick_Blind_Aim_Sim2real_actor.pt"
        self.policy.clip_path = "models/kick_R_p000_t01_swing15.npz"


register_task("k1_kick_blind", K1BlindKickTaskCfg())


@configclass
class K1BlindKickStanceTaskCfg(K1BlindKickTaskCfg):
    def __post_init__(self):
        super().__post_init__()
        self.policy.kick_checkpoint_path = "models/k1_Kick_Blind_Stance_actor.pt"
        self.policy.walk_with_kick_model = True
        self.policy.stance_gate = False
        self.policy.settle_s = 0.2


register_task("k1_kick_blind_stance", K1BlindKickStanceTaskCfg())


@configclass
class K1ChaseKickTaskCfg(K1BlindKickStanceTaskCfg):
    policy: K1ChaseKickPolicyCfg = K1ChaseKickPolicyCfg(
        policy_joint_names=K1WalkControllerCfg().policy.policy_joint_names,
    )


register_task("k1_kick_chase", K1ChaseKickTaskCfg())


@configclass
class K1VisionKickTaskCfg(K1BlindKickStanceTaskCfg):
    policy: K1VisionKickPolicyCfg = K1VisionKickPolicyCfg(
        policy_joint_names=K1WalkControllerCfg().policy.policy_joint_names,
    )

    def __post_init__(self):
        super().__post_init__()
        self.policy.kick_checkpoint_path = "models/k1_Kick_Chase_actor.pt"


register_task("k1_kick_vision", K1VisionKickTaskCfg())

__all__ = ["K1VisionKickPolicy", "K1VisionKickPolicyCfg", "K1VisionKickTaskCfg", "K1ChaseKickPolicy", "K1ChaseKickPolicyCfg", "K1ChaseKickTaskCfg", "K1BlindKickPolicy", "K1BlindKickPolicyCfg", "K1BlindKickStanceTaskCfg", "K1BlindKickTaskCfg"]
