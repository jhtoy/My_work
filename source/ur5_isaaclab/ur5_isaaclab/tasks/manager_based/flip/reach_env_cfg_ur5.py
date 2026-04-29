

# TO run training: python scripts/rsl_rl/train.py --task=Isaac-Reach-UR5-v0 --headless
# TO play the train policy: python scripts/rsl_rl/play.py --task=Isaac-Reach-UR5-v0 --numm_envs=1

from dataclasses import MISSING
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab_tasks.manager_based.manipulation.reach import mdp
import ur5_isaaclab.tasks.manager_based.flip.mdp as mymdp
from isaaclab.assets import RigidObjectCfg, DeformableObjectCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab.sensors import CameraCfg, RayCasterCameraCfg, TiledCameraCfg
from isaaclab.utils.noise import AdditiveGaussianNoiseCfg as Gnoise

@configclass
class GraspSceneCfg(InteractiveSceneCfg):
    """Configuration for the scene with a robotic arm."""

    # world
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )


    # base: RigidObjectCfg = MISSING

    # 物体
    object: RigidObjectCfg = MISSING



    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )

    # base: RigidObjectCfg | DeformableObjectCfg = MISSING
    


    # robots
    robot: ArticulationCfg = MISSING    
    

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_inner_knuckle",
        # prim_path="{ENV_REGEX_NS}/Robot/.*",
        update_period=0.0,
        history_length=6,
        debug_vis=True,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/object"],

    )    

##
# MDP settings
##


# 这里有一个命令目标项，这里显示的是物体目标位姿
@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    # InHandReOrientationCommandCfg 是isaaclab框架中专门为 “手内物体重定向” 任务设计的预定义命令类
    # 目标姿态由框架自动随机生成，泛化性强
    object_pose = mymdp.InHandReOrientationCommandCfg(
        asset_name="object",
        init_pos_offset=(0.0, 0.0, 0.0),
        update_goal_on_success=True,
        orientation_success_threshold=0.1,        # 误差阈值
        make_quat_unique=True,
        marker_pos_offset=(-0.2, -0.06, 0.08),
        debug_vis=True,
    )
    
# 这里的动作分成两个，一个是夹爪的位姿(pos+quat)， 另一个是夹爪的开合动作
@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    arm_action: mdp.JointPositionActionCfg | mdp.DifferentialInverseKinematicsActionCfg = MISSING
    gripper_action: mdp.BinaryJointPositionActionCfg = MISSING


@configclass
class ObservationsCfg:


    @configclass
    class PolicyCfg(ObsGroup):
        """
        1.物体的相对于机械臂的位姿  2.夹爪的上一步动作  3.物体线速度  4.物体角速度  5.命令项中的命令  6.目标姿态和实际姿态之间的差距   
        """
        # 物体相对于机械臂的位姿
        object_to_robot = ObsTerm(
            func=mymdp.object_to_robot
        )

        # # 物体的线速度和角速度
        # object_lin_vel = ObsTerm(
        #     func=mdp.root_lin_vel_w, noise=Gnoise(std=0.002), params={"asset_cfg": SceneEntityCfg("object")}
        # )
        # object_ang_vel = ObsTerm(
        #     func=mdp.root_ang_vel_w,
        #     scale=0.2,
        #     noise=Gnoise(std=0.002),
        #     params={"asset_cfg": SceneEntityCfg("object")},
        # )
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        # 目标位姿
        goal_pose = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})        # 获取命令项中生成的命令
        
        # 物体姿态和目标姿态之间的误差
        goal_quat_diff = ObsTerm(
            func=mymdp.goal_quat_diff,
            params={"asset_cfg": SceneEntityCfg("object"), "command_name": "object_pose", "make_quat_unique": True},
        )

        # -- action terms
        last_action = ObsTerm(func=mdp.last_action)
        
        # # 夹爪在机械臂坐标系下的坐标
        # gripper_to_robot = ObsTerm(
        #     func=mymdp.gripper_to_robot,
        # )
        
        # object_pos = ObsTerm(
        #     func=mymdp.object_pos,
        # )     

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for randomization."""
    # reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    # 随机初始化刚体属性
    object_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
            "static_friction_range": (0.7, 1.3),
            "dynamic_friction_range": (0.7, 1.3),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 250,
        },
    )
    
    # 初始化质量
    object_scale_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "mass_distribution_params": (0.4, 1.6),
            "operation": "scale",
        },
    )

    # 初始化物体的位置
    reset_object = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": [-0.02, 0.02], "y": [-0.02, 0.02], "z": [-0.02, 0.02]},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
        },
    )
    
    reset_robot_joints = EventTerm(
        func=mymdp.reset_joints_within_limits_range,
        mode="reset",
        params={
            "position_range": {".*": [0.2, 0.2]},
            "velocity_range": {".*": [0.0, 0.0]},
            "use_default_offset": True,
            "operation": "scale",
        },
    )
    # 重置机械爪的关节角度
    reset_joints_event = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset", 
        params={
            "position_range":(1.0, 1.0),  # 缩放因子为1，即保持默认值
            "velocity_range":(0.0, 0.0)   # 缩放因子为1，即保持默认值 
        }

    )

    randomize_object_scale = EventTerm(
        func=mdp.randomize_rigid_body_scale,
        mode="prestartup",
        params={
            "scale_range": {"x": (0.75, 1.8), "y": (0.75, 1.8), "z": (0.75, 1.8)},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )    

@configclass
class RewardsCfg:
    """
    奖励： 1.物体实际朝向和目标朝向差距  2.成功稀疏奖励  3.夹爪和物体之间是否接触
    """

    # # -- task
    track_orientation_inv_l2 = RewTerm(
        func=mymdp.track_orientation_inv_l2,
        weight=0.1,
        params={"object_cfg": SceneEntityCfg("object"), "rot_eps": 0.1, "command_name": "object_pose"},
    )
    success_bonus = RewTerm(
        func=mymdp.success_bonus,
        weight=0.1,
        params={"object_cfg": SceneEntityCfg("object"), "command_name": "object_pose"},
    )

    # -- penalties
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1e-5,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    action_l2 = RewTerm(func=mdp.action_l2, weight=-0.001)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    
    
    # # 物体掉落惩罚
    # object_fall = RewTerm(
    #     func=mymdp.object_fall,
    #     weight=-0.1,
    #     params={
    #         "object_cfg":SceneEntityCfg("object"),
    #         "base_cfg":SceneEntityCfg("base")
    #     }
    # )

    # gripper_object = RewTerm(
    #     func=mymdp.gripper_object,
    #     weight=1.0,
    # )

    
    # 夹爪接近奖励
    gripper_distance = RewTerm(
        func=mymdp.gripper_distance,
        weight=1.0,
    )

    # lifting_object = RewTerm(func=mymdp.object_is_lifted, params={"minimal_height": 0.45}, weight=2.0)
    
    # 夹爪内测与物体是否碰撞
    contact_reward = RewTerm(
        func=mymdp.contact_reward,
        weight=1.0,
        params={
            "contact_cfg":SceneEntityCfg("contact_forces")
        }
    )
    

@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    max_consecutive_success = DoneTerm(
        func=mymdp.max_consecutive_success, params={"num_success": 50, "command_name": "object_pose"}
    )
    
    # object_out_of_reach = DoneTerm(func=mymdp.object_away_from_base, params={"threshold": 1.0})
    
@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    # object_fall = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "object_fall", "weight": -3.0, "num_steps": 15000})
    success_bonus = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "success_bonus", "weight": 10.0, "num_steps": 15000})
    track_orientation_inv_l2 = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "track_orientation_inv_l2", "weight": 7.0, "num_steps": 15000})


##
# Environment configuration
##


@configclass
class GraspEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the reach end-effector pose tracking environment."""

    # Scene settings
    scene: GraspSceneCfg = GraspSceneCfg(num_envs=4096, env_spacing=3, replicate_physics = False)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 5.0
        self.viewer.eye = (3.5, 3.5, 3.5)
        # simulation settings
        self.sim.dt = 1.0 / 60.0






