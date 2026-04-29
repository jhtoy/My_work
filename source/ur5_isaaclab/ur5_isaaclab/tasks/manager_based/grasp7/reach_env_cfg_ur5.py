

# TO run training: python scripts/rsl_rl/train.py --task=Isaac-Reach-UR5-v0 --headless
# TO play the train policy: python scripts/rsl_rl/play.py --task=Isaac-Reach-UR5-v0 --numm_envs=1





'''
这里的创新在于
1. 使用强化学习作为后处理模块，调节抓取点
2. 添加域随机化处理，随机物体的大小形状质量，夹爪的随机干扰，更易于sim2real
3. 添加了抓取点的场景碰撞
4. 后处理阶段添加了机械臂末端是否可到达的检测
'''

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
import ur5_isaaclab.tasks.manager_based.grasp7.mdp as mymdp
from isaaclab.assets import RigidObjectCfg, DeformableObjectCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCollectionCfg

from isaaclab.sensors import CameraCfg, RayCasterCameraCfg, TiledCameraCfg

@configclass
class GraspSceneCfg(InteractiveSceneCfg):
    """Configuration for the scene with a robotic arm."""

    # world
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )




    base: RigidObjectCfg = MISSING


    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )

    object: RigidObjectCfg | DeformableObjectCfg = MISSING
    


    # robots
    robot: ArticulationCfg = MISSING    
    
    camera: TiledCameraCfg = MISSING
    
    # miss_objects: RigidObjectCollectionCfg = MISSING
    
    

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Dofbot/panda_(left|right)finger", 
        update_period=0.0,
        history_length=1,
        debug_vis=True,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )
    

    wrong_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Dofbot/panda_hand",
        update_period=0.0,
        history_length=1,
        debug_vis=True,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )
    
    miss_objects: RigidObjectCollectionCfg = MISSING
    kuangzi: RigidObjectCfg = MISSING
    # zhangai2: RigidObjectCfg = MISSING
    # zhangai3: RigidObjectCfg = MISSING
    
##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command terms for the MDP."""

    pass


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    # arm_action: ActionTerm = MISSING
    grasp_action: ActionTerm = MISSING


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """
        1. 目标物体的点云信息/场景点云   2. 初始抓取点信息   3. 目标物体的大小和姿态？？？？？    4. 任务阶段   
        """
        
        # # 这里存的是graspgen中用到的中心化下采样点云
        # object_pc = ObsTerm(
        #     func=mymdp.object_point,
        #     params={
        #         "camera_cfg":SceneEntityCfg("camera")
        #     }
        # )
        
        # 这里存的是graspgen中用到的中心化下采样点云
        object_pc = ObsTerm(
            func=mymdp.object_scene_point,
            params={
                "camera_cfg":SceneEntityCfg("camera")
            }
        )
        
        # 这里存的是graspgen直接生成的初始抓取点，已经是中心化之后的抓取点
        initial_grasp = ObsTerm(
            func=mymdp.grasppoint,
        )
        
        # grasp_phrase = ObsTerm(
        #     func=mymdp.task_phrase,
        # )
        
        
        # # 这里加一个任务进度
        # task_episode = ObsTerm(
        #     func = mymdp.task_episode
        # )
        
        # 加一个物体相对于机器人的高度观测
        object_height = ObsTerm(
            func = mymdp.object_height,
            params={
                'object_cfg':SceneEntityCfg("object")
            }
        )
        
        # 加一个关节角度的观测
        joint_position = ObsTerm(
            func = mymdp.joint_position,
        )
        
        # 加一个夹爪是否碰撞物体，夹爪内测是否碰撞物体
        grasp_object = ObsTerm(
            func = mymdp.grasp_object
        )
        
        

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """
    1. 随机大小   2. 随机重量   3.随机形状   4.随机质心   5.随机外力干扰
    """


    randomize_object_scale = EventTerm(
        func=mdp.randomize_rigid_body_scale,
        mode="prestartup",
        params={
            "scale_range": {"x": (0.75, 1.5), "y": (0.75, 1.5), "z": (0.75, 1.5)},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )    
    # randomize_object_scale = EventTerm(
    #     func=mdp.randomize_rigid_body_scale,
    #     mode="prestartup",
    #     params={
    #         "scale_range": {"x": (1.0, 1.1), "y": (1.0, 1.1), "z": (0.75,0.85)},
    #         "asset_cfg": SceneEntityCfg("object"),
    #     },
    # )       
    add_pole_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names=["Object"]),
            "mass_distribution_params": (-0.5, 0.5),
            "operation": "add",
        },
    )
    

    
    # reset_object_position = EventTerm(
    #     func=mdp.reset_root_state_uniform,
    #     mode="reset",
    #     params={
    #         "pose_range": {"x": (0,0), "y": (-0.1, 0.1), "z":(0.02, 0.03), "yaw": (-3.14, 3.14)},
    #         "velocity_range": {},
    #         "asset_cfg": SceneEntityCfg("object", body_names="Object"),
    #     },
    # )
    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (0,0), "y": (0.0, 0.0), "z":(0.02, 0.03), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object", body_names="Object"),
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
@configclass
class RewardsCfg:
    """
    1. 提升阶段奖励抓取的高度一直和机械爪贴近 还有 掉落惩罚   2. 奖励抓取必要接触点是否接触    3. 准备阶段太久了   4. 碰撞其他地方扣分
    """
  

    # 这里是物体是否掉落
    object_fall = RewTerm(
        func=mymdp.object_fall,
        weight=0.3,
        params={
            "object_cfg":SceneEntityCfg("object"),
            "robot_cfg":SceneEntityCfg("robot")
        }
    )
    
    # 夹爪内测与物体是否碰撞
    contact_reward = RewTerm(
        func=mymdp.contact_reward,
        weight=0.5,
        params={
            "contact_cfg":SceneEntityCfg("contact_forces")
        }
    )
    

    # 物体是否碰到其他地方
    contact_punish = RewTerm(
        func=mymdp.wrong_contact,
        weight=-0.1
    )
    
    # 增加一个夹爪夹住物体保持的奖励
    object_stay = RewTerm(
        func=mymdp.object_stay,
        weight=3.0,
        params={
            "object_cfg":SceneEntityCfg("object"),
            "robot_cfg":SceneEntityCfg("robot")
        }        
    )
    
    # 加一个成功抓取物体的奖励
    success_grasp = RewTerm(
        func = mymdp.success_grasp,
        weight = 1.0,
        params={
            "contact_cfg":SceneEntityCfg("contact_forces")
        }        
    )
    
    object_height_punish = RewTerm(
        func=mymdp.object_height_punish,
        weight=1.0,
        params={
            "object_cfg":SceneEntityCfg("object"),
        }
    )
    

@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    contact_punish = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "contact_punish", "weight": -0.2, "num_steps": 135000}
    )

    # object_fall = CurrTerm(
    #     func=mdp.modify_reward_weight, params={"term_name": "object_fall", "weight": -4, "num_steps": 135000}
    # )


##
# Environment configuration
##


@configclass
class GraspEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the reach end-effector pose tracking environment."""

    # Scene settings
    scene: GraspSceneCfg = GraspSceneCfg(num_envs=4096, env_spacing=2.5, replicate_physics = False)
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
        self.episode_length_s = 1.0
        self.viewer.eye = (3.5, 3.5, 3.5)
        # simulation settings
        self.sim.dt = 1.0 / 60.0






