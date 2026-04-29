'''
python scripts/rsl_rl/train.py --task=camera-reach  --num_envs=1 --enable_camera
python scripts/rsl_rl/train.py --task=camera-reach --enable_camera --num_envs=16 --headless

'''


'''
模型的使用：
这里训练出来的模型，是让camera_platform的+x轴对准物体，如果想用在机械臂上，就需要明白，机械臂的夹爪方向必须是camera_platform的+x轴方向
'''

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
from isaaclab.sensors import CameraCfg
from isaaclab_tasks.manager_based.manipulation.reach import mdp
import ur5_isaaclab.tasks.manager_based.camera_reach.mdp as mymdp
from isaaclab.assets import RigidObjectCfg, DeformableObjectCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.sim import CapsuleCfg, ConeCfg, CuboidCfg, RigidBodyMaterialCfg, SphereCfg
@configclass
class ReachSceneCfg(InteractiveSceneCfg):
    """Configuration for the scene with a robotic arm."""

    # world
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )

    # robots
    # robot: ArticulationCfg = MISSING

    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )


    # object: RigidObjectCfg = RigidObjectCfg(
    #     prim_path="/World/envs/env_.*/Object",
    #     spawn=sim_utils.MultiAssetSpawnerCfg(
    #         assets_cfg=[
    #             sim_utils.CuboidCfg(
    #                 size=(0.2, 0.2, 0.25),
    #                 visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3,0.8,0.9), metallic=0.2),
    #             ),
    #             sim_utils.CuboidCfg(
    #                 size=(0.12, 0.14, 0.07),
    #                 visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3,0.8,0.9), metallic=0.2),
    #             ),
    #         ],
    #         random_choice=True,  # 随机选择
    #         rigid_props=sim_utils.RigidBodyPropertiesCfg(
    #             solver_position_iteration_count=4, solver_velocity_iteration_count=0
    #         ),
    #         mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
    #         collision_props=sim_utils.CollisionPropertiesCfg(),
    #     ),
    #     init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 2.0)),  # 初始位置
    # )


    object: RigidObjectCfg | DeformableObjectCfg = MISSING
    
    miss_objects: RigidObjectCollectionCfg = MISSING

    
    camera_platform: RigidObjectCfg | DeformableObjectCfg = MISSING
    camera: CameraCfg = MISSING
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

    camera_action: ActionTerm = MISSING
    

@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        
        # 物体在世界坐标系下的位姿
        object_pose_quat = ObsTerm(
            func=mymdp.get_object_pose,
            params={
                "asset_cfg":SceneEntityCfg("object")
            }
        )
        
        
        # 干扰物体的位置
        miss_object_pose = ObsTerm(
            func=mymdp.get_miss_object_pose,
            params={
                "asset_cfg":SceneEntityCfg("miss_objects")
            }
        )
        
        
        # 相机平台当前 7-DoF 位姿
        cam_pose = ObsTerm(
            func=mymdp.camera_pose_in_world,
            params={
                "camera_cfg": SceneEntityCfg("camera"),
                "camera_platform": SceneEntityCfg("camera_platform"),
                }
        )
        
        
        
        # 物体在相机中的位置 
        object_camera_position = ObsTerm(func=mymdp.object_position_in_camera_frame)





        # 还需要编写一个观测项，是相机姿态和对准物体角度的差值，这里的坐标对齐很迷
        look_err = ObsTerm(
            func=mymdp.camera_dir_error_with_angle,
            params={"camera_cfg": SceneEntityCfg("camera"),
                    "asset_cfg_obj": SceneEntityCfg("object")}
        )
         
        # actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""
    
    randomize_scale = EventTerm(
        func=mdp.randomize_rigid_body_scale,
        mode="prestartup",
        params={
            "scale_range": {"x": (0.7, 1.1), "y": (0.8, 1.2), "z": (0.7, 1.3)},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


    
    # 新增：每次 reset 时把 cube 随机摆到桌面上
    randomize_cube_pos = EventTerm(
        func=mymdp.randomize_cube_pos_on_reset,
        mode="reset",                           # 只在“被终止”的行触发
        # mode="step",
        params={
            "asset_cfg": SceneEntityCfg("object"),  # 名字要和场景里 RigidObjectCfg 的 key 一致
            "x_range": (0.3, 0.9),
            "y_range": (-0.4, 0.4),
            "z_range": (0.01, 0.4),                   # 桌面以上 2 cm
        },
    )
    
    # 新增：每次 reset 时把 干扰cube 随机摆到桌面上
    randomize_miss_cube_pos = EventTerm(
        func=mymdp.reset_miss_object_pos,
        mode="reset",
        params={
            "x_range": (0.2, 1.0),
            "y_range": (-0.45, 0.45),
            "z_range": (0.01, 0.35),
        },
    )
    
    reset_camera_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (0.25, 0.8), "y": (-0.3, 0.3), "z": (0.02, 0.9), "roll": (-3.14, 3.14), "pitch": (-3.14, 3.14), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("camera_platform", body_names="camera_platform"),
        },
    )
    
    


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""




    camera_object_dist_xy = RewTerm(
        func=mymdp.camera_obj_dist_xy,
        weight=-0.3,
        params={
            "asset_cfg_a": SceneEntityCfg("camera_platform"),
            "asset_cfg_b": SceneEntityCfg("object"),
            "threshold": 0.08,
 
        },
    )

    camera_object_dist_z = RewTerm(
        func=mymdp.camera_obj_dist_z,
        weight=-0.4,
        params={
            "asset_cfg_a": SceneEntityCfg("camera_platform"),
            "asset_cfg_b": SceneEntityCfg("object"),
            "threshold": 0.05,

        },
    )
    
    # # 奖励z轴距离
    # camera_object_dist_z_tanh = RewTerm(
    #     func=mymdp.camera_obj_dist_z_tanh,
    #     weight=0.1,
    #     params={
    #         "asset_cfg_a": SceneEntityCfg("camera_platform"),
    #         "asset_cfg_b": SceneEntityCfg("object"),
    #         "tanh_std": 0.1,
    #     },
    # )


    camera_object_dist_tanh = RewTerm(
        func=mymdp.camera_obj_dist_tanh,
        weight=0.15,
        params={
            "asset_cfg_a": SceneEntityCfg("camera_platform"),
            "asset_cfg_b": SceneEntityCfg("object"),
            "threshold": 0.04,
            "tanh_std": 0.2,
        },
    )

    
    # # 新加一个镜头对着物体法线方向
    # align_with_object_top = RewTerm(
    #     func=mymdp.camera_align_with_object_top,
    #     weight=0.01,                   
    #     params={
    #         "camera": SceneEntityCfg("camera"),
    #         "obj_cfg":    SceneEntityCfg("object"),
    #         "threshold":  0.1,        # cos 误差<0.1 给满奖励
    #         "tanh_std":   0.2,
    #     },
    # )
    
    # 镜头中有目标物体就加分
    add_obj_in_view = RewTerm(
        func=mymdp.camera_add_obj_pixel_penalty,
        weight= 0.005,                       # 根据量级调
        params={
            "camera_cfg": SceneEntityCfg("camera"),
        },
    )
    
 
    
    # 惩罚镜头中有干扰物体
    miss_obj_in_view = RewTerm(
        func=mymdp.camera_miss_obj_pixel_penalty,
        weight= -0.01,                       # 根据量级调
        params={
            "camera_cfg": SceneEntityCfg("camera"),
        },        
    )
    
    
    # 奖励镜头对准物体
    camera_to_object = RewTerm(
        func=mymdp.camera_to_object,
        weight=0.2,
        params={
            "camera_cfg": SceneEntityCfg("camera"),
            "asset_cfg_obj": SceneEntityCfg("object"),
        },
    )
    
    # 惩罚相机在物体的下方
    camera_z_below_penalty = RewTerm(
        func=mymdp.camera_z_below_penalty,
        weight=-3.0,
        params={"cam_cfg": SceneEntityCfg("camera_platform"),
                "obj_cfg": SceneEntityCfg("object"), 
                "margin": 0.005},
    )


    # # 惩罚相机在物体的上方
    # camera_z_up_penalty = RewTerm(
    #     func=mymdp.camera_z_up_penalty,
    #     weight=-3.0,
    #     params={"cam_cfg": SceneEntityCfg("camera_platform"),
    #             "obj_cfg": SceneEntityCfg("object"), 
    #             "margin": 0.2},
    # )

    # 合理位姿
    proper_pose = RewTerm(
        func=mymdp.proper_pose_re,
        weight=0.2,
        params={
            "cam_cfg": SceneEntityCfg("camera_platform"),
            "camera_cfg": SceneEntityCfg("camera"),
        },
    )
    


    
    

@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""



    proper_pose = CurrTerm(
        func=mdp.modify_reward_weight, 
        params={"term_name": "proper_pose", "weight": 0.5, "num_steps": 15000}
    )
    
    miss_obj_in_view = CurrTerm(
        func=mdp.modify_reward_weight, 
        params={"term_name": "miss_obj_in_view", "weight": -0.2, "num_steps": 20000}
    )

    camera_to_object = CurrTerm(
        func=mdp.modify_reward_weight, 
        params={"term_name": "camera_to_object", "weight": 1.0, "num_steps": 10000}
    )
    
    # camera_z_below_penalty = CurrTerm(
    #     func=mdp.modify_reward_weight, 
    #     params={"term_name": "camera_z_below_penalty", "weight": -0.8, "num_steps": 50000}
    # )

    


##
# Environment configuration
##


@configclass
class ReachEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the reach end-effector pose tracking environment."""

    # Scene settings
    scene: ReachSceneCfg = ReachSceneCfg(num_envs=16, env_spacing=4, replicate_physics=False)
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






