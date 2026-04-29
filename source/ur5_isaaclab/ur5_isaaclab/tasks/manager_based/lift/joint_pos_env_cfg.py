import math
import os
from isaaclab.assets import RigidObjectCfg, DeformableObjectCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg, GroundPlaneCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    CurriculumTermCfg as CurrTerm,
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import isaaclab.sim as sim_utils
# Pre-defined configs
from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip
from ur5_isaaclab.robots.ur5_cfg import UR5_CFG
from isaaclab_tasks.manager_based.manipulation.lift import mdp
from ur5_isaaclab.tasks.manager_based.lift.lift_env_cfg import LiftEnvCfg



@configclass
class UR5CubeLiftEnvCfg(LiftEnvCfg):
    def __post_init__(self):

        super().__post_init__()

        self.scene.robot = UR5_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=[
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "wrist_1_joint",
                "wrist_2_joint",
                "wrist_3_joint",
            ],
        )

        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=[
                "robotiq_85_left_knuckle_joint",
                "robotiq_85_right_knuckle_joint"
            ],
            open_command_expr={
                "robotiq_85_left_knuckle_joint": 0.0,
                "robotiq_85_right_knuckle_joint": 0.0
            },
            close_command_expr={
                "robotiq_85_left_knuckle_joint": math.radians(41.0),
                "robotiq_85_right_knuckle_joint": math.radians(41.0)
            },
        )

        self.commands.object_pose.body_name = "gripper_link" 

        # self.scene.object = RigidObjectCfg(
        #     prim_path="{ENV_REGEX_NS}/Object",
        #     debug_vis=False,
        #     init_state=RigidObjectCfg.InitialStateCfg(
        #         pos=[0.5, 0, 0.02]   # initial position of the object
        #     ),
        #     spawn=UsdFileCfg(
        #         usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
        #         scale=(0.5, 0.5, 0.5),
        #         rigid_props=RigidBodyPropertiesCfg(
        #             solver_position_iteration_count=16,
        #             solver_velocity_iteration_count=1,
        #             max_angular_velocity=0,
        #             max_linear_velocity=0,
        #             max_depenetration_velocity=5.0,
        #             disable_gravity=False,
        #         ),
        #     ),
        # )


        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",  # 物体在USD中的路径，带环境命名空间（并行环境中每个环境的物体路径唯一）
            debug_vis=False,  # 关闭调试可视化（如碰撞框等）
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.5, 0, 0.02]   # 物体初始位置[x,y,z]，这里设置在桌子上方（0.02高度）
            ),
            spawn=sim_utils.CuboidCfg(  # 生成配置，使用USD文件加载物体模型
                size=(0.04, 0.04, 0.04),  # 模型缩放比例（x,y,z方向均缩放为0.6倍）
                rigid_props=RigidBodyPropertiesCfg(  # 刚体物理属性配置
                    solver_position_iteration_count=16,  # 位置求解器迭代次数（影响物理精度，越高越精确但计算量大）
                    solver_velocity_iteration_count=1,  # 速度求解器迭代次数
                    max_angular_velocity=0,  # 最大角速度限制
                    max_linear_velocity=0.0,  # 最大线速度限制
                    max_depenetration_velocity=5.0,  # 最大分离速度（避免穿透时的剧烈运动）
                    disable_gravity=False,  # 不关闭重力（物体受重力影响）
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.3,0.8,0.9),  # 随意给个颜色
                ),
            ),
        )

        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/world",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/gripper_link",
                    name="end_effector",
                    offset=OffsetCfg(pos=[0.0, 0, 0.0]),
                ),
            ],
        )

        object_marker_cfg = FRAME_MARKER_CFG.copy()
        object_marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        object_marker_cfg.prim_path = "/Visuals/ObjectMarker"
        self.scene.object_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Object",  
            debug_vis=False,
            visualizer_cfg=object_marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Object",
                    name="object_frame",
                    offset=OffsetCfg(pos=[0.0, 0.0, 0.0]),
                ),
            ],
        )

        world_marker_cfg = FRAME_MARKER_CFG.copy()
        world_marker_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)  
        world_marker_cfg.prim_path = "/Visuals/WorldMarker"
        self.scene.world_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/world",
            debug_vis=False,
            visualizer_cfg=world_marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/world",
                    name="world_frame",
                    offset=OffsetCfg(pos=[0.0, 0.0, 0.0]),
                ),
            ],
        )



@configclass
class UR5CubeLiftEnvCfg_PLAY(UR5CubeLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.episode_length_s = 60

