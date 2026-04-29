import math
import os
import sys
from isaaclab.utils import configclass
import ur5_isaaclab.tasks.manager_based.flip.mdp as mdp
from ur5_isaaclab.tasks.manager_based.flip.reach_env_cfg_ur5 import GraspEnvCfg

from ur5_isaaclab.robots.xin_with_gripper import Xin_witn_gripper
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from ur5_isaaclab.robots.ur5_cfg import UR5_CFG
from ur5_isaaclab.robots.my_robot import MY_ROBOT
from isaaclab.sensors import CameraCfg, RayCasterCameraCfg, TiledCameraCfg
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
# from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG 
from isaaclab.controllers.pink_ik.pink_ik_cfg import PinkIKControllerCfg
from isaaclab.envs.mdp.actions.pink_actions_cfg import PinkInverseKinematicsActionCfg
from isaaclab.controllers.pink_ik.local_frame_task import LocalFrameTask
from isaaclab.controllers.pink_ik.null_space_posture_task import NullSpacePostureTask
from pink.tasks import DampingTask, FrameTask
import numpy as np
from ur5_isaaclab.robots.ur5_cfg import UR5_CFG
@configclass
class FlipEnvCfg(GraspEnvCfg):

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # switch robot to UR5
        
        # self.scene.robot = FRANKA_PANDA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot = Xin_witn_gripper.replace(prim_path="{ENV_REGEX_NS}/Robot")
     

        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=[
                "joint_1",
                "joint_2",
                "joint_3",
                "joint_4",
                "joint_5",
                "joint_6",
                "joint_7",
            ],
            body_name="grasp_frame",
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.0]),
        )
        # self.actions.arm_action = mdp.EMAJointPositionToLimitsActionCfg(
        #     asset_name="robot",
        #     joint_names=[
        #         "joint_1",
        #         "joint_2",
        #         "joint_3",
        #         "joint_4",
        #         "joint_5",
        #         "joint_6",
        #         "joint_7",
        #     ],
        #     alpha=0.95,
        #     rescale_to_limits=True,
        # )
   
      
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(   
            asset_name="robot",
            joint_names=[             # 左右两个关节
                "finger_joint",
                "right_inner_knuckle_joint"
            ],
            open_command_expr={                          # 打开状态具体的关节角度
                "finger_joint": 0.8,
                "right_inner_knuckle_joint": -0.8
            },
            close_command_expr={
                "finger_joint": -0.8,
                "right_inner_knuckle_joint": 0.8
            },
        )


        # self.actions.arm_action = mdp.EMAJointPositionToLimitsActionCfg(
        #     asset_name="robot",
        #     joint_names=[
        #         "panda_joint[1-7]",
        #     ],
        #     alpha=0.95,
        #     rescale_to_limits=True,
        # )
   

        # self.actions.arm_action = mdp.JointPositionActionCfg(
        #     asset_name="robot",
        #     joint_names=[
        #         "panda_joint[1-7]",
        #     ],
        # )
                
        # self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(   
        #     asset_name="robot",
        #     joint_names=[             # 左右两个关节
        #         "panda_finger_joint1",
        #         "panda_finger_joint2"
        #     ],
        #     open_command_expr={                          # 打开状态具体的关节角度
        #         "panda_finger_joint1": 0.4,
        #         "panda_finger_joint2": 0.4
        #     },
        #     close_command_expr={
        #         "panda_finger_joint1": 0.0,
        #         "panda_finger_joint2": 0.0
        #     },
        # )





        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/object",
            spawn=sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
                scale=(5,5,5),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=False,
                    disable_gravity=False,
                    enable_gyroscopic_forces=True,
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=2,
                    sleep_threshold=0.005,
                    stabilization_threshold=0.0025,
                    max_depenetration_velocity=1.0,
                ),
                mass_props=sim_utils.MassPropertiesCfg(density=1.0),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    collision_enabled=True,
                    contact_offset=0.05,  # 增加接触偏移
                    rest_offset=0.001,
                ),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.4), rot=(1.0, 0.0, 0.0, 0.0)),
        )

        # self.scene.base = RigidObjectCfg(
        #     prim_path="{ENV_REGEX_NS}/Base",  # 物体在USD中的路径，带环境命名空间（并行环境中每个环境的物体路径唯一）
        #     debug_vis=False,  # 关闭调试可视化（如碰撞框等）
        #     init_state=RigidObjectCfg.InitialStateCfg(
        #         pos=[0.7, 0.0, 0.085]   # 物体初始位置[x,y,z]，这里设置在桌子上方（0.02高度）
        #     ),
            
        #     spawn=sim_utils.CuboidCfg(  # 生成配置，使用USD文件加载物体模型
        #         size=(1.0, 1.0, 0.25),  # 模型缩放比例（x,y,z方向均缩放为0.6倍）
        #         # size=(0.05, 0.05, 0.16),  # 模型缩放比例（x,y,z方向均缩放为0.6倍）
        #         rigid_props=RigidBodyPropertiesCfg(  # 刚体物理属性配置
        #             solver_position_iteration_count=16,  # 位置求解器迭代次数（影响物理精度，越高越精确但计算量大）
        #             solver_velocity_iteration_count=2,  # 速度求解器迭代次数
        #             max_angular_velocity=0,  # 最大角速度限制
        #             max_linear_velocity=0,  # 最大线速度限制
        #             max_depenetration_velocity=100.0,  # 最大分离速度（避免穿透时的剧烈运动）
        #             disable_gravity=False,  # 不关闭重力（物体受重力影响）
        #         ),
        #         physics_material=sim_utils.RigidBodyMaterialCfg(
        #             static_friction=40,   # 静摩擦系数，抓取任务需要高值
        #             dynamic_friction=35,  # 动摩擦系数
        #             restitution=0.01        # 恢复系数（弹性），设低些防止弹跳
        #             ),
        #         mass_props=sim_utils.MassPropertiesCfg(mass=40000),
        #         collision_props=sim_utils.CollisionPropertiesCfg(
        #             collision_enabled=True,
        #             contact_offset=0.05,     # 增加接触偏移
        #             rest_offset=0.001,       # 减小休息偏移
        #         ),
        #         visual_material=sim_utils.PreviewSurfaceCfg(
        #             diffuse_color=(0.01, 0.01, 0.01),  # 随意给个颜色
        #         ),
        #     ),
        # ) 
    
        
        

       
       
            
        
from isaaclab.sensors import Camera, CameraCfg
import isaaclab.sim as sim_utils
@configclass
class FlipEnvCfg_PLAY(FlipEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 2
        self.scene.env_spacing = 4


        # disable randomization for play
        self.observations.policy.enable_corruption = False
        self.episode_length_s = 4
     
     
