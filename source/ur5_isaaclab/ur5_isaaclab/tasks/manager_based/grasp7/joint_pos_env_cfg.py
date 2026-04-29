import math
import os
import sys
from isaaclab.utils import configclass
import ur5_isaaclab.tasks.manager_based.grasp7.mdp as mdp
from ur5_isaaclab.tasks.manager_based.grasp7.reach_env_cfg_ur5 import GraspEnvCfg
from ur5_isaaclab.robots.panda_grasp import FRANKA_PANDA_CFG
# from ur5_isaaclab.robots.grasp_hand import Grasp_HAND_CFG

from ur5_isaaclab.robots.ur5_cfg import UR5_CFG
from ur5_isaaclab.robots.my_robot import MY_ROBOT
from isaaclab.sensors import CameraCfg, RayCasterCameraCfg, TiledCameraCfg
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
# from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG, UR10_CFG, FRANKA_ROBOTIQ_GRIPPER_CFG, UR10e_ROBOTIQ_GRIPPER_CFG   # isort:skip 导入预定义的机器人配置
from isaaclab.sim.spawners import materials
# ISAACLAB_PATH = os.getenv("ISAACLAB_PATH", os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
# ISAAC_NUCLEUS_DIR = 
import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from dataclasses import MISSING

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
@configclass
class UR5GraspEnv7Cfg(GraspEnvCfg):

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # switch robot to UR5
        


        # override actions
        self.actions.grasp_action = mdp.GraspActionCfg(asset_name="object")
        # self.scene.base: RigidObjectCfg = MISSING

        
        
        # self.scene.object = RigidObjectCfg(
        #     prim_path="{ENV_REGEX_NS}/Object",
        #     debug_vis=False,
        #     init_state=RigidObjectCfg.InitialStateCfg(
        #         pos=[0.3, 0.1, 0.02]   
        #     ),
        #     spawn=UsdFileCfg(
        #         # usd_path=f"/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/bowl_xiu2.usd",
        #         usd_path=f"/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/plate.usd",
        #         scale=(1.0, 1.0, 1.0),
             
        #         # 1. 刚体物理属性 (Rigid Body Properties)
        #         rigid_props=sim_utils.RigidBodyPropertiesCfg(
        #             solver_position_iteration_count=16,
        #             solver_velocity_iteration_count=1,
        #             max_angular_velocity=0.0, # 修正：原代码为0，建议放开限制
        #             max_linear_velocity=10.0,   # 修正：原代码为0，建议放开限制
        #             max_depenetration_velocity=0.5,
        #             disable_gravity=False,        # 控制重力
        #         ),
                
        #         visual_material=sim_utils.PreviewSurfaceCfg(
        #             diffuse_color=(0.3,0.8,0.9),  # 随意给个颜色
        #         ),
        #         # 3. 质量属性 (Mass Properties)
        #         mass_props=sim_utils.MassPropertiesCfg(
        #             mass=0.5                  # 质量
        #         ),
        #         semantic_tags=[("class", "Object")],
        #         # 4. 碰撞属性 (Collision Properties)
        #         collision_props=sim_utils.CollisionPropertiesCfg(
        #             collision_enabled=True,
        #             contact_offset=0.005,
        #         ),
        #     ),
        # )

        self.scene.object = RigidObjectCfg(
            prim_path="/World/envs/env_.*/Object",
            spawn=sim_utils.MultiAssetSpawnerCfg(
                assets_cfg=[
                    UsdFileCfg(
                        usd_path=f"/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/plate.usd",
                        # usd_path=f"/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/bowl_xiu2.usd",
                        scale=(1.0, 1.0, 1.0),   
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.3,0.8,0.9),  # 随意给个颜色
                        ),                                             
                    ),
                    UsdFileCfg(
                        usd_path=f"/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/bowl_xiu2.usd",
                        scale=(1.0, 1.0, 1.0),   
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.3,0.8,0.9),  # 随意给个颜色
                        ),                                             
                    ),
                ],
                random_choice=True,  # 随机选择
                # 1. 刚体物理属性 (Rigid Body Properties)
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=0.0, # 修正：原代码为0，建议放开限制
                    max_linear_velocity=5.0,   # 修正：原代码为0，建议放开限制
                    max_depenetration_velocity=10.0,
                    disable_gravity=False,        # 控制重力
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.5),

                semantic_tags=[("class", "Object")],
                # 4. 碰撞属性 (Collision Properties)
                collision_props=sim_utils.CollisionPropertiesCfg(
                    collision_enabled=True,
                    contact_offset=0.005,
                ),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.1, 0.02)),  # 初始位置
        )    
        
        
        
        self.scene.robot = FRANKA_PANDA_CFG.replace(prim_path="{ENV_REGEX_NS}/Dofbot")
        

        
        

        

        self.scene.camera = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/camera_sensor",
            update_period=0.033,
            height=480,
            width=640,
            data_types=["rgb","distance_to_image_plane","instance_segmentation_fast"],
            colorize_semantic_segmentation=True,
            # 是否对实例ID分割图进行颜色化（便于区分不同实例）
            colorize_instance_id_segmentation=True,
            # 是否对实例分割图进行颜色化（便于可视化实例边界）
            colorize_instance_segmentation=True,
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                clipping_range=(0.1, 1000.0),
            ),
            offset=TiledCameraCfg.OffsetCfg(pos=(0.05, 1.0, 2.0), rot=(0.0000,  0.0000, -0.9659,  0.2588), convention="ros"),
            # offset=TiledCameraCfg.OffsetCfg(pos=(0.05, 1.0, 1.0), rot=(0.0000,  0.0000, -0.85,  0.35), convention="ros"),
        )       
 
 
 

       
       
            
        
from isaaclab.sensors import Camera, CameraCfg
import isaaclab.sim as sim_utils
@configclass
class UR5GraspEnv7Cfg_PLAY(UR5GraspEnv7Cfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        
        self.scene.robot = FRANKA_PANDA_CFG.replace(prim_path="{ENV_REGEX_NS}/Dofbot").replace(
                                                                                    init_state=ArticulationCfg.InitialStateCfg(
                                                                                        pos=(0.0, 0.0, 0.0),
                                                                                        # pos=(-0.6, 0.0, 0.0),
                                                                                        joint_pos={
                                                                                            "panda_joint1": 0.0,   # 基座不旋转
                                                                                            "panda_joint2": 0.349,  # 肩部轻微下放
                                                                                            "panda_joint3": 0.0,   # 肘部弯曲，关键动作
                                                                                            "panda_joint4": -0.8727,  # 第一个腕关节，配合调整
                                                                                            "panda_joint5": 0.0,   # 第二个腕关节，微调
                                                                                            "panda_joint6": 1.2217,   # 第三个腕关节，对夹爪朝向影响大
                                                                                            "panda_joint7": 0.741,   # 末端不旋转
                                                                                            "panda_finger_joint.*": 0.04,
                                                                                        },

                                                                                    )
                                                                                )
        
        self.scene.base = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Base",  # 物体在USD中的路径，带环境命名空间（并行环境中每个环境的物体路径唯一）
            debug_vis=False,  # 关闭调试可视化（如碰撞框等）
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.5, 0.0, 0.07]   # 物体初始位置[x,y,z]，这里设置在桌子上方（0.02高度）
            ),
            
            spawn=sim_utils.CuboidCfg(  # 生成配置，使用USD文件加载物体模型
                size=(0.8, 0.6, 0.138),  # 模型缩放比例（x,y,z方向均缩放为0.6倍）
                # size=(0.05, 0.05, 0.16),  # 模型缩放比例（x,y,z方向均缩放为0.6倍）
                rigid_props=RigidBodyPropertiesCfg(  # 刚体物理属性配置
                    solver_position_iteration_count=16,  # 位置求解器迭代次数（影响物理精度，越高越精确但计算量大）
                    solver_velocity_iteration_count=1,  # 速度求解器迭代次数
                    max_angular_velocity=0,  # 最大角速度限制
                    max_linear_velocity=10,  # 最大线速度限制
                    max_depenetration_velocity=1.0,  # 最大分离速度（避免穿透时的剧烈运动）
                    disable_gravity=False,  # 不关闭重力（物体受重力影响）
                ),
                # physics_material=sim_utils.RigidBodyMaterialCfg(
                #     static_friction=4,   # 静摩擦系数，抓取任务需要高值
                #     dynamic_friction=3.5,  # 动摩擦系数
                #     restitution=0.1        # 恢复系数（弹性），设低些防止弹跳
                #     ),
                mass_props=sim_utils.MassPropertiesCfg(mass=400),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    collision_enabled=True,
                    contact_offset=0.005,
                    ),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.01, 0.01, 0.01),  # 随意给个颜色
                ),
            ),
        )    
        
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            debug_vis=False,
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.5, 0.0, 0.2]   
                # pos=[0.3, 0.1, 0.02]  
            ),
            
            spawn=UsdFileCfg(
                usd_path=f"/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/bowl_xiu2.usd",
                # usd_path=f"/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/plate.usd",
                scale=(1.0, 1.0, 1.0),
                # 1. 刚体物理属性 (Rigid Body Properties)
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0, # 修正：原代码为0，建议放开限制
                    max_linear_velocity=1000.0,   # 修正：原代码为0，建议放开限制
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,        # 控制重力
                ),
                # 2. 物理材质 (Physics Material) - 修正：参数名改为 material
                # 2. 物理材质配置 - 添加摩擦力的关键

                # 3. 质量属性 (Mass Properties)
                mass_props=sim_utils.MassPropertiesCfg(
                    mass=0.05                # 质量
                ),
                semantic_tags=[("class", "Object")],
                # 4. 碰撞属性 (Collision Properties)
                collision_props=sim_utils.CollisionPropertiesCfg(
                    collision_enabled=True,
                    contact_offset=0.005,
                ),
            ),
        )           

        # self.scene.zhangai1 = RigidObjectCfg(
        #     prim_path="{ENV_REGEX_NS}/Zhangai1",
        #     debug_vis=False,
        #     init_state=RigidObjectCfg.InitialStateCfg(
        #         pos=[0.65, -0.1, 0.3],
        #         rot=[0.1, 0, 0, 0.1]   
        #     ),
        #     spawn=sim_utils.CuboidCfg(  # 生成配置，使用USD文件加载物体模型
        #         # size=(0.25, 0.08, 0.2),  # 模型缩放比例（x,y,z方向均缩放为0.6倍）
        #         size=(0.08, 0.25, 0.2),
        #         rigid_props=RigidBodyPropertiesCfg(  # 刚体物理属性配置
        #             solver_position_iteration_count=16,  # 位置求解器迭代次数（影响物理精度，越高越精确但计算量大）
        #             solver_velocity_iteration_count=1,  # 速度求解器迭代次数
        #             max_angular_velocity=0,  # 最大角速度限制
        #             max_linear_velocity=10,  # 最大线速度限制
        #             max_depenetration_velocity=1.0,  # 最大分离速度（避免穿透时的剧烈运动）
        #             disable_gravity=False,  # 不关闭重力（物体受重力影响）
        #         ),
        #         # physics_material=sim_utils.RigidBodyMaterialCfg(
        #         #     static_friction=4,   # 静摩擦系数，抓取任务需要高值
        #         #     dynamic_friction=3.5,  # 动摩擦系数
        #         #     restitution=0.1        # 恢复系数（弹性），设低些防止弹跳
        #         #     ),
        #         semantic_tags=[("class", "Zhangai1")],
        #         mass_props=sim_utils.MassPropertiesCfg(mass=400),
        #         collision_props=sim_utils.CollisionPropertiesCfg(
        #             collision_enabled=True,
        #             contact_offset=0.005,
        #             ),
        #         visual_material=sim_utils.PreviewSurfaceCfg(
        #             diffuse_color=(0.9,0.3,0.4),  # 随意给个颜色
        #         ),
        #     ),
        # )          


        # self.scene.zhangai2 = RigidObjectCfg(
        #     prim_path="{ENV_REGEX_NS}/Zhangai2",
        #     debug_vis=False,
        #     init_state=RigidObjectCfg.InitialStateCfg(
        #         pos=[0.45, -0.2, 0.3],
        #         rot=[0.1, 0, 0, 0.1]   
        #     ),
        #     spawn=sim_utils.CuboidCfg(  # 生成配置，使用USD文件加载物体模型
        #         size=(0.25, 0.08, 0.2),  # 模型缩放比例（x,y,z方向均缩放为0.6倍）
        #         # size=(0.08, 0.25, 0.2),
        #         rigid_props=RigidBodyPropertiesCfg(  # 刚体物理属性配置
        #             solver_position_iteration_count=16,  # 位置求解器迭代次数（影响物理精度，越高越精确但计算量大）
        #             solver_velocity_iteration_count=1,  # 速度求解器迭代次数
        #             max_angular_velocity=0,  # 最大角速度限制
        #             max_linear_velocity=10,  # 最大线速度限制
        #             max_depenetration_velocity=1.0,  # 最大分离速度（避免穿透时的剧烈运动）
        #             disable_gravity=False,  # 不关闭重力（物体受重力影响）
        #         ),
        #         # physics_material=sim_utils.RigidBodyMaterialCfg(
        #         #     static_friction=4,   # 静摩擦系数，抓取任务需要高值
        #         #     dynamic_friction=3.5,  # 动摩擦系数
        #         #     restitution=0.1        # 恢复系数（弹性），设低些防止弹跳
        #         #     ),
        #         semantic_tags=[("class", "Zhangai2")],
        #         mass_props=sim_utils.MassPropertiesCfg(mass=400),
        #         collision_props=sim_utils.CollisionPropertiesCfg(
        #             collision_enabled=True,
        #             contact_offset=0.005,
        #             ),
        #         visual_material=sim_utils.PreviewSurfaceCfg(
        #             diffuse_color=(0.9,0.3,0.4),  # 随意给个颜色
        #         ),
        #     ),
        # )  
        # self.scene.zhangai3 = RigidObjectCfg(
        #     prim_path="{ENV_REGEX_NS}/Zhangai3",
        #     debug_vis=False,
        #     init_state=RigidObjectCfg.InitialStateCfg(
        #         pos=[0.3, -0.1, 0.3],
        #         rot=[0.1, 0, 0, 0.1]   
        #     ),
        #     spawn=sim_utils.CuboidCfg(  # 生成配置，使用USD文件加载物体模型
        #         # size=(0.25, 0.08, 0.2),  # 模型缩放比例（x,y,z方向均缩放为0.6倍）
        #         size=(0.08, 0.25, 0.05),
        #         rigid_props=RigidBodyPropertiesCfg(  # 刚体物理属性配置
        #             solver_position_iteration_count=16,  # 位置求解器迭代次数（影响物理精度，越高越精确但计算量大）
        #             solver_velocity_iteration_count=1,  # 速度求解器迭代次数
        #             max_angular_velocity=0,  # 最大角速度限制
        #             max_linear_velocity=10,  # 最大线速度限制
        #             max_depenetration_velocity=1.0,  # 最大分离速度（避免穿透时的剧烈运动）
        #             disable_gravity=False,  # 不关闭重力（物体受重力影响）
        #         ),
        #         # physics_material=sim_utils.RigidBodyMaterialCfg(
        #         #     static_friction=4,   # 静摩擦系数，抓取任务需要高值
        #         #     dynamic_friction=3.5,  # 动摩擦系数
        #         #     restitution=0.1        # 恢复系数（弹性），设低些防止弹跳
        #         #     ),
        #         semantic_tags=[("class", "Zhangai3")],
        #         mass_props=sim_utils.MassPropertiesCfg(mass=400),
        #         collision_props=sim_utils.CollisionPropertiesCfg(
        #             collision_enabled=True,
        #             contact_offset=0.005,
        #             ),
        #         visual_material=sim_utils.PreviewSurfaceCfg(
        #             diffuse_color=(0.9,0.3,0.4),  # 随意给个颜色
        #         ),
        #     ),
        # )          


        
        self.scene.camera = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/camera_sensor",
            update_period=0.033,
            height=480,
            width=640,
            data_types=["rgb","distance_to_image_plane","instance_segmentation_fast"],
            colorize_semantic_segmentation=True,
            # 是否对实例ID分割图进行颜色化（便于区分不同实例）
            colorize_instance_id_segmentation=True,
            # 是否对实例分割图进行颜色化（便于可视化实例边界）
            colorize_instance_segmentation=True,
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                clipping_range=(0.1, 1000.0),
            ),
            offset=TiledCameraCfg.OffsetCfg(pos=(0.5, 1.0, 2.0), rot=(0.0000,  0.0000, -0.9659,  0.2588), convention="ros"),
            # offset=TiledCameraCfg.OffsetCfg(pos=(0.05, 1.0, 2.0), rot=(0.0000,  0.0000, -0.9659,  0.2588), convention="ros"),
        )     




        positions = [(0.7, 0.2, 0.142), (0.65, -0.15, 0.142), (0.5, 0.0, 0.142), (0.35, 0.15, 0.142),
                    (0.7, 0.2, 0.142)]
        sizes     = [(1.2, 1.2, 0.9),  (1.1, 1.1, 0.8), (1.3, 1.3, 0.8), (1.0, 1.0, 1.0),
                    (1.0, 1.0, 1.0)]
        self.scene.miss_objects = RigidObjectCollectionCfg(
            rigid_objects={
                f"object_{i+1}": RigidObjectCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Object_{i+1}",
                    init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
                    spawn=UsdFileCfg(
                        usd_path=f"/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/bowl_xiu2.usd",
                        scale=ss,
                        semantic_tags=[("class", f"miss_obj_{i+1}")],
                        rigid_props=RigidBodyPropertiesCfg(
                            solver_position_iteration_count=16,
                            solver_velocity_iteration_count=1,
                            max_angular_velocity=0,
                            max_linear_velocity=0,
                            max_depenetration_velocity=5.0,
                            disable_gravity=False,
                        ),
                        mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
                        # collision_props=sim_utils.CollisionPropertiesCfg(),
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.8, 0.4, 0.2),
                        ),
                    ),
                )
                for i, (pos, ss) in enumerate(zip(positions, sizes))   # 一一对应
            }
        )


        self.scene.kuangzi = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/kuangzi",
            debug_vis=False,
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.5, 0.0, 0.14]   
                # pos=[0.3, 0.1, 0.02]  
            ),
            
            spawn=UsdFileCfg(
                usd_path=f"/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/shuicao.usd",
                # usd_path=f"/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/plate.usd",
                scale=(2.8, 2.8, 2.8),
                # 1. 刚体物理属性 (Rigid Body Properties)
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0, # 修正：原代码为0，建议放开限制
                    max_linear_velocity=1000.0,   # 修正：原代码为0，建议放开限制
                    max_depenetration_velocity=5.0,
                    disable_gravity=True,        # 控制重力
                ),
                # 2. 物理材质 (Physics Material) - 修正：参数名改为 material
                # 2. 物理材质配置 - 添加摩擦力的关键

                # 3. 质量属性 (Mass Properties)
                mass_props=sim_utils.MassPropertiesCfg(
                    mass=0.05                # 质量
                ),
                semantic_tags=[("class", "Object")],
                # 4. 碰撞属性 (Collision Properties)
                collision_props=sim_utils.CollisionPropertiesCfg(
                    collision_enabled=True,
                    contact_offset=0.005,
                ),
            ),
        )           

        
        # make a smaller scene for play
        self.scene.num_envs = 2
        self.scene.env_spacing = 2.5


        # disable randomization for play
        self.observations.policy.enable_corruption = False
        self.episode_length_s = 8
     
     
