# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import argparse

from isaaclab.app import AppLauncher
import math
# add argparse arguments
parser = argparse.ArgumentParser(
    description="This script demonstrates adding a custom robot to an Isaac Lab environment."
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
# parser.add_argument(
#     "--enable_camera", 
#     action="store_true",  # 布尔开关，不传为 False，传了为 True
#     help="Enable camera streaming or processing"
# )
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch
import json
import datetime
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
import math
from isaaclab.utils import configclass

from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg

import math
from isaaclab.utils import configclass
import sys
sys.path.append("/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/robots")
sys.path.append("/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/robots")
# from grasp_hand import Grasp_HAND_CFG


from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg






import math

import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR




import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg, GroundPlaneCfg
##
# 独立 Robotiq_2F_140 夹爪配置（仅夹爪，支持张开/闭合控制）
##
from pathlib import Path
current_path = Path.cwd()
script_path = Path(__file__).parent.absolute()
if str(current_path).startswith("/home"):
    supple_path = "/home/nfs-share/docker_sim"
elif str(current_path).startswith("/workspace"):
    supple_path = ""
else:
    print("Check script path to run !")
    exit(1)

        
        
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka Emika机器人的配置。

以下配置可用：

* :obj:`FRANKA_PANDA_CFG`: 带Panda夹爪的Franka Emika Panda机器人
* :obj:`FRANKA_PANDA_HIGH_PD_CFG`: 带有更硬PD控制的带Panda夹爪的Franka Emika Panda机器人
* :obj:`FRANKA_ROBOTIQ_GRIPPER_CFG`: 带Robotiq_2f_85夹爪的Franka机器人

参考: https://github.com/frankaemika/franka_ros
"""
import sys
# 导入IsaacLab仿真工具模块
import isaaclab.sim as sim_utils
# 导入隐式执行器配置类
from isaaclab.actuators import ImplicitActuatorCfg
# 导入关节系统配置类
from isaaclab.assets.articulation import ArticulationCfg
# 导入资产目录路径
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR


##
# 配置定义
##



import math

import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR


from isaaclab.sensors import CameraCfg, RayCasterCameraCfg, TiledCameraCfg

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

##
# 独立 Robotiq_2F_140 夹爪配置（仅夹爪，支持张开/闭合控制）
##
from pathlib import Path
current_path = Path.cwd()
script_path = Path(__file__).parent.absolute()
if str(current_path).startswith("/home"):
    supple_path = "/home/nfs-share/docker_sim"
elif str(current_path).startswith("/workspace"):
    supple_path = ""
else:
    print("Check script path to run !")
    exit(1)

        
        
# Grasp_HAND_CFG = ArticulationCfg(
#     spawn=sim_utils.UsdFileCfg(
#         # 优先使用 Isaac 内置独立夹爪模型（无需依赖机械臂，直接加载夹爪本体）
#         usd_path="/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/gripper_3fingers_v7.usd",
#         # 若内置模型不可用，替换为你的自定义 USD 路径（取消下方注释）
#         # usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd",
        
#         activate_contact_sensors=True,  # 激活接触传感器（夹爪抓取需检测与物体接触）
        
#         rigid_props=sim_utils.RigidBodyPropertiesCfg(
#             disable_gravity=True,          # 禁用重力（避免夹爪无支撑时坠落，聚焦抓取逻辑）
#             kinematic_enabled=False,
#             retain_accelerations=False,     # 保留加速度（提升动态响应精度）
#             enable_gyroscopic_forces=False, # 启用陀螺力（增强运动稳定性）
            
#             angular_damping=0.01,          # 角阻尼（抑制震荡）
#             max_linear_velocity=0.0,    # 最大线速度（适配快速抓取）
#             max_angular_velocity=0.0,  # 最大角速度（约 366.5 °/s，匹配夹爪真实速度）
#             max_depenetration_velocity=20.0,  # 碰撞分离速度（防止穿透）
#             max_contact_impulse=1e32,      # 最大接触冲量（避免抓取时夹爪"弹开"）
            
#         ),
#         # visible=False,  # 如需隐藏夹爪可视化，取消注释
#         articulation_props=sim_utils.ArticulationRootPropertiesCfg(
#             enabled_self_collisions=True,  # 启用自身碰撞（防止手指闭合时互相穿透）
#             solver_position_iteration_count=8,  # 位置求解器迭代次数（平衡精度与速度）
#             solver_velocity_iteration_count=2,  # 速度求解器迭代次数（优先保证位置精度）
#             sleep_threshold=0.005,         # 休眠阈值（静止时休眠，降低开销）
#             stabilization_threshold=0.0005,  # 稳定阈值（提升静态稳定性）
#             fix_root_link=True,
#         ),
#         # joint_drive_props=sim_utils.JointDrivePropertiesCfg(drive_type="force"),
#         # physics_material=sim_utils.RigidBodyMaterialCfg(
#         #     static_friction=0.9,
#         #     dynamic_friction=0.7
#         # ),
#         collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.005, rest_offset=0.0),  # 如需自定义碰撞参数，取消注释
#     ),
#     # init_state=ArticulationCfg.InitialStateCfg(
#     #     pos=(0.6, 1.5, 2.0),  # 夹爪初始位置（与你的目标格式一致）
#     #     rot=(1, 0, 0, 0),  # 如需自定义初始姿态，取消注释（四元数）
#     #     joint_pos={
#     #         # 所有夹爪关节初始设为 0.0（完全张开状态，避免初始闭合）
#     #         "finger_joint": 0.0,                          # 夹爪主驱动关节（核心开合关节）  1
#     #         ".*_inner_finger_joint": 0.0,                 # 内指关节（联动张开）            2
#     #         # ".*_inner_finger_pad_joint": 0.0,             # 内指垫关节（适配物体轮廓）   
#     #         # ".*_outer_finger_joint": 0.0,                 # 外指关节（联动张开）         1
#     #         "right_outer_knuckle_joint": 0.0,             # 右侧外指关节（补充联动）        2
#     #         ".*_inner_knuckle_joint":0.0,
#     #     },
#     init_state=ArticulationCfg.InitialStateCfg(
#         pos=(0.6, 1.5, 2.0),  # 夹爪初始位置（与你的目标格式一致）
#         rot=(0, 0, 1, 0),  # 如需自定义初始姿态，取消注释（四元数）
#         joint_pos={
#             # 所有夹爪关节初始设为 0.0（完全张开状态，避免初始闭合）
#             "finger_joint": 0.8,                          # 夹爪主驱动关节（核心开合关节）  1
#             "right_inner_finger_joint": 0.0,                 # 内指关节（联动张开）            1
#             # ".*_inner_finger_pad_joint": 0.0,             # 内指垫关节（适配物体轮廓）   
#             ".*_outer_finger_joint": 0.0,                 # 外指关节（联动张开）      1   
#             ".*_outer_knuckle_joint": 0.0,             # 右侧外指关节（补充联动）        2
#             ".*_inner_knuckle_joint":-0.8,             # 1
#         },
#     ),
    
#     actuators={
#         # 主驱动执行器（控制核心开合关节，决定夹爪闭合力度和速度）
#         "gripper_drive": ImplicitActuatorCfg(
#             joint_names_expr=["finger_joint","right_inner_knuckle_joint"],  # 精准匹配主驱动关节（避免误控其他关节）
#             effort_limit_sim=20,                  # 最大输出力（10N，符合 Robotiq 2F-140 真实夹持力）
#             velocity_limit_sim=20,                 # 最大开合速度（1 rad/s，避免夹爪动作过快）
#             stiffness=11.25,                    # 关节刚度（11.25 N·m/rad，兼顾夹持稳定性与灵活性）
#             damping=0.1,                        # 关节阻尼（0.1 N·m·s/rad，抑制闭合震荡）
#             friction=0.8,# 关节摩擦（模拟真实机械阻力）
#         ),
#         # 内指联动执行器（辅助内指关节同步运动，适配物体形状）
#         # "gripper_finger": ImplicitActuatorCfg(
#         #     joint_names_expr=[".*_inner_finger_joint", ".*_inner_knuckle_joint"],  # 匹配所有内指关节
#         #     effort_limit_sim=10,  # 辅助关节出力（1N，仅提供联动支撑）
#         #     velocity_limit_sim=20.0,  # 辅助关节速度（1 rad/s，与主关节同步）
#         #     stiffness=0.2,  # 低刚度（0.2 N·m/rad，避免影响主关节控制）
#         #     damping=0.001,  # 低阻尼（0.001 N·m·s/rad，减少联动阻力）
#         #     friction=0.5,
#         #     armature=0.0,
#         # ),
#         "gripper_finger": ImplicitActuatorCfg(
#             joint_names_expr=[".*_inner_finger_joint"],  # 匹配所有内指关节
#             effort_limit_sim=10,  # 辅助关节出力（1N，仅提供联动支撑）
#             velocity_limit_sim=20.0,  # 辅助关节速度（1 rad/s，与主关节同步）
#             stiffness=0.2,  # 低刚度（0.2 N·m/rad，避免影响主关节控制）
#             damping=0.001,  # 低阻尼（0.001 N·m·s/rad，减少联动阻力）
#             friction=0.5,
#             armature=0.0,
#         ),
#         # 被动关节执行器（无主动控制，仅通过机械结构联动，设为低阻特性）
#         "gripper_passive": ImplicitActuatorCfg(
#             # joint_names_expr=[".*_inner_finger_pad_joint", ".*_outer_finger_joint", "right_outer_knuckle_joint"],
#             # joint_names_expr=[ "right_outer_knuckle_joint"],
#             joint_names_expr=[ ".*_outer_knuckle_joint"],
#             effort_limit_sim=10,  # 被动关节出力限制（1N，防止关节过度受力）
#             velocity_limit_sim=20.0,  # 被动关节速度限制（1 rad/s）
#             stiffness=0,  # 刚度为0（完全被动，不主动产生力）
#             damping=0.0,  # 阻尼为0（无额外阻力）
#             friction=0.5,
#             armature=0.0,
#         ),        
#     },
#     soft_joint_pos_limit_factor=1.0,  # 关节限位因子（1.0 表示使用 USD 模型定义的最大限位）
# )





# Grasp_HAND_CFG2 = ArticulationCfg(
#     spawn=sim_utils.UsdFileCfg(
#         # 优先使用 Isaac 内置独立夹爪模型（无需依赖机械臂，直接加载夹爪本体）
#         usd_path="/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/gripper_3fingers_v2.usd",
#         # 若内置模型不可用，替换为你的自定义 USD 路径（取消下方注释）
#         # usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd",
        
#         activate_contact_sensors=True,  # 激活接触传感器（夹爪抓取需检测与物体接触）
        
#         rigid_props=sim_utils.RigidBodyPropertiesCfg(
#             disable_gravity=True,          # 禁用重力（避免夹爪无支撑时坠落，聚焦抓取逻辑）
#             kinematic_enabled=False,
#             retain_accelerations=False,     # 保留加速度（提升动态响应精度）
#             enable_gyroscopic_forces=False, # 启用陀螺力（增强运动稳定性）
            
#             angular_damping=0.01,          # 角阻尼（抑制震荡）
#             max_linear_velocity=0.0,    # 最大线速度（适配快速抓取）
#             max_angular_velocity=0.0,  # 最大角速度（约 366.5 °/s，匹配夹爪真实速度）
#             max_depenetration_velocity=20.0,  # 碰撞分离速度（防止穿透）
#             max_contact_impulse=1e32,      # 最大接触冲量（避免抓取时夹爪"弹开"）
            
#         ),
#         # visible=False,  # 如需隐藏夹爪可视化，取消注释
#         articulation_props=sim_utils.ArticulationRootPropertiesCfg(
#             enabled_self_collisions=True,  # 启用自身碰撞（防止手指闭合时互相穿透）
#             solver_position_iteration_count=8,  # 位置求解器迭代次数（平衡精度与速度）
#             solver_velocity_iteration_count=2,  # 速度求解器迭代次数（优先保证位置精度）
#             sleep_threshold=0.005,         # 休眠阈值（静止时休眠，降低开销）
#             stabilization_threshold=0.0005,  # 稳定阈值（提升静态稳定性）
#             fix_root_link=True,
#         ),
#         # joint_drive_props=sim_utils.JointDrivePropertiesCfg(drive_type="force"),
#         # physics_material=sim_utils.RigidBodyMaterialCfg(
#         #     static_friction=0.9,
#         #     dynamic_friction=0.7
#         # ),
#         collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.005, rest_offset=0.0),  # 如需自定义碰撞参数，取消注释
#     ),
#     init_state=ArticulationCfg.InitialStateCfg(
#         pos=(-0.6, 1.5, 2.0),  # 夹爪初始位置（与你的目标格式一致）
#         rot=(1, 0, 0, 0),  # 如需自定义初始姿态，取消注释（四元数）
#         joint_pos={
#             # 所有夹爪关节初始设为 0.0（完全张开状态，避免初始闭合）
#             "finger_joint": 0.9,                          # 夹爪主驱动关节（核心开合关节）  1
#             ".*_inner_finger_joint": 0.0,                 # 内指关节（联动张开）            2
#             # ".*_inner_finger_pad_joint": 0.0,             # 内指垫关节（适配物体轮廓）   
#             # ".*_outer_finger_joint": 0.0,                 # 外指关节（联动张开）         1
#             "right_outer_knuckle_joint": 0.0,             # 右侧外指关节（补充联动）        2
#             ".*_inner_knuckle_joint":-0.9,
#         },
#     # init_state=ArticulationCfg.InitialStateCfg(
#     #     pos=(0.6, 1.5, 2.0),  # 夹爪初始位置（与你的目标格式一致）
#     #     rot=(1, 0, 0, 0),  # 如需自定义初始姿态，取消注释（四元数）
#     #     joint_pos={
#     #         # 所有夹爪关节初始设为 0.0（完全张开状态，避免初始闭合）
#     #         "finger_joint": 0.0,                          # 夹爪主驱动关节（核心开合关节）  1
#     #         "right_inner_finger_joint": 0.0,                 # 内指关节（联动张开）            1
#     #         # ".*_inner_finger_pad_joint": 0.0,             # 内指垫关节（适配物体轮廓）   
#     #         # ".*_outer_finger_joint": 0.0,                 # 外指关节（联动张开）         
#     #         ".*_outer_knuckle_joint": 0.0,             # 右侧外指关节（补充联动）        2
#     #         ".*_inner_knuckle_joint":0.0,             # 2
#     #     },
#     ),
    
#     actuators={
#         # 主驱动执行器（控制核心开合关节，决定夹爪闭合力度和速度）
#         "gripper_drive": ImplicitActuatorCfg(
#             joint_names_expr=["finger_joint"],  # 精准匹配主驱动关节（避免误控其他关节）
#             effort_limit_sim=20,                  # 最大输出力（10N，符合 Robotiq 2F-140 真实夹持力）
#             velocity_limit_sim=20,                 # 最大开合速度（1 rad/s，避免夹爪动作过快）
#             stiffness=11.25,                    # 关节刚度（11.25 N·m/rad，兼顾夹持稳定性与灵活性）
#             damping=0.1,                        # 关节阻尼（0.1 N·m·s/rad，抑制闭合震荡）
#             friction=0.8,# 关节摩擦（模拟真实机械阻力）
#         ),
#         # 内指联动执行器（辅助内指关节同步运动，适配物体形状）
#         "gripper_finger": ImplicitActuatorCfg(
#             joint_names_expr=[".*_inner_finger_joint", ".*_inner_knuckle_joint"],  # 匹配所有内指关节
#             effort_limit_sim=10,  # 辅助关节出力（1N，仅提供联动支撑）
#             velocity_limit_sim=20.0,  # 辅助关节速度（1 rad/s，与主关节同步）
#             stiffness=0.2,  # 低刚度（0.2 N·m/rad，避免影响主关节控制）
#             damping=0.001,  # 低阻尼（0.001 N·m·s/rad，减少联动阻力）
#             friction=0.5,
#             armature=0.0,
#         ),
#         # 被动关节执行器（无主动控制，仅通过机械结构联动，设为低阻特性）
#         "gripper_passive": ImplicitActuatorCfg(
#             # joint_names_expr=[".*_inner_finger_pad_joint", ".*_outer_finger_joint", "right_outer_knuckle_joint"],
#             # joint_names_expr=[ "right_outer_knuckle_joint"],
#             joint_names_expr=[ ".*_outer_knuckle_joint"],
#             effort_limit_sim=10,  # 被动关节出力限制（1N，防止关节过度受力）
#             velocity_limit_sim=20.0,  # 被动关节速度限制（1 rad/s）
#             stiffness=0,  # 刚度为0（完全被动，不主动产生力）
#             damping=0.0,  # 阻尼为0（无额外阻力）
#             friction=0.5,
#             armature=0.0,
#         ),        
#     },
#     soft_joint_pos_limit_factor=1.0,  # 关节限位因子（1.0 表示使用 USD 模型定义的最大限位）
# )

Xin_witn_gripper = ArticulationCfg(
    prim_path="/xin_with_gripper",
    spawn=sim_utils.UsdFileCfg(
        # usd_path="/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/shiyan.usd",
        usd_path="/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/axis_7_yun_3fingers_v3.usd",
        # usd_path="/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/axis_7_yun_3fingers.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=20.0,
            max_angular_velocity=20.0,
            max_depenetration_velocity=20.0,
            # enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,  # 4
            solver_velocity_iteration_count=2,  # 0
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={
            "joint_1": math.radians(0.0),             # 132.0°
            "joint_2": math.radians(0.0),           # -8.9°
            "joint_3": math.radians(0.0),                   # -86.3°
            "joint_4": math.radians(0.0),                # -104.0°
            "joint_5": math.radians(0.0),                 # -1.0°
            "joint_6": math.radians(-8.0),                  # 33.0°
            "joint_7": math.radians(0.0),                  # 33.0°
            "finger_joint": -0.8,        # 夹爪控制关节
            "right_inner_knuckle_joint": 0.8,  # 26.0°
        }
    ),
    actuators={
        "arm_actuator1": ImplicitActuatorCfg(
            joint_names_expr=[
                "joint_1",
                "joint_2",
                "joint_3",
                "joint_4",
                # "joint_5",
                # "joint_6",
                "joint_7",
            ],
            velocity_limit_sim=1,  # 0.5,
            effort_limit_sim=300,  # 300
            stiffness=800,        # 400
            # damping=50.0,           # 80
            damping=100.0,           # 80
        ),
        "arm_actuator2": ImplicitActuatorCfg(
            joint_names_expr=[
                # "joint_1",
                # "joint_2",
                # "joint_3",
                # "joint_4",
                "joint_5",
                "joint_6",
                # "joint_7",
            ],
            velocity_limit_sim=0.5,  # 0.5,
            effort_limit_sim=300,  # 300
            stiffness=400,        # 400
            # damping=50.0,           # 80
            damping=50.0,           # 80
        ),
        
        
        # 主驱动执行器（控制核心开合关节，决定夹爪闭合力度和速度）
        "gripper_drive": ImplicitActuatorCfg(
            joint_names_expr=["finger_joint","right_inner_knuckle_joint"],  # 精准匹配主驱动关节（避免误控其他关节）
            effort_limit_sim=20,                  # 最大输出力（10N，符合 Robotiq 2F-140 真实夹持力）
            velocity_limit_sim=20,                 # 最大开合速度（1 rad/s，避免夹爪动作过快）
            stiffness=11.25,                    # 关节刚度（11.25 N·m/rad，兼顾夹持稳定性与灵活性）
            damping=0.1,                        # 关节阻尼（0.1 N·m·s/rad，抑制闭合震荡）
            friction=0.8,# 关节摩擦（模拟真实机械阻力）
        ),

        "gripper_finger": ImplicitActuatorCfg(
            joint_names_expr=[".*_inner_finger_joint"],  # 匹配所有内指关节
            effort_limit_sim=10,  # 辅助关节出力（1N，仅提供联动支撑）
            velocity_limit_sim=20.0,  # 辅助关节速度（1 rad/s，与主关节同步）
            stiffness=0.2,  # 低刚度（0.2 N·m/rad，避免影响主关节控制）
            damping=0.001,  # 低阻尼（0.001 N·m·s/rad，减少联动阻力）
            friction=0.5,
            armature=0.0,
        ),
        # 被动关节执行器（无主动控制，仅通过机械结构联动，设为低阻特性）
        "gripper_passive": ImplicitActuatorCfg(
            # joint_names_expr=[".*_inner_finger_pad_joint", ".*_outer_finger_joint", "right_outer_knuckle_joint"],
            # joint_names_expr=[ "right_outer_knuckle_joint"],
            joint_names_expr=[ ".*_outer_knuckle_joint"],
            effort_limit_sim=10,  # 被动关节出力限制（1N，防止关节过度受力）
            velocity_limit_sim=20.0,  # 被动关节速度限制（1 rad/s）
            stiffness=0,  # 刚度为0（完全被动，不主动产生力）
            damping=0.0,  # 阻尼为0（无额外阻力）
            friction=0.5,
            armature=0.0,
        ),     
    },
    soft_joint_pos_limit_factor=1.0,
)








import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import subtract_frame_transforms





from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG, UR10_CFG  # isort:skip
class NewRobotsSceneCfg(InteractiveSceneCfg):
    """Designs the scene."""

    # Ground-plane
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    # robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    robot: ArticulationCfg = Xin_witn_gripper.replace(prim_path="{ENV_REGEX_NS}/Robot")
    
    # grasp2: ArticulationCfg = Grasp_HAND_CFG2.replace(prim_path="{ENV_REGEX_NS}/Robot2")

    # object = RigidObjectCfg(
    #     prim_path="{ENV_REGEX_NS}/Base",  # 物体在USD中的路径，带环境命名空间（并行环境中每个环境的物体路径唯一）
    #     debug_vis=False,  # 关闭调试可视化（如碰撞框等）
    #     init_state=RigidObjectCfg.InitialStateCfg(
    #         pos=[0.5, 0.0, 0.25]   # 物体初始位置[x,y,z]，这里设置在桌子上方（0.02高度）
    #     ),
    #     spawn=sim_utils.CuboidCfg(  # 生成配置，使用USD文件加载物体模型
    #         size=(0.1, 2.0, 0.5),  # 模型缩放比例（x,y,z方向均缩放为0.6倍）
    #         rigid_props=RigidBodyPropertiesCfg(  # 刚体物理属性配置
    #             solver_position_iteration_count=16,  # 位置求解器迭代次数（影响物理精度，越高越精确但计算量大）
    #             solver_velocity_iteration_count=1,  # 速度求解器迭代次数
    #             max_angular_velocity=0,  # 最大角速度限制
    #             max_linear_velocity=10,  # 最大线速度限制
    #             max_depenetration_velocity=1.0,  # 最大分离速度（避免穿透时的剧烈运动）
    #             disable_gravity=False,  # 不关闭重力（物体受重力影响）
    #         ),
    #         mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
    #         collision_props=sim_utils.CollisionPropertiesCfg(
    #             collision_enabled=True,
    #             contact_offset=0.005,
    #             ),
    #         visual_material=sim_utils.PreviewSurfaceCfg(
    #             diffuse_color=(0.6,0.7,0.4),  # 随意给个颜色
    #         ),
    #     ),
    # )
    


     

def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    sim_dt = sim.get_physics_dt()
    sim_time = 0.0
    count = 0

    close_pos = 0.9
    open_pos = 0.0
    # close_jia = torch.tensor([[close_pos, -close_pos]],            # (1, 2)  单环境、单关节
    #                             dtype=torch.float32,
    #                             device=scene.device)
    close_jia = torch.tensor([[close_pos, -close_pos]],            # (1, 2)  单环境、单关节
                                dtype=torch.float32,
                                device=scene.device)
    # close_jia = torch.tensor([[ -close_pos]],            # (1, 2)  单环境、单关节
    #                             dtype=torch.float32,
    #                             device=scene.device)
    close_sudu = torch.tensor([[0.0]],            # (1, 2)  单环境、单关节
                            dtype=torch.float32,
                            device=scene.device)
    open_jia = torch.tensor([[open_pos, open_pos, open_pos, open_pos]],            # (1, 2)  单环境、单关节
                                dtype=torch.float32,
                                device=scene.device)
    robot = scene["robot"]

    # object = scene["object"]
    joint_ids, joint_names = robot.find_joints(["finger_joint", "right_inner_knuckle_joint"])

    close_joint = torch.tensor([[-0.8, 0.8]],            # (1, 2)  单环境、单关节
                                dtype=torch.float32, device=scene.device)
    
    open_joint = torch.tensor([[0.8, -0.8]],            # (1, 2)  单环境、单关节
                                dtype=torch.float32, device=scene.device)    
    # ik控制
    diff_ik_cfg = DifferentialIKControllerCfg(  # 差分IK控制器配置
        command_type="pose",  # 命令类型：姿态
        use_relative_mode=False,  # 使用绝对模式（非相对模式）
        ik_method="dls",  # IK方法：阻尼最小二乘法
    )
    diff_ik_controller = DifferentialIKController(  # 创建差分IK控制器实例
        diff_ik_cfg,  # 控制器配置
        num_envs=args_cli.num_envs,  # 环境数量
        device=scene.device  # 设备（CPU/GPU）
    )
    
    # Markers
    frame_marker_cfg = FRAME_MARKER_CFG.copy()
    frame_marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
    ee_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_current"))
    goal_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_goal"))
    
    
    ee_goals = torch.tensor([[0.2, 0.0, 0.5, 0.83, 0, 0.5, 0],[0.4, 0.01, 0.3, 0,0,1,0],[-0.4, 0.01, 0.3, 0,0,1,0]], dtype=torch.float32, device=scene.device)
    # ee_goals2 = torch.tensor([[0.4, 0.01, 0.2, 1,0,0,0]], dtype=torch.float32, device=scene.device)
    # ee_goals3 = torch.tensor([[-0.4, 0.1, 0.2, 1,0,0,0]], dtype=torch.float32, device=scene.device)    
    # Specify robot-specific parameters
    '''
    这里修改读取的机械臂的关节名字还有夹爪名字
    '''
    # robot_entity_cfg = SceneEntityCfg("robot", joint_names=["joint_[1-7]"], body_names=["grasp_frame"])
    robot_entity_cfg = SceneEntityCfg("robot", joint_names=["joint_[1-7]"], body_names=["link_7"])
    
    
    # Resolving the scene entities
    robot_entity_cfg.resolve(scene)
    # Obtain the frame index of the end-effector
    # For a fixed base robot, the frame index is one less than the body index. This is because
    # the root body is not included in the returned Jacobians.
    if robot.is_fixed_base:
        ee_jacobi_idx = robot_entity_cfg.body_ids[0] - 1
    else:
        ee_jacobi_idx = robot_entity_cfg.body_ids[0]


    ik_commands = ee_goals[0].unsqueeze(0)
    
    # diff_ik_controller.set_command(ik_commands)   

    # diff_ik_controller.reset()
    while simulation_app.is_running():
        print(f"关节限位是{robot.data.soft_joint_pos_limits}")
        print(f"关节是{robot.data.joint_pos}")
        if count%200==0 and count<=400:
            ik_commands = ee_goals[count//200].unsqueeze(0)
        # print(f"索引是{ee_jacobi_idx}!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        # print(f"{robot.body_names}")
        diff_ik_controller.set_command(ik_commands)   
        indices, names = robot.find_bodies("grasp_frame")
        # print(f"名字{names}，序号{indices}")
        pos = robot.data.body_link_pos_w
        gripper_pos = pos[:, indices].squeeze(1)
        # print(f"gripper_pos是{gripper_pos.squeeze(1)}")
        # if count==0 or count%10==0:
        #     print(f"{gripper_pos}")
            # print(f"距离是{torch.norm(gripper_pos-object.data.root_pos_w, dim=-1)}")
        # ---- 6.3 差分 IK 计算 ---- #
        # obtain quantities from simulation
        jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, robot_entity_cfg.joint_ids]
        # print(f"jacobian是{jacobian}")
        ee_pose_w = robot.data.body_pose_w[:, robot_entity_cfg.body_ids[0]]
        root_pose_w = robot.data.root_pose_w
        joint_pos = robot.data.joint_pos[:, robot_entity_cfg.joint_ids]
        # compute frame in root frame
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
        )
        # print(f"root_pose_w是{root_pose_w}")
        # print(f"ee_pose_w{ee_pose_w}")
        # compute the joint commands
        joint_pos_des = diff_ik_controller.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos) 
        # print(f"角度是{joint_pos_des}")
        robot.set_joint_position_target(joint_pos_des, joint_ids=robot_entity_cfg.joint_ids)
        
        scene.write_data_to_sim()
        sim.step()
        sim_time += sim_dt
        count += 1
        scene.update(sim_dt)
        # obtain quantities from simulation
        ee_pose_w = robot.data.body_state_w[:, robot_entity_cfg.body_ids[0], 0:7]
        # update marker positions
        ee_marker.visualize(ee_pose_w[:, 0:3], ee_pose_w[:, 3:7])
        goal_marker.visualize(ik_commands[:, 0:3] + scene.env_origins, ik_commands[:, 3:7])

        robot.set_joint_position_target(close_joint, joint_ids=joint_ids)

        if count>200:
            robot.set_joint_position_target(open_joint, joint_ids=joint_ids)

def main():
    """Main function."""
    # Initialize the simulation context
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device, dt=1.0/60.0)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view([3.5, 0.0, 3.2], [0.0, 0.0, 0.5])
    # Design scene
    scene_cfg = NewRobotsSceneCfg(args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    # Play the simulator
    sim.reset()
    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    run_simulator(sim, scene)


if __name__ == "__main__":
    main()
    simulation_app.close()
