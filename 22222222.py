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

        
        
Grasp_HAND_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        # 优先使用 Isaac 内置独立夹爪模型（无需依赖机械臂，直接加载夹爪本体）
        usd_path="/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/wupengzhuang.usd",
        # 若内置模型不可用，替换为你的自定义 USD 路径（取消下方注释）
        # usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd",
        
        activate_contact_sensors=True,  # 激活接触传感器（夹爪抓取需检测与物体接触）
        
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,          # 禁用重力（避免夹爪无支撑时坠落，聚焦抓取逻辑）
            kinematic_enabled=False,
            retain_accelerations=False,     # 保留加速度（提升动态响应精度）
            enable_gyroscopic_forces=False, # 启用陀螺力（增强运动稳定性）
            
            angular_damping=0.01,          # 角阻尼（抑制震荡）
            max_linear_velocity=0.0,    # 最大线速度（适配快速抓取）
            max_angular_velocity=0.0,  # 最大角速度（约 366.5 °/s，匹配夹爪真实速度）
            max_depenetration_velocity=20.0,  # 碰撞分离速度（防止穿透）
            max_contact_impulse=1e32,      # 最大接触冲量（避免抓取时夹爪"弹开"）
            
        ),
        # visible=False,  # 如需隐藏夹爪可视化，取消注释
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,  # 启用自身碰撞（防止手指闭合时互相穿透）
            solver_position_iteration_count=8,  # 位置求解器迭代次数（平衡精度与速度）
            solver_velocity_iteration_count=2,  # 速度求解器迭代次数（优先保证位置精度）
            sleep_threshold=0.005,         # 休眠阈值（静止时休眠，降低开销）
            stabilization_threshold=0.0005,  # 稳定阈值（提升静态稳定性）
            fix_root_link=True,
        ),
        # joint_drive_props=sim_utils.JointDrivePropertiesCfg(drive_type="force"),
        # physics_material=sim_utils.RigidBodyMaterialCfg(
        #     static_friction=0.9,
        #     dynamic_friction=0.7
        # ),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.005, rest_offset=0.0),  # 如需自定义碰撞参数，取消注释
    ),

    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.6, 1.5, 2.0),  # 夹爪初始位置（与你的目标格式一致）
        rot=(0, 0, 1, 0),  # 如需自定义初始姿态，取消注释（四元数）
        joint_pos={
            # 所有夹爪关节初始设为 0.0（完全张开状态，避免初始闭合）
            "finger_joint": 0.6,                          # 夹爪主驱动关节（核心开合关节）  1
            # "finger_joint": 0.0,
            "right_inner_finger_joint": 0.0,                 # 内指关节（联动张开）            1
            # ".*_inner_finger_pad_joint": 0.0,             # 内指垫关节（适配物体轮廓）   
            ".*_outer_finger_joint": 0.0,                 # 外指关节（联动张开）      1   
            ".*_outer_knuckle_joint": 0.0,             # 右侧外指关节（补充联动）        2
            ".*_inner_knuckle_joint":-0.6,             # 1
            # ".*_inner_knuckle_joint":0.0,
        },
    ),
    
    actuators={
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
    soft_joint_pos_limit_factor=1.0,  # 关节限位因子（1.0 表示使用 USD 模型定义的最大限位）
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
    
    
    

    
    robot: ArticulationCfg = Grasp_HAND_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    


     

def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    sim_dt = sim.get_physics_dt()
    sim_time = 0.0
    count = 0

    close_pos = 1.0
    open_pos = 0.0
    # close_jia = torch.tensor([[close_pos, -close_pos]],            # (1, 2)  单环境、单关节
    #                             dtype=torch.float32,
    #                             device=scene.device)
    close_jia = torch.tensor([[close_pos, close_pos]],            # (1, 2)  单环境、单关节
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


    # joint_ids, joint_names = robot.find_joints(["finger_joint", "right_inner_knuckle_joint"])

    close_joint = torch.tensor([[-0.9, 0.9]],            # (1, 2)  单环境、单关节
                                dtype=torch.float32, device=scene.device)
    
    

    # diff_ik_controller.reset()
    while simulation_app.is_running():
     
        
        scene.write_data_to_sim()
        sim.step()
        sim_time += sim_dt
        count += 1
        scene.update(sim_dt)
 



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
