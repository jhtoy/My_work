# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
这个脚本演示了如何在仿真器中使用差分逆运动学控制器。

差分IK控制器可以配置为不同模式。它使用PhysX计算的雅可比矩阵。
这有助于并行化计算逆运动学。

.. code-block:: bash

    # 使用方法
    ./isaaclab.sh -p scripts/tutorials/05_controllers/run_diff_ik.py

"""

"""首先启动Isaac Sim仿真器。"""

import argparse  # 导入命令行参数解析模块

from isaaclab.app import AppLauncher  # 从IsaacLab导入应用启动器

# 添加argparse参数
parser = argparse.ArgumentParser(description="使用差分IK控制器的教程。")
parser.add_argument("--robot", type=str, default="franka_panda", help="机器人的名称。")
parser.add_argument("--num_envs", type=int, default=128, help="要生成的环境数量。")
# 添加AppLauncher命令行参数
AppLauncher.add_app_launcher_args(parser)
# 解析参数
args_cli = parser.parse_args()

# 启动Omniverse应用
app_launcher = AppLauncher(args_cli)  # 创建应用启动器实例
simulation_app = app_launcher.app  # 获取仿真应用实例

"""以下是其他所有代码。"""

import torch  # 导入PyTorch深度学习框架

import isaaclab.sim as sim_utils  # 导入IsaacLab仿真工具
from isaaclab.assets import AssetBaseCfg  # 导入资产基础配置类
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # 导入差分IK控制器及其配置
from isaaclab.managers import SceneEntityCfg  # 导入场景实体配置
from isaaclab.markers import VisualizationMarkers  # 导入可视化标记
from isaaclab.markers.config import FRAME_MARKER_CFG  # 导入帧标记配置
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # 导入交互场景类
from isaaclab.utils import configclass  # 导入配置类装饰器
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # 导入Isaac Nucleus目录路径
from isaaclab.utils.math import subtract_frame_transforms  # 导入坐标系变换减法函数

##
# 预定义配置
##
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG, UR10_CFG   # isort:skip 导入预定义的机器人配置




# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Franka Emika robots.

The following configurations are available:

* :obj:`FRANKA_PANDA_CFG`: Franka Emika Panda robot with Panda hand
* :obj:`FRANKA_PANDA_HIGH_PD_CFG`: Franka Emika Panda robot with Panda hand with stiffer PD control
* :obj:`FRANKA_ROBOTIQ_GRIPPER_CFG`: Franka robot with Robotiq_2f_85 gripper

Reference: https://github.com/frankaemika/franka_ros
"""


# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Configuration for the Universal Robots.

The following configuration parameters are available:

* :obj:`UR10_CFG`: The UR10 arm without a gripper.
* :obj:`UR10E_ROBOTIQ_GRIPPER_CFG`: The UR10E arm with Robotiq_2f_140 gripper.

Reference: https://github.com/ros-industrial/universal_robot
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

##
# Configuration
##

UR10_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/UniversalRobots/UR10/ur10_instanceable.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        activate_contact_sensors=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "shoulder_pan_joint": 0.0,
            "shoulder_lift_joint": -1.712,
            "elbow_joint": 1.712,
            "wrist_1_joint": 0.0,
            "wrist_2_joint": 0.0,
            "wrist_3_joint": 0.0,
        },
    ),
    actuators={
        "arm": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            effort_limit_sim=87.0,
            stiffness=800.0,
            damping=40.0,
        ),
    },
)

UR10e_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots/ur10e/ur10e.usd",
        # usd_path="/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/ur10e.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=1
        ),
        activate_contact_sensors=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # joint_pos={
        #     "shoulder_pan_joint": 3.141592653589793,
        #     "shoulder_lift_joint": -1.5707963267948966,
        #     "elbow_joint": 1.5707963267948966,
        #     "wrist_1_joint": -1.5707963267948966,
        #     "wrist_2_joint": -1.5707963267948966,
        #     "wrist_3_joint": 0.0,
        # },
        # pos=(0.0, 0.0, 0.0),
        # rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={
            "shoulder_pan_joint": 0.0,
            "shoulder_lift_joint": -1.712,
            "elbow_joint": 1.712,
            "wrist_1_joint": 0.0,
            "wrist_2_joint": 0.0,
            "wrist_3_joint": 0.0,
        },
    ),
    actuators={
        # 'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'
        # "shoulder": ImplicitActuatorCfg(
        #     joint_names_expr=["shoulder_.*"],
        #     stiffness=1320.0,
        #     damping=72.6636085,
        #     friction=0.0,
        #     armature=0.0,
        # ),
        # "elbow": ImplicitActuatorCfg(
        #     joint_names_expr=["elbow_joint"],
        #     stiffness=600.0,
        #     damping=34.64101615,
        #     friction=0.0,
        #     armature=0.0,
        # ),
        # "wrist": ImplicitActuatorCfg(
        #     joint_names_expr=["wrist_.*"],
        #     stiffness=216.0,
        #     damping=29.39387691,
        #     friction=0.0,
        #     armature=0.0,
        # ),
        "arm": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            effort_limit_sim=87.0,
            stiffness=800.0,
            damping=40.0,
        )
    },
)

"""Configuration of UR-10 arm using implicit actuator models."""

UR10_LONG_SUCTION_CFG = UR10_CFG.copy()
UR10_LONG_SUCTION_CFG.spawn.usd_path = f"{ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots/ur10/ur10.usd"
UR10_LONG_SUCTION_CFG.spawn.variants = {"Gripper": "Long_Suction"}
UR10_LONG_SUCTION_CFG.spawn.rigid_props.disable_gravity = True
UR10_LONG_SUCTION_CFG.init_state.joint_pos = {
    "shoulder_pan_joint": 0.0,
    "shoulder_lift_joint": -1.5707,
    "elbow_joint": 1.5707,
    "wrist_1_joint": -1.5707,
    "wrist_2_joint": 1.5707,
    "wrist_3_joint": 0.0,
}

"""Configuration of UR10 arm with long suction gripper."""

UR10_SHORT_SUCTION_CFG = UR10_LONG_SUCTION_CFG.copy()
UR10_SHORT_SUCTION_CFG.spawn.variants = {"Gripper": "Short_Suction"}

"""Configuration of UR10 arm with short suction gripper."""

UR10e_ROBOTIQ_GRIPPER_CFG = UR10e_CFG.copy()
UR10e_ROBOTIQ_GRIPPER_CFG.spawn.variants = {"Gripper": "Robotiq_2f_140"}
UR10e_ROBOTIQ_GRIPPER_CFG.spawn.rigid_props.disable_gravity = True
UR10e_ROBOTIQ_GRIPPER_CFG.init_state.joint_pos["finger_joint"] = 0.0
UR10e_ROBOTIQ_GRIPPER_CFG.init_state.joint_pos[".*_inner_finger_joint"] = 0.0
UR10e_ROBOTIQ_GRIPPER_CFG.init_state.joint_pos[".*_inner_finger_pad_joint"] = 0.0
UR10e_ROBOTIQ_GRIPPER_CFG.init_state.joint_pos[".*_outer_.*_joint"] = 0.0
# the major actuator joint for gripper
UR10e_ROBOTIQ_GRIPPER_CFG.actuators["gripper_drive"] = ImplicitActuatorCfg(
    joint_names_expr=["finger_joint"],
    effort_limit_sim=10.0,
    velocity_limit_sim=1.0,
    stiffness=11.25,
    damping=0.1,
    friction=0.0,
    armature=0.0,
)
# the auxiliary actuator joint for gripper
UR10e_ROBOTIQ_GRIPPER_CFG.actuators["gripper_finger"] = ImplicitActuatorCfg(
    joint_names_expr=[".*_inner_finger_joint"],
    effort_limit_sim=1.0,
    velocity_limit_sim=1.0,
    stiffness=0.2,
    damping=0.001,
    friction=0.0,
    armature=0.0,
)
# the passive joints for gripper
UR10e_ROBOTIQ_GRIPPER_CFG.actuators["gripper_passive"] = ImplicitActuatorCfg(
    joint_names_expr=[".*_inner_finger_pad_joint", ".*_outer_finger_joint", "right_outer_knuckle_joint"],
    effort_limit_sim=1.0,
    velocity_limit_sim=1.0,
    stiffness=0.0,
    damping=0.0,
    friction=0.0,
    armature=0.0,
)

"""Configuration of UR-10E arm with Robotiq_2f_140 gripper."""













@configclass  # 使用配置类装饰器，自动生成配置类的__init__方法
class TableTopSceneCfg(InteractiveSceneCfg):  # 定义桌面场景配置类
    """用于笛卡尔-极点场景的配置。"""

    # 地面平面
    ground = AssetBaseCfg(  # 地面资产配置
        prim_path="/World/defaultGroundPlane",  # USD场景中的Prim路径
        spawn=sim_utils.GroundPlaneCfg(),  # 生成地面平面的配置
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),  # 初始状态（位置）
    )

    # 灯光
    dome_light = AssetBaseCfg(  # 穹顶灯光配置
        prim_path="/World/Light",  # 灯光Prim路径
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))  # 穹顶灯光配置：强度和颜色
    )

    # 底座/桌子
    table = AssetBaseCfg(  # 桌子资产配置
        prim_path="{ENV_REGEX_NS}/Table",  # 使用环境正则命名空间
        spawn=sim_utils.UsdFileCfg(  # USD文件配置
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/Stand/stand_instanceable.usd",  # USD文件路径
            scale=(2.0, 2.0, 2.0)  # 缩放比例
        ),
    )

    # 关节机器人
    if args_cli.robot == "franka_panda":  # 如果命令行参数指定franka_panda机器人
        robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # 替换机器人Prim路径
        # robot = FRANKA_ROBOTIQ_GRIPPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    elif args_cli.robot == "ur10":  # 如果命令行参数指定ur10机器人
        # robot = UR10e_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # 替换机器人Prim路径
        robot = UR10_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    else:
        raise ValueError(f"Robot {args_cli.robot} is not supported. Valid: franka_panda, ur10")  # 不支持其他机器人
    # robot = UR10_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # 替换机器人Prim路径

def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    """运行仿真循环。"""
    # 提取场景实体
    # 注意：这里只是为了代码可读性
    robot = scene["robot"]  # 从场景中获取机器人实体

    # 创建控制器
    diff_ik_cfg = DifferentialIKControllerCfg(  # 差分IK控制器配置
        command_type="pose",  # 命令类型：姿态
        use_relative_mode=False,  # 使用绝对模式（非相对模式）
        ik_method="dls"  # IK方法：阻尼最小二乘法
    )
    diff_ik_controller = DifferentialIKController(  # 创建差分IK控制器实例
        diff_ik_cfg,  # 控制器配置
        num_envs=scene.num_envs,  # 环境数量
        device=sim.device  # 设备（CPU/GPU）
    )

    # 标记
    frame_marker_cfg = FRAME_MARKER_CFG.copy()  # 复制帧标记配置
    frame_marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)  # 设置标记缩放比例
    ee_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_current"))  # 末端执行器当前位置标记
    goal_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_goal"))  # 末端执行器目标位置标记

    # 定义机械臂的目标姿态
    ee_goals = [  # 末端执行器目标姿态列表（位置XYZ + 四元数XYZW）
        [0.5, 0.5, 0.7, 0.707, 0, 0.707, 0],  # 第一个目标
        [0.5, -0.4, 0.6, 0.707, 0.707, 0.0, 0.0],  # 第二个目标
        [0.5, 0, 0.5, 0.0, 1.0, 0.0, 0.0],  # 第三个目标
    ]
    ee_goals = torch.tensor(ee_goals, device=sim.device)  # 转换为PyTorch张量
    # 跟踪当前目标
    current_goal_idx = 0  # 当前目标索引
    # 创建缓冲区存储动作
    ik_commands = torch.zeros(scene.num_envs, diff_ik_controller.action_dim, device=robot.device)  # 初始化IK命令缓冲区
    ik_commands[:] = ee_goals[current_goal_idx]  # 所有环境设置为第一个目标

    # 指定机器人特定参数
    if args_cli.robot == "franka_panda":  # Franka Panda机器人
        robot_entity_cfg = SceneEntityCfg(  # 场景实体配置
            "robot",  # 实体名称
            joint_names=["panda_joint.*"],  # 关节名称正则表达式
            body_names=["panda_hand"]  # 末端执行器体名称
        )
    elif args_cli.robot == "ur10":  # UR10机器人
        robot_entity_cfg = SceneEntityCfg(  # 场景实体配置
            "robot",  # 实体名称
            joint_names=[".*"],  # 所有关节
            # body_names=["ee_link"]  # 末端执行器体名称
            body_names=["wrist_3_link"]
        )
    else:
        raise ValueError(f"Robot {args_cli.robot} is not supported. Valid: franka_panda, ur10")  # 不支持其他机器人
    
    # 解析场景实体（将名称转换为ID）
    robot_entity_cfg.resolve(scene)  # 解析场景实体，获取关节ID和体ID
    
    # 获取末端执行器的帧索引
    # 对于固定基座机器人，帧索引比体索引少1。这是因为根体不包含在返回的雅可比矩阵中。
    if robot.is_fixed_base:  # 如果机器人是固定基座
        ee_jacobi_idx = robot_entity_cfg.body_ids[0] - 1  # 末端执行器雅可比索引
    else:
        ee_jacobi_idx = robot_entity_cfg.body_ids[0]  # 非固定基座机器人

    # 定义仿真步进
    sim_dt = sim.get_physics_dt()  # 获取物理时间步长
    count = 0  # 计数器
    # 仿真循环
    while simulation_app.is_running():  # 当仿真应用正在运行时
        # 重置
        if count % 150 == 0:  # 每150步重置一次
            # 重置时间
            count = 0
            # 重置关节状态
            joint_pos = robot.data.default_joint_pos.clone()  # 复制默认关节位置
            joint_vel = robot.data.default_joint_vel.clone()  # 复制默认关节速度
            robot.write_joint_state_to_sim(joint_pos, joint_vel)  # 将关节状态写入仿真
            robot.reset()  # 重置机器人
            # 重置动作
            ik_commands[:] = ee_goals[current_goal_idx]  # 设置新的目标姿态
            joint_pos_des = joint_pos[:, robot_entity_cfg.joint_ids].clone()  # 期望关节位置
            # 重置控制器
            diff_ik_controller.reset()  # 重置控制器内部状态
            diff_ik_controller.set_command(ik_commands)  # 设置控制器命令
            # 改变目标
            current_goal_idx = (current_goal_idx + 1) % len(ee_goals)  # 循环切换目标
        else:
            # 从仿真中获取量
            jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, robot_entity_cfg.joint_ids]  # 获取雅可比矩阵
            ee_pose_w = robot.data.body_pose_w[:, robot_entity_cfg.body_ids[0]]  # 获取末端执行器在世界坐标系中的姿态
            root_pose_w = robot.data.root_pose_w  # 获取根在世界坐标系中的姿态
            joint_pos = robot.data.joint_pos[:, robot_entity_cfg.joint_ids]  # 获取关节位置
            
            # 在根坐标系中计算帧
            ee_pos_b, ee_quat_b = subtract_frame_transforms(  # 计算末端执行器在基座坐标系中的姿态
                root_pose_w[:, 0:3],  # 基座位置
                root_pose_w[:, 3:7],  # 基座四元数
                ee_pose_w[:, 0:3],  # 末端执行器位置
                ee_pose_w[:, 3:7]  # 末端执行器四元数
            )
            # 计算关节命令
            joint_pos_des = diff_ik_controller.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)  # 使用差分IK计算关节位置

        # 应用动作
        robot.set_joint_position_target(joint_pos_des, joint_ids=robot_entity_cfg.joint_ids)  # 设置关节位置目标
        scene.write_data_to_sim()  # 将场景数据写入仿真
        # 执行步进
        sim.step()  # 仿真步进
        # 更新时间
        count += 1  # 计数器递增
        # 更新缓冲区
        scene.update(sim_dt)  # 更新场景数据

        # 从仿真中获取量
        ee_pose_w = robot.data.body_state_w[:, robot_entity_cfg.body_ids[0], 0:7]  # 获取末端执行器姿态
        # 更新标记位置
        ee_marker.visualize(ee_pose_w[:, 0:3], ee_pose_w[:, 3:7])  # 可视化当前末端执行器位置
        goal_marker.visualize(ik_commands[:, 0:3] + scene.env_origins, ik_commands[:, 3:7])  # 可视化目标位置


def main():
    """主函数。"""
    # 加载kit助手
    sim_cfg = sim_utils.SimulationCfg(dt=0.01, device=args_cli.device)  # 仿真配置：时间步长和设备
    sim = sim_utils.SimulationContext(sim_cfg)  # 创建仿真上下文
    # 设置主摄像机
    sim.set_camera_view([2.5, 2.5, 2.5], [0.0, 0.0, 0.0])  # 设置摄像机位置和目标
    # 设计场景
    scene_cfg = TableTopSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.0)  # 创建场景配置
    scene = InteractiveScene(scene_cfg)  # 创建交互场景
    # 播放仿真器
    sim.reset()  # 重置仿真
    # 现在准备好了！
    print("[INFO]: Setup complete...")  # 打印完成信息
    # 运行仿真器
    run_simulator(sim, scene)  # 运行仿真循环


if __name__ == "__main__":
    # 运行主函数
    main()
    # 关闭仿真应用
    simulation_app.close()