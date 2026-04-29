# THis file is the overall configuration of the UR5 fined tuned for simulation
# You can have different configuration for different scenarios

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
import os
import math
# configuration
import math

import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

Xin_witn_gripper = ArticulationCfg(
    prim_path="/xin_with_gripper",
    spawn=sim_utils.UsdFileCfg(
        # usd_path="/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/shiyan.usd",
        usd_path="/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/axis_7_yun_3fingers_v3.usd",
        # usd_path="/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/axis_7_yun_3fingers.usd",
        
        activate_contact_sensors = True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=20.0,
            max_angular_velocity=20.0,
            max_depenetration_velocity=20.0,
            # enable_gyroscopic_forces=True,
            
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,  # 4
            solver_velocity_iteration_count=2,  # 0
        ),
        
        # collision_props=sim_utils.CollisionPropertiesCfg(
        #     collision_enabled=True,
        #     contact_offset=0.005,  # 增加接触偏移量
        #     rest_offset=0.0,
        #     collision_group="robot",
        # )
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={
            # "joint_1": 0.1332,             # 132.0°
            # "joint_2": -0.8713,           # -8.9°
            # "joint_3": -0.072,                   # -86.3°
            # "joint_4": 2.042,                # -104.0°
            # "joint_5": 0.1343,                 # -1.0°
            # "joint_6": 0,                  # 33.0°
            # "joint_7": -0.1759,                  # 33.0°
            "joint_1": 0.0,             # 132.0°
            "joint_2": -0.0,           # -8.9°
            "joint_3": -0.0,                   # -86.3°
            "joint_4": 0,                # -104.0°
            "joint_5": 0,                 # -1.0°
            "joint_6": 0,                  # 33.0°
            "joint_7": 0,                  # 33.0°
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
                "joint_5",
                "joint_6",
                "joint_7",
            ],
            velocity_limit_sim=5,  # 0.5,
            effort_limit_sim=200,  # 300
            stiffness=400,        # 400
            damping=50,           # 80
        ),
        "arm_actuator2": ImplicitActuatorCfg(
            joint_names_expr=[
                # "joint_1",
                # "joint_2",
                # "joint_3",
                "joint_4",
                # "joint_5",
                # "joint_6",
                # "joint_7",
            ],
            velocity_limit_sim=5,  # 0.5,
            effort_limit_sim=300,  # 300
            stiffness=400,        # 400
            damping=50.0,           # 80
            # damping=11.25,           # 80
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