import math

import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR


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

        
FRANKA_PANDA_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/FrankaEmika/panda_instanceable.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=0
        ),
        # collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # joint_pos={
        #     "panda_joint1": 0.0,
        #     "panda_joint2": -0.569,
            
        #     "panda_joint3": 0.0,
        #     "panda_joint4": -2.810,
          
        #     "panda_joint5": 0.0,
        #     "panda_joint6": 3.037,
          
        #     "panda_joint7": 0.741,
        #     "panda_finger_joint.*": 0.04,
        # },
        pos=(0.6, 1.8, 0.0),
        # pos=(-0.6, 1.8, 0.0),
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

    ),
    actuators={
        "panda_shoulder": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[1-7]"],
            effort_limit_sim=87.0,
            # stiffness=800.0,
            # damping=4.0,
            stiffness=1e6,
            damping=1e6,
        ),
        # "panda_forearm": ImplicitActuatorCfg(
        #     joint_names_expr=["panda_joint[5-7]"],
        #     effort_limit_sim=12.0,
        #     stiffness=800.0,
        #     damping=4.0,
        # ),
        "panda_hand": ImplicitActuatorCfg(
            joint_names_expr=["panda_finger_joint.*"],
            effort_limit_sim=200.0,
            stiffness=2000,
            # damping=1e2,
            damping=10,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)











