# THis file is the overall configuration of the UR5 fined tuned for simulation
# You can have different configuration for different scenarios

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
import os
import math
# configuration
from ur5_isaaclab import package_root


# UR5_CFG = ArticulationCfg(
#     prim_path="/myrobot",
#     spawn=sim_utils.UsdFileCfg(
#         usd_path=os.path.join(package_root, "assets", "ur5.usdz"),
#         rigid_props=sim_utils.RigidBodyPropertiesCfg(
#             rigid_body_enabled=True,
#             max_linear_velocity=2.0,
#             max_angular_velocity=2.0,
#             max_depenetration_velocity=2.0,
#             enable_gyroscopic_forces=True,
#         ),
#         articulation_props=sim_utils.ArticulationRootPropertiesCfg(
#             enabled_self_collisions=True,
#             solver_position_iteration_count=8,  # 4
#             solver_velocity_iteration_count=2,  # 0
#         ),
#     ),
#     init_state=ArticulationCfg.InitialStateCfg(
#         pos=(0.0, 0.0, 0.0),
#         joint_pos={
#             "shoulder_pan_joint": math.radians(-7.0),             # 132.0°
#             "shoulder_lift_joint": math.radians(-85.0),           # -8.9°
#             "elbow_joint": math.radians(113.0),                   # -86.3°
#             "wrist_1_joint": math.radians(-117.0),                # -104.0°
#             "wrist_2_joint": math.radians(-90.0),                 # -1.0°
#             "wrist_3_joint": math.radians(-8.0),                  # 33.0°
#             "robotiq_85_left_knuckle_joint": math.radians(0.0),   # 26.0°
#             "robotiq_85_right_knuckle_joint": math.radians(0.0),  # 26.0°
#         }
#     ),
#     actuators={
#         "arm_actuator": ImplicitActuatorCfg(
#             joint_names_expr=[
#                 "shoulder_pan_joint",
#                 "shoulder_lift_joint",
#                 "elbow_joint",
#                 "wrist_1_joint",
#                 "wrist_2_joint",
#                 "wrist_3_joint",
#             ],
#             velocity_limit_sim=0.5,  # 0.5,
#             effort_limit_sim=300.0,  # 300
#             stiffness=2000.0,        # 2000
#             damping=100.0,           # 100
#         ),
#         "gripper_actuator": ImplicitActuatorCfg(
#             joint_names_expr=["robotiq_85_left_knuckle_joint", "robotiq_85_right_knuckle_joint"],
#             effort_limit_sim=0.6,    # 0.6
#             velocity_limit_sim=5.0,  # 5
#             stiffness=1000,          # 6oo
#             damping=100,             # 40
#         ),
#     }
# )


MY_ROBOT = ArticulationCfg(
    prim_path="/myrobot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"/workspace/curobo/src/curobo/content/assets/robot/yun/pt_6axis_real/pt_6axis_real.usd",
        # usd_path=f"/workspace/assets/YunDing/Robot/YUN/pt_6axis_v2.usd",
        activate_contact_sensors=False,
        
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=2.0,
            max_angular_velocity=2.0,
            max_depenetration_velocity=2.0,
            enable_gyroscopic_forces=True,
        ),
        # visible=False, 
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,  # 4
            solver_velocity_iteration_count=2,  # 0
        ),
        # collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0),
        # rot=(0.257551, 0.283045, 0.683330, -0.621782),
        joint_pos={"^(?!joint_1).*": 0.0, "joint_1": 0.28},
    ),
    actuators={
        "arm_actuator": ImplicitActuatorCfg(
            joint_names_expr=[
                "joint_1",
                "joint_2",
                "joint_3",
                "joint_4",
                "joint_5",
                "joint_6",
            ],
            velocity_limit_sim=0.5,  # 0.5,
            effort_limit_sim=300.0,  # 300
            stiffness=2000.0,        # 2000
            damping=100.0,           # 100
        ),
    }
)