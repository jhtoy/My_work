import math
from isaaclab.utils import configclass
import ur5_isaaclab.tasks.manager_based.reach.mdp as mdp
from ur5_isaaclab.tasks.manager_based.reach.reach_env_cfg_ur5 import ReachEnvCfg
from ur5_isaaclab.robots.ur5_cfg import UR5_CFG


@configclass
class UR5ReachEnvCfg(ReachEnvCfg):

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # switch robot to UR5
        self.scene.robot = UR5_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # override events
        self.events.reset_robot_joints.params["position_range"] = (0.75, 1.25)
        # override rewards
        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = ["gripper_link"]
        self.rewards.end_effector_position_tracking_fine_grained.params["asset_cfg"].body_names = ["gripper_link"]
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = ["gripper_link"]

        # override actions
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"], scale=0.1, use_default_offset=True
        )

        # override command generator body
        # end-effector is along x-direction
        self.commands.ee_pose.body_name = "gripper_link"
        self.commands.ee_pose.ranges.pitch = (math.pi / 2, math.pi / 2)

from isaaclab.sensors import CameraSensor, CameraCfg 
import isaaclab.sim as sim_utils
@configclass
class UR5ReachEnvCfg_PLAY(UR5ReachEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 2
        self.scene.env_spacing = 2.5
        self.scene.camera = CameraCfg(
            cls=CameraSensor,
            prim_path="{ENV_REGEX_NS}/Robot/base/front_cam",  # 相机安装位置
            update_period=0.1,         # 更新周期0.1秒（10Hz）
            height=480, width=640,     # 图像分辨率640x480
            data_types=["rgb", "distance_to_image_plane"],  # 采集RGB和深度数据
            spawn=sim_utils.PinholeCameraCfg(  # 针孔相机模型参数
                focal_length=24.0,        # 焦距（毫米）
                focus_distance=400.0,      # 对焦距离（单位米）
                horizontal_aperture=20.955,# 水平孔径（毫米）
                clipping_range=(0.1, 1.0e5)# 可视范围（0.1m~100km）
            ),
            offset=CameraCfg.OffsetCfg(   # 安装位姿偏移
                pos=(0.510, 0.0, 0.015),   # 位置偏移（X,Y,Z）米
                rot=(0.5, -0.5, 0.5, -0.5), # 四元数旋转（ROS坐标系约定）
                convention="ros"           # 使用ROS坐标系规范
            )
        )

        # disable randomization for play
        self.observations.policy.enable_corruption = False
        self.episode_length_s = 30
    