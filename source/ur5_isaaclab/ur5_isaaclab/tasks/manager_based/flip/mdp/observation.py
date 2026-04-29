from __future__ import annotations

import torch
from typing import TYPE_CHECKING
import numpy as np
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude, quat_mul, quat_from_matrix
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import CameraCfg, ContactSensorCfg
# import omni.replicator.core as rep
import isaaclab.utils.math as math_utils
from isaaclab.utils import convert_dict_to_backend
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import quat_from_euler_xyz, quat_from_matrix, combine_frame_transforms,quat_inv, quat_apply, quat_mul, normalize, subtract_frame_transforms
# from .get_pcd import get_pcd_by_name
import time

import open3d as o3d
import numpy as np
import cv2
import json

# 添加project路径
import sys
sys.path.append("/workspace/project/")
sys.path.append("/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/tasks/manager_based/grasp2/mdp")

import time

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




import cv2 as cv

# 目标姿态与实际姿态之间的误差
def goal_quat_diff(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str, make_quat_unique: bool
) -> torch.Tensor:
    """Goal orientation relative to the asset's root frame.

    The quaternion is represented as (w, x, y, z). The real part is always positive.
    """
    # extract useful elements
    asset: RigidObject = env.scene[asset_cfg.name]
    command_term: InHandReOrientationCommand = env.command_manager.get_term(command_name)

    # obtain the orientations
    goal_quat_w = command_term.command[:, 3:7]
    asset_quat_w = asset.data.root_quat_w

    # 计算姿态差， 从目标姿态到当前姿态的旋转误差。quat_conjugate表示旋转方向取反，quat_mul表示旋转方向叠加，就比如想计算 c=a-b，就必须计算 c=a+(-b)
    quat = math_utils.quat_mul(asset_quat_w, math_utils.quat_conjugate(goal_quat_w))
    # 处理四元数的 “双重表示” 特性，根据参数make_quat_unique决定是否将姿态差异的四元数转换为唯一表示形式
    return math_utils.quat_unique(quat) if make_quat_unique else quat


# 物体相对于机械臂的位姿
def object_to_robot(env:ManagerBasedRLEnv):
    robot = env.scene["robot"]
    object = env.scene["object"]
    object_to_robot_pos, object_to_robot_quat = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, object.data.root_pos_w, object.data.root_quat_w)
    object_to_robot_all = torch.cat([object_to_robot_pos, object_to_robot_quat],dim=-1)
    return object_to_robot_all


def gripper_to_robot(env:ManagerBasedRLEnv):
    robot=env.scene["robot"]
    indices, names = robot.find_bodies("grasp_frame")
    pos = robot.data.body_link_pose_w
    gripper_pos = pos[:, indices].squeeze(1)   
    pos_to_robot, quat_to_robot = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, gripper_pos[:,:3], gripper_pos[:,3:])
    return torch.cat([pos_to_robot, quat_to_robot], dim=-1)

def object_pos(env:ManagerBasedRLEnv):
    object = env.scene["object"]
    # print(f"物体的位置是{object.data.root_pos_w - env.scene.env_origins}")
    return object.data.root_pos_w - env.scene.env_origins