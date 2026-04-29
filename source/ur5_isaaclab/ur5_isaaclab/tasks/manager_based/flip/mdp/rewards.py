# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING
import isaaclab.utils.math as math_utils
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude, quat_mul

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# 这是一个稀疏奖励，成功为1， 失败为0
def success_bonus(
    env: ManagerBasedRLEnv, command_name: str, object_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    """Bonus reward for successfully reaching the goal.

    The object is considered to have reached the goal when the object orientation is within the threshold.
    The reward is 1.0 if the object has reached the goal, otherwise 0.0.

    Args:
        env: The environment object.
        command_name: The command term to be used for extracting the goal.
        object_cfg: The configuration for the scene entity. Default is "object".
    """
    # extract useful elements
    asset: RigidObject = env.scene[object_cfg.name]
    command_term: InHandReOrientationCommand = env.command_manager.get_term(command_name)

    # obtain the goal orientation
    goal_quat_w = command_term.command[:, 3:7]
    # obtain the threshold for the orientation error
    threshold = command_term.cfg.orientation_success_threshold
    # calculate the orientation error
    dtheta = math_utils.quat_error_magnitude(asset.data.root_quat_w, goal_quat_w)

    success_lift = torch.where(
        asset.data.root_pos_w[:, 2:3]>=0.45,
        1,
        0
    )

    # pos_all = robot.data.joint_pos
    # print()
    return dtheta <= threshold


def track_pos_l2(
    env: ManagerBasedRLEnv, command_name: str, object_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    """Reward for tracking the object position using the L2 norm.

    The reward is the distance between the object position and the goal position.

    Args:
        env: The environment object.
        command_term: The command term to be used for extracting the goal.
        object_cfg: The configuration for the scene entity. Default is "object".
    """
    # extract useful elements
    asset: RigidObject = env.scene[object_cfg.name]
    command_term: InHandReOrientationCommand = env.command_manager.get_term(command_name)

    # obtain the goal position
    goal_pos_e = command_term.command[:, 0:3]
    # obtain the object position in the environment frame
    object_pos_e = asset.data.root_pos_w - env.scene.env_origins

    return torch.norm(goal_pos_e - object_pos_e, p=2, dim=-1)


def track_orientation_inv_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    rot_eps: float = 1e-3,
) -> torch.Tensor:
    """Reward for tracking the object orientation using the inverse of the orientation error.

    The reward is the inverse of the orientation error between the object orientation and the goal orientation.

    Args:
        env: The environment object.
        command_name: The command term to be used for extracting the goal.
        object_cfg: The configuration for the scene entity. Default is "object".
        rot_eps: The threshold for the orientation error. Default is 1e-3.
    """
    # extract useful elements
    asset: RigidObject = env.scene[object_cfg.name]
    command_term: InHandReOrientationCommand = env.command_manager.get_term(command_name)

    # obtain the goal orientation
    goal_quat_w = command_term.command[:, 3:7]
    
    # quat_error_magnitude 函数负责计算两个姿态朝向误差
    dtheta = math_utils.quat_error_magnitude(asset.data.root_quat_w, goal_quat_w)

    robot = env.scene["robot"]
    indices, names = robot.find_bodies("grasp_frame")
    pos = robot.data.body_link_pos_w
    gripper_pos = pos[:, indices]
    dd = torch.norm(gripper_pos.squeeze(1)-asset.data.root_pos_w[:, :3], dim=-1) 
    
    # success_lift = torch.where(
    #     dd<0.12,
    #     1.0 / (dtheta + rot_eps),
    #     0
    # )   
    return 1.0 / (dtheta + rot_eps)

def object_fall(env:ManagerBasedRLEnv, object_cfg:SceneEntityCfg=SceneEntityCfg("object"), base_cfg:SceneEntityCfg=SceneEntityCfg("base")):
    object = env.scene[object_cfg.name]
    base = env.scene[base_cfg.name]
    height = torch.where(
        object.data.root_pos_w[:,2:3]-base.data.root_pos_w[:,2:3]<0,
        1,
        0
    )
    # print(height.squeeze(-1))
    return height.squeeze(-1)

def gripper_distance(env:ManagerBasedRLEnv):
    robot = env.scene["robot"]
    object = env.scene["object"]
    std = 0.8
    indices, names = robot.find_bodies("grasp_frame")
    # indices, names = robot.find_bodies("panda_hand")
    pos = robot.data.body_link_pos_w
    gripper_pos = pos[:, indices]
    # print(f"夹爪的位置是{gripper_pos}")
    # print(gripper_pos.squeeze(1))
    dd = torch.norm(gripper_pos.squeeze(1)-object.data.root_pos_w[:, :3], dim=-1)
    # print(f"物体的位置是{object.data.root_pos_w[:, :3]}")
    # print(f"距离是{dd}")
    distance_reward = 1 - torch.tanh(dd / std)
    # print(f"奖励是{distance_reward}")
    joint_pos_all = robot.data.joint_pos
    # joint_idsj, joint_names = robot.find_joints(["joint_1","joint_2","joint_3","joint_4","joint_5","joint_6","joint_7","finger_joint","right_inner_knuckle_joint"])
    # print(f"关节的期望角度是{robot.data.joint_pos_target[:, joint_idsj]}")
    # print(f"关节角度是{joint_pos_all[:,joint_idsj]}")
    # print(f"关节6软限位: {robot.data.soft_joint_pos_limits[:, joint_idsj[5]]}")
    # print(f"关节6硬限位: {robot.data.joint_pos_limits[:, joint_idsj[5]]}")
    # print(f"关节角度是{joint_pos_all[:,indices_j]}")
    return distance_reward


def object_is_lifted(
    env: ManagerBasedRLEnv, minimal_height: float, object_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    """Reward the agent for lifting the object above the minimal height."""
    object: RigidObject = env.scene[object_cfg.name]
    return torch.where(object.data.root_pos_w[:, 2] > minimal_height, 1.0, 0.0)


def gripper_object(env:ManagerBasedRLEnv):
    robot = env.scene["robot"]
    object = env.scene["object"]
    indices, names = robot.find_bodies("grasp_frame")
    pos = robot.data.body_link_pos_w
    gripper_pos = pos[:, indices]
    dd = torch.norm(gripper_pos.squeeze(1)-object.data.root_pos_w[:, :3], dim=-1)
    distance_true = torch.where(
        dd<0.08,
        torch.clamp(object.data.root_pos_w[:, 2:3].squeeze(1) - 0.25,max=0.2) ,
        0
    )
    # print(object.data.root_pos_w[:, 2:3].squeeze(1) - 0.3)
    # print(distance_true)
    return distance_true
    
    
def contact_reward(env:ManagerBasedRLEnv, contact_cfg:SceneEntityCfg):
    robot_contact = env.scene["contact_forces"]
    # force_matrix = robot_contact.data.force_matrix_w
    force_matrix = robot_contact.data.net_forces_w
        # 检查传感器是否存在
    if robot_contact is None:
        print("ERROR: 接触传感器不存在!")
    
    
    # print(f"原始矩阵是{force_matrix}")
    force_norm = torch.norm(force_matrix, dim=-1)
    # print(f"碰撞矩阵是{force_norm}")
    count_per_env = torch.count_nonzero(force_norm, dim=1)  # 同时检查所有传感器和筛选物体
    # print(f"{has_contact}")
    return count_per_env.float()

     