# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude, quat_mul

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

def object_height(env: ManagerBasedRLEnv, object_cfg:SceneEntityCfg, robot_cfg:SceneEntityCfg) -> torch.Tensor:
    object = env.scene[object_cfg.name]
    robot = env.scene[robot_cfg.name]
    height_object = object.data.root_pos_w
    height_robot = robot.data.root_com_pos_w
    distance_z = abs(height_object[:,2] - height_robot[:, 2])       # 原始高度50cm
    reward = torch.where(
        distance_z<0.3,                      # 差距不能少于30cm     这里可能还需要改一下
        1,
        0
    )
    # print(f"奖励1{reward & env.task_phrase & env.fail_env}")
    return reward & env.task_phrase 
    
def object_fall(env: ManagerBasedRLEnv, object_cfg:SceneEntityCfg, robot_cfg:SceneEntityCfg) -> torch.Tensor:
    object = env.scene[object_cfg.name]
    action_term = env.action_manager._terms["grasp_action"]
    # robot = env.scene[robot_cfg.name]
    height_object = object.data.root_pos_w[:, 2:3]
    wish_object = action_term.obj_to_world[:, 2:3]
    distance_z = torch.norm(height_object - wish_object, dim=-1)       # 原始高度50cm
    reward1 = torch.where(
        distance_z>0.02,                      # 差距不能高于40cm     这里可能还需要改一下
        1,
        0
    )
    reward = distance_z * (reward1 & env.fail_env & env.task_phrase) * 10
    # print(f"物体在世界坐标系下的z轴是{wish_object}")
    # print(f"距离是{distance_z}")
    # print(f"奖励是{reward }")
    return reward
     
    
def contact_reward(env:ManagerBasedRLEnv, contact_cfg:SceneEntityCfg):
    robot_contact = env.scene[contact_cfg.name]
    contacts = robot_contact.data.net_forces_w
    # print(f"碰撞传感器信息{contacts}")
    contact_true = (contacts != 0).all(dim=(1, 2))
    # print(f"夹爪接触：{contact_true}")
    # print(f"奖励3{contact_true & env.fail_env & env.task_phrase}")
    return contact_true & env.fail_env 
     
    
    
def punish_prepare(env:ManagerBasedRLEnv):
    grasp_class = env.action_manager._terms["grasp_action"]
    # print(f"奖励4{1-grasp_class.fail_time}")
    return 1-grasp_class.fail_time
    
    
    
def wrong_contact(env:ManagerBasedEnv):
    contactor = env.scene["wrong_contact"]
    contacts = contactor.data.net_forces_w
    contact_true = (contacts != 0).all(dim=(1, 2))
    return contact_true & env.fail_env 

def force_contact(env:ManagerBasedEnv):
    contactor = env.scene["contact_forces"]
    contacts = contactor.data.net_forces_w
    # 计算合力大小 (L2范数)
    force_magnitude = torch.norm(contacts, dim=-1)  # [num_envs, num_bodies]
    # 找出最大接触力（每个环境）
    max_force_per_env, _ = torch.max(force_magnitude, dim=1)  # [num_envs]
    punish = torch.where(
        max_force_per_env>10,
        1, 
        0
    )
    # print(f"接触力是{max_force_per_env}")
    # contact_true = (contacts != 0).all(dim=(1, 2))
    return punish