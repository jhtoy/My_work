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
from isaaclab.utils.math import quat_from_euler_xyz, quat_from_matrix, combine_frame_transforms,quat_inv, quat_apply, quat_mul, normalize, subtract_frame_transforms


    
def object_fall(env: ManagerBasedRLEnv, object_cfg:SceneEntityCfg, robot_cfg:SceneEntityCfg) -> torch.Tensor:
    object = env.scene[object_cfg.name]
    action_term = env.action_manager._terms["grasp_action"]
    
    # robot = env.scene[robot_cfg.name]
    height_object = object.data.root_pos_w[:, 2:3]
    wish_object = action_term.obj_to_world[:, 2:3]
    distance_z = torch.norm(height_object - wish_object, dim=-1)       # 原始高度50cm
    # reward1 = torch.where(
    #     distance_z>0.05,                      # 差距不能高于40cm     这里可能还需要改一下
    #     1,
    #     0
    # )
    # 替代二值条件的平滑函数
    reward = torch.exp(-5 * torch.abs(distance_z)**2)
    # reward = distance_z * reward1  * 5
    # print(f"物体在世界坐标系下的z轴是{wish_object}")
    # print(f"距离是{distance_z}")
    # print(f"奖励1是{reward }")
    return reward
     
    
def contact_reward(env:ManagerBasedRLEnv, contact_cfg:SceneEntityCfg):
    robot_contact = env.scene["contact_forces"]
    contacts = robot_contact.data.net_forces_w

    # robot_contact2 = env.scene["contact_forces_knuckle"]
    # contacts2 = robot_contact2.data.net_forces_w  
    # print(f"接触力是{contacts}")  

    cc = contacts.sum(dim=-1)
    # dd = contacts2.sum(dim=-1)
    # print(f"cc是{cc}, dd是{dd}")
    # true_contact = torch.cat([cc, dd], dim=-1)
    count_per_env = torch.count_nonzero(cc, dim=1)
    # print(f"碰撞奖励是{count_per_env}")
    return count_per_env
    # return contact_true.unsqueeze(-1)    
     
    
    

    
    
    
def wrong_contact(env:ManagerBasedEnv):
    contactor = env.scene["wrong_contact"]
    contacts = contactor.data.net_forces_w
    contact_true = (contacts != 0).all(dim=(1, 2))
    # print(f"误触{contact_true & env.fail_env }")
    return contact_true 

def object_stay(env: ManagerBasedRLEnv, object_cfg:SceneEntityCfg, robot_cfg:SceneEntityCfg) -> torch.Tensor:
    object = env.scene[object_cfg.name]
    action_term = env.action_manager._terms["grasp_action"]
    # robot = env.scene[robot_cfg.name]
    height_object = object.data.root_pos_w[:, 2:3]
    wish_object = action_term.obj_to_world[:, 2:3]
    distance_z = torch.norm(height_object - wish_object, dim=-1)       # 原始高度50cm
    env.grasp_duration_time = torch.where(
        distance_z<0.1,                      # 差距不能高于40cm     这里可能还需要改一下
        env.grasp_duration_time+1,
        env.grasp_duration_time
    )
    reward = torch.where(
        # env.grasp_duration_time>20,
        env.grasp_duration_time>15,
        1, 
        0
    )
    # print(f"距离是{distance_z}")
    # print(f"停留时间是{env.grasp_duration_time}")
    # print(f"停留奖励是{reward}")
    return reward


def success_grasp(env:ManagerBasedRLEnv, contact_cfg:SceneEntityCfg):
    robot_contact1 = env.scene["contact_forces"]
    contacts1 = robot_contact1.data.net_forces_w
    # robot_contact2 = env.scene["contact_forces_knuckle"]
    # contacts2 = robot_contact2.data.net_forces_w    
 
    # contact_true = torch.logical_or(
    #     (contacts1 != 0).all(dim=(1, 2)), 
    #     (contacts2 != 0).all(dim=(1, 2))
    # )
    contact_true = (contacts1 != 0).all(dim=(1, 2))
     
    
    # print(f"夹住效果是{contacts1}和{contacts2}")
    # print(f"成功夹取{contact_true}")
    return contact_true


def object_height_punish(env:GraspEnv1, object_cfg:SceneEntityCfg):
    object = env.scene[object_cfg.name]
    robot = env.scene["robot"]
    body_ids, body_names = robot.find_bodies("panda_hand")
    posa = robot.data.body_link_pos_w[:, body_ids].squeeze(1)
    quata = robot.data.body_link_quat_w[:, body_ids].squeeze(1)
    object_to_robot, _ = subtract_frame_transforms(posa, quata,object.data.root_pos_w)
    # print(f"物体相对的高度是{object_to_robot[:, 2:3]}")
    reward = torch.where(
        object_to_robot[:, 2:3]<0,
        object_to_robot[:, 2:3],
        0
    )
    # print(f"高度惩罚是{reward.squeeze(1)}")
    return reward.squeeze(1)