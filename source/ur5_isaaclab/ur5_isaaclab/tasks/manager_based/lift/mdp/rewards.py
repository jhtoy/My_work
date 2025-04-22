from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import combine_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_is_lifted(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    """Reward the agent for lifting the object above the minimal height."""
    object: RigidObject = env.scene[object_cfg.name]
    return torch.where(object.data.root_pos_w[:, 2] > minimal_height, 1.0, 0.0)


def object_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """
    Reward the agent for reaching the object using tanh-kernel.
    
    Se imprimen la posición y orientación del efector final, la posición y orientación del objeto,
    y se calcula un error angular entre las orientaciones (si se dispone de estos datos).
    """
    object: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    
    cube_pos_w = object.data.root_pos_w
    
    ee_w = ee_frame.data.target_pos_w[..., 0, :]

    if hasattr(ee_frame.data, "target_quat_w"):
        ee_orient = ee_frame.data.target_quat_w[..., 0, :]

    else:
        ee_orient = None
    

    if hasattr(object.data, "root_state_w"):
        cube_orient = object.data.root_state_w[:, 3:7]

    else:
        cube_orient = None
    
    pos_error = torch.norm(cube_pos_w - ee_w, dim=1)

    if ee_orient is not None and cube_orient is not None:
        dot_product = torch.abs(torch.sum(ee_orient * cube_orient, dim=1))
        dot_product = torch.clamp(dot_product, max=1.0)
        orient_error = 2 * torch.acos(dot_product)

    else:
        orient_error = None
    
    return 1 - torch.tanh(pos_error / std)


def object_goal_distance(
    env: ManagerBasedRLEnv,
    std: float,
    minimal_height: float,
    command_name: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Reward the agent for tracking the goal pose using tanh-kernel."""
    robot: RigidObject = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(
        robot.data.root_state_w[:, :3],
        robot.data.root_state_w[:, 3:7],
        des_pos_b
    )
    distance = torch.norm(des_pos_w - object.data.root_pos_w[:, :3], dim=1)
    return (object.data.root_pos_w[:, 2] > minimal_height) * (1 - torch.tanh(distance / std))


"""def gripper_close_reward(
    env,
    gripper_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.5,
    near_thresh: float = 0.6  
) -> torch.Tensor:
    import math

    robot = env.scene[gripper_cfg.name]
    
    left_joint_name = "robotiq_85_left_knuckle_joint"
    right_joint_name = "robotiq_85_right_knuckle_joint"
    left_index = robot.data.joint_names.index(left_joint_name)
    right_index = robot.data.joint_names.index(right_joint_name)
    
    left_value = robot.data.joint_pos[:, left_index]
    right_value = robot.data.joint_pos[:, right_index]
    
    gripper_state = torch.stack([left_value, right_value], dim=1)
    
    target_close = torch.tensor([math.radians(41.0), math.radians(41.0)], device=gripper_state.device)
    
    error = torch.norm(gripper_state - target_close, dim=1)
    
    ee_frame = env.scene["ee_frame"]  
    ee_pos = ee_frame.data.target_pos_w[..., 0, :]  # [num_envs, 3]
    
    object_state = env.scene["object"]
    cube_pos = object_state.data.root_pos_w  # [num_envs, 3]
    
    ee_obj_distance = torch.norm(ee_pos - cube_pos, dim=1)
    
    near_object = ee_obj_distance < near_thresh  
    

    gripper_reward = 1 - torch.tanh(error / threshold)
    reward = torch.where(near_object, gripper_reward, torch.zeros_like(gripper_reward))
    

    
    return reward
"""