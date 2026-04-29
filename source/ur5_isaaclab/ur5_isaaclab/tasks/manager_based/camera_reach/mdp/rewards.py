# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.math import  normalize


####################################################################################

def camera_obj_dist_xy(
    env: ManagerBasedRLEnv,
    asset_cfg_a: SceneEntityCfg,
    asset_cfg_b: SceneEntityCfg,
    threshold: float = 0.15,                     # 距离阈值

) -> torch.Tensor:
    """
    计算 camera_platform 与 object 中心之间的距离奖励。
    奖励 = 1 - tanh(dist / tanh_std)   当 dist > threshold 时平滑衰减；
          1                          当 dist <= threshold 时饱和。
    返回 (num_envs,) 的奖励张量。
    """
    # 抽取两个根节点状态
    cam_asset = env.scene[asset_cfg_a.name]
    obj_asset = env.scene[asset_cfg_b.name]

    cam_pos = cam_asset.data.root_pos_w          # (n, 3)
    # print(f"相机位置是{cam_pos}")
    obj_pos = obj_asset.data.root_pos_w          # (n, 3)
    # print(f"物体位置是{obj_pos}")
    target_pos = obj_pos + torch.tensor([0., 0., 0.05], device=env.device)
    # print(f"目标位置是{target_pos}")
    dist_xy = torch.norm(cam_pos[:, 0:2] - target_pos[:, 0:2], dim=-1)

    reward = torch.where(dist_xy <= threshold, 0, dist_xy)
    # print(f"距离奖励是{reward}")
    # print(f"目标与物体之间的距离是{target_pos-obj_pos}")
    # print(f"成功调用xy距离{dist_xy}")
    return reward


def camera_obj_dist_z(
    env: ManagerBasedRLEnv,
    asset_cfg_a: SceneEntityCfg,
    asset_cfg_b: SceneEntityCfg,
    threshold: float = 0.15,                     # 距离阈值

) -> torch.Tensor:
    """
    计算 camera_platform 与 object 中心之间的距离奖励。
    奖励 = 1 - tanh(dist / tanh_std)   当 dist > threshold 时平滑衰减；
          1                          当 dist <= threshold 时饱和。
    返回 (num_envs,) 的奖励张量。
    """
    # 抽取两个根节点状态
    cam_asset = env.scene[asset_cfg_a.name]
    obj_asset = env.scene[asset_cfg_b.name]

    cam_pos = cam_asset.data.root_pos_w          # (n, 3)
    # print(f"相机位置是{cam_pos}")
    obj_pos = obj_asset.data.root_pos_w          # (n, 3)
    # print(f"物体位置是{obj_pos}")
    target_pos = obj_pos + torch.tensor([0., 0., 0.03], device=env.device)
    # print(f"目标位置是{target_pos}")

    dist_z = torch.abs(cam_pos[:,2]-target_pos[:,2])
    # aa = torch.stack([dist_xy*1.2, dist_z], dim=-1)
    # dist = torch.norm(aa, dim=-1) # (n,)
    # print(f"z轴距离是{dist_z}")
    reward = torch.where(dist_z <= threshold, 0, dist_z)
    # print(f"距离奖励是{reward}")
    # print(f"成功调用z距离")
    return reward


# z轴距离改成奖励
def camera_obj_dist_z_tanh(
    env: ManagerBasedRLEnv,
    asset_cfg_a: SceneEntityCfg,
    asset_cfg_b: SceneEntityCfg,
    threshold: float = 0.15,                     # 距离阈值
    tanh_std: float = 1.0,
) -> torch.Tensor:
    # 抽取两个根节点状态
    cam_asset = env.scene[asset_cfg_a.name]
    obj_asset = env.scene[asset_cfg_b.name]

    cam_pos = cam_asset.data.root_pos_w          # (n, 3)
    # print(f"相机位置是{cam_pos}")
    obj_pos = obj_asset.data.root_pos_w          # (n, 3)
    
    dist_z = cam_pos[:,2] - obj_pos[:,2] - 0.03  # 理想距离是目标物体z轴上方3cm处
    
    reward = torch.where(
        dist_z>0,
        1.0 - torch.tanh(dist_z / tanh_std),
        0
    )
    return reward 



def camera_obj_dist_tanh(
    env: ManagerBasedRLEnv,
    asset_cfg_a: SceneEntityCfg,
    asset_cfg_b: SceneEntityCfg,
    threshold: float = 0.1,                     # 距离阈值
    tanh_std: float = 0.25,
) -> torch.Tensor:
    """
    计算 camera_platform 与 object 中心之间的距离奖励。
    奖励 = 1 - tanh(dist / tanh_std)   当 dist > threshold 时平滑衰减；
          1                          当 dist <= threshold 时饱和。
    返回 (num_envs,) 的奖励张量。
    """
    # 抽取两个根节点状态
    cam_asset = env.scene[asset_cfg_a.name]
    obj_asset = env.scene[asset_cfg_b.name]

    cam_pos = cam_asset.data.root_pos_w          # (n, 3)
    obj_pos = obj_asset.data.root_pos_w          # (n, 3)
    
    target_pos = obj_pos + torch.tensor([0., 0., 0.03], device=env.device)
    # print(target_pos)
    dist = torch.norm(cam_pos - target_pos, dim=-1) # (n,)
    # print(dist)
    reward = 1.0 - torch.tanh(dist / tanh_std)
    reward = torch.where(dist <= threshold, 1.0, reward)
    # print(f"距离奖励是{reward}")
    return reward



def camera_add_obj_pixel_penalty(
        env,                          # 框架自动传
        camera_cfg: SceneEntityCfg,
) -> torch.Tensor:
    num_envs = env.scene.num_envs
    camera = env.scene[camera_cfg.name]
    rewards = torch.zeros(num_envs, dtype=torch.float32, device=env.device)
    for eid in range(num_envs):
        mapping = camera.data.info[eid]["instance_segmentation_fast"]["idToLabels"]
        # 检查是否有物体路径以 "/Object" 结尾（避免匹配到 Object_1 等）
        found_object = any(
            label.endswith("/Object") for label in mapping.values()
        )
        
        if found_object:
            rewards[eid] = 1.0  # 你可以调整这个值，比如 0.5, 1.0, 等
    
    # print(f"正常使用奖励函数，奖励函数为{rewards}")
    return rewards














def camera_miss_obj_pixel_penalty(
        env,                          # 框架自动传
        camera_cfg: SceneEntityCfg,
) -> torch.Tensor:
    num_envs = env.scene.num_envs
    camera = env.scene[camera_cfg.name]
    rewards = torch.zeros(num_envs, dtype=torch.float32, device=env.device)
    whitelist = {"BACKGROUND", "UNLABELLED"}
    for eid in range(num_envs):
        mapping = camera.data.info[eid]["instance_segmentation_fast"]["idToLabels"]
        
        # 2. 是否有“杂物”（不在白名单且不是 Object）
        illegal_obj = any(
            (not lbl.endswith("/Object")) and (lbl not in whitelist)
            for lbl in mapping.values()
        )
        
        if illegal_obj:
            rewards[eid] = 1.0  # 你可以调整这个值，比如 0.5, 1.0, 等
    
    # print(f"正常使用惩罚函数，惩罚函数为{rewards}")
    return rewards
    
    
    
from isaaclab.utils.math import quat_apply, normalize
def camera_to_object(
    env: ManagerBasedRLEnv,
    camera_cfg: SceneEntityCfg,
    asset_cfg_obj: SceneEntityCfg,
    angle_w: float = 1.0,      # cosθ 项权重
    dir_w: float = 1.0,        # 方向 L2 项权重
    tanh_std: float = 0.3,     # tanh 压缩强度
) -> torch.Tensor:

   
   
    cam = env.scene[camera_cfg.name]
    obj = env.scene[asset_cfg_obj.name]
    n = env.num_envs
    device = cam.device

    # 1. 取出相机 +x 轴在世界坐标系下的方向，单位向量
    cam_x = quat_apply(cam.data.quat_w_world,
                       torch.tensor([1., 0., 0.], device=device).expand(n, 3))  # 关键改动

    # 2. 平台→物体的单位向量
    
    dir_po = normalize(obj.data.root_pos_w - cam.data.pos_w)

    # 3. 方向误差向量
    error_v = cam_x - dir_po

    # 4. 夹角cos值， a · b = |a||b| cosθ = cosθ （a，b为单位向量）
    cos_theta = torch.clamp((cam_x * dir_po).sum(dim=1), -1, 1)

    # 1. 角度奖励：cosθ 越大越好，先 tanh 压缩
    angle_reward = torch.tanh(cos_theta / tanh_std)
    angle = torch.acos(cos_theta)
    sin_theta = abs(torch.sin(angle))
    # 2. 方向向量奖励：L2 越小越好，取负再 tanh
    l2_dir = torch.norm(error_v, dim=1)
    dir_reward = -torch.tanh(l2_dir / tanh_std)
    sin_theta_reward = torch.tanh(sin_theta / 0.1)
    # 3. 加权融合
    # total = angle_w * angle_reward - dir_w * (dir_reward+1)/2
    total = angle_w * angle_reward - dir_w * sin_theta_reward
    # print(f"当前奖励是{total}")
    # print(f"当前cos{cos_theta},sin是{sin_theta}")
    # print(f"当前角度是{angle}")
    return total
    # return torch.where(cos_theta>=0, total, -5)


def camera_align_with_object_top(
    env: ManagerBasedRLEnv,
    camera: SceneEntityCfg,
    obj_cfg: SceneEntityCfg,
    threshold: float = 0.1,
    tanh_std: float = 0.5,
) -> torch.Tensor:
    """
    奖励 camera_platform 的 +X 轴 与物体上表面法线对齐。
    物体上表面法线 = 物体自身 +Z 轴转到世界坐标系。
    返回值：平滑的 tanh 奖励，范围 ~ (0,1)
    """
    # 解析实体
    cam_pl = env.scene[camera.name]   # camera_platform
    obj      = env.scene[obj_cfg.name]     # 目标物体

    # 1. 物体上表面法线（物体坐标系 +Z → 世界）
    obj_z_world = quat_apply(obj.data.root_quat_w,torch.tensor([0.0, 0.0, 1.0],device=obj.device,dtype=torch.float32).expand(env.num_envs, 3))
    obj_z_world = normalize(obj_z_world)          # 确保单位向量

    # 2. camera_platform 的 +X 轴（世界坐标系）
    cam_x_world = quat_apply(cam_pl.data.quat_w_world, torch.tensor([1.0, 0.0, 0.0],device=cam_pl.device,dtype=torch.float32).expand(env.num_envs, 3))
    cam_x_world = normalize(cam_x_world)

    # # 3. 夹角余弦
    # cos_ang = torch.clamp(torch.sum(cam_x_world * (-obj_z_world), dim=1), -1.0, 1.0)
    # angle = torch.acos(cos_ang)
    # sin_theta = torch.sin(angle)
    # # 4. 转成 0~1 的平滑奖励
    # reward = (1.0 + cos_ang) * 0.5                # 先映射到 0~1
    # # reward = torch.tanh(reward / tanh_std)        # 可选：再压一下坡度
    # # print(reward)
    # return reward
    
    # 奖励：对齐程度
    cos_theta = torch.clamp((cam_x_world * (-obj_z_world)).sum(1), -1, 1)
    return torch.tanh((cos_theta - 0.8) / 0.1)  # 只有 cosθ > 0.8 才给奖励
    




def camera_z_below_penalty(
    env: ManagerBasedRLEnv,
    cam_cfg: SceneEntityCfg,
    obj_cfg: SceneEntityCfg,
    margin: float = 0.07,
) -> torch.Tensor:
    """
    返回 (num_envs,) 负奖励：
    相机 z < obj z + margin 时，每低 1 米扣 1 分（可再乘权重放大）。
    不低于就 0。
    """
    cam = env.scene[cam_cfg.name]
    obj = env.scene[obj_cfg.name]
    cam_z = cam.data.root_pos_w[:, 2]          # (n,)
    obj_z = obj.data.root_pos_w[:, 2] + margin
    # print(f"目标的高度是{obj_z}")
    # 误差 = 低于阈值的部分（正值）
    delta = obj_z - cam_z                      # 越大表示越靠下
    penalty = torch.clamp(delta, min=0.0)      # 只惩罚低于
    # print(f'惩罚是{torch.tanh(penalty / 0.1)}')
    return torch.tanh(penalty / 0.1)                           # 负号 → 扣分


def camera_z_up_penalty(
    env: ManagerBasedRLEnv,
    cam_cfg: SceneEntityCfg,
    obj_cfg: SceneEntityCfg,
    margin: float = 0.07,
) -> torch.Tensor:
    """
    返回 (num_envs,) 负奖励：
    相机 z < obj z + margin 时，每低 1 米扣 1 分（可再乘权重放大）。
    不低于就 0。
    """
    cam = env.scene[cam_cfg.name]
    obj = env.scene[obj_cfg.name]
    cam_z = cam.data.root_pos_w[:, 2]          # (n,)
    obj_z = obj.data.root_pos_w[:, 2] + margin

    delta = cam_z - obj_z                     # 越大表示越靠下
    penalty = torch.clamp(delta, min=0.0)      # 只惩罚低于
    # print(f'惩罚是{penalty}')
    return torch.tanh(penalty / 0.1)                           # 负号 → 扣分


# import sys, pprint
# pprint.pprint([p for p in sys.path if 'robot_motion' in p])
# # from isaacsim.robot_motion.lula import LulaKinematicsSolver
# print("OK")
import sys, os
EXT_ROOT = "/workspace/isaaclab/_isaac_sim/kit/data/Kit/Isaac-Sim Python/4.5/exts/3/isaacsim.robot_motion.motion_generation-8.0.6/isaacsim/robot_motion/motion_generation/"


# import lula

# from motion_generation.kinematics_interface import KinematicsSolver
# from lula.kinematics import LulaKinematicsSolver
# from ...motion_generation.kinematics_interface import KinematicsSolver


sys.path.append(EXT_ROOT)          # 这里包含“isaacsim”这一级
# sys.path.append("/workspace/isaaclab/_isaac_sim/kit/data/Kit/Isaac-Sim Python/4.5/exts/3/")
sys.path.append("/isaac-sim/kit/data/Kit/Isaac-Sim Python/4.5/exts/3/")
sys.path.append("/isaac-sim/kit/data/Kit/Isaac-Sim Python/4.5/exts/3/isaacsim.robot_motion.motion_generation-8.0.6/")
sys.path.append("/workspace/isaaclab/yun/omni.isaac.motion_generation/")
sys.path.append("/workspace/isaaclab/yun/omni.isaac.core/")
sys.path.append("/workspace/isaaclab/yun/isaacsim.robot_motion.motion_generation-8.0.6/")
# /isaac-sim/kit/data/Kit/Isaac-Sim Python/4.5/exts/3/isaacsim.robot_motion.motion_generation-8.0.6/isaacsim/robot_motion/motion_generation/tests/test_trajectory_generator.py
# /workspace/isaaclab/_isaac_sim/kit/data/Kit/Isaac-Sim Python/4.5/exts/3/isaacsim.robot_motion.motion_generation-8.0.6/isaacsim/robot_motion/motion_generation/lula/kinematics.py
# if ISAAC_EXT not in sys.path:

# from omni.isaac.motion_generation import ArticulationKinematicsSolver, interface_config_loader, LulaKinematicsSolver
# from isaacsim.robot_motion.motion_generation.lula.kinematics import LulaKinematicsSolver
# from motion_generation.lula.kinematics import LulaKinematicsSolver


sys.path.append("/workspace/isaaclab/yun/isaacsim.robot_motion.motion_generation-8.0.6/isaacsim/")


from robot_motion.motion_generation.articulation_kinematics_solver import ArticulationKinematicsSolver
from robot_motion.motion_generation.lula_yun.kinematics import LulaKinematicsSolver
from isaaclab.utils.math import quat_from_euler_xyz, axis_angle_from_quat, matrix_from_quat, quat_unique, quat_mul
import math
import numpy as np

def proper_pose_re(
    env: ManagerBasedRLEnv,
    cam_cfg: SceneEntityCfg,
    camera_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """
    奖励 = (have_obj) * (align_bonus) * (1 - alpha * n_miss)) * reachable
    其中
      have_obj   : 画面里有 /Object  → 0/1
      align_bonus: 对准奖励，cosθ 映射到 [0~1]
      n_miss     : 干扰物数量（非白名单且非 /Object）
      reachable  : IK 有解 → 0/1
    """
    from isaaclab.utils.math import quat_apply, normalize

    # --- 准备 ---
    device = env.device
    n = env.num_envs
    cam_plat = env.scene[cam_cfg.name]
    camera = env.scene[camera_cfg.name]
    obj = env.scene["object"]          # 目标物体
    whitelist = {"BACKGROUND", "UNLABELLED"}

    # 1. 画面里有没有目标
    have_obj = torch.zeros(n, device=device)            # (num_envs,)
    # 2. 干扰物数量
    n_miss = torch.zeros(n, device=device)              # (num_envs,)
    for eid in range(n):
        labels = set(camera.data.info[eid]["instance_segmentation_fast"]["idToLabels"].values())
        # print(labels)
        have_obj[eid] = 1.0 if any(lbl.endswith("/Object") for lbl in labels) else 0.0
        n_miss[eid] = float(sum(
            (not lbl.endswith("/Object")) and (lbl not in whitelist)
            for lbl in labels
        ))

    # print(n_miss)
    # print(f"目标物体为{have_obj}")
    
    # 3. 对准奖励：相机 +x 与 →obj 方向夹角，cam_x是camera的x轴在世界坐标系中的方向坐标
    cam_x = quat_apply(camera.data.quat_w_world,
                       torch.tensor([1., 0., 0.], device=device).expand(n, -1))
    dir_to_obj = normalize(obj.data.root_pos_w - camera.data.pos_w)
    cos_theta = torch.clamp((cam_x * dir_to_obj).sum(1), -1, 1)
    # print(cos_theta)
    align_bonus = 0.5 + 0.5 * cos_theta        # → [0,1]  1 为完全对准
    # print(f"对准奖励为{align_bonus}")
    # 4. 干扰惩罚（软）
    alpha = 0.05                                # 可调：每个干扰物最大扣 0.05
    purity = 1.0 - alpha * n_miss               # (num_envs,)
    purity = torch.clamp(purity, 0.0, 1.0)
    # print(f"干扰惩罚为{purity}")
    # 5. 质量分
    quality = have_obj * align_bonus * purity   # [0~1]
    # print(f"质量得分为{quality}")
    # 6. IK 可达门控
    solver = LulaKinematicsSolver(
        robot_description_path="/workspace/curobo/src/curobo/content/configs/robot/isaac_sim_description/yun.yaml",
        urdf_path="/workspace/curobo/src/curobo/content/assets/robot/yun/pt_6axis_real.urdf"
    )
    reachable = torch.zeros(n, device=device)
    pos = cam_plat.data.root_pos_w
    # print(f"绝对位置{pos}")
    quat = cam_plat.data.root_quat_w
    pos = pos - env.scene.env_origins  
    # print(quat)
    # print(env.scene.env_origins  )  
    # print(f"相对位置{pos}")
    # print(n)
    
    '''
    这里有个点，就是usd模型文件中机械臂的底座被抬高了10cm，在验证合理位姿的时候是否需要手动设置底座的位置set_robot_base_pose？
    '''

    # # 将 camera_platform 的 +x 轴对准 → 机械臂末端的 +y 轴对准
    # roll = torch.zeros(n, device=device)
    # pitch = torch.zeros(n, device=device)
    # yaw = torch.full((n,), -math.pi/2, device=device)
    # quat_transform = quat_from_euler_xyz(roll, pitch, yaw)
        
    # arm_quat = quat_mul(quat, quat_transform)
    for i in range(n):
        # print("11111")
        if have_obj[i] == 0:          # 没目标就不用算 IK
            continue
        pos_np = pos[i].cpu().numpy()
        quat_np = quat[i].cpu().numpy()[[1, 2, 3, 0]]
        
        # solver.set_robot_base_pose(robot_pos, robot_quat)
        
        _, ok = solver.compute_inverse_kinematics(
            frame_name="TCP",
            # frame_name="CAM_in_arm",
            target_position=pos_np,
            target_orientation=quat_np,
            position_tolerance=1e-2,
            orientation_tolerance=0.05,
        )
        
        reachable[i] = 1.0 if ok else 0.0
        # print("22222")
        # print(f"ok是{ok}")
    # 最终奖励

    # print(f"合理位姿奖励{reachable}")
    # print(f"目标物体的位置是{obj.data.root_pos_w-env.scene.env_origins}")
    # print(f"相机的位置是{cam_plat.data.root_pos_w-env.scene.env_origins}+{cam_plat.data.root_quat_w}")
    # print(f"相机距离目标物体距离{obj.data.root_pos_w-cam_plat.data.root_pos_w}")
    reward = quality * reachable
    # print(f"成功调用奖励函数{reward}")
    # print("----------------------------------")
    return reward


