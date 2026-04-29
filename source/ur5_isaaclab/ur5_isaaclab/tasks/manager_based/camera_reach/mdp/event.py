import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs import ManagerBasedRLEnv


def randomize_cube_pos_on_reset(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,                 # 被选中的行号（BoolTensor.nonzero）
    asset_cfg: SceneEntityCfg,             # 对应刚体配置
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float] = (0.05, 3.0),                # 桌面以上高度
) -> None:
    """原地改写指定行的刚体 root state（位置+线速度置 0）。"""
    
    # print("事件函数已经被调用")
    
    n_rows = len(env_ids)
    asset = env.scene[asset_cfg.name]       # RigidObject 句柄

    # 1. 采样随机位置
    new_pos = torch.empty(n_rows, 3, device=env.device)
    new_pos[:, 0].uniform_(*x_range)
    new_pos[:, 1].uniform_(*y_range)
    new_pos[:, 2].uniform_(*z_range)               # 统一桌面高度
    # print(f"new_pos1为{new_pos[:, 2]}")

    # # 2. 零速度
    # new_quat = asset.data.default_root_state[env_ids, 3:7]  # 保持原四元数（不旋转）
    # new_lin_vel = torch.zeros_like(new_pos)
    # new_ang_vel = torch.zeros_like(new_pos)

    # # 3. 一次性写回 PhysX（只改 env_ids 这几行）
    # asset.write_root_state_to_sim(
    #     torch.cat([new_pos, new_quat, new_lin_vel, new_ang_vel], dim=-1),
    #     env_ids
    # )
    # ✅ 转换为世界坐标
    env_origins = env.scene.env_origins[env_ids]
    # print(f"局部坐标偏移是{env_origins[:, 2]}")
    new_pos_w = new_pos + env_origins
    # print(f"new_pos2为{new_pos[:, 2]}")
    # 2. 零速度
    new_quat = asset.data.default_root_state[env_ids, 3:7]  # 保持原四元数（不旋转）
    new_lin_vel = torch.zeros_like(new_pos_w)
    new_ang_vel = torch.zeros_like(new_pos_w)

    # 3. 一次性写回 PhysX（只改 env_ids 这几行）
    asset.write_root_state_to_sim(
        torch.cat([new_pos_w, new_quat, new_lin_vel, new_ang_vel], dim=-1),
        env_ids
    )
    

from collections.abc import Sequence
# def reset_miss_object_pos(
#     env: ManagerBasedRLEnv,
#     env_ids: Sequence[int],
#     x_range: tuple[float, float] = (-0.3, 0.5),
#     y_range: tuple[float, float] = (-0.3, 0.5),
#     z_range: tuple[float, float] = (0.1, 1.0),
# ) -> None:

#     miss_obj: RigidObjectCollection = env.scene["miss_objects"]

#     # 集合里有多少个物体
#     n_objects = miss_obj.num_objects
#     n_envs = len(env_ids)

#     # 一次性生成所有新位置
#     # shape: (n_envs, n_objects, 3)
#     new_pos = torch.zeros((n_envs, n_objects, 3), device=miss_obj.device)
#     new_pos[:] = 10                                 # 放在停用区
#     new_pos[..., 0].uniform_(*x_range)              # new_pos[..., 0]就表示最后一维度
#     new_pos[..., 1].uniform_(*y_range)              # .uniform_把张量里所有元素就地改成 连续均匀分布 U(a, b) 的采样值。
#     new_pos[..., 2].uniform_(*z_range) 
#     env_origins = env.scene.env_origins[env_ids]
#     new_pos_w = new_pos + env_origins.unsqueeze(1)

#     quat = torch.tensor([1., 0., 0., 0.], device=miss_obj.device)   # shape (4,)
#     quat = quat.view(1, 1, 4).repeat(n_envs, n_objects, 1)         # shape (n_envs, n_objects, 4)
#     root_pose = torch.cat([new_pos_w, quat], dim=-1)  # (N, O, 7)
#     # print(f"quat的shape是{quat.shape}")
#     miss_obj.write_object_pose_to_sim(root_pose, env_ids)
#     # print(f"成功重置miss_object")



import random
def reset_miss_object_pos(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    x_range: tuple[float, float] = (-0.3, 0.5),
    y_range: tuple[float, float] = (-0.3, 0.5),
    z_range: tuple[float, float] = (0.1, 1.0),
) -> None:

    miss_obj: RigidObjectCollection = env.scene["miss_objects"]

    # 集合里有多少个物体
    n_objects = miss_obj.num_objects
    n_envs = len(env_ids)

    active_counts = torch.randint(0, n_objects + 1, (n_envs,))
    # 一次性生成所有新位置
    # shape: (n_envs, n_objects, 3)
    # print(f"干扰物有{active_counts}个")
    new_pos = torch.zeros((n_envs, n_objects, 3), device=miss_obj.device)
    new_pos[:] = -1                                # 放在停用区
    # print(f"new_pos的位置是{new_pos}")
    for i, num_indx in enumerate(active_counts):
        for j in range(num_indx):
            new_pos[i, j, 0] = torch.empty(1, device=miss_obj.device).uniform_(x_range[0], x_range[1])
            new_pos[i, j, 1] = torch.empty(1, device=miss_obj.device).uniform_(y_range[0], y_range[1])
            new_pos[i, j, 2] = torch.empty(1, device=miss_obj.device).uniform_(z_range[0], z_range[1])
    env_origins = env.scene.env_origins[env_ids]
    new_pos_w = new_pos + env_origins.unsqueeze(1)

    quat = torch.tensor([1., 0., 0., 0.], device=miss_obj.device)   # shape (4,)
    quat = quat.view(1, 1, 4).repeat(n_envs, n_objects, 1)         # shape (n_envs, n_objects, 4)
    root_pose = torch.cat([new_pos_w, quat], dim=-1)  # (N, O, 7)
    # print(f"quat的shape是{quat.shape}")
    miss_obj.write_object_pose_to_sim(root_pose, env_ids)
    # print(f"成功重置miss_object")
    

import isaaclab.utils.math as math_utils

import torch
from isaaclab.utils import math as math_utils   # 官方 math 工具
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude, quat_mul, subtract_frame_transforms

# ------------------------------------------------------------------
# 让 camera_platform 始终看向 object（仅改旋转，位置不动）
# ------------------------------------------------------------------
def camera_platform_look_at_object(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    up_axis: str = "z",
) -> None:
    """
    让 camera_platform 的本地 +z 轴精确指向目标物体。
    与相机传感器本身的坐标系无关，只动平台本体。
    """
    # print(f'成功调用事件项')
    
    # 1. 拿到两个刚体在世界里的当前位置
    platform = env.scene["camera_platform"]          # 要旋转的平台
    obj      = env.scene[asset_cfg.name]             # 要看的目标物体
    eye = platform.data.root_pos_w[env_ids]          # (n, 3) 平台位置
    tgt = obj.data.root_pos_w[env_ids]               # (n, 3) 目标位置

    # 2. 计算“前向”——平台 +z 应该指向的方向
    forward = torch.nn.functional.normalize(tgt - eye, dim=-1)  # (n, 3)

    # 3. 构造一个临时的“上”向量（与 forward 不共线即可）
    up = torch.zeros_like(forward)
    up[:, {"x": 0, "y": 1, "z": 2}[up_axis.lower()]] = 1.0

    # 4. 用两次叉乘得到一组右手正交基
    #    right = up × forward （与 forward 垂直）
    #    up    = forward × right （重新正交化，与 forward 垂直）
    right = torch.linalg.cross(up, forward, dim=-1)
    right = torch.nn.functional.normalize(right, dim=-1)
    up    = torch.linalg.cross(forward, right, dim=-1)  # 已不再使用原始 up

    # 5. 组装 3×3 旋转矩阵
    # 列顺序：[right, up, forward] 分别对应平台本地 x, y, z 轴在世界坐标下的方向
    rot_mat = torch.stack([right, up, forward], dim=-1)  # (n, 3, 3)

    # 6. 3×3 矩阵 → 四元数 (wxyz, Isaac 官方工具)
    quat = math_utils.quat_from_matrix(rot_mat)          # (n, 4)

    # 7. 写回仿真（位置不变，只改旋转）
    pose = torch.cat([eye, quat], dim=-1)
    platform.write_root_pose_to_sim(pose, env_ids)






# import numpy as np
# import os
# from pxr import Usd, UsdGeom, Sdf


# def swap_cube_usd_on_reset(env, 
#                            env_ids: torch.Tensor,
#                            asset_cfg: SceneEntityCfg,
#                            ):
#     """
#     每轮reset时给{ENV_REGEX_NS}/Object/Cube换reference
#     usd_dir里必须提前放好cube_06.usd ... cube_14.usd
#     """
#     asset = env.scene[asset_cfg.name]          # RigidObject
#     stage = env.stage                          # UsdStage
#     usd_dir = "/home/nfs-share/docker_sim/workspace/assets/YunDing/Box_origin/Save/0"
#     # stage0.usd
#     usd_pool = [os.path.join(usd_dir, f"stage{i:02d}.usd")
#                 for i in range(10)]                   # 编号(6,8,10,12,14)

#     for i in range(env.num_envs):
#         # 1. 拿到env-i的根prim路径 
#         root_path = asset._root_prim_path[i]          # 形如/World/env_0/Object
#         cube_path = f"{root_path}/Cube"               # USD嵌套路径
#         cube_prim = stage.GetPrimAtPath(cube_path)
#         if not cube_prim or not cube_prim.IsA(UsdGeom.Cube):
#             continue

#         # 2. 随机挑一个usd换上
#         new_usd = np.random.choice(usd_pool)
#         cube_prim.GetReferences().ClearReferences()
#         cube_prim.GetReferences().AddReference(Sdf.Reference(new_usd))