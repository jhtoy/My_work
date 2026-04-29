from __future__ import annotations

import torch
from typing import TYPE_CHECKING
from isaaclab.utils.math import quat_from_euler_xyz, axis_angle_from_quat, matrix_from_quat, quat_unique, quat_mul
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude, quat_mul, subtract_frame_transforms
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import normalize

def get_object_pose(env:ManagerBasedRLEnv, asset_cfg:SceneEntityCfg) -> torch.Tensor:
    obj = env.scene[asset_cfg.name]
    obj_pose = obj.data.root_pos_w
    obj_quat = normalize(obj.data.root_quat_w)
    pos = obj_pose - env.scene.env_origins  
    # print(f"世界坐标{obj_pose}")
    # print(f"局部坐标{pos}")
    # print(f"get目标物体的位姿是{torch.cat([pos, obj_quat], dim=-1)}")
    return torch.cat([pos, obj_quat], dim=-1)



def object_position_in_camera_frame(
    env: ManagerBasedRLEnv,
    camera_cfg: SceneEntityCfg = SceneEntityCfg("camera_platform"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    
    camera_platform: RigidObject = env.scene[camera_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    object_pos = obj.data.root_pos_w
    object_quat = normalize(obj.data.root_quat_w)
    camera_plat_pos = camera_platform.data.root_pos_w
    camera_plat_quat = normalize(camera_platform.data.root_quat_w) 
    object_pos_b, _ = subtract_frame_transforms(camera_plat_pos, camera_plat_quat, object_pos)
    # print(f"平台位置{camera_plat_pos}")
    # print(f"物体位置{object_pos}")
    # print(f"相对位置是{object_pos_b}")
    # A=env.action_manager._terms["camera_action"]
    # print(f"动作管理器中的动作是{A.a}")
    return object_pos_b


def camera_pose_in_world(env: ManagerBasedRLEnv, camera_cfg: SceneEntityCfg, camera_platform: SceneEntityCfg):
    camera: Camera = env.scene[camera_cfg.name]
    camera_platform = env.scene[camera_platform.name]
    pos = camera.data.pos_w
    pos_b = pos - env.scene.env_origins
    quat = camera.data.quat_w_world
    camera_w = torch.cat([pos_b, quat], dim=-1)
    
    pos_w = camera_platform.data.root_pos_w
    pos_p = pos_w - env.scene.env_origins
    quat_p = normalize(camera_platform.data.root_quat_w)
    camera_platform_w = torch.cat([pos_p, quat_p], dim=-1)
    # print(f"相机的位置是{camera_w}")
    # origin_pos = torch.cat([camera_platform.data.root_pos_w, quat_p], dim=-1)
    # print(f"相机平台的位置是{camera_platform_w}")
    # cam_norm = torch.norm(quat, dim=-1)
    # plat_norm = torch.norm(quat_p, dim=-1)
    # print(f"相机四元数的模{cam_norm}")
    # print(f"相机平台四元数的模{plat_norm}")
    # print(f"平台转换1{axis_angle_from_quat(quat_p)}")
    # print(f"平台转换2{matrix_from_quat(quat_p)}")
    # print(f"相机转换1{axis_angle_from_quat(quat)}")
    # print(f"相机转换2{matrix_from_quat(quat)}")
    plat_camera_pos, plat_camera_quat = subtract_frame_transforms(pos_p, quat_p, camera.data.pos_w, quat)
    # print(f"相机相对平台位置{plat_camera_pos}")
    # print(f"相机相对平台旋转{plat_camera_quat}")
    # print(f"相对旋转转换{plat_camera_quat}")
    return camera_platform_w


# def object_size(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg):
#     obj = env.scene[asset_cfg.name]
#     print(f"物体的大小是{obj.data.scale}")
#     return obj.data.scale


def count_num(env: ManagerBasedRLEnv,
              camera_cfg: SceneEntityCfg,):   # ← 必须保留
    camera: Camera = env.scene[camera_cfg.name]
    num_envs = env.scene.num_envs
    cnt = torch.zeros(num_envs, dtype=torch.float32, device=env.device)
    for eid in range(num_envs):
        mapping = camera.data.info[eid]["instance_segmentation_fast"]["idToLabels"]
        
        # print(mapping)     # 检测相机中有什么东西
        
        cnt[eid] = sum(1 for k, v in mapping.items()
                     if k != (0, 0, 0, 0) and k != (0, 0, 0, 255))
    # print(cnt.shape)
    # print(cnt)
    return cnt.unsqueeze(-1)
    # return cnt



from isaaclab.utils.math import quat_apply, normalize


def camera_dir_error_with_angle(
    env: ManagerBasedRLEnv,
    camera_cfg: SceneEntityCfg,
    asset_cfg_obj: SceneEntityCfg,
) -> torch.Tensor:
    """
    返回 (n,5)：
    [dir_error_x, dir_error_y, dir_error_z, sin(angle), cos(angle)]
    现在真正比较：相机 +Z 轴 与 平台→物体 方向
    """
    cam = env.scene[camera_cfg.name]
    obj = env.scene[asset_cfg_obj.name]
    n = env.num_envs
    device = cam.device
    cam_plat = env.scene["camera_platform"]
    # 1. 取出相机 +x 轴在世界坐标系下的方向
    cam_x = quat_apply(cam.data.quat_w_world,
                       torch.tensor([1., 0., 0.], device=device).expand(n, 3))  # 关键改动
    # print(f"相机x轴方向是{cam_x}")
    # 2. 相机平台→物体的单位向量
    dir_po = normalize(obj.data.root_pos_w - cam.data.pos_w)

    # 3. 方向误差向量
    error_v = cam_x - dir_po

    # 4. 夹角
    cos_theta = torch.clamp((cam_x * dir_po).sum(dim=1), -1, 1)
    angle = torch.acos(cos_theta)
    sin_theta = torch.sin(angle)
    error = torch.cat([error_v, sin_theta.unsqueeze(-1), cos_theta.unsqueeze(-1)], dim=-1)
    
    # print(f"角度误差是{error}")
    
    
    
    
    # cam_plat_x = quat_apply(cam_plat.data.root_quat_w,
    #                    torch.tensor([0., 1., 0.], device=device).expand(n, 3))  # 关键改动

    # # 2. 相机平台→物体的单位向量
    # dir_po_plat = normalize(obj.data.root_pos_w - cam_plat.data.root_pos_w)

    # # 3. 方向误差向量
    # error_v_plat = cam_plat_x - dir_po_plat

    # # 4. 夹角
    # cos_theta_plat = torch.clamp((cam_plat_x * dir_po_plat).sum(dim=1), -1, 1)
    # angle = torch.acos(cos_theta_plat)
    # sin_theta_plat = torch.sin(angle)
    # error_plat = torch.cat([error_v_plat, sin_theta_plat.unsqueeze(-1), cos_theta_plat.unsqueeze(-1)], dim=-1)
    
    # print(f"平台角度误差是{error_plat}")
    
    
    return error


def get_miss_object_pose(env:ManagerBasedRLEnv, asset_cfg:SceneEntityCfg):
    
    coll_object = env.scene[asset_cfg.name]
    coll_pos = coll_object.data.object_pos_w - env.scene.env_origins.unsqueeze(1)
    # print(f"获取到miss_object的位置是{coll_object.data.object_pos_w - env.scene.env_origins.unsqueeze(1)}")
    # print(coll_pos.reshape(env.scene.num_envs, -1))
    return coll_pos.reshape(env.scene.num_envs, -1)