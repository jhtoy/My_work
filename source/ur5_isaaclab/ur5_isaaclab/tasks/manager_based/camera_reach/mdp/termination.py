# my_task/mdp/terminations.py  （或仍放在你原来的 mdp 文件里）
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs import ManagerBasedRLEnv

def camera_below_object(
    env: ManagerBasedRLEnv,
    cam_cfg: SceneEntityCfg,
    obj_cfg: SceneEntityCfg,
    margin: float = 0.00,          # 相机必须 ≥ obj_z + margin，否则终止
) -> torch.Tensor:
    """返回 (num_envs,) 的布尔张量，True 表示该行环境需要终止。"""
    cam = env.scene[cam_cfg.name]
    obj = env.scene[obj_cfg.name]
    cam_z = cam.data.root_pos_w[:, 2]          # (n,)
    obj_z = obj.data.root_pos_w[:, 2] + margin
    # print(f'失败的的时{obj_z}')
    return cam_z < obj_z                       # 低于阈值即触发终止



# def camera_below_object(
#     env: ManagerBasedRLEnv,
#     cam_cfg: SceneEntityCfg,
#     obj_cfg: SceneEntityCfg,
#     margin: float = 0.05,
#     min_time_s: float = 2.0,        # 前 2 s 不触发
# ) -> torch.Tensor:
#     cam   = env.scene[cam_cfg.name]
#     obj   = env.scene[obj_cfg.name]
#     cam_z = cam.data.root_pos_w[:, 2]
#     obj_z = obj.data.root_pos_w[:, 2] + margin

#     # 当前仿真时间（秒）
#     curr_t = env.current_time         # 单位：秒，从 reset 开始累计
#     print(f'现在的时间是{curr_t}')
#     # 只有超过最小时间才允许终止
#     should_term = (cam_z < obj_z) & (curr_t >= min_time_s)
#     return should_term