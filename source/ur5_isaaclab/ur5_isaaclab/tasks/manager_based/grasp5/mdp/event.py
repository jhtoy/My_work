import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs import ManagerBasedRLEnv


from collections.abc import Sequence

import random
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

#     active_counts = torch.randint(0, n_objects + 1, (n_envs,))
#     # 一次性生成所有新位置
#     # shape: (n_envs, n_objects, 3)
#     # print(f"干扰物有{active_counts}个")
#     new_pos = torch.zeros((n_envs, n_objects, 3), device=miss_obj.device)
#     new_pos[:] = -1                                # 放在停用区

#     new_pos[:, :, -1] = 0.1
#     # print(f"new_pos的位置是{new_pos}")
#     for i, num_indx in enumerate(active_counts):
#         for j in range(num_indx):
#             new_pos[i, j, 0] = torch.empty(1, device=miss_obj.device).uniform_(x_range[0], x_range[1])
#             new_pos[i, j, 1] = torch.empty(1, device=miss_obj.device).uniform_(y_range[0], y_range[1])
#             new_pos[i, j, 2] = torch.empty(1, device=miss_obj.device).uniform_(z_range[0], z_range[1])
#     env_origins = env.scene.env_origins[env_ids]
#     new_pos_w = new_pos + env_origins.unsqueeze(1)

#     quat = torch.tensor([1., 0., 0., 0.], device=miss_obj.device)   # shape (4,)
#     quat = quat.view(1, 1, 4).repeat(n_envs, n_objects, 1)         # shape (n_envs, n_objects, 4)
#     root_pose = torch.cat([new_pos_w, quat], dim=-1)  # (N, O, 7)
#     # print(f"quat的shape是{quat.shape}")
#     miss_obj.write_object_pose_to_sim(root_pose, env_ids)
#     # print(f"成功重置miss_object")