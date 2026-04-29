import torch
from isaaclab.envs import ManagerBasedRLEnv

class ReachEnv(ManagerBasedRLEnv):
    """唯一作用：给每个并行环境挂一张量。"""
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)           # 框架建好 scene、manager
        self.object_num_idx = 5

    def _reset_idx(self, env_ids):                # 框架每次 reset 会调它
        super()._reset_idx(env_ids)
        self.object_num_idx[env_ids] = 5      # 自动清零