# actions.py
from __future__ import annotations          # 允许类内前向类型注解（Python 3.7 兼容）
import torch                                # 张量运算
from typing import Sequence                 # 类型提示：reset 参数可以是列表或切片

from isaaclab.managers import ActionTerm, ActionTermCfg  # 框架基类
from isaaclab.assets import Articulation               # 我们要控制的刚体资产
from isaaclab.utils import configclass                 # 把类变成“配置数据类”
from isaaclab.utils.math import quat_from_euler_xyz    # 欧拉角 → 四元数，供 PhysX 使用
from isaaclab.assets import RigidObject



from typing import TYPE_CHECKING, Sequence


from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.assets import RigidObject
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, normalize

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv




class CameraAbsolutePoseAction(ActionTerm):
    """6-DoF 绝对位姿动作：把网络输出 (x,y,z,roll,pitch,yaw) 映射到相机平台世界位姿。"""
    _asset: RigidObject

    def __init__(self, cfg: CameraAbsolutePoseActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._asset: RigidObject = env.scene[cfg.asset_name]
        dev = env.device
        self.env = env

        # 缓存超参数
        self._scale = torch.tensor(cfg.scale, device=dev, dtype=torch.float32).unsqueeze(0)
        self._offset = torch.tensor(cfg.offset, device=dev, dtype=torch.float32).unsqueeze(0)

        # 真正创建属性，占位即可
        self.raw_actions = torch.zeros(env.num_envs, 7, device=dev)
        self.processed_actions = torch.zeros(env.num_envs, 7, device=dev)
        # self.a = 1

    # ------------------------------------------------------------------
    #  框架要求的抽象 property —— 必须实现
    # ------------------------------------------------------------------
    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @raw_actions.setter
    def raw_actions(self, value: torch.Tensor) -> None:
        self._raw_actions = value

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @processed_actions.setter
    def processed_actions(self, value: torch.Tensor) -> None:
        self._processed_actions = value

    # ------------------------------------------------------------------
    #  用户自定义：把网络输出 -> 物理命令
    # ------------------------------------------------------------------
    def process_actions(self, actions: torch.Tensor) -> None:              # 一个环境步调用一次
        """
        每 decimation 步被调用。
        actions: (num_envs, 7)  网络输出
        """
        self.raw_actions[:] = actions

        # 将新坐标转换为世界坐标
        env_ids = torch.arange(self.env.scene.num_envs, dtype=torch.long ,device=self.env.device)
        env_origins = self.env.scene.env_origins[env_ids]      # 获取每个仿真环境相对于整个地图的坐标偏移
        # self.processed_actions[:, :3] += env_origins
        pos = actions[:, :3] * self._scale[:, :3] + self._offset[:, :3]
        quat = actions[:, 3:7] * self._scale[:, 3:7] + self._offset[:, 3:7]
        quat = normalize(quat)
        
        target_pose = pos + env_origins
        self.processed_actions[:] = torch.cat([target_pose, quat], dim=-1)
        # print(f"动作是{self.processed_actions}")

    # ------------------------------------------------------------------
    #  框架每步调用：把 processed_actions 写进仿真
    # ------------------------------------------------------------------
    def apply_actions(self) -> None:
        self._asset.write_root_pose_to_sim(
            self.processed_actions, env_ids=self._asset._ALL_INDICES
        )
        

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        pass

    @property
    def action_dim(self) -> int:
        return 7


@configclass
class CameraAbsolutePoseActionCfg(ActionTermCfg):
    class_type = CameraAbsolutePoseAction
    asset_name: str = "camera_platform"
    # scale: tuple[float, ...] = (0.1, 0.1, 0.1, 0.2, 0.2, 0.2)
    scale: tuple[float, ...] = (0.1, 0.1, 0.1, 0.4, 0.4, 0.4, 0.4)
    offset: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)