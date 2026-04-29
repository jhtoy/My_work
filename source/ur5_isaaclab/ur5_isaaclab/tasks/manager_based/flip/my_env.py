# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# needed to import for allowing type-hinting: np.ndarray | None
from __future__ import annotations

import gymnasium as gym
import math
import numpy as np
import torch
from collections.abc import Sequence
from typing import Any, ClassVar

from isaacsim.core.version import get_version

from isaaclab.managers import CommandManager, CurriculumManager, RewardManager, TerminationManager
from isaaclab.ui.widgets import ManagerLiveVisualizer



from isaaclab.envs import ManagerBasedRLEnvCfg, ManagerBasedRLEnv



class GraspEnv7(ManagerBasedRLEnv):

    is_vector_env: ClassVar[bool] = True
    """Whether the environment is a vectorized environment."""
    metadata: ClassVar[dict[str, Any]] = {
        "render_modes": [None, "human", "rgb_array"],
        "isaac_sim_version": get_version(),
    }
    """Metadata for the environment."""

    cfg: ManagerBasedRLEnvCfg
    """Configuration for the environment."""

    def __init__(self, cfg: ManagerBasedRLEnvCfg, render_mode: str | None = None, **kwargs):
        
        super().__init__(cfg=cfg)
        









        
    def _reset_idx(self, env_ids: Sequence[int]):
        """Reset environments based on specified indices.

        Args:
            env_ids: List of environment ids which must be reset
        """
        # update the curriculum for environments that need a reset
        self.curriculum_manager.compute(env_ids=env_ids)
        # reset the internal buffers of the scene elements
        self.scene.reset(env_ids)
        # apply events such as randomizations for environments that need a reset
        if "reset" in self.event_manager.available_modes:
            env_step_count = self._sim_step_counter // self.cfg.decimation
            self.event_manager.apply(mode="reset", env_ids=env_ids, global_env_step_count=env_step_count)

        # iterate over all managers and reset them
        # this returns a dictionary of information which is stored in the extras
        # note: This is order-sensitive! Certain things need be reset before others.
        self.extras["log"] = dict()
        # -- observation manager
        info = self.observation_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- action manager
        info = self.action_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- rewards manager
        info = self.reward_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- curriculum manager
        info = self.curriculum_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- command manager
        info = self.command_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- event manager
        info = self.event_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- termination manager
        info = self.termination_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- recorder manager
        info = self.recorder_manager.reset(env_ids)
        self.extras["log"].update(info)




        # 重置环境变量
        self.episode_length_buf[env_ids] = 0



        
        # robot = self.scene["robot"]
        # joint_ids, joint_names = robot.find_joints(["joint_1","joint_2","joint_3","joint_4","joint_5","joint_6","joint_7","finger_joint","right_inner_knuckle_joint"])


        # close_joint = torch.tensor([[0.1332, -0.8713, -0.072, 2.042, 0.1343, 0, -0.1759, -0.8, 0.8]],            # (1, 2)  单环境、单关节
        #                             dtype=torch.float32,
        #                             device=self.device)
        # close_joint_force = torch.tensor([[0.0, 0.0, 0,0,0,0,0,0,0]],            # (1, 2)  单环境、单关节
        #                             dtype=torch.float32,
        #                             device=self.device)    
        # robot.set_joint_position_target(close_joint, joint_ids=joint_ids, env_ids=env_ids)
        # robot.set_joint_effort_target(close_joint_force, joint_ids=joint_ids, env_ids=env_ids)
        # print(f"关节的期望角度是{robot.data.joint_pos_target[:, joint_ids]}+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
        
        # # ====================== 关键修复：添加以下两行 ======================
        # # 1. 将应用状态写入物理引擎
        # self.scene.write_data_to_sim()
        # # 2. 执行一次物理步进以同步状态
        # self.sim.step(render=False)
        # # 3. 更新场景状态
        # self.scene.update(dt=self.physics_dt)
        # # ==============================================================