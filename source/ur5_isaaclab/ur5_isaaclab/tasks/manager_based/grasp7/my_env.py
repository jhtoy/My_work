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
        
        # 每个仿真环境的任务阶段，抓取0/提升高度1
        self.task_phrase = torch.zeros(cfg.scene.num_envs, device=cfg.sim.device, dtype=torch.float32)
        # 初始化观测中需要用到的 first_graspgen
        self.first_grasp_gen = torch.zeros(cfg.scene.num_envs, 4, 4, device=cfg.sim.device, dtype=torch.float32)


        # 记录每轮是否是第一次使用graspgen生成抓取点
        self.first_graspgen = torch.zeros(cfg.scene.num_envs, device=cfg.sim.device, dtype=torch.float32)
        
        # 跳过每次训练的第一帧，因为相机没有准备好
        self.camera_first = torch.zeros(cfg.scene.num_envs, device=cfg.sim.device, dtype=torch.float32)
        
        # # # 这里再每轮前10步都是graspgen生成抓取点的时间，做一个延时，避免因为仿真生成的时候，仿真渲染延迟导致相机拍不到物体
        # self.camera_graspgen_time = torch.zeros(cfg.scene.num_envs, device=cfg.sim.device, dtype=torch.float32)
        self.point_count = 100
        self.Down_points = torch.zeros(cfg.scene.num_envs, self.point_count*3, dtype=torch.float32, device=cfg.sim.device)
        self.episode_length_buf = torch.zeros(cfg.scene.num_envs, device=cfg.sim.device, dtype=torch.long)
        
        
        # 这里创建一个用于状态观测的graspgen中心抓取点
        self.graspgen_center = torch.zeros(cfg.scene.num_envs, 4, 4, device=cfg.sim.device, dtype=torch.float32)
        self.graspgen_center_pos_quat = torch.zeros(cfg.scene.num_envs, 4, 4, device=cfg.sim.device, dtype=torch.float32)
        super().__init__(cfg=cfg)
        
        
        # # 每个仿真环境的任务阶段，抓取0/提升高度1
        # self.task_phrase = torch.zeros(cfg.scene.num_envs, device=cfg.sim.device, dtype=torch.long)
        
        # 夹爪闭合前的准备阶段计时
        # self.prepare_time = torch.zeros(cfg.scene.num_envs, device=cfg.sim.device, dtype=torch.long)
        
        # 记录每个子环境“本回合已走步数”，用于 truncated 判断
        
        
        # 环境中的接触传感器
        # self.contact_sensor = self.scene["contact_forces"]
        # 外力记录
        # self.force_record = [0 for i in range(cfg.scene.num_envs)]

        # 记录已经失败的环境,成功1 / 失败0
        self.fail_env = torch.zeros(cfg.scene.num_envs, device=cfg.sim.device, dtype=torch.long)
        self.fail_env[:] = 1
        
        # 每个环境中保持夹取物体的时间
        self.grasp_duration_time = torch.zeros(cfg.scene.num_envs, device=cfg.sim.device, dtype=torch.long)







    def step(self, action: torch.Tensor) -> VecEnvStepReturn:

        # process actions，确保传入的动作的shape永远正确
        
        action = action.view(-1, 7)
        # print(f"env中的action是{action}, 此时的env数是{self.episode_length_buf}")
        # print(f"action是{action},shape是{action.shape}")
        self.action_manager.process_action(action.to(self.device))

        self.recorder_manager.record_pre_step()

        # check if we need to do rendering within the physics loop
        # note: checked here once to avoid multiple checks within the loop
        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()

        # perform physics stepping
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            # set actions into buffers
            # self.action_manager.apply_action()
            if self.episode_length_buf[0]<=7:
                self.action_manager.apply_action()
            # set actions into simulator
            self.scene.write_data_to_sim()
            # simulate
            self.sim.step(render=False)
            # render between steps only if the GUI or an RTX sensor needs it
            # note: we assume the render interval to be the shortest accepted rendering interval.
            #    If a camera needs rendering at a faster frequency, this will lead to unexpected behavior.
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render()
            # update buffers at sim dt
            self.scene.update(dt=self.physics_dt)
            
            
        # 在观测中，前1步不动只使用graspgen预测抓取点
        self.first_graspgen = torch.where(
            # self.episode_length_buf==1,
            self.episode_length_buf==1+5,
            1, 
            0
        )

        
        # post-step:
        # -- update env counters (used for curriculum generation)
        self.episode_length_buf += 1  # step in current episode (per env)
        self.common_step_counter += 1  # total step (common for all envs)
        
        
        # 统计准备时间超过90步还在抓取的的环境，并且更新action_manager中的失败环境，失败的环境就是 1 
        self.fail_env = torch.where(
            (self.episode_length_buf > 90) & (self.task_phrase==0),
            0,
            1
        )

        
        grasp_class = self.action_manager._terms["grasp_action"]
        grasp_class.fail_time = self.fail_env

        '''
        测试设置
        '''
        # self.task_phrase = torch.where(
        #     self.episode_length_buf>85,
        #     1.0,
        #     0.0
        # )
        
        
        
        # print(f"任务阶段是{self.task_phrase}")
        # # 对已经满足条件的环境，标记为准备结束，就是contact传感器同时接触
        # contact_record = self.contact_sensor.data.net_forces_w       #(num_envs*num, bodys, 3)
        # ready_envs = (contact_record != 0).all(dim=(1, 2))
        # self.task_phrase = (ready_envs|grasp_class.action_true)
        self.task_phrase = grasp_class.action_true    
        # print(f"任务阶段更新是{grasp_class.action_true}")
        
        
        
        
        # -- check terminations
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        # -- reward computation
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)

        if len(self.recorder_manager.active_terms) > 0:
            # update observations for recording if needed
            self.obs_buf = self.observation_manager.compute()
            self.recorder_manager.record_post_step()

        # -- reset envs that terminated/timed-out and log the episode information
        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            # trigger recorder terms for pre-reset calls
            self.recorder_manager.record_pre_reset(reset_env_ids)

            self._reset_idx(reset_env_ids)
            # update articulation kinematics
            self.scene.write_data_to_sim()
            self.sim.forward()

            # if sensors are added to the scene, make sure we render to reflect changes in reset
            if self.sim.has_rtx_sensors() and self.cfg.rerender_on_reset:
                self.sim.render()

            # trigger recorder terms for post-reset calls
            self.recorder_manager.record_post_reset(reset_env_ids)

        # -- update command
        self.command_manager.compute(dt=self.step_dt)
        # -- step interval events
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        # -- compute observations
        # note: done after reset to get the correct observations for reset envs


        self.obs_buf = self.observation_manager.compute()

        # return observations, rewards, resets and extras
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras



 
        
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
        grasp_class = self.action_manager._terms["grasp_action"]
        grasp_class.action_true[env_ids] = 0.0
        self.first_graspgen[env_ids]=0.0
        # grasp_class.camera_wait_time[env_ids]=0.0          # 重置相机观测时间
        # self.camera_graspgen_time[env_ids]=0.0
        self.task_phrase[env_ids]=0
        
        robot = self.scene["robot"]
        joint_ids, joint_names = robot.find_joints(["panda_finger_joint1", "panda_finger_joint2"])


        close_joint = torch.tensor([[0.04, 0.04]],            # (1, 2)  单环境、单关节
                                    dtype=torch.float32,
                                    device=self.device)
        close_joint_force = torch.tensor([[0.0, 0.0]],            # (1, 2)  单环境、单关节
                                    dtype=torch.float32,
                                    device=self.device)    
        robot.set_joint_position_target(close_joint, joint_ids=joint_ids, env_ids=env_ids)
        robot.set_joint_effort_target(close_joint_force, joint_ids=joint_ids, env_ids=env_ids)
        self.Down_points[env_ids] = torch.zeros_like(self.Down_points[env_ids])
        self.grasp_duration_time[env_ids] = 0
        
        # # ====================== 关键修复：添加以下两行 ======================
        # # 1. 将应用状态写入物理引擎
        # self.scene.write_data_to_sim()
        # # 2. 执行一次物理步进以同步状态
        # self.sim.step(render=False)
        # # 3. 更新场景状态
        # self.scene.update(dt=self.physics_dt)
        # # ==============================================================