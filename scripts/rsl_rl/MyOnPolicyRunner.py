# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import statistics
import time
import torch
from collections import deque

import rsl_rl
# from rsl_rl.algorithms import PPO
from rsl_rl.algorithms import  Distillation
from rsl_rl.env import VecEnv
from rsl_rl.modules import (
    ActorCritic,
    ActorCriticRecurrent,
    EmpiricalNormalization,
    StudentTeacher,
    StudentTeacherRecurrent,
)
from rsl_rl.utils import store_code_state
import sys
sys.path.append("/workspace/lib/ur5_isaaclab/scripts/rsl_rl")
from MyPPO import PPO

class MyPolicyrunner:
    """On-policy runner for training and evaluation."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env

        # check if multi-gpu is enabled
        self._configure_multi_gpu()

        # resolve training type depending on the algorithm
        if self.alg_cfg["class_name"] == "PPO":
            self.training_type = "rl"
        elif self.alg_cfg["class_name"] == "Distillation":
            self.training_type = "distillation"
        else:
            raise ValueError(f"Training type not found for algorithm {self.alg_cfg['class_name']}.")

        # resolve dimensions of observations
        obs, extras = self.env.get_observations()
        num_obs = obs.shape[1]

        # resolve type of privileged observations
        if self.training_type == "rl":
            if "critic" in extras["observations"]:
                self.privileged_obs_type = "critic"  # actor-critic reinforcement learnig, e.g., PPO
            else:
                self.privileged_obs_type = None
        if self.training_type == "distillation":
            if "teacher" in extras["observations"]:
                self.privileged_obs_type = "teacher"  # policy distillation
            else:
                self.privileged_obs_type = None

        # resolve dimensions of privileged observations
        if self.privileged_obs_type is not None:
            num_privileged_obs = extras["observations"][self.privileged_obs_type].shape[1]
        else:
            num_privileged_obs = num_obs

        # evaluate the policy class
        policy_class = eval(self.policy_cfg.pop("class_name"))
        policy: ActorCritic | ActorCriticRecurrent | StudentTeacher | StudentTeacherRecurrent = policy_class(
            num_obs, num_privileged_obs, self.env.num_actions, **self.policy_cfg
        ).to(self.device)

        # resolve dimension of rnd gated state
        if "rnd_cfg" in self.alg_cfg and self.alg_cfg["rnd_cfg"] is not None:
            # check if rnd gated state is present
            rnd_state = extras["observations"].get("rnd_state")
            if rnd_state is None:
                raise ValueError("Observations for the key 'rnd_state' not found in infos['observations'].")
            # get dimension of rnd gated state
            num_rnd_state = rnd_state.shape[1]
            # add rnd gated state to config
            self.alg_cfg["rnd_cfg"]["num_states"] = num_rnd_state
            # scale down the rnd weight with timestep (similar to how rewards are scaled down in legged_gym envs)
            self.alg_cfg["rnd_cfg"]["weight"] *= env.unwrapped.step_dt

        # if using symmetry then pass the environment config object
        if "symmetry_cfg" in self.alg_cfg and self.alg_cfg["symmetry_cfg"] is not None:
            # this is used by the symmetry function for handling different observation terms
            self.alg_cfg["symmetry_cfg"]["_env"] = env

        # initialize algorithm
        alg_class = eval(self.alg_cfg.pop("class_name"))
        self.alg: PPO | Distillation = PPO(policy, device=self.device, **self.alg_cfg, multi_gpu_cfg=self.multi_gpu_cfg)

        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.empirical_normalization = self.cfg["empirical_normalization"]
        if self.empirical_normalization:
            self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=1.0e8).to(self.device)
            self.privileged_obs_normalizer = EmpiricalNormalization(shape=[num_privileged_obs], until=1.0e8).to(
                self.device
            )
        else:
            self.obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
            self.privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization

        # init storage and model
        self.alg.init_storage(
            self.training_type,
            self.env.num_envs,
            self.num_steps_per_env,
            [num_obs],
            [num_privileged_obs],
            [self.env.num_actions],
        )

        # Decide whether to disable logging
        # We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0
        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        """
        主训练循环方法，执行强化学习策略的训练流程
        :param num_learning_iterations: 总训练迭代次数
        :param init_at_random_ep_len: 是否随机初始化episode长度以增加探索性
        """
        
        # 初始化训练日志记录器（Tensorboard/Neptune/Wandb）
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # 从配置文件中获取日志记录器类型，默认为tensorboard
            self.logger_type = self.cfg.get("logger", "tensorboard")
            # 转换为小写以确保比较时的一致性
            self.logger_type = self.logger_type.lower()

            # 如果使用Neptune日志记录器（云端实验管理工具）
            if self.logger_type == "neptune":
                # 导入Neptune日志记录器模块
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter
                # 创建Neptune日志记录器实例，设置日志刷新间隔为10秒
                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                # 记录环境、算法和策略的配置参数
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            
            # 如果使用Weights & Biases日志记录器
            elif self.logger_type == "wandb":
                # 导入Wandb日志记录器模块
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter
                # 创建Wandb日志记录器实例
                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                # 记录所有配置信息
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            
            # 如果使用Tensorboard日志记录器（默认）
            elif self.logger_type == "tensorboard":
                # 导入PyTorch的Tensorboard模块
                from torch.utils.tensorboard import SummaryWriter
                # 创建标准Tensorboard日志记录器
                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                # 如果指定的日志记录器类型不支持，抛出错误
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

        # 知识蒸馏训练模式下的教师模型检查
        if self.training_type == "distillation" and not self.alg.policy.loaded_teacher:
            # 确保教师模型参数已加载，否则无法执行蒸馏
            raise ValueError("Teacher model parameters not loaded. Please load a teacher model to distill.")

        # 随机初始化episode长度以增加训练初期的探索性
        if init_at_random_ep_len:
            # 使用torch.randint_like生成随机整数，范围为[0, max_episode_length)
            # 这会使每个环境从不同的episode阶段开始，增加经验多样性
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # 获取初始观察值，开始训练循环
        obs, extras = self.env.get_observations()
        # 从extras中提取特权观察值（privileged observations），如果不可用则使用普通观察值
        # 特权观察值包含训练时可用的额外信息（如真实状态），推理时不可用
        privileged_obs = extras["observations"].get(self.privileged_obs_type, obs)
        # 将观察值张量移动到指定设备（GPU/CPU）
        obs, privileged_obs = obs.to(self.device), privileged_obs.to(self.device)
        # 切换模型到训练模式（启用dropout、batch normalization等训练特性）
        self.train_mode()

        # 初始化用于记录训练统计信息的缓冲区
        ep_infos = []  # 存储episode信息的列表
        rewbuffer = deque(maxlen=100)  # 最近100个episode的奖励双端队列
        lenbuffer = deque(maxlen=100)  # 最近100个episode长度的双端队列
        # 记录当前正在进行的episode的累计奖励
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        # 记录当前正在进行的episode长度
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # 如果使用RND（Random Network Distillation）内在奖励机制
        if self.alg.rnd:
            # 创建额外的缓冲区来分别跟踪外在奖励和内在奖励
            erewbuffer = deque(maxlen=100)  # 外在奖励缓冲区
            irewbuffer = deque(maxlen=100)  # 内在奖励缓冲区
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # 分布式训练环境下的参数同步
        if self.is_distributed:
            # 打印当前进程的GPU全局排名
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            # 广播模型参数确保所有进程从相同权重开始
            self.alg.broadcast_parameters()
            # TODO: 是否需要同步经验归一化器？目前认为它们会渐近收敛到相同值，因此暂不同步

        # 开始主训练循环
        start_iter = self.current_learning_iteration  # 获取当前训练迭代次数作为起始点
        tot_iter = start_iter + num_learning_iterations  # 计算总的目标迭代次数
        for it in range(start_iter, tot_iter):  # 遍历每个训练迭代
            start = time.time()  # 记录本次迭代开始时间
            
            # ============ 经验收集阶段（Rollout） ============
            with torch.inference_mode():  # 禁用梯度计算，提高性能并减少内存使用
                # 在每个环境中执行固定步数的交互
                for _ in range(self.num_steps_per_env):
                    # 使用当前策略根据观察值采样动作
                    # 这里的obs是第n-1轮计算得出的next_obs
                    # print(f"1111111111111111111111111111111111111111111111111111111111111111当前动作是第{self.env.episode_length_buf}轮")
                    actions = self.alg.act(obs, privileged_obs, self.env.episode_length_buf, self.env.num_envs)
                    
                    # 在环境中执行动作，获取下一个观察值、奖励和完成标志
                    obs, rewards, dones, infos = self.env.step(actions.to(self.env.device))
                    # print(f"、、、、、、、、、、、、、、、、、、、、、、、、、、、、当前动作是第{self.env.episode_length_buf}轮")
                    # 将所有返回数据移动到训练设备
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    
                    # 对观察值进行归一化处理，稳定训练过程
                    obs = self.obs_normalizer(obs)
                    
                    # 如果有特权观察值，同样进行归一化
                    if self.privileged_obs_type is not None:
                        privileged_obs = self.privileged_obs_normalizer(
                            infos["observations"][self.privileged_obs_type].to(self.device)
                        )
                    else:
                        # 否则使用普通观察值作为特权观察值
                        privileged_obs = obs

                    # 处理环境步，存储经验到buffer并更新策略状态,这里加入的是第n-1轮的数据
                    self.alg.process_env_step(rewards, dones, infos, self.env.episode_length_buf)

                    # 提取内在奖励（仅用于日志记录）
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None

                    # ============ 统计信息记录 ============
                    if self.log_dir is not None:
                        # 从infos中提取episode结束信息（奖励、长度等）
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])
                        
                        # 更新奖励累计值
                        if self.alg.rnd:
                            cur_ereward_sum += rewards  # 累计外在奖励
                            cur_ireward_sum += intrinsic_rewards  # 累计内在奖励
                            cur_reward_sum += rewards + intrinsic_rewards  # 总奖励 = 外在 + 内在
                        else:
                            cur_reward_sum += rewards  # 无内在奖励时直接累计总奖励
                        
                        # 更新episode长度
                        cur_episode_length += 1
                        
                        # ============ 处理完成的episode ============
                        # 找出所有完成的episode索引（dones > 0）
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        
                        # 将完成的episode统计信息添加到缓冲区
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        
                        # 重置已完成episode的累计值
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                        
                        # 如果有内在奖励，同样重置其累计值
                        if self.alg.rnd:
                            erewbuffer.extend(cur_ereward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            irewbuffer.extend(cur_ireward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            cur_ereward_sum[new_ids] = 0
                            cur_ireward_sum[new_ids] = 0

                    stop = time.time()  # 记录经验收集阶段结束时间
                    collection_time = stop - start  # 计算经验收集耗时
                    start = stop  # 重置计时器

                    # 计算Returns（回报）用于RL训练
                    if self.training_type == "rl":
                        self.alg.compute_returns(privileged_obs)

            # ============ 策略更新阶段 ============
            loss_dict = self.alg.update()  # 执行策略网络的梯度更新，返回损失字典
            
            stop = time.time()  # 记录策略更新阶段结束时间
            learn_time = stop - start  # 计算策略更新耗时
            
            self.current_learning_iteration = it  # 更新当前迭代次数

            # ============ 日志记录和模型保存 ============
            if self.log_dir is not None and not self.disable_logs:
                # 记录本次迭代的统计信息（包括时间、奖励、损失等）
                self.log(locals())
                
                # 按照设定间隔保存模型检查点
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # 清空episode信息列表，准备下一轮收集
            ep_infos.clear()
            
            # 在第一次迭代时保存代码状态
            if it == start_iter and not self.disable_logs:
                # 获取所有Git仓库的差异文件路径
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                
                # 如果可能，将这些文件上传到wandb/neptune
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # ============ 训练结束后的最终操作 ============
        if self.log_dir is not None and not self.disable_logs:
            # 保存最终训练完成的模型
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))
            
            
            
            
            
            
            
            
            
            
            

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        # Compute the collection size
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        # Update total time-steps and time
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        # -- Episode info
        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    # handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                # log to logger and terminal
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        mean_std = self.alg.policy.action_std.mean()
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        # -- Losses
        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])

        # -- Policy
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])

        # -- Performance
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        # -- Training
        if len(locs["rewbuffer"]) > 0:
            # separate logging for intrinsic and extrinsic rewards
            if self.alg.rnd:
                self.writer.add_scalar("Rnd/mean_extrinsic_reward", statistics.mean(locs["erewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/mean_intrinsic_reward", statistics.mean(locs["irewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/weight", self.alg.rnd.weight, locs["it"])
            # everything else
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(locs["rewbuffer"]), self.tot_time)
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                )

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            # -- Losses
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'Mean {key} loss:':>{pad}} {value:.4f}\n"""
            # -- Rewards
            if self.alg.rnd:
                log_string += (
                    f"""{'Mean extrinsic reward:':>{pad}} {statistics.mean(locs['erewbuffer']):.2f}\n"""
                    f"""{'Mean intrinsic reward:':>{pad}} {statistics.mean(locs['irewbuffer']):.2f}\n"""
                )
            log_string += f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
            # -- episode info
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{'ETA:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time / (locs['it'] - locs['start_iter'] + 1) * (
                               locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])))}\n"""
        )
        print(log_string)

    def save(self, path: str, infos=None):
        # -- Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_actor_state_dict": self.alg.optimizer_actor.state_dict(),
            "optimizer_critic_state_dict": self.alg.optimizer_critic.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        # -- Save RND model if used
        if self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        # -- Save observation normalizer if used
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["privileged_obs_norm_state_dict"] = self.privileged_obs_normalizer.state_dict()

        # save model
        torch.save(saved_dict, path)

        # upload model to external logging service
        if self.logger_type in ["neptune", "wandb"] and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True):
        loaded_dict = torch.load(path, weights_only=False)
        # -- Load model
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        # -- Load RND model if used
        if self.alg.rnd:
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        # -- Load observation normalizer if used
        if self.empirical_normalization:
            if resumed_training:
                # if a previous training is resumed, the actor/student normalizer is loaded for the actor/student
                # and the critic/teacher normalizer is loaded for the critic/teacher
                self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["privileged_obs_norm_state_dict"])
            else:
                # if the training is not resumed but a model is loaded, this run must be distillation training following
                # an rl training. Thus the actor normalizer is loaded for the teacher model. The student's normalizer
                # is not loaded, as the observation space could differ from the previous rl training.
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
        # -- load optimizer if used
        if load_optimizer and resumed_training:
            # -- algorithm optimizer
            # self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            self.alg.optimizer_actor.load_state_dict(loaded_dict["optimizer_actor_state_dict"])
            self.alg.optimizer_critic.load_state_dict(loaded_dict["optimizer_critic_state_dict"])
            # -- RND optimizer if used
            if self.alg.rnd:
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        # -- load current learning iteration
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict["infos"]

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.policy.to(device)
        policy = self.alg.policy.act_inference
        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)
            policy = lambda x: self.alg.policy.act_inference(self.obs_normalizer(x))  # noqa: E731
        return policy

    def train_mode(self):
        # -- PPO
        self.alg.policy.train()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.train()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.train()
            self.privileged_obs_normalizer.train()

    def eval_mode(self):
        # -- PPO
        self.alg.policy.eval()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.eval()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.eval()
            self.privileged_obs_normalizer.eval()

    def add_git_repo_to_log(self, repo_file_path):
        self.git_status_repos.append(repo_file_path)

    """
    Helper functions.
    """

    def _configure_multi_gpu(self):
        """Configure multi-gpu training."""
        # check if distributed training is enabled
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1

        # if not distributed training, set local and global rank to 0 and return
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.multi_gpu_cfg = None
            return

        # get rank and world size
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))

        # make a configuration dictionary
        self.multi_gpu_cfg = {
            "global_rank": self.gpu_global_rank,  # rank of the main process
            "local_rank": self.gpu_local_rank,  # rank of the current process
            "world_size": self.gpu_world_size,  # total number of processes
        }

        # check if user has device specified for local rank
        if self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'.")
        # validate multi-gpu configuration
        if self.gpu_local_rank >= self.gpu_world_size:
            raise ValueError(f"Local rank '{self.gpu_local_rank}' is greater than or equal to world size '{self.gpu_world_size}'.")
        if self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(f"Global rank '{self.gpu_global_rank}' is greater than or equal to world size '{self.gpu_world_size}'.")

        # initialize torch distributed
        torch.distributed.init_process_group(
            backend="nccl", rank=self.gpu_global_rank, world_size=self.gpu_world_size
        )
        # set device to the local rank
        torch.cuda.set_device(self.gpu_local_rank)
