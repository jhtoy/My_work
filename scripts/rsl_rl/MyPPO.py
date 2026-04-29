# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain

from rsl_rl.modules import ActorCritic
from rsl_rl.modules.rnd import RandomNetworkDistillation
# from rsl_rl.storage import RolloutStorage

from rsl_rl.utils import string_to_callable
import sys
sys.path.append("/workspace/lib/ur5_isaaclab/scripts/rsl_rl")
from storage import RolloutStorage

class PPO:
    """Proximal Policy Optimization algorithm (https://arxiv.org/abs/1707.06347)."""

    policy: ActorCritic
    """The actor critic module."""

    def __init__(
        self,
        policy,
        num_learning_epochs=1,
        num_mini_batches=1,
        clip_param=0.2,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.0,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        device="cpu",
        normalize_advantage_per_mini_batch=False,
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ):
        # device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg is not None:
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_cfg.get("learning_rate", 1e-3))
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            # Check if symmetry is enabled
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            # Print that we are not using symmetry
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            # If function is a string then resolve it to a function
            if isinstance(symmetry_cfg["data_augmentation_func"], str):
                symmetry_cfg["data_augmentation_func"] = string_to_callable(symmetry_cfg["data_augmentation_func"])
            # Check valid configuration
            if symmetry_cfg["use_data_augmentation"] and not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    "Data augmentation enabled but the function is not callable:"
                    f" {symmetry_cfg['data_augmentation_func']}"
                )
            # Store symmetry configuration
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # PPO components
        self.policy = policy
        self.policy.to(self.device)
        # Create optimizer
        # self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.optimizer_actor = optim.Adam(self.policy.actor.parameters(), lr=learning_rate)
        self.critic_learning_rate=0.000075
        self.optimizer_critic = optim.Adam(self.policy.critic.parameters(), lr=self.critic_learning_rate)
        # Create rollout storage
        self.storage: RolloutStorage = None  # type: ignore
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch
        
        self.last_action = torch.zeros(2, 7, device = self.device)

    def init_storage(
        self, training_type, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, actions_shape
    ):
        # create memory for RND as well :)
        if self.rnd:
            rnd_state_shape = [self.rnd.num_states]
        else:
            rnd_state_shape = None
        # create rollout storage
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            actions_shape,
            rnd_state_shape,
            self.device,
        )







    '''
    下面是需修改的函数
    '''
    # def act(self, obs, critic_obs):
    #     """
    #     策略动作选择方法：根据观察值计算并返回动作，同时记录transition相关信息
    #     :param obs: 观测值（用于actor）
    #     :param critic_obs: 用于critic的观察值（可能包含特权信息）
    #     """
        
    #     # 如果策略是循环神经网络（RNN/LSTM），则需要保存当前隐藏状态
    #     # 这用于在序列数据中保持时间维度上的状态传递
    #     if self.policy.is_recurrent:
    #         # 获取策略网络当前的隐藏状态（如LSTM的hidden/cell state）
    #         # 这些状态将在下一次前向传播时使用
    #         self.transition.hidden_states = self.policy.get_hidden_states()
        
    #     # 计算动作和价值：调用策略网络进行前向传播
    #     # 这是强化学习的核心，actor根据观察决定采取什么动作
    #     print(f"轨迹是{self.transition}")
    #     print(f"轨迹的动作是{self.transition.actions}")
    #     self.transition.actions = self.policy.act(obs).detach()
    #     print(f"轨迹的动作是{self.transition.actions}")
    #     print('+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
    #     # 计算状态价值函数V(s)，用于评估当前状态的好坏
    #     self.transition.values = self.policy.evaluate(critic_obs).detach()
    #     # 计算所选动作的对数概率，用于PPO等策略梯度方法的重要性采样
    #     self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
    #     # 记录动作分布的均值，用于分析策略行为和调试
    #     self.transition.action_mean = self.policy.action_mean.detach()
    #     # 记录动作分布的标准差，反映策略探索程度（std越大探索越强）
    #     self.transition.action_sigma = self.policy.action_std.detach()
        
    #     # 必须在执行env.step()之前记录观察和critic观察
    #     # 因为step后这些值会被覆盖，而后续计算优势函数等需要这些原始观察
    #     self.transition.observations = obs
    #     self.transition.privileged_observations = critic_obs
        
    #     # 返回计算出的动作，将被发送到环境执行
    #     return self.transition.actions



    def act(self, obs, critic_obs, episode_length_buf, env_nums):
        """
        策略动作选择方法：根据观察值计算并返回动作，同时记录transition相关信息
        :param obs: 观测值（用于actor）
        :param critic_obs: 用于critic的观察值（可能包含特权信息）
        """
        
        # 如果策略是循环神经网络（RNN/LSTM），则需要保存当前隐藏状态
        # 这用于在序列数据中保持时间维度上的状态传递
        if self.policy.is_recurrent:
            # 获取策略网络当前的隐藏状态（如LSTM的hidden/cell state）
            # 这些状态将在下一次前向传播时使用
            self.transition.hidden_states = self.policy.get_hidden_states()
        
        # 计算动作和价值：调用策略网络进行前向传播
        # 这是强化学习的核心，actor根据观察决定采取什么动作
        # print(f"轨迹是的{self.transition}")
        # print(f"轨迹的动作是{self.transition.actions}")
        # self.transition.actions = self.policy.act(obs).detach()
        # self.transition.actions = self.policy.act(obs).detach() if episode_length_buf[0]<3 else self.transition.actions
        # self.transition.actions = self.policy.act(obs).detach() if self.transition.actions==None else self.transition.actions
        no_op = torch.zeros(env_nums, 7, dtype=torch.float32, device=self.device) 
        no_op[:, 3:4] = 1
        
        '''
        这里再仿真中，第一步相机没有渲染出来，所以第一步的轨迹不能要，这里rl输出两步有效轨迹
        '''
        self.transition.actions = self.policy.act(obs).detach() if episode_length_buf[0]<=2 else no_op 
        # self.transition.actions = self.policy.act(obs).detach() if episode_length_buf[0]==1 else no_op 
        # print(f"111111111111111111111111111111111111111111111111rl轨迹采用的动作是{self.transition.actions},当前是第{episode_length_buf[0]}轮的动作")
        
        # self.last_action = self.policy.act(obs).detach() if episode_length_buf[0]==0 else self.last_action
        # self.transition.actions = self.last_action
        # print(f"轨迹的动作是{self.transition.actions}")
       
        # 计算状态价值函数V(s)，用于评估当前状态的好坏
        self.transition.values = self.policy.evaluate(critic_obs).detach()
        # 计算所选动作的对数概率，用于PPO等策略梯度方法的重要性采样
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        # 记录动作分布的均值，用于分析策略行为和调试
        self.transition.action_mean = self.policy.action_mean.detach()
        # 记录动作分布的标准差，反映策略探索程度（std越大探索越强）
        self.transition.action_sigma = self.policy.action_std.detach()
        
        # 必须在执行env.step()之前记录观察和critic观察
        # 因为step后这些值会被覆盖，而后续计算优势函数等需要这些原始观察
        self.transition.observations = obs
        # print(f"轨迹的观测状态时{self.transition.observations}")
        self.transition.privileged_observations = critic_obs
        
        # 返回计算出的动作，将被发送到环境执行
        return self.transition.actions




    '''
    以下是必须修改的代码
    '''
    # def process_env_step(self, rewards, dones, infos):
    #     """
    #     处理环境步的结果：记录transition数据，处理奖励，准备存入经验缓冲区
    #     :param rewards: 外在奖励
    #     :param dones: 终止标志（1表示episode结束）
    #     :param infos: 额外信息字典
    #     """
    #     # 记录奖励和终止状态到transition对象
    #     # 使用.clone()深拷贝，因为后续会根据timeout情况修改奖励
    #     self.transition.rewards = rewards.clone()
    #     self.transition.dones = dones

    #     # 计算内在奖励（RND机制）并添加到外在奖励
    #     if self.rnd:
    #         # 从infos中获取RND模块需要的观察状态
    #         # rnd_state通常是经过门控和归一化处理的观察
    #         rnd_state = infos["observations"]["rnd_state"]
            
    #         # 通过RND网络计算内在奖励（好奇心驱动）
    #         # 内在奖励 = RND目标网络与预测网络的预测误差
    #         # rnd_state是归一化后的门控状态
    #         self.intrinsic_rewards, rnd_state = self.rnd.get_intrinsic_reward(rnd_state)
            
    #         # 将内在奖励加到外在奖励上，形成总奖励
    #         # 这鼓励智能体探索未知状态，增加探索效率
    #         self.transition.rewards += self.intrinsic_rewards
            
    #         # 记录RND状态，用于后续分析和调试
    #         self.transition.rnd_state = rnd_state.clone()

    #     # 处理超时（timeout）情况的bootstraping
    #     # 当episode因达到最大长度而结束时，不应视为真正的终止
    #     # 需要使用价值函数进行bootstrapping，避免价值估计偏差
    #     if "time_outs" in infos:
    #         # rewards += gamma * V(s') * (1 - time_outs)
    #         # 只有当time_outs=1（超时）时才添加bootstrap项
    #         # 这确保了即使episode结束，如果是因为超时，仍考虑后续潜在价值
    #         self.transition.rewards += self.gamma * torch.squeeze(
    #             self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device), 1
    #         )

    #     # 将完整的transition记录添加到经验存储缓冲区
    #     # 存储后可用于后续的策略更新（如PPO的多个epoch训练）
    #     self.storage.add_transitions(self.transition)
        
    #     # 清空transition对象，准备存储下一个时间步的数据
    #     # 这防止数据混淆和内存泄漏
    #     self.transition.clear()
        
    #     # 重置策略网络的状态（如RNN的隐藏状态）
    #     # 对于结束的episode（dones=1），重置对应环境的网络状态
    #     self.policy.reset(dones)

    def process_env_step(self, rewards, dones, infos, episode_length_buf):
        """
        处理环境步的结果：记录transition数据，处理奖励，准备存入经验缓冲区
        :param rewards: 外在奖励
        :param dones: 终止标志（1表示episode结束）
        :param infos: 额外信息字典
        """
        # 记录奖励和终止状态到transition对象
        # 使用.clone()深拷贝，因为后续会根据timeout情况修改奖励
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # print(f"轨迹的奖励是{self.transition.rewards}")
        # print(f"轨迹的dones是{self.transition.dones}")
        # 计算内在奖励（RND机制）并添加到外在奖励
        if self.rnd:
            # 从infos中获取RND模块需要的观察状态
            # rnd_state通常是经过门控和归一化处理的观察
            rnd_state = infos["observations"]["rnd_state"]
            
            # 通过RND网络计算内在奖励（好奇心驱动）
            # 内在奖励 = RND目标网络与预测网络的预测误差
            # rnd_state是归一化后的门控状态
            self.intrinsic_rewards, rnd_state = self.rnd.get_intrinsic_reward(rnd_state)
            
            # 将内在奖励加到外在奖励上，形成总奖励
            # 这鼓励智能体探索未知状态，增加探索效率
            self.transition.rewards += self.intrinsic_rewards
            
            # 记录RND状态，用于后续分析和调试
            self.transition.rnd_state = rnd_state.clone()

        # 处理超时（timeout）情况的bootstraping
        # 当episode因达到最大长度而结束时，不应视为真正的终止
        # 需要使用价值函数进行bootstrapping，避免价值估计偏差
        if "time_outs" in infos:
            # rewards += gamma * V(s') * (1 - time_outs)
            # 只有当time_outs=1（超时）时才添加bootstrap项
            # 这确保了即使episode结束，如果是因为超时，仍考虑后续潜在价值
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device), 1
            )

        # print('+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
        # if torch.any(dones==1):
        # # 将完整的transition记录添加到经验存储缓冲区
        # # 存储后可用于后续的策略更新（如PPO的多个epoch训练）
        #     # print("33333333333333333333333333333333333333333333333333333333333333333333333333333333333")
        #     # print(f"轨迹的动作是{self.transition.actions}")
        #     # print(f"轨迹的奖励是{self.transition.rewards}")
        #     # print(f"轨迹的观测状态时{self.transition.observations}")
        #     self.storage.add_transitions(self.transition)
        #     # 清空transition对象，准备存储下一个时间步的数据
        #     # 这防止数据混淆和内存泄漏
        #     self.transition.clear()
        
        
        if episode_length_buf[0]!=1 and episode_length_buf[0]!=2:
            # print(f"123456789123456789123456789123456789123456789123456789123456789,加入buffer中的轮次是{episode_length_buf}")
            self.storage.add_transitions(self.transition)
                # 清空transition对象，准备存储下一个时间步的数据
                # 这防止数据混淆和内存泄漏
        self.transition.clear()        
            
        # print(f"************************存储显示************************")
        # print(f"当前是第{episode_length_buf[0]}步")
        # print(f"self.storage.actions是{self.storage.actions}")
        
        
        # 重置策略网络的状态（如RNN的隐藏状态）
        # 对于结束的episode（dones=1），重置对应环境的网络状态
        self.policy.reset(dones)








    def compute_returns(self, last_critic_obs):
        # compute value for the last step
        last_values = self.policy.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(
            last_values, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )


    '''
    这里为了任务做了改进，在计算策略损失的时候，并不是将所有的动作都拿来做策略损失，而是将除了no-op以外的动作拿来做损失
    '''
    def update(self):  # noqa: C901
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        # -- RND loss
        if self.rnd:
            mean_rnd_loss = 0
        else:
            mean_rnd_loss = None
        # -- Symmetry loss
        if self.symmetry:
            mean_symmetry_loss = 0
        else:
            mean_symmetry_loss = None

        # generator for mini batches
        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        
        nnnnn = 0
        # iterate over batches
        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
            rnd_state_batch,
        ) in generator:

            # number of augmentations per sample
            # we start with 1 and increase it if we use symmetry augmentation
            num_aug = 1
            # original batch size
            original_batch_size = obs_batch.shape[0]

            # # check if we should normalize advantages per mini batch
            # if self.normalize_advantage_per_mini_batch:
            #     with torch.no_grad():
            #         advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)
            nnnnn += 1
            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # returned shape: [batch_size * num_aug, ...]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch, actions=actions_batch, env=self.symmetry["_env"], obs_type="policy"
                )
                critic_obs_batch, _ = data_augmentation_func(
                    obs=critic_obs_batch, actions=None, env=self.symmetry["_env"], obs_type="critic"
                )
                # compute number of augmentations per sample
                num_aug = int(obs_batch.shape[0] / original_batch_size)
                # repeat the rest of the batch
                # -- actor
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                # -- critic
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: we need to do this because we updated the policy with the new parameters
            # -- actor
            '''
            这里就需要开始修改，采用输出动作的状态重新计算正态分布的
            '''
            # print(f"参与更新的状态是{obs_batch}")
            # print(f"参与更新的状态shape是{obs_batch.shape}")
            # target = torch.tensor([0.0000, 0.0000, 0.0000, 1.0000, 0.0000, 0.0000, 0.0000], dtype=torch.float32, device=self.device)
            # indices = torch.where(~torch.all(actions_batch == target, dim=1))[0]

            self.policy.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])         # 更新策略的mean和std，(original_batch_size, action_dim)
            # print(f"参与更新的动作是{actions_batch}***************************************************************************************************************************************")
            # print(f"参与更新的动作的shape{actions_batch.shape}")
            # print(f"参与更新的动作概率是{old_actions_log_prob_batch}")
            # print(f"更新{nnnnn}轮")
            '''
            这里做出的修改是将no-op动作去掉，不参与策略网络损失,这里提取出来参与更新的动作actions_batch1，和参与更新的旧动作的概率old_actions_log_prob_batch1，还有对应的优势函数advantages_batch1，在后面的时候替换
            3个修改的地方
            '''
            target = torch.tensor([0.0000, 0.0000, 0.0000, 1.0000, 0.0000, 0.0000, 0.0000], dtype=torch.float32, device=self.device)

            indices = torch.where(~torch.all(actions_batch == target, dim=1))[0]

            actions_batch1 = actions_batch[indices]
            old_actions_log_prob_batch1 = torch.squeeze(old_actions_log_prob_batch)[indices]
            
            # 归一化优势函数
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch1 = (advantages_batch[indices] - advantages_batch[indices].mean()) / (advantages_batch[indices].std() + 1e-8)
                    advantages_batch1 = torch.squeeze(advantages_batch1)
            else:
                advantages_batch1 = torch.squeeze(advantages_batch)[indices]
            # print(f"序列号是{indices}")
            # print(f"参与策略网络损失的动作是{actions_batch1}")  
            # print(f"参与策略网络损失的动作shape是{actions_batch1.shape}")  
            # print(f"参与策略网络损失的动作是{old_actions_log_prob_batch1}")  
            # print(f"参与策略网络损失的动作是{advantages_batch1}")
            # print(f"参与策略网络损失的动作概率是{old_actions_log_prob_batch1}")       
            '''
            这里使用根据实际参与训练的动作的序号取新概率,修改的地方1
            ''' 
            # actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            # print(f"新动作的概率是{actions_log_prob_batch}")
            actions_log_prob_batch1 = actions_log_prob_batch[indices]
            # print(f"新动作使用的概率是{actions_log_prob_batch1}")
            
            
            # -- critic
            value_batch = self.policy.evaluate(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
            
            '''
            这里计算熵的时候需要处理，只取与动作相同序号的
            '''
            # -- entropy
            # we only keep the entropy of the first augmentation (the original one)
            # mu_batch = self.policy.action_mean[:original_batch_size]
            # sigma_batch = self.policy.action_std[:original_batch_size]
            mu_batch = self.policy.action_mean[indices]
            sigma_batch = self.policy.action_std[indices]
            # print(f"所有sigma_batch是{self.policy.action_std}")
            # print(f"sigma_batch是{sigma_batch}")
            # print(f"sigma_batch的shape是{sigma_batch}")
            # entropy_batch = self.policy.entropy[:original_batch_size]
            entropy_batch = self.policy.entropy[indices]
            # print(f"所有熵是{self.policy.entropy}")
            # print(f"熵值是{entropy_batch}")
            # print(f"熵系数是{self.entropy_coef}, 熵shape是{entropy_batch.shape}")
            old_mu_batch = old_mu_batch[indices]
            old_sigma_batch = old_sigma_batch[indices]
            
            # KL散度计算与自适应学习率调整
            # 当设置了目标KL散度且使用自适应调度策略时执行
            if self.desired_kl is not None and self.schedule == "adaptive":
                # 使用torch.inference_mode()上下文管理器，禁用梯度计算以提高计算效率
                with torch.inference_mode():
                    # 计算KL散度：新旧策略分布之间的差异
                    # KL散度公式：KL(old||new) = Σ [log(σ_new/σ_old) + (σ_old² + (μ_old - μ_new)²)/(2σ_new²) - 0.5]
                    # 这个公式用于两个高斯分布之间的KL散度计算
                    kl = torch.sum(
                        # 第一项：标准差比值的对数
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        # 第二项：均值差异和方差差异的加权和
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        # 第三项：常数偏移
                        - 0.5,
                        # 沿最后一个维度求和（通常是动作维度）
                        axis=-1,
                    )
                    
                    # 计算KL散度的批次平均值
                    kl_mean = torch.mean(kl)

                    # 如果是多GPU训练环境，需要跨所有GPU聚合KL散度
                    if self.is_multi_gpu:
                        # 使用all_reduce操作汇总所有GPU上的kl_mean
                        # ReduceOp.SUM表示求和操作
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        # 计算所有GPU的平均值
                        kl_mean /= self.gpu_world_size

                    # 更新学习率 - 只在主进程（rank 0）上进行决策
                    # TODO中的问题：由于KL散度在所有GPU上相同，学习率调整决策只需在一个进程上进行
                    if self.gpu_global_rank == 0:
                        # 如果当前KL散度是目标KL散度的两倍以上，说明策略更新过大
                        if kl_mean > self.desired_kl * 2.0:
                            # 降低学习率，最小不低于1e-5
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        # 如果KL散度小于目标值的一半且大于0，说明策略更新过小
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            # 提高学习率，最大不超过1e-2
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # 在多GPU环境下，将主进程调整后的学习率广播到所有GPU
                    if self.is_multi_gpu:
                        # 创建包含学习率的张量
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        # 从主进程（src=0）广播学习率到所有进程
                        torch.distributed.broadcast(lr_tensor, src=0)
                        # 更新当前进程的学习率
                        self.learning_rate = lr_tensor.item()

                    # 将调整后的学习率应用到优化器的所有参数组
                    for param_group in self.optimizer_actor.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate loss
            '''
            这里使用old_actions_log_prob_batch1替换old_actions_log_prob_batch，修改地方2
            '''
            # ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            ratio = torch.exp(actions_log_prob_batch1 - old_actions_log_prob_batch1)
            
            '''
            这里使用advantages_batch1替换advantages_batch，修改地方3
            '''
            # surrogate = -torch.squeeze(advantages_batch) * ratio
            # surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
            #     ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            # )
            surrogate = -advantages_batch1 * ratio
            surrogate_clipped = -advantages_batch1 * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )            
            
            
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            self.use_clipped_value_loss = True
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            # Symmetry loss
            if self.symmetry:
                # obtain the symmetric actions
                # if we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(
                        obs=obs_batch, actions=None, env=self.symmetry["_env"], obs_type="policy"
                    )
                    # compute number of augmentations per sample
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                # actions predicted by the actor for symmetrically-augmented observations
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())

                # compute the symmetrically augmented actions
                # note: we are assuming the first augmentation is the original one.
                #   We do not use the action_batch from earlier since that action was sampled from the distribution.
                #   However, the symmetry loss is computed using the mean of the distribution.
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"], obs_type="policy"
                )

                # compute the loss (we skip the first augmentation as it is the original one)
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                # add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # Random Network Distillation loss
            if self.rnd:
                # predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                # compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # Compute the gradients
            # -- For PPO
            # self.optimizer.zero_grad()
            self.optimizer_actor.zero_grad()
            self.optimizer_critic.zero_grad()
            loss.backward()
            # -- For RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()  # type: ignore
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients
            # -- For PPO
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            # self.optimizer.step()
            self.optimizer_actor.step()
            self.optimizer_critic.step()
            # -- For RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            # -- RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # -- Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # -- For PPO
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        # -- For RND
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        # -- For Symmetry
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        # -- Clear the storage
        self.storage.clear()

        # construct the loss dictionary
        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        return loss_dict

    """
    Helper functions
    """

    def broadcast_parameters(self):
        """Broadcast model parameters to all GPUs."""
        # obtain the model parameters on current GPU
        model_params = [self.policy.state_dict()]
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        # broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # load the model parameters on all GPUs from source GPU
        self.policy.load_state_dict(model_params[0])
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[1])

    def reduce_parameters(self):
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        if self.rnd:
            grads += [param.grad.view(-1) for param in self.rnd.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)

        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        # Get all parameters
        all_params = self.policy.parameters()
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())

        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                # copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                # update the offset for the next parameter
                offset += numel
