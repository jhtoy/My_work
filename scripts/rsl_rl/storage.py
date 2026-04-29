# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# 版权声明：NVIDIA和ETH Zurich的版权信息，使用BSD-3-Clause许可证

from __future__ import annotations
# 导入未来的注解特性，支持类型提示中的前向引用

import torch
# 导入PyTorch深度学习框架

from rsl_rl.utils import split_and_pad_trajectories
# 从rsl_rl工具模块导入轨迹分割和填充函数，用于处理RNN的变长序列


class RolloutStorage:
    """
     rollout存储类：用于收集和存储强化学习训练过程中的交互数据
    支持RL训练、蒸馏训练和RND（随机网络蒸馏）等多种模式
    """
    class Transition:
        """
        内部Transition类：定义单个时间步的数据容器
        用于临时存储从环境收集的转移数据
        """
        def __init__(self):
            # 初始化所有可能的转移数据字段，默认为None
            self.observations = None  # 环境观测值
            self.privileged_observations = None  # 特权观测（教师策略使用的完整信息）
            self.actions = None  # 执行的动作
            self.privileged_actions = None  # 教师策略生成的动作（用于蒸馏）
            self.rewards = None  # 获得的奖励
            self.dones = None  # 终止标志
            self.values = None  # 状态价值估计
            self.actions_log_prob = None  # 动作对数概率
            self.action_mean = None  # 策略分布均值
            self.action_sigma = None  # 策略分布标准差
            self.hidden_states = None  # RNN隐藏状态
            self.rnd_state = None  # RND随机网络状态

        def clear(self):
            # 重置Transition对象，重新初始化所有字段
            self.__init__()

    def __init__(
        self,
        training_type,  # 训练类型："rl"或"distillation"
        num_envs,  # 并行环境数量
        num_transitions_per_env,  # 每个环境收集的转移步数（rollout长度）
        obs_shape,  # 观测空间的形状
        privileged_obs_shape,  # 特权观测空间的形状（可能为None）
        actions_shape,  # 动作空间的形状
        rnd_state_shape=None,  # RND状态的形状（可选）
        device="cpu",  # 存储设备，默认为CPU
    ):
        # 存储输入参数，供后续方法使用
        self.training_type = training_type  # 标识当前训练模式
        self.device = device  # 数据存储的计算设备
        # self.num_transitions_per_env = num_transitions_per_env  # rollout缓冲区的时间步长度
        '''
        这里是需要修改的地方，每轮15步，但是我只是用了14步++++++++++++++++++++++++++
        '''
        num_transitions_per_env = 420   # 140/420
        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs  # 并行环境数，影响批次大小
        self.obs_shape = obs_shape  # 普通观测的维度信息
        self.privileged_obs_shape = privileged_obs_shape  # 教师观测的维度信息
        self.rnd_state_shape = rnd_state_shape  # RND状态的维度信息
        self.actions_shape = actions_shape  # 动作空间的维度信息

        # Core
        # 初始化核心数据缓冲区：[时间步, 环境数, *数据形状]
        self.observations = torch.zeros(num_transitions_per_env, num_envs, *obs_shape, device=self.device)
        # 特权观测缓冲区，如果提供了形状则创建，否则设为None
        if privileged_obs_shape is not None:
            self.privileged_observations = torch.zeros(
                num_transitions_per_env, num_envs, *privileged_obs_shape, device=self.device
            )
        else:
            self.privileged_observations = None
        # 奖励缓冲区，形状为[时间步, 环境数, 1]，保持最后一维用于广播
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        # 动作缓冲区，存储实际执行的动作
        self.actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        # 终止标志缓冲区，使用byte类型节省内存
        self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()

        # for distillation
        # 蒸馏训练模式：存储教师策略生成的特权动作
        if training_type == "distillation":
            self.privileged_actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)

        # for reinforcement learning
        # RL训练模式：存储PPO等算法所需额外数据
        if training_type == "rl":
            self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)  # 状态价值
            self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)  # 动作对数概率
            self.mu = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)  # 策略均值
            self.sigma = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)  # 策略标准差
            self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)  # 折扣回报
            self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)  # 优势函数值

        # For RND
        # 随机网络蒸馏模式：存储RND状态用于好奇心驱动探索
        if rnd_state_shape is not None:
            self.rnd_state = torch.zeros(num_transitions_per_env, num_envs, *rnd_state_shape, device=self.device)

        # For RNN networks
        # 为循环神经网络准备隐藏状态存储，初始为None
        self.saved_hidden_states_a = None  # Actor网络的隐藏状态
        self.saved_hidden_states_c = None  # Critic网络的隐藏状态

        # counter for the number of transitions stored
        # 当前已存储的转移步数计数器，作为时间维度的索引指针
        self.step = 0

    def add_transitions(self, transition: Transition):
        """
        添加一个转移数据到缓冲区
        transition: Transition对象，包含当前时间步的所有数据
        """
        # 检查缓冲区是否已满，防止溢出
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("Rollout buffer overflow! You should call clear() before adding new transitions.")

        # Core
        # 将观测数据复制到当前时间步索引位置，使用copy_保持数据连续性
        self.observations[self.step].copy_(transition.observations)
        # 如果存在特权观测，同样复制
        if self.privileged_observations is not None:
            self.privileged_observations[self.step].copy_(transition.privileged_observations)
        # 复制动作数据
        self.actions[self.step].copy_(transition.actions)
        # 重塑奖励形状为[batch, 1]后复制
        self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
        # 重塑终止标志形状后复制
        self.dones[self.step].copy_(transition.dones.view(-1, 1))

        # for distillation
        # 蒸馏模式：复制教师策略动作
        if self.training_type == "distillation":
            self.privileged_actions[self.step].copy_(transition.privileged_actions)

        # for reinforcement learning
        # RL模式：复制价值、对数概率、策略分布参数
        if self.training_type == "rl":
            self.values[self.step].copy_(transition.values)  # 状态价值
            self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))  # 动作对数概率
            self.mu[self.step].copy_(transition.action_mean)  # 策略分布均值
            self.sigma[self.step].copy_(transition.action_sigma)  # 策略分布标准差

        # For RND
        # 复制RND状态
        if self.rnd_state_shape is not None:
            self.rnd_state[self.step].copy_(transition.rnd_state)

        # For RNN networks
        # 保存RNN隐藏状态
        self._save_hidden_states(transition.hidden_states)

        # increment the counter
        # 递增步数计数器，指向下一个存储位置
        self.step += 1

    def _save_hidden_states(self, hidden_states):
        """
        保存RNN隐藏状态，支持LSTM和GRU
        hidden_states: 元组形式 (actor_hidden, critic_hidden)
        """
        # 如果隐藏状态为None，直接返回
        if hidden_states is None or hidden_states == (None, None):
            return
        # 将GRU的隐藏状态转换为元组格式以匹配LSTM的(h_c, h_h)结构
        hid_a = hidden_states[0] if isinstance(hidden_states[0], tuple) else (hidden_states[0],)
        hid_c = hidden_states[1] if isinstance(hidden_states[1], tuple) else (hidden_states[1],)
        # 首次调用时初始化隐藏状态缓冲区
        if self.saved_hidden_states_a is None:
            # 为Actor创建零张量列表，每个元素对应一个隐藏层
            self.saved_hidden_states_a = [
                torch.zeros(self.observations.shape[0], *hid_a[i].shape, device=self.device) for i in range(len(hid_a))
            ]
            # 为Critic创建零张量列表
            self.saved_hidden_states_c = [
                torch.zeros(self.observations.shape[0], *hid_c[i].shape, device=self.device) for i in range(len(hid_c))
            ]
        # 复制当前时间步的隐藏状态
        for i in range(len(hid_a)):
            self.saved_hidden_states_a[i][self.step].copy_(hid_a[i])
            self.saved_hidden_states_c[i][self.step].copy_(hid_c[i])

    def clear(self):
        """
        清空缓冲区，重置步数计数器
        实际数据保留在内存中，下次写入时会覆盖
        """
        self.step = 0

    def compute_returns(self, last_values, gamma, lam, normalize_advantage: bool = True):
        """
        计算GAE（广义优势估计）回报和优势函数
        last_values: 最后一个时间步的价值估计，用于bootstrap
        gamma: 折扣因子
        lam: GAE的lambda参数，控制方差-偏差权衡
        normalize_advantage: 是否对优势函数进行标准化
        """
        advantage = 0  # 初始化累积优势函数
        # 逆序遍历所有时间步（从最后到最初）
        for step in reversed(range(self.num_transitions_per_env)):
            # 如果是最后一步，使用提供的最后价值进行bootstrap
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]  # 否则使用下一步的价值
            # 计算非终止状态掩码：1表示未终止，0表示已终止
            next_is_not_terminal = 1.0 - self.dones[step].float()
            # TD误差：r_t + gamma * V(s_{t+1}) - V(s_t)，即时序差分误差
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
            # GAE优势函数：A_t = delta_t + gamma * lambda * (1 - done) * A_{t+1}
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            # 回报：R_t = A_t + V(s_t)，即优势函数加价值估计
            self.returns[step] = advantage + self.values[step]

        # Compute the advantages
        # 计算优势函数：returns - values，表示相对于状态价值的优势
        self.advantages = self.returns - self.values
        # Normalize the advantages if flag is set
        # 标准化优势函数：减去均值除以标准差，提升训练稳定性
        # 避免双重标准化（如果已经在minibatch级别标准化）
        if normalize_advantage:
            self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    # for distillation
    def generator(self):
        """
        蒸馏训练的数据生成器
        逐时间步生成观测、特权观测、动作等数据
        """
        # 验证训练类型
        if self.training_type != "distillation":
            raise ValueError("This function is only available for distillation training.")

        # 遍历所有时间步
        for i in range(self.num_transitions_per_env):
            # 准备特权观测，如果不存在则使用普通观测
            if self.privileged_observations is not None:
                privileged_observations = self.privileged_observations[i]
            else:
                privileged_observations = self.observations[i]
            # 生成单个时间步的数据元组
            yield self.observations[i], privileged_observations, self.actions[i], self.privileged_actions[
                i
            ], self.dones[i]

    # for reinforcement learning with feedforward networks
    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        """
        为前馈网络创建小批量数据生成器
        将所有转移数据展平并随机打乱，然后分成多个小批量
        num_mini_batches: 每个epoch的小批量数量
        num_epochs: 总共训练多少轮
        """
        # 验证训练类型
        if self.training_type != "rl":
            raise ValueError("This function is only available for reinforcement learning training.")
        # 计算总批次大小：环境数 × 时间步数
        batch_size = self.num_envs * self.num_transitions_per_env
        # 每个小批量的大小
        mini_batch_size = batch_size // num_mini_batches
        # 生成随机打乱后的索引，禁用梯度跟踪以节省内存
        indices = torch.randperm(num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)

        # Core
        # 将时间维度和环境维度展平，得到[总数, 特征]形状
        observations = self.observations.flatten(0, 1)
        if self.privileged_observations is not None:
            privileged_observations = self.privileged_observations.flatten(0, 1)
        else:
            privileged_observations = observations  # 如果没有特权观测则使用普通观测

        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)

        # For PPO
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)

        # For RND
        if self.rnd_state_shape is not None:
            rnd_state = self.rnd_state.flatten(0, 1)

        # 训练多个epoch
        for epoch in range(num_epochs):
            for i in range(num_mini_batches):
                # Select the indices for the mini-batch
                # 计算当前小批量的起始和结束索引
                start = i * mini_batch_size
                end = (i + 1) * mini_batch_size
                batch_idx = indices[start:end]  # 获取打乱后的索引

                # Create the mini-batch
                # -- Core
                # 根据索引收集小批量数据
                obs_batch = observations[batch_idx]
                privileged_observations_batch = privileged_observations[batch_idx]
                actions_batch = actions[batch_idx]

                # -- For PPO
                target_values_batch = values[batch_idx]  # 价值目标
                returns_batch = returns[batch_idx]  # 回报
                old_actions_log_prob_batch = old_actions_log_prob[batch_idx]  # 旧策略对数概率
                advantages_batch = advantages[batch_idx]  # 优势函数
                old_mu_batch = old_mu[batch_idx]  # 旧策略均值
                old_sigma_batch = old_sigma[batch_idx]  # 旧策略标准差

                # -- For RND
                if self.rnd_state_shape is not None:
                    rnd_state_batch = rnd_state[batch_idx]
                else:
                    rnd_state_batch = None

                # yield the mini-batch
                # 生成小批量数据元组，包含所有PPO训练所需数据
                # 空元组(None, None)是hidden_states占位符，前馈网络不需要
                yield obs_batch, privileged_observations_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, (
                    None,
                    None,
                ), None, rnd_state_batch

    # for reinfrocement learning with recurrent networks
    def recurrent_mini_batch_generator(self, num_mini_batches, num_epochs=8):
        """
        为循环神经网络创建小批量数据生成器
        保持序列结构，按环境维度分割，处理变长序列
        num_mini_batches: 每个epoch的小批量数量
        num_epochs: 训练轮数
        """
        # 验证训练类型
        if self.training_type != "rl":
            raise ValueError("This function is only available for reinforcement learning training.")
        # 将观测数据按终止标志分割并填充，得到[padded_len, traj_num, *obs_shape]
        padded_obs_trajectories, trajectory_masks = split_and_pad_trajectories(self.observations, self.dones)
        # 对特权观测进行同样处理
        if self.privileged_observations is not None:
            padded_privileged_obs_trajectories, _ = split_and_pad_trajectories(self.privileged_observations, self.dones)
        else:
            padded_privileged_obs_trajectories = padded_obs_trajectories

        # 对RND状态进行同样处理
        if self.rnd_state_shape is not None:
            padded_rnd_state_trajectories, _ = split_and_pad_trajectories(self.rnd_state, self.dones)
        else:
            padded_rnd_state_trajectories = None

        # 小批量大小按环境维度分割
        mini_batch_size = self.num_envs // num_mini_batches

        for ep in range(num_epochs):
            first_traj = 0  # 起始轨迹索引
            for i in range(num_mini_batches):
                # 计算当前小批量包含的环境范围
                start = i * mini_batch_size
                stop = (i + 1) * mini_batch_size

                # 计算轨迹边界
                dones = self.dones.squeeze(-1)  # 移除最后的维度
                last_was_done = torch.zeros_like(dones, dtype=torch.bool)  # 标记每个时间步是否为新轨迹开始
                last_was_done[1:] = dones[:-1]  # 当前步是否为终止后的第一步
                last_was_done[0] = True  # 第一个时间步总是新轨迹开始
                # 统计当前环境切片中的轨迹数量
                trajectories_batch_size = torch.sum(last_was_done[:, start:stop])
                last_traj = first_traj + trajectories_batch_size  # 结束轨迹索引

                # 获取当前批次的数据
                masks_batch = trajectory_masks[:, first_traj:last_traj]  # 掩码标记有效时间步
                obs_batch = padded_obs_trajectories[:, first_traj:last_traj]
                privileged_obs_batch = padded_privileged_obs_trajectories[:, first_traj:last_traj]

                if padded_rnd_state_trajectories is not None:
                    rnd_state_batch = padded_rnd_state_trajectories[:, first_traj:last_traj]
                else:
                    rnd_state_batch = None

                # 其他数据按环境维度切片（未展平）
                actions_batch = self.actions[:, start:stop]
                old_mu_batch = self.mu[:, start:stop]
                old_sigma_batch = self.sigma[:, start:stop]
                returns_batch = self.returns[:, start:stop]
                advantages_batch = self.advantages[:, start:stop]
                values_batch = self.values[:, start:stop]
                old_actions_log_prob_batch = self.actions_log_prob[:, start:stop]

                # 处理RNN隐藏状态
                # reshape to [num_envs, time, num layers, hidden dim] (original shape: [time, num_layers, num_envs, hidden_dim])
                # 将隐藏状态维度从[time, num_layers, num_envs, hidden_dim]转换为[num_envs, time, num_layers, hidden_dim]
                # then take only time steps after dones (flattens num envs and time dimensions),
                # 只保留轨迹开始后的时间步，展平环境维度和时间维度
                # take a batch of trajectories and finally reshape back to [num_layers, batch, hidden_dim]
                # 选取一批轨迹，最后重塑回[num_layers, batch, hidden_dim]
                last_was_done = last_was_done.permute(1, 0)  # 转置为[env, time]
                # 对每个Actor隐藏层：选择轨迹起始位置并重塑
                hid_a_batch = [
                    saved_hidden_states.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj]
                    .transpose(1, 0)
                    .contiguous()
                    for saved_hidden_states in self.saved_hidden_states_a
                ]
                # 对每个Critic隐藏层同样处理
                hid_c_batch = [
                    saved_hidden_states.permute(2, 0, 1, 3)[last_was_done][first_traj:last_traj]
                    .transpose(1, 0)
                    .contiguous()
                    for saved_hidden_states in self.saved_hidden_states_c
                ]
                # remove the tuple for GRU
                # 如果是GRU（单隐藏状态），移除元组包装
                hid_a_batch = hid_a_batch[0] if len(hid_a_batch) == 1 else hid_a_batch
                hid_c_batch = hid_c_batch[0] if len(hid_c_batch) == 1 else hid_c_batch

                # 生成小批量数据，包含RNN所需的隐藏状态和掩码
                yield obs_batch, privileged_obs_batch, actions_batch, values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, (
                    hid_a_batch,
                    hid_c_batch,
                ), masks_batch, rnd_state_batch

                first_traj = last_traj  # 更新下一批次的起始轨迹索引