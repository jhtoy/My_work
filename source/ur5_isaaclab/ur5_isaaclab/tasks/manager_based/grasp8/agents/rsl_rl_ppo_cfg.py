# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from isaaclab.utils import configclass


@configclass
class UR5ReachPPORunnerCfg1(RslRlOnPolicyRunnerCfg):     # 父类中默认device= cude:0
    num_steps_per_env = 150                    # 每个环境中取多少步训练网络 这里要考虑每轮15步，但是我只用了14步，所以实际使用的时候要修改storage存储中的空间，免得有全0
    max_iterations = 2000                    # 最大更新多少轮
    save_interval = 20                        # 50轮保存一次模型
    experiment_name = "grasp_test"
    run_name = ""
    resume = True
    load_run = "2026-01-13_18-01-58"
    load_checkpoint="model_680"
    clip_actions=1.0
    empirical_normalization = True
    policy = RslRlPpoActorCriticCfg(
        # init_noise_std=1.0,
        init_noise_std=0.65,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        # actor_hidden_dims=[128, 128, 128],
        # critic_hidden_dims=[128, 128, 128],
        actor_hidden_dims=[256,128,128],
        critic_hidden_dims=[256,256,128],
        # critic_hidden_dims=[256,128,128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        # value_loss_coef=1.0,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        # clip_param=0.2,
        clip_param=0.2,
        entropy_coef=0.01,
        # entropy_coef=0.01,                 # 这里降低熵系数
        num_learning_epochs=7,              # 同一批数据训练网络32次
        num_mini_batches=4,                 # 同一批数据拆成4个batch训练网络， 也就是一批数据用 8*4=32次网络训练
        # learning_rate=1.0e-3,
        learning_rate=1.5e-4,
        schedule="adaptive",
        gamma=0.99,
        # lam=0.95,
        lam=0.95,

        desired_kl=0.01,
        # max_grad_norm=1.0,
        max_grad_norm=1.0,
    )
