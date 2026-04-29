# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from isaaclab.utils import configclass


@configclass
class UR5ReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):     # 父类中默认device= cude:0
    num_steps_per_env = 450                    # 每个环境中取多少步训练网络
    max_iterations = 100000                    # 最大更新多少轮
    save_interval = 50                        # 50轮保存一次模型
    experiment_name = "grasp_test"
    run_name = ""
    resume = True
    load_run = "2025-12-16_06-15-15"
    load_checkpoint="model_100"
    clip_actions=1.0
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[256, 256],
        critic_hidden_dims=[256, 256],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=8,              # 同一批数据训练网络32次
        num_mini_batches=4,                 # 同一批数据拆成4个batch训练网络， 也就是一批数据用 8*4=32次网络训练
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
