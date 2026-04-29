# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# This file is used to play a checkpoint of an RL agent from RSL-RL. It will create a onnx file as well as a pt file. THe modification to the code is to allow to test the performance of grasping.


"""Script to play a checkpoint if an RL agent from RSL-RL."""
"""Launch Isaac Sim Simulator first."""

import argparse
from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--episodes_per_env", type=int, default=1, help="Number of episodes to run per environment."
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import os
import time
import torch
import numpy as np
import pandas as pd

from rsl_rl.runners import OnPolicyRunner
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
)
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
import sys
sys.path.append("/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab")
import ur5_isaaclab.tasks  # noqa: F401
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import subtract_frame_transforms 
from ur5_isaaclab.robots.my_robot import MY_ROBOT
from isaaclab.utils.math import quat_from_euler_xyz
##
# Pre-defined configs
##
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG, UR10_CFG  # isort:skip
 
 
import torch

from isaaclab.utils.math import quat_mul



def main():
    """Play with RSL-RL agent: report first time z > 0.1m each episode and save CSV."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)


    
    # locate checkpoint
    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            print("[ERROR] No pretrained checkpoint.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root, agent_cfg.load_run, agent_cfg.load_checkpoint)
    log_dir = os.path.dirname(resume_path)

    # create and wrap env
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    robot = env.scene["robot"]
    env_origins = env.scene.env_origins
    camera_platform = env.scene["camera_platform"]

    
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during play.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)
    

    
    # Create controller
    diff_ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
    diff_ik_controller = DifferentialIKController(diff_ik_cfg, num_envs=env.scene.num_envs, device=env.scene.device)
    
    # Markers
    frame_marker_cfg = FRAME_MARKER_CFG.copy()
    frame_marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
    ee_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_current"))
    # goal_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_goal"))
    
    
    robot_entity_cfg = SceneEntityCfg(
            "robot",
            joint_names= [
            "joint_1",
            "joint_2",
            "joint_3",
            "joint_4",
            "joint_5",
            "joint_6",
        ],
            body_names=["TCP"]
        )
    robot_entity_cfg.resolve(env.scene)
    
    # 末端在 Jacobian 中的索引
    if robot.is_fixed_base:
        ee_jacobi_idx = robot_entity_cfg.body_ids[0] - 1
    else:
        ee_jacobi_idx = robot_entity_cfg.body_ids[0]

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    # load trained model
    ppo = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo.load(resume_path)
    policy = ppo.get_inference_policy(device=env.unwrapped.device)

    # export artifacts
    try:
        policy_nn = ppo.alg.policy
    except AttributeError:
        policy_nn = ppo.alg.actor_critic
    export_dir = os.path.join(os.path.dirname(resume_path), "arm_exported")
    export_policy_as_jit(policy_nn, ppo.obs_normalizer, path=export_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=ppo.obs_normalizer, path=export_dir, filename="policy.onnx")

    # prepare logging across multiple envs
    num_envs = args_cli.num_envs or 1
    TARGET_EPISODES = args_cli.episodes_per_env
    lift_events = []
    step_counts = np.zeros(num_envs, dtype=int)
    threshold_crossed = [False] * num_envs
    episodes_done = np.zeros(num_envs, dtype=int)

    ik_commands = torch.zeros(env.num_envs, diff_ik_controller.action_dim,
                              device=robot.device)
    
    # initial observations
    obs, _ = env.get_observations()
    dt = env.unwrapped.step_dt

    scale = torch.tensor([0.4, 0.4, 0.8, 0.5, 0.5, 0.5, 0.5], device=robot.device)
    
  




    while simulation_app.is_running():
        start_time = time.time()

        with torch.inference_mode():
            # ---- 6.1 策略推理 ---- #
            actions = policy(obs)          # [N, 6] 假设后3维是 rpy（弧度）
            actions1 = actions * scale


            # # ---- 6.2 构造目标位姿 ---- #
            # # roll, pitch, yaw = actions1[:, 3], actions1[:, 4], actions1[:, 5]
            # # quat = quat_from_euler_xyz(roll, pitch, yaw)  # [N,4]
            #   # [N,7]
            
            # # 绕Z轴-90°的补偿旋转
            
            
            # quat_z_neg90 = quat_from_euler_xyz(
            #     torch.zeros_like(actions1[:, 3]),               # roll
            #     torch.zeros_like(actions1[:, 4]),               # pitch
            #     torch.full_like(actions1[:, 5], -np.pi / 2)     # yaw
            # )

            # # quat_x_pos90 = quat_from_euler_xyz(
            # #     torch.full_like(actions1[:, 5], np.pi / 2),     # roll
            # #     torch.zeros_like(actions1[:, 3]),               # pitch
            # #     torch.zeros_like(actions1[:, 4])                # yaw
            # # )
            
            # # quat_fix = quat_mul(quat_z_neg90, quat_x_pos90)   # [N,4]
            # # 补偿后的四元数
            # quat_compensated = quat_mul(quat, quat_z_neg90)

            # # 最终目标位姿
            # ee_goals = torch.cat([actions1[:, :3], quat], dim=-1)
            
            
            
            ik_commands[:] = actions1

            # ---- 6.3 差分 IK 计算 ---- #
            jacobian = robot.root_physx_view.get_jacobians()[:,
                                                             ee_jacobi_idx,
                                                             :,
                                                             robot_entity_cfg.joint_ids]  # [N,6,DoF]
            ee_pose_w = robot.data.body_state_w[:,
                                                robot_entity_cfg.body_ids[0],
                                                0:7]                              # [N,7]
            root_pose_w = robot.data.root_state_w[:, 0:7]                         # [N,7]
            joint_pos = robot.data.joint_pos[:, robot_entity_cfg.joint_ids]       # [N,DoF]

            # 转换到根坐标系
            ee_pos_b, ee_quat_b = subtract_frame_transforms(
                root_pose_w[:, 0:3], root_pose_w[:, 3:7],
                ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
            )

            # 计算期望关节位置
            diff_ik_controller.set_command(ik_commands)
            joint_pos_des = diff_ik_controller.compute(
                ee_pos_b, ee_quat_b, jacobian, joint_pos
            )

            # ---- 6.4 下发关节目标 ---- #
            robot.set_joint_position_target(
                joint_pos_des, joint_ids=robot_entity_cfg.joint_ids
            )

            # ---- 6.5 环境步进（含物理 step） ---- #
            obs, rewards, dones, _ = env.step(actions)
            # print(obs)

        step_counts += 1

        # # threshold check
        # arr = obs.detach().cpu().numpy() if torch.is_tensor(obs) else np.array(obs)
        # for i in range(num_envs):
        #     if not threshold_crossed[i] and arr[i][26] > 0.1:
        #         t_i = step_counts[i] * dt
        #         print(f"Env {i}, Episode {episodes_done[i]+1}: z={arr[i][26]:.3f}m at {t_i:.3f}s → good lift")
        #         lift_events.append({
        #             "env":    i,
        #             "episode":episodes_done[i] + 1,
        #             "z":      float(arr[i][26]),
        #             "time_s": t_i,
        #         })
        #         threshold_crossed[i] = True

        # handle done
        for i, done in enumerate(dones):
            if done:
                episodes_done[i]    += 1
                step_counts[i]       = 0
                threshold_crossed[i] = False

        # stop when done
        if np.all(episodes_done >= TARGET_EPISODES):
            break

        # real-time pacing
        sleep = dt - (time.time() - start_time)
        if args_cli.real_time and sleep > 0:
            time.sleep(sleep)
        
        ee_pose_w = robot.data.body_state_w[:, robot_entity_cfg.body_ids[0], 0:7]
        ee_marker.visualize(ee_pose_w[:, 0:3], ee_pose_w[:, 3:7])
        # print(f"机械臂末端位姿{ee_pose_w}")
        
        form_pos = camera_platform.data.root_pos_w - env_origins
        form_quat = camera_platform.data.root_quat_w
        # goal_marker.visualize(ik_commands[:, 0:3] , form_quat)
        # print(f"camera_platform的位姿是{torch.cat([form_pos, form_quat], dim=-1)}")
        # print(f"动作是{actions1}")
 

    env.close()

    # save CSV
    df = pd.DataFrame(lift_events)
    csv_path = os.path.join(log_dir, "lift_events.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved lift events to {csv_path}")

if __name__ == "__main__":
    main()
    simulation_app.close()
