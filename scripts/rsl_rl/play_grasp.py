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
import sys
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
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
sys.path.append("/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab")
sys.path.append("/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab")
import ur5_isaaclab.tasks  # noqa: F401
from isaaclab.utils.math import quat_from_euler_xyz, quat_from_matrix, combine_frame_transforms,quat_inv, quat_apply, quat_mul, normalize, subtract_frame_transforms  
import isaaclab.sim as sim_utils  # 导入IsaacLab仿真工具
from isaaclab.assets import AssetBaseCfg  # 导入资产基础配置类
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # 导入差分IK控制器及其配置
from isaaclab.managers import SceneEntityCfg  # 导入场景实体配置
from isaaclab.markers import VisualizationMarkers  # 导入可视化标记
from isaaclab.markers.config import FRAME_MARKER_CFG  # 导入帧标记配置
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # 导入交互场景类
from isaaclab.utils import configclass  # 导入配置类装饰器
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # 导入Isaac Nucleus目录路径
from isaaclab.utils.math import subtract_frame_transforms  # 导入坐标系变换减法函数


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
        
    # # 创建控制器
    # diff_ik_cfg = DifferentialIKControllerCfg(  # 差分IK控制器配置
    #     command_type="pose",  # 命令类型：姿态
    #     use_relative_mode=False,  # 使用绝对模式（非相对模式）
    #     ik_method="dls"  # IK方法：阻尼最小二乘法
    # )
    # num_envs = args_cli.num_envs or 1
    # diff_ik_controller = DifferentialIKController(  # 创建差分IK控制器实例
    #     diff_ik_cfg,  # 控制器配置
    #     num_envs=num_envs,  # 环境数量
    #     device=args_cli.device  # 设备（CPU/GPU）
    # )
    
    # robot_entity_cfg = SceneEntityCfg("robot", joint_names=["panda_joint.*"], body_names=["panda_hand"])
    # robot_entity_cfg.resolve(env.unwrapped.scene)
    # # 末端在 Jacobian 中的索引
    # if robot.is_fixed_base:
    #     ee_jacobi_idx = robot_entity_cfg.body_ids[0] - 1
    # else:
    #     ee_jacobi_idx = robot_entity_cfg.body_ids[0]       
        
        
        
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
    normalizer = policy_nn.actor_obs_normalizer
    export_dir = os.path.join(os.path.dirname(resume_path), "exported")
    # export_policy_as_jit(policy_nn, ppo.obs_normalizer, path=export_dir, filename="policy.pt")
    # export_policy_as_onnx(policy_nn, normalizer=ppo.obs_normalizer, path=export_dir, filename="policy.onnx")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_dir, filename="policy.onnx")
    
    
    # prepare logging across multiple envs
    num_envs = args_cli.num_envs or 1
    TARGET_EPISODES = args_cli.episodes_per_env
    lift_events = []
    step_counts = np.zeros(num_envs, dtype=int)
    threshold_crossed = [False] * num_envs
    episodes_done = np.zeros(num_envs, dtype=int)

    # initial observations
    obs= env.get_observations()
    dt = env.unwrapped.step_dt
    scale = torch.tensor([[0.03, 0.03, 0.04, 0.707, 0.41, 0.41, 0.41]], device=agent_cfg.device)
    
    grasp_class = env.unwrapped.action_manager._terms["grasp_action"]
    
    # 初始化机械臂
    robot = env.unwrapped.scene["robot"]
    # 创建控制器
    diff_ik_cfg = DifferentialIKControllerCfg(  # 差分IK控制器配置
        command_type="pose",  # 命令类型：姿态
        use_relative_mode=False,  # 使用绝对模式（非相对模式）
        ik_method="dls"  # IK方法：阻尼最小二乘法
    )
    diff_ik_controller = DifferentialIKController(  # 创建差分IK控制器实例
        diff_ik_cfg,  # 控制器配置
        num_envs=num_envs,  # 环境数量
        device=agent_cfg.device  # 设备（CPU/GPU）
    )
    
    robot_entity_cfg = SceneEntityCfg("robot", joint_names=["panda_joint.*"], body_names=["panda_hand"])
    robot_entity_cfg.resolve(env.unwrapped.scene)
    # 末端在 Jacobian 中的索引
    if robot.is_fixed_base:
        ee_jacobi_idx = robot_entity_cfg.body_ids[0] - 1
    else:
        ee_jacobi_idx = robot_entity_cfg.body_ids[0]
    # 标记
    frame_marker_cfg = FRAME_MARKER_CFG.copy()  # 复制帧标记配置
    frame_marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)  # 设置标记缩放比例
    ee_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_current"))  # 末端执行器当前位置标记
    goal_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_goal"))  # 末端执行器目标位置标记
    
    nnnnnnnnnnnnnnnnnnnnnn=False
    ss=True
    move = 0
    tisheng = torch.zeros(num_envs,dtype=torch.float32, device=agent_cfg.device)
    while simulation_app.is_running():
        start_time = time.time()
        
        # ---- 6.3 差分 IK 计算 ---- #
        jacobian = robot.root_physx_view.get_jacobians()[:,
                                                        ee_jacobi_idx,
                                                        :,
                                                        robot_entity_cfg.joint_ids]  # [N,6,DoF]
        ee_pose_w = robot.data.body_state_w[:,
                                            robot_entity_cfg.body_ids[0],
                                            0:7]                              # [N,7]
        # print(f"末端的空间位姿是{ee_pose_w}")
        init_ee_pose = ee_pose_w
        root_pose_w = robot.data.root_state_w[:, 0:7]                         # [N,7]
        joint_pos = robot.data.joint_pos[:, robot_entity_cfg.joint_ids]       # [N,DoF]            
        
        # 将末端位姿从世界坐标系转换到基座坐标系
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],      # 基座位置
            root_pose_w[:, 3:7],      # 基座姿态
            ee_pose_w[:, 0:3],        # 末端位置（世界坐标系）
            ee_pose_w[:, 3:7]         # 末端姿态（世界坐标系）
        )
        aaaaaaaaaaaaaaa = torch.zeros(num_envs, 7, dtype=torch.float32, device=agent_cfg.device)


        with torch.inference_mode():
            print(f"当前轮次是{step_counts[0]}")
            if step_counts[0] == 7:
                actions = policy(obs)
                # print(f"action是{actions}")
                # regular_camera_pose = actions[:, 0:3] * scale[:, 0:3] + grasp_class.grasp_point_to_object[:, 0:3]
                # quat = actions[:, 3:] * scale[:, 3:]
                # quat = normalize(quat)
                # quat = torch.where(quat[:, 0:1] < 0, -quat, quat)
                # regular_quat = quat_mul(quat, grasp_class.grasp_point_to_object[:, 3:]) 
                
                # regular_camera_pose =  grasp_class.grasp_point_to_object[:, 0:3]
                # regular_quat = grasp_class.grasp_point_to_object[:, 3:] 
                
                # regular_camera_quat = normalize(regular_quat)  
                # 获得世界坐标系下的抓取点     
                raw_grasp_world_pos, raw_grasp_world_quat = combine_frame_transforms(grasp_class.camera.data.pos_w, grasp_class.camera.data.quat_w_ros, grasp_class.grasp_point_to_object[:, 0:3], grasp_class.grasp_point_to_object[:, 3:])  
                # print(f"世界坐标系下的抓取点位姿是{torch.cat([regular_grasp_world_pos, regular_grasp_world_quat],dim=-1)}")
                actions[:, 2:3] = -torch.abs(actions[:, 2:3])
                regular_grasp_world_pos = actions[:, 0:3] * scale[:, 0:3] + raw_grasp_world_pos
                quat = actions[:, 3:] * scale[:, 3:]
                quat = normalize(quat)
                quat = torch.where(quat[:, 0:1] < 0, -quat, quat)
                regular_quat = quat_mul(quat, raw_grasp_world_quat) 

                regular_grasp_world_quat = normalize(regular_quat)  

                
                
                zhuan = torch.tensor([[0.707, 0, 0, -0.707]], dtype=torch.float32, device=agent_cfg.device).repeat(num_envs, 1) 
                regular_grasp_world_quat = quat_mul(zhuan,regular_grasp_world_quat)
                # zhuan = torch.tensor([[0.707, 0, -0.707, 0]], dtype=torch.float32, device=agent_cfg.device).repeat(num_envs, 1) 
                # regular_grasp_world_quat = quat_mul(zhuan,regular_grasp_world_quat)
                # zhuan_pan = torch.tensor([[0.707, 0.7070, 0, 0]], dtype=torch.float32, device=agent_cfg.device).repeat(num_envs, 1) 
                # regular_grasp_world_quat = quat_mul(zhuan_pan,regular_grasp_world_quat)                
         
                # regular_grasp_world_pos[:, 2:3] += 0.005
            else:
                actions = torch.zeros(num_envs, 7, dtype=torch.float32, device=agent_cfg.device)

            if step_counts[0] > 7 and not nnnnnnnnnnnnnnnnnnnnnn:
                
                # 计算期望关节位置
                ik_commands = torch.cat([regular_grasp_world_pos, regular_grasp_world_quat],dim=-1)
                aaaaaaaaaaaaaaa = ik_commands
                diff_ik_controller.set_command(ik_commands)
                joint_pos_des = diff_ik_controller.compute(
                    ee_pos_b, ee_quat_b, jacobian, joint_pos
                )
                # ---- 6.4 下发关节目标 ---- #
                robot.set_joint_position_target(
                    joint_pos_des, joint_ids=robot_entity_cfg.joint_ids
                )                       
                # obtain quantities from simulation
                ee_pose_w = robot.data.body_state_w[:, robot_entity_cfg.body_ids[0], 0:7]
                # update marker positions
                ee_marker.visualize(ee_pose_w[:, 0:3], ee_pose_w[:, 3:7])
                goal_marker.visualize(ik_commands[:, 0:3], ik_commands[:, 3:7])   
                print(torch.norm(ee_pose_w-aaaaaaaaaaaaaaa, dim=-1))
                tisheng = torch.where(
                    torch.norm(ee_pose_w-aaaaaaaaaaaaaaa, dim=-1)<=0.04,
                    1, 
                    0
                )
            if tisheng[0]:

                nnnnnnnnnnnnnnnnnnnnnn=True
                # for i in range(5):
                # print(f"停滞")
                joint_ids, joint_names = robot.find_joints(["panda_finger_joint1", "panda_finger_joint2"])   
                all_joint_positions = robot.data.joint_pos
                specific_joint_angle = all_joint_positions[:, joint_ids]
                aa = torch.any(specific_joint_angle<0.05, dim=-1)
                print(specific_joint_angle)
                # print(f"进入抓取")
                close_joint = torch.tensor([[0.0, 0.0]],            # (1, 2)  单环境、单关节
                                            dtype=torch.float32,
                                            device=agent_cfg.device)
                    
                robot.set_joint_position_target(close_joint, joint_ids=joint_ids)   
                print(step_counts[0]) 
                print(aa) 
                if  aa[0] and step_counts[0]>200:
                    print(f"进入提升阶段")
                    close_joint = torch.tensor([[0.0, 0.0]],            # (1, 2)  单环境、单关节
                                                dtype=torch.float32,
                                                device=agent_cfg.device)
                       
                    robot.set_joint_position_target(close_joint, joint_ids=joint_ids)  
                    ee_pose_w = robot.data.body_state_w[:,
                                                        robot_entity_cfg.body_ids[0],
                                                        0:7]                              # [N,7]
                    root_pose_w = robot.data.root_state_w[:, 0:7]                         # [N,7]
                    joint_pos = robot.data.joint_pos[:, robot_entity_cfg.joint_ids]       # [N,DoF]            
                    
                    # 将末端位姿从世界坐标系转换到基座坐标系
                    ee_pos_b, ee_quat_b = subtract_frame_transforms(
                        root_pose_w[:, 0:3],      # 基座位置
                        root_pose_w[:, 3:7],      # 基座姿态
                        ee_pose_w[:, 0:3],        # 末端位置（世界坐标系）
                        ee_pose_w[:, 3:7]         # 末端姿态（世界坐标系）
                    )
                            
                    # 计算期望关节位置
                    # ik_commands = init_ee_pose
                    ik_commands = torch.tensor([[0.60620,  0,  0.70361, 0,  0.99975,0.022198,  0]], dtype=torch.float32, device=agent_cfg.device)
                    diff_ik_controller.set_command(ik_commands)
                    joint_pos_des = diff_ik_controller.compute(
                        ee_pos_b, ee_quat_b, jacobian, joint_pos
                    )
                    # ---- 6.4 下发关节目标 ---- #
                    robot.set_joint_position_target(
                        joint_pos_des, joint_ids=robot_entity_cfg.joint_ids
                    )                       
                    # obtain quantities from simulation
                    ee_pose_w = robot.data.body_state_w[:, robot_entity_cfg.body_ids[0], 0:7]
                    # update marker positions
                    ee_marker.visualize(ee_pose_w[:, 0:3], ee_pose_w[:, 3:7])
                    goal_marker.visualize(ik_commands[:, 0:3], ik_commands[:, 3:7])                   
                    
                
                
                
                
                         
            obs, rewards, dones, _ = env.step(actions)

        
        step_counts += 1



        # handle done
        for i, done in enumerate(dones):
            if done:
                episodes_done[i]    += 1
                step_counts[i]       = 0
                threshold_crossed[i] = False
                tisheng = torch.zeros(num_envs,dtype=torch.float32, device=agent_cfg.device)

        # stop when done
        if np.all(episodes_done >= TARGET_EPISODES):
            break

        # real-time pacing
        sleep = dt - (time.time() - start_time)
        if args_cli.real_time and sleep > 0:
            time.sleep(sleep)

    env.close()

    # save CSV
    df = pd.DataFrame(lift_events)
    csv_path = os.path.join(log_dir, "lift_events.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved lift events to {csv_path}")

if __name__ == "__main__":
    main()
    simulation_app.close()










