# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
# parser.add_argument("--load_run", type=str, default=None, help="Run training with multiple GPUs or nodes.")
# parser.add_argument("--load_checkpoint", type=str, default=None, help="Run training with multiple GPUs or nodes.")


# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
import torch
# print(f"000 PyTorch CUDA版本: {torch.version.cuda}")

# 【【【【【【【【【【【【【【【【】】】】】】】】】】】】】】】】】】】】】】
#测试段落：

import isaaclab.sim as sim_utils

# 导入各种Isaac Lab模块
from isaaclab.assets import Articulation, AssetBaseCfg
from isaaclab.controllers import OperationalSpaceController, OperationalSpaceControllerCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    combine_frame_transforms,
    matrix_from_quat,
    quat_inv,
    quat_rotate_inverse,
    subtract_frame_transforms,
)


import omni.kit
print("Omniverse Kit 导入成功")
# 尝试导入 core，并打印其文件路径，确认来源
# from isaacsim.core.api.objects import ArticulationKinematicsSolver
# from isaacsim import SimulationApp
# simulation_app = SimulationApp({"headless": True})
from isaacsim.core.api import World
from isaacsim.core.api.objects import cuboid
from isaacsim.core.api.robots import Robot
from isaacsim.core.utils.prims import create_prim
print("core 导入成功")


# from isaacsim.robot_motion.motion_generation.articulation_motion_policy import ArticulationMotionPolicy




# import isaacsim.robot_motion.motion_generation as mg
# print("motion_generation 导入成功")
# from isaacsim.robot_motion.motion_generation.articulation_kinematics_solver  import ArticulationKinematicsSolver
# # from omni.isaac.motion_generation.articulation_kinematics_solver import ArticulationKinematicsSolver
# from isaacsim.robot_motion.motion_generation.lula.kinematics import LulaKinematicsSolver
print("ArticulationKinematicsSolver LulaKinematicsSolver 导入成功")
# import omni.isaac.core

# 【【【【【【【【【【【【【【【【】】】】】】】】】】】】】】】】】】】】】】
# from omni.isaac.core import World
# from omni.isaac.motion_generation.articulation_kinematics_solver import ArticulationKinematicsSolver
# from omni.isaac.motion_generation.lula.kinematics import LulaKinematicsSolver
# print(f"成功import")
# print(f"成功import")
# print(f"成功import")
# print(f"成功import")
# print(f"成功import")

# print(f"成功import")
# print(f"成功import")


# Torch 版本确认：
import sys
import os

# 在导入任何其他模块之前，强制设置正确的Python路径
correct_paths = [
    "/workspace/isaaclab/_isaac_sim/kit/python/lib/python3.10/site-packages",
    # 添加其他包含正确torch的路径
]

for path in correct_paths:
    if path not in sys.path:
        sys.path.insert(0, path)

# # 现在导入torch并验证
# import torch
print("=== 强制环境验证 ===")
print(f"Python路径: {sys.executable}")
print(f"PyTorch版本: {torch.__version__}")
print(f"PyTorch CUDA版本: {torch.version.cuda}")
print(f"PyTorch文件路径: {torch.__file__}")


"""Check for minimum supported RSL-RL version."""




from pathlib import Path
current_path = Path.cwd()

if not current_path.exists():
    print("当前路径不存在")
else:
    print(current_path)







import importlib.metadata as metadata
import platform

from packaging import version


import logging
# print("="*30)
# print([name for name in logging.Logger.manager.loggerDict.keys() if name])
# print("="*30)

# 在导入grasp_gen模块之前设置
logging.getLogger('grasp_gen').setLevel(logging.WARNING)


# for distributed training, check minimum supported rsl-rl version
RSL_RL_VERSION = "2.3.1"
installed_version = metadata.version("rsl-rl-lib")
if args_cli.distributed and version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import gymnasium as gym
import os
import torch
from datetime import datetime

from pathlib import Path

current_path = Path.cwd()
script_path = Path(__file__).parent.absolute()
if str(current_path).startswith("/home"):
    supple_path = "/home/nfs-share/docker_sim"
elif str(current_path).startswith("/workspace"):
    supple_path = ""
else:
    print("Check script path to run !")
    exit(1)
from rsl_rl.runners import OnPolicyRunner
sys.path.append(supple_path+"/workspace/lib/ur5_isaaclab/scripts/rsl_rl")
sys.path.append("/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab")
sys.path.append("/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab")
sys.path.append("/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/scripts/rsl_rl")
from DGXOnPolicyRunner import MyOnPolicyRunner
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import  dump_yaml
# from isaaclab.utils.io import dump_yaml

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import ur5_isaaclab.tasks  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False




import inspect

for name in (
    "gym", "gymnasium",
    "omni.kit.async_engine", "omni.kit.async_engine.async_engine", "omni.kit", "omni",
    "asyncio", "concurrent.futures"
):
    logging.getLogger(name).setLevel(logging.DEBUG)
    

@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    
    cfg_file_path = inspect.getfile(agent_cfg.__class__)
    print(f"\n{'='*60}")
    print(f"Config class: {agent_cfg.__class__.__name__}")
    print(f"Defined in file: {cfg_file_path}")
    print(f"Module name: {agent_cfg.__class__.__module__}")
    print(f"{'='*60}\n")
    print('-----------------------------------------------------------------------------------------------------------------------------------------------------------------')
    
    
    
    
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # This way, the Ray Tune workflow can extract experiment name.
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # create isaac environment
    print("$"*40)
    print("Ready to make gym env...")
    # 加载环境的时候进不去
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    print("Finish make gym!")

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    
    '''
    这里是加载模型，重新训练需要取消！！！！！！！！！！！！！！！！！！！！！！！！
    ！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！
    ！！！！！！！！！！
    '''
    if agent_cfg.resume==False:
        agent_cfg.resume=True
    print(f"加载模型：{agent_cfg.resume}++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
    # save resume path before creating a new log_dir

    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        # print(f"+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner from rsl-rl
    runner = MyOnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
