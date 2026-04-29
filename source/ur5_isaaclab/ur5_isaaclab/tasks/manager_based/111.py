# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""This script demonstrates how to use the interactive scene interface to setup a scene with multiple prims.

.. code-block:: bash

    # Usage
    ./isaaclab.sh -p scripts/tutorials/02_scene/create_scene.py --num_envs 32

"""

"""Launch Isaac Sim Simulator first."""


import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Tutorial on using the interactive scene interface.")
parser.add_argument("--num_envs", type=int, default=2, help="Number of environments to spawn.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
import math
from isaaclab.utils import configclass

from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.sim import CapsuleCfg, ConeCfg, CuboidCfg, RigidBodyMaterialCfg, SphereCfg

##
# Pre-defined configs
##
from isaaclab_assets import CARTPOLE_CFG  # isort:skip


@configclass
class CartpoleSceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # ground plane
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    # articulation
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",  # 物体在USD中的路径，带环境命名空间（并行环境中每个环境的物体路径唯一）
        debug_vis=False,  # 关闭调试可视化（如碰撞框等）
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=[0.5, 0, 0.5]   # 物体初始位置[x,y,z]，这里设置在桌子上方（0.02高度）
        ),
        spawn=UsdFileCfg(  # 生成配置，使用USD文件加载物体模型
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",  # 立方体模型USD路径（来自Isaac Nucleus资产库）
            scale=(0.6, 0.6, 0.6),  # 模型缩放比例（x,y,z方向均缩放为0.6倍）
            rigid_props=RigidBodyPropertiesCfg(  # 刚体物理属性配置
                solver_position_iteration_count=16,  # 位置求解器迭代次数（影响物理精度，越高越精确但计算量大）
                solver_velocity_iteration_count=1,  # 速度求解器迭代次数
                max_angular_velocity=1000.0,  # 最大角速度限制
                max_linear_velocity=1000.0,  # 最大线速度限制
                max_depenetration_velocity=5.0,  # 最大分离速度（避免穿透时的剧烈运动）
                disable_gravity=True,  # 不关闭重力（物体受重力影响）
            ),
        ),
    )



def apply_force_time(env_ids, scene: InteractiveScene):
    objects = scene["object"]
    force=torch.zeros(scene.num_envs, 1, 3, dtype=torch.float32, device=args_cli.device)
    force[:,:]=torch.tensor([0,0,-9.8])
    torques=torch.zeros(scene.num_envs, 1, 3, dtype=torch.float32, device=args_cli.device)
    objects.set_external_force_and_torque(force, torques, env_ids=env_ids)


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    """Runs the simulation loop."""
    # Extract scene entities
    # note: we only do this here for readability.
    # robot = scene["cartpole"]
    # Define simulation stepping
    sim_dt = sim.get_physics_dt()
    count = 0
    # Simulation loop

    episode_length_buf = torch.zeros(scene.num_envs, device=args_cli.device, dtype=torch.long)
    force_record = []
    while simulation_app.is_running():
        # Reset
        if len(force_record)!=0:
            apply_force_time(force_record, scene)
        
        episode_length_buf += 1
        list_force = torch.where(
            episode_length_buf > 100,
            1,
            0
        )
        force_record = torch.nonzero(list_force, as_tuple=True)[0]
        print(f"当前索引是{force_record}")
        episode_length_buf = torch.where(
            episode_length_buf>300,
            0,
            episode_length_buf
        )
        # Apply random action
        # -- generate random joint efforts
        # efforts = torch.randn_like(robot.data.joint_pos) * 5.0
        # -- apply action to the robot
        # robot.set_joint_effort_target(efforts)
        # -- write data to sim
        scene.write_data_to_sim()
        # Perform step
        sim.step()
        # Increment counter
        count += 1
        # Update buffers
        scene.update(sim_dt)


def main():
    """Main function."""
    # Load kit helper
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    # Set main camera
    sim.set_camera_view([2.5, 0.0, 4.0], [0.0, 0.0, 2.0])
    # Design scene
    scene_cfg = CartpoleSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    # Play the simulator
    sim.reset()
    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    run_simulator(sim, scene)


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
