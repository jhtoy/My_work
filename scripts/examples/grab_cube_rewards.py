import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="UR5 with Differential IK Controller")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os, sys, time, torch
sys.path.insert(0, os.path.dirname(__file__))

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms

import mdp
from scene import scene_config
from plot_rewards import plot_reward_terms
from controller import control_gripper

def run_simulator(sim, scene):
    sim_dt = sim.get_physics_dt()
    diff_ik = DifferentialIKController(
        DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
        num_envs=scene.num_envs, device=sim.device
    )
    phase, gripper_closed = "above", False
    wait_before, wait_after = 3.0, 10.0
    phase_start = None
    pre_offset, above_offset = 0.27, 0.57
    post_target = torch.tensor([[0.0,0.5,0.5]], device=sim.device).repeat(scene.num_envs,1)
    robot_cfg = SceneEntityCfg(
        "ur5",
        joint_names=[
            "shoulder_pan_joint","shoulder_lift_joint","elbow_joint",
            "wrist_1_joint","wrist_2_joint","wrist_3_joint"
        ],
        body_names=["wrist_3_link"]
    )
    robot_cfg.resolve(scene)
    ee_idx = robot_cfg.body_ids[0] - 1
    ur5 = scene["ur5"]
    ur5.write_joint_state_to_sim(ur5.data.default_joint_pos, ur5.data.default_joint_vel)
    ur5.reset()
    diff_ik.reset()

    timesteps, reach_vals, rate_vals, vel_vals = [], [], [], []
    step = 0

    while simulation_app.is_running():
        cube_pos = scene["cube_transform"].data.target_pos_source
        if cube_pos.dim() == 3:
            cube_pos = cube_pos.squeeze(1)
        if phase == "above":
            cube_pos[:,2] = 0.01 + above_offset
        else:
            cube_pos[:,2] = 0.01 + pre_offset
        target = cube_pos if phase in ("above","descend") else post_target

        ee_pose = ur5.data.body_state_w[:, robot_cfg.body_ids[0], 0:7]
        orient = torch.tensor([0.707,-0.707,0,0], device=sim.device).repeat(scene.num_envs,1)
        diff_ik.set_command(torch.cat([target, orient], dim=1))
        jac = ur5.root_physx_view.get_jacobians()[:, ee_idx, :, robot_cfg.joint_ids]
        joint_pos = ur5.data.joint_pos[:, robot_cfg.joint_ids]
        root = ur5.data.root_state_w[:,0:7]
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root[:,:3], root[:,3:7], ee_pose[:,:3], ee_pose[:,3:7]
        )
        action = diff_ik.compute(ee_pos_b, ee_quat_b, jac, joint_pos)
        ur5.set_joint_position_target(action, joint_ids=robot_cfg.joint_ids)

        error = torch.norm(ee_pos_b - target, dim=1)
        if phase == "above" and torch.all(error < 0.05):
            phase, phase_start = "descend", time.time()
        elif phase == "descend" and torch.all(error < 0.05):
            elapsed = time.time() - phase_start
            if elapsed > wait_before and not gripper_closed:
                control_gripper(ur5, open=False)
                gripper_closed = True
            if elapsed > wait_before + wait_after:
                phase = "move"

        r1 = 7.0 * mdp.object_ee_distance(ee_pos_b, cube_pos, std=0.1)
        r2 = -1e-6 * mdp.action_rate_l2(action)
        r3 = -1e-6 * mdp.joint_vel_l2(ur5.data.joint_vel)
        timesteps.append(step)
        reach_vals.append(r1.item())
        rate_vals.append(r2.item())
        vel_vals.append(r3.item())
        step += 1

        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)
        ur5.update(sim_dt)

    plot_reward_terms(timesteps, reach_vals, rate_vals, vel_vals)

def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device=args_cli.device))
    sim.set_camera_view([-0.8,2.0,1.3],[-0.2,0.3,0.70])
    scene = InteractiveScene(scene_config(num_envs=args_cli.num_envs, env_spacing=3.0))
    sim.reset()
    run_simulator(sim, scene)

if __name__ == "__main__":
    main()
    simulation_app.close()
