# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations
import isaaclab.sim as sim_utils

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms
import carb
if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

import math
def object_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """The position of the object in the robot's root frame."""
    robot: RigidObject = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    object_pos_w = object.data.root_pos_w[:, :3]
    object_pos_b, _ = subtract_frame_transforms(
        robot.data.root_state_w[:, :3], robot.data.root_state_w[:, 3:7], object_pos_w
    )
    return object_pos_b





import math
import torch

def continuous_move(
    env,
    valid_env_ids,
    *,
    asset_cfg,
    speed=None,
    speed_range=None,
    amplitude: float = 0.04,      # escala de la oscilación en X
    threshold_steps: int = 40,
    motion_type: str = "square",
    period: int = 200,           # longitud del ciclo para la onda
    axis: int = 0
):
    # — Inicialización única —
    if not hasattr(env, "_move_counter"):
        env._move_counter = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        if speed_range is not None:
            low, high = speed_range
            env._move_speed = torch.empty(env.num_envs, device=env.device).uniform_(low, high)
        else:
            env._move_speed = torch.full((env.num_envs,), speed, device=env.device)
        env._move_type   = motion_type
        env._move_period = period
        env._move_thresh = threshold_steps

        # guardamos la posición inicial (x, y, z) del objeto
        obj                = env.scene[asset_cfg.name]
        root               = obj.data.root_state_w.clone()
        env._move_init_pos = root[:, :3].clone()

    # índices y contador local
    idx     = valid_env_ids
    cnt     = env._move_counter[idx].to(torch.float32)
    speed_t = env._move_speed[idx]

    # — 1) cálculo de la señal normalizada ∈ [–1,+1] en eje `axis` —
    if env._move_type == "linear":
        # Comportamiento lineal: velocidad constante en Y e inversión cada threshold_steps
        obj  = env.scene[asset_cfg.name]
        root = obj.data.root_state_w.clone()
        lin  = root[:, 7:10]
        ang  = root[:, 10:13]

        # asigna velocidad en Y
        lin[idx, 1] = env._move_speed[idx]
        obj.write_root_velocity_to_sim(torch.cat([lin, ang], dim=1))

        # avanzamos contador e invertimos si toca
        env._move_counter[idx] += 1
        flip = env._move_counter >= env._move_thresh
        if flip.any():
            env._move_speed[flip] = -env._move_speed[flip]
            env._move_counter[flip] = 0
        return

    elif env._move_type == "sin":
        phase = 2 * math.pi * torch.remainder(cnt, env._move_period) / env._move_period
        shape = torch.sin(phase)
        cycle_len = float(env._move_period)

    elif env._move_type == "triangle":
        frac  = torch.remainder(cnt, env._move_period) / env._move_period
        tri   = torch.where(frac < 0.5, frac * 2, 2 - frac * 2)
        shape = tri * 2 - 1
        cycle_len = float(env._move_period)

    elif env._move_type == "square":
        phase = 2 * math.pi * torch.remainder(cnt, env._move_period) / env._move_period
        shape = torch.sign(torch.sin(phase))
        cycle_len = float(env._move_period)

    else:
        raise ValueError(f"Unknown motion_type: {env._move_type}")

    # aplicamos amplitud separada de la velocidad en Y
    disp_wave = amplitude * shape

    # — 2) obtenemos el timestep real —
    if hasattr(env, "physics_dt"):
        dt = env.physics_dt
    elif hasattr(env, "sim_params") and hasattr(env.sim_params, "dt"):
        dt = env.sim_params.dt
    else:
        dt = 1.0 / 60.0

    # — 3) ciclos completos y signo en Y tras 10 ciclos —
    cycles = torch.floor(cnt / cycle_len)
    y_sign = torch.where(cycles < 10, 1.0, -1.0)

    # — 4) lectura y modificación de la posición —
    obj  = env.scene[asset_cfg.name]
    root = obj.data.root_state_w.clone()
    pos  = root[:, :3]

    # oscilación en X
    pos[idx, axis] = env._move_init_pos[idx, axis] + disp_wave
    # velocidad constante en Y
    pos[idx, 1]   += y_sign * speed_t * dt

    # escribimos y avanzamos el contador
    root[:, :3] = pos
    obj.write_root_state_to_sim(root)
    env._move_counter[idx] += 1


"""def continuous_move(env, valid_env_ids, *, asset_cfg, speed=None, speed_range=None, threshold_steps=40):
    # lazy init
    if not hasattr(env, "_move_counter"):
        env._move_counter = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        
        if speed_range is not None:
            low, high = speed_range
            speeds = torch.empty(env.num_envs, device=env.device).uniform_(low, high)
            env._move_speed = speeds
        else:
            env._move_speed = torch.full((env.num_envs,), speed, device=env.device)

        env._move_thresh = threshold_steps

    idx = valid_env_ids
    obj = env.scene[asset_cfg.name]
    root = obj.data.root_state_w.clone()
    lin = root[:, 7:10]
    ang = root[:, 10:13]

    lin[idx, 1] = env._move_speed[idx]
    obj.write_root_velocity_to_sim(torch.cat([lin, ang], dim=1))

    carb.log_info(f"[continuous_move] envs={idx.tolist()}, "
                  f"counter={int(env._move_counter[idx][0])}, "
                  f"speed={env._move_speed[idx][0]:.3f}")

    env._move_counter[idx] += 1
    flip = env._move_counter >= env._move_thresh
    if flip.any():
        # Invert speed for flipped environments
        env._move_speed[flip] = -env._move_speed[flip]
        env._move_counter[flip] = 0
"""