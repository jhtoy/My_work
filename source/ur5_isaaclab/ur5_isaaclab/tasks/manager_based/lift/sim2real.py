#!/usr/bin/env python3

# -------------------------------
# 1) Lanza primero la app de Isaac Sim (Omniverse Kit)
# -------------------------------
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Sim2Real UR5 Lift Policy")
parser.add_argument("--num_envs", type=int, default=1,
                    help="Número de entornos para sim2real")
AppLauncher.add_app_launcher_args(parser)   # agrega --headless, --renderer, etc.
args = parser.parse_args()

# Este import arranca omni.kit.app y todas las dependencias de IsaacLab
app_launcher   = AppLauncher(args)
simulation_app = app_launcher.app


# -------------------------------
# 2) Ahora que Isaac Sim está vivo, importamos lo demás
# -------------------------------
import os
import numpy as np
import torch
import torch.nn as nn
from gymnasium.spaces import Box, Dict as SpaceDict
from isaaclab.envs import ManagerBasedRLEnv
from ur5_isaaclab.tasks.manager_based.lift.joint_pos_env_cfg import UR5CubeLiftEnvCfg


# -------------------------------
# 3) Crea tu entorno RL y haz reset
# -------------------------------
cfg = UR5CubeLiftEnvCfg()
cfg.scene.num_envs = args.num_envs
env = ManagerBasedRLEnv(cfg=cfg)

# Gymnasium-style reset puede devolver (obs, info) o sólo obs
reset_res = env.reset()
obs = reset_res[0] if isinstance(reset_res, tuple) else reset_res

# -------------------------------
# 4) Detecta dims de observación y acción
# -------------------------------
# Observación: usamos el espacio 'policy'
obs_space = env.observation_space.spaces["policy"]
obs_dim   = int(np.prod(obs_space.shape))

# Acción: suma las dimensiones de cada subespacio (arm_action y gripper_action)
action_space = env.action_space
if isinstance(action_space, Box):
    action_dim = int(np.prod(action_space.shape))
elif isinstance(action_space, SpaceDict):
    action_dim = 0
    for sp in action_space.spaces.values():
        if isinstance(sp, Box):
            action_dim += int(np.prod(sp.shape))
        else:
            raise RuntimeError(f"Subespacio de acción no soportado: {sp}")
else:
    raise RuntimeError(f"Action space inesperado: {action_space}")

print(f"Detected obs_dim={obs_dim}, action_dim={action_dim}")


# -------------------------------
# 5) Define la clase ActorPolicy
# -------------------------------
class ActorPolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
        )
        self.actor_head = nn.Linear(64, action_dim)
        self.log_std     = nn.Parameter(torch.zeros(action_dim))

    def forward(self, x: torch.Tensor):
        h  = self.net(x)
        mu = self.actor_head(h)
        return mu


# -------------------------------
# 6) Carga y remapea tu checkpoint
# -------------------------------
device     = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model_path = os.path.join(os.path.dirname(__file__), "model_1499.pt")

# 6.1) Carga completo y extrae el state_dict
ckpt     = torch.load(model_path, map_location=device)
raw_sd   = ckpt.get("model_state_dict", ckpt)

# 6.2) Filtra sólo 'actor.*' y 'std', y remapea a nuestro modelo
new_sd = {}
for key, tensor in raw_sd.items():
    if key == "std":
        new_sd["log_std"] = tensor
    elif key.startswith("actor."):
        # key = "actor.<layer_idx>.<param>"
        _, layer_str, param = key.split(".", 2)
        layer_idx = int(layer_str)
        if layer_idx in (0, 2, 4):
            # corresponde a self.net
            new_sd[f"net.{layer_idx}.{param}"] = tensor
        elif layer_idx == 6:
            # corresponde a self.actor_head
            new_sd[f"actor_head.{param}"] = tensor

# 6.3) Instancia y carga pesos
policy = ActorPolicy(obs_dim, action_dim).to(device)
policy.load_state_dict(new_sd)
policy.eval()


# -------------------------------
# 7) Bucle de simulación + inferencia
# -------------------------------
done = False
while simulation_app.is_running() and not done:
    # Extrae el batch de observaciones
    # ManagerBasedRLEnv devuelve siempre un array (num_envs, obs_dim)
    obs_batch = obs
    if isinstance(obs_batch, dict):
        obs_batch = obs_batch["policy"]

    with torch.no_grad():
        t_obs = torch.from_numpy(obs_batch).float().to(device)
        t_act = policy(t_obs)  
        action = t_act.cpu().numpy()

    # Aplica la acción y recibe el siguiente paso
    step_res = env.step(action)
    if isinstance(step_res, tuple):
        if len(step_res) == 5:
            obs, _, term, trunc, _ = step_res
            done = term or trunc
        else:
            obs, _, done, _ = step_res
    else:
        raise RuntimeError("Formato inesperado de retorno de env.step()")

    # Avanza Isaac Sim: física, escena, render…
    simulation_app.update()


# -------------------------------
# 8) Cierre limpio
# -------------------------------
env.close()
simulation_app.close()
