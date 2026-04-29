import math
import os
import sys
from isaaclab.utils import configclass
import ur5_isaaclab.tasks.manager_based.grasp5.mdp as mdp
from ur5_isaaclab.tasks.manager_based.grasp5.reach_env_cfg_ur5 import GraspEnvCfg
from ur5_isaaclab.robots.DGX_grasp import Grasp_HAND_CFG
# from ur5_isaaclab.robots.grasp_hand import Grasp_HAND_CFG

from ur5_isaaclab.robots.ur5_cfg import UR5_CFG
from ur5_isaaclab.robots.my_robot import MY_ROBOT
from isaaclab.sensors import CameraCfg, RayCasterCameraCfg, TiledCameraCfg
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
# from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG, UR10_CFG, FRANKA_ROBOTIQ_GRIPPER_CFG, UR10e_ROBOTIQ_GRIPPER_CFG   # isort:skip 导入预定义的机器人配置
from isaaclab.sim.spawners import materials
# ISAACLAB_PATH = os.getenv("ISAACLAB_PATH", os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
# ISAAC_NUCLEUS_DIR = 

@configclass
class UR5GraspEnv5Cfg(GraspEnvCfg):

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # switch robot to UR5
        


        # override actions
        self.actions.grasp_action = mdp.GraspActionCfg(asset_name="object")


        
        
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            debug_vis=False,
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.3, 0.1, 0.02]   
            ),
            spawn=UsdFileCfg(
                usd_path=f"/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/bowl_xiu2.usd",
                # usd_path=f"/home/nfs-share/docker_sim/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/assets/plate.usd",
                scale=(1.0, 1.0, 1.0),
             
                # 1. 刚体物理属性 (Rigid Body Properties)
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=0.0, # 修正：原代码为0，建议放开限制
                    max_linear_velocity=10.0,   # 修正：原代码为0，建议放开限制
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,        # 控制重力
                ),
                
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.3,0.8,0.9),  # 随意给个颜色
                ),
                # 3. 质量属性 (Mass Properties)
                mass_props=sim_utils.MassPropertiesCfg(
                    mass=0.5                  # 质量
                ),
                semantic_tags=[("class", "Object")],
                # 4. 碰撞属性 (Collision Properties)
                collision_props=sim_utils.CollisionPropertiesCfg(
                    collision_enabled=True,
                    contact_offset=0.005,
                ),
            ),
        )

    
        self.scene.robot = Grasp_HAND_CFG.replace(prim_path="{ENV_REGEX_NS}/Dofbot")
        

        
        

        

        self.scene.camera = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/camera_sensor",
            update_period=0.033,
            height=480,
            width=640,
            data_types=["rgb","distance_to_image_plane","instance_segmentation_fast"],
            colorize_semantic_segmentation=True,
            # 是否对实例ID分割图进行颜色化（便于区分不同实例）
            colorize_instance_id_segmentation=True,
            # 是否对实例分割图进行颜色化（便于可视化实例边界）
            colorize_instance_segmentation=True,
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                clipping_range=(0.1, 1000.0),
            ),
            offset=TiledCameraCfg.OffsetCfg(pos=(0.05, 1.0, 2.0), rot=(0.0000,  0.0000, -0.9659,  0.2588), convention="ros"),
            # offset=TiledCameraCfg.OffsetCfg(pos=(0.05, 1.0, 1.0), rot=(0.0000,  0.0000, -0.85,  0.35), convention="ros"),
        )       
 
 
 

       
       
            
        
from isaaclab.sensors import Camera, CameraCfg
import isaaclab.sim as sim_utils
@configclass
class UR5GraspEnv5Cfg_PLAY(UR5GraspEnv5Cfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        
        # self.scene.robot = UR10e_ROBOTIQ_GRIPPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Dofbot")
        
        
        
        # make a smaller scene for play
        self.scene.num_envs = 2
        self.scene.env_spacing = 2.5


        # disable randomization for play
        self.observations.policy.enable_corruption = False
        self.episode_length_s = 1.5
     
     
