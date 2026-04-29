import math
from isaaclab.utils import configclass
import ur5_isaaclab.tasks.manager_based.camera_reach.mdp as mdp
from ur5_isaaclab.tasks.manager_based.camera_reach.reach_env_cfg_ur5 import ReachEnvCfg
from ur5_isaaclab.robots.my_robot import MY_ROBOT
from ur5_isaaclab.robots.grasp_hand import Grasp_HAND_CFG

from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.sim import CapsuleCfg, ConeCfg, CuboidCfg, RigidBodyMaterialCfg, SphereCfg
@configclass
class UR5ReachEnvCfg(ReachEnvCfg):

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # # switch robot 
        # self.scene.robot = MY_ROBOT.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # self.scene.robot = MY_ROBOT.replace(prim_path="{ENV_REGEX_NS}/Robot")



        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",  # 物体在USD中的路径，带环境命名空间（并行环境中每个环境的物体路径唯一）
            debug_vis=False,  # 关闭调试可视化（如碰撞框等）
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.5, 0, 0.14]   # 物体初始位置[x,y,z]，这里设置在桌子上方（0.02高度）
            ),
            spawn=sim_utils.CuboidCfg(  # 生成配置，使用USD文件加载物体模型
                size=(0.06, 0.06, 0.02),  # 模型缩放比例（x,y,z方向均缩放为0.6倍）
                rigid_props=RigidBodyPropertiesCfg(  # 刚体物理属性配置
                    solver_position_iteration_count=16,  # 位置求解器迭代次数（影响物理精度，越高越精确但计算量大）
                    solver_velocity_iteration_count=1,  # 速度求解器迭代次数
                    max_angular_velocity=0,  # 最大角速度限制
                    max_linear_velocity=0.0,  # 最大线速度限制
                    max_depenetration_velocity=5.0,  # 最大分离速度（避免穿透时的剧烈运动）
                    disable_gravity=True,  # 不关闭重力（物体受重力影响）
                ),
                semantic_tags=[("class", "cube")],
                mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.3,0.8,0.9),  # 随意给个颜色
                ),
            ),
        )
        

        
        

        # {键: 值 for 变量 in 可迭代对象}
        # positions = [(0.5, 0, 0.02), (0.5, 0.5, 0.04), (0, 0.5, 0.06),
        #             (0, 0, 0.08), (0.2, 0, 0.02)]
        positions = [(-1, -1, -1), (-1, -1, -1), (-1, -1, -1),(-1, -1, -1), (-1, -1, -1),
                    (-1, -1, -1), (-1, -1, -1), (-1, -1, -1), (-1, -1, -1), (-1, -1, -1)]
        sizes     = [(0.06, 0.06, 0.02), (0.06, 0.06, 0.02), (0.06, 0.06, 0.02), (0.06, 0.06, 0.02), (0.06, 0.06, 0.02), (0.06, 0.06, 0.02),
                    (0.06, 0.06, 0.02), (0.06, 0.06, 0.02), (0.06, 0.06, 0.02), (0.06, 0.06, 0.02)]
        self.scene.miss_objects = RigidObjectCollectionCfg(
            rigid_objects={
                f"object_{i+1}": RigidObjectCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Object_{i+1}",
                    init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
                    spawn=sim_utils.CuboidCfg(
                        size=ss,
                        semantic_tags=[("class", f"miss_obj_{i+1}")],
                        rigid_props=RigidBodyPropertiesCfg(
                            solver_position_iteration_count=16,
                            solver_velocity_iteration_count=1,
                            max_angular_velocity=0,
                            max_linear_velocity=0,
                            max_depenetration_velocity=5.0,
                            disable_gravity=True,
                        ),
                        mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
                        # collision_props=sim_utils.CollisionPropertiesCfg(),
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.8, 0.4, 0.2),
                        ),
                    ),
                )
                for i, (pos, ss) in enumerate(zip(positions, sizes))   # 一一对应
            }
        )
        
        
        
        self.scene.camera_platform = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/camera_platform",
            spawn=sim_utils.CuboidCfg(
                size=(0.05, 0.05, 0.05),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=True, 
                    kinematic_enabled=True
                ),
            ),
            debug_vis=True,
            # init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 1.0, 1.0)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.5), rot=(0.7071, 0.0000, 0.7071, 0.0000)),     # rot=(0.7071, 0.0000, 0.7071, 0.0000)
        )
        
        
        self.scene.camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/camera_platform/camera_sensor",
            update_period=0,
            height=480,
            width=640,
            data_types=["instance_segmentation_fast"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                clipping_range=(0.1, 1000.0),  
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(0.0, 0.0, 0.0),  # 相对平台无偏移
                # rot=(0.7071, 0.7071, 0.0, 0.0),  # w,x,y,z
                # rot=(0.85, 0.65, 0.0, 0.0),        # 相机相对于平台的旋转，为了朝向物体
                # rot=(0.5, -0.5, 0.5, -0.5),  # w, x, y, z
                # rot=(0.7071, 0.0, 0.0, 0.7071),
                rot=(1,0,0,0),
                convention="ros",
            ),
        )
        

        
        
        # 相机的动作
        self.actions.camera_action = mdp.CameraAbsolutePoseActionCfg(
            asset_name="camera_platform",
            scale=(0.3, 0.3, 0.4, 0.6, 0.6, 0.6, 0.6),
            offset=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        )
       
       
       
       
            
'''
python scripts/rsl_rl/play.py --task=camera-reach-Play --enable_camera --num_envs=1 --checkpoint=./logs/rsl_rl/camera_reach/2025-11-02_02-28-04/model_999.pt --episodes_per_env=10
每个环境执行10轮
'''
from isaaclab.sensors import CameraCfg
import isaaclab.sim as sim_utils
from dataclasses import MISSING
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg


    
@configclass
class UR5ReachEnvCfg_PLAY(UR5ReachEnvCfg):
    

    
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5


        # self.scene.camera_platform = RigidObjectCfg(
        #     prim_path="{ENV_REGEX_NS}/camera_platform",
        #     spawn=sim_utils.CuboidCfg(
        #         size=(0.05, 0.05, 0.05),
        #         rigid_props=sim_utils.RigidBodyPropertiesCfg(
        #             disable_gravity=True, 
        #             kinematic_enabled=True
        #         ),
        #     ),
        #     debug_vis=True,
        #     # init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 1.0, 1.0)),
        #     init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, 0.5), rot=(0.7071, 0.0000, 0.7071, 0.0000)),     # rot=(0.0000, 0.7071, 0.0000, 0.7071)
        # )

        # disable randomization for play
        self.observations.policy.enable_corruption = False
        self.episode_length_s = 1          # 一轮时间多久
     
        # self.scene.robot = MY_ROBOT.replace(prim_path="{ENV_REGEX_NS}/Robot")
