

from __future__ import annotations          # 允许类内前向类型注解（Python 3.7 兼容）
import torch                                # 张量运算
from typing import Sequence                 # 类型提示：reset 参数可以是列表或切片

from isaaclab.managers import ActionTerm, ActionTermCfg  # 框架基类
from isaaclab.assets import Articulation               # 我们要控制的刚体资产
from isaaclab.utils import configclass                 # 把类变成“配置数据类”
from isaaclab.utils.math import quat_from_euler_xyz, quat_from_matrix, combine_frame_transforms,quat_inv, quat_apply, quat_mul, normalize, subtract_frame_transforms    # 欧拉角 → 四元数，供 PhysX 使用
from isaaclab.assets import RigidObject

from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from typing import TYPE_CHECKING, Sequence
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude, quat_mul
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.assets import RigidObject
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
from .get_pcd import get_pcd_by_name
from .model_pc import model_from_pc
# 添加project路径
import sys
sys.path.append("/workspace/project/")
sys.path.append("/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/tasks/manager_based/grasp2/mdp")
from train_module.rgbd_pcd_tools import get_pcd
import time
import time

import open3d as o3d
import numpy as np
import cv2
import json
class GraspAction(ActionTerm):
    """
    初始的时候是 4*4 的齐次矩阵，要变换成 pos 和 quat, 并且同时还需要坐标系变换, 从物体坐标系变成世界坐标系
    """
    cfg:GraspActionCfg

    def __init__(self, cfg: GraspActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        
        # 抓取点信息需要从外面获取？？？？？？？？？？？？？？？？？？？？？？？
        
        self.dev = env.device
        self.env=env
        self.asset = env.scene[cfg.asset_name]
        self.robot = env.scene[cfg.robot_name]
        self.camera = env.scene["camera"]
        self.contact_sensor = env.scene["contact_forces"]
        # graspgen输出的初始抓取点，抓取点相对于物体的局部位姿
        self.grasp_point_to_object = torch.zeros(env.num_envs, 7, device=env.device, dtype=torch.float32)
        self.grasp_point_to_object_center = torch.zeros(env.num_envs, 7, device=env.device, dtype=torch.float32)
        # 相对于机械爪的物体局部坐标
        self.grasp_point_to_grasp = torch.zeros(env.num_envs, 7, device=env.device, dtype=torch.float32)
        self.object_to_grasp_raw = torch.zeros(env.num_envs, 7, device=env.device, dtype=torch.float32)
        
        
        # 测试使用
        self.grasp_point_to_object[:,:] = torch.tensor([0.0,0.0,-0.3,1.0,0.0,0.0,0.0])
        # print(f"grasp_point_to_object是{self.grasp_point_to_object}")
        
        
        # 定义哪些环境需要已经执行动作/哪些环境已经准备好了，代表任务阶段 0抓取/1提升
        self.action_true = torch.zeros(env.num_envs, device=env.device, dtype=torch.long) 
        
        # 定义每个环境的准备时间，>30步/1s, 就是失败为0，也可以作为检测仿真环境是否是准备阶段的变量
        self.fail_time = torch.zeros(env.num_envs, device=env.device, dtype=torch.long) 
        self.fail_time[:] = 1
        # 缓存超参数
        self._scale = torch.tensor(cfg.scale, device=self.dev, dtype=torch.float32).unsqueeze(0)
        self._offset = torch.tensor(cfg.offset, device=self.dev, dtype=torch.float32).unsqueeze(0)

        # 真正创建属性，占位即可
        self.raw_actions = torch.zeros(env.num_envs, 7, device=self.dev)
        self.processed_actions = torch.zeros(env.num_envs, 7, device=self.dev)


        
        # 相机的观测等待时间，避免因为过快导致渲染不出来，相机看10步
        # self.camera_wait_time = torch.zeros(env.num_envs, device=self.dev, dtype=torch.float32)
        self.action111111 = torch.zeros(env.num_envs, 7,device=self.dev, dtype=torch.float32)
    
        # 物体在世界坐标系下的目标位置
        self.obj_to_world = torch.zeros(env.num_envs, 7 ,device=self.dev, dtype=torch.float32)
    # ------------------------------------------------------------------
    #  框架要求的抽象 property —— 必须实现
    # ------------------------------------------------------------------
    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @raw_actions.setter
    def raw_actions(self, value: torch.Tensor) -> None:
        self._raw_actions = value

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @processed_actions.setter
    def processed_actions(self, value: torch.Tensor) -> None:
        self._processed_actions = value


    def process_actions(self, actions: torch.Tensor) -> None:
                    

        self.raw_actions[:] = actions
        
        '''
        这里的初始抓取点是相对于相机坐标系下的坐标，要做坐标变换，变成夹爪坐标系下的抓取姿态，然后再使用rl动作调节
        '''

        # rl动作直接调节相机坐标系下的抓取点
        regular_camera_pose = actions[:, 0:3] * self._scale[:, 0:3] + self._offset[:, 0:3] + self.grasp_point_to_object[:, 0:3]
        quat = actions[:, 3:] * self._scale[:, 3:]
        quat = normalize(quat)
        quat = torch.where(quat[:, 0:1] < 0, -quat, quat)
        regular_quat = quat_mul(quat, self.grasp_point_to_object[:, 3:]) 
        regular_camera_quat = normalize(regular_quat)
        # print(f"相机坐标系下调节完的抓取点是{torch.cat([regular_camera_pose,regular_camera_quat],dim=-1)}")
        # self.object_to_grasp_raw = torch.cat([self.grasp_point_to_object[:, 0:3], self.grasp_point_to_object[:, 3:]], dim=-1)
   
   
        '''中心坐标和相机视角坐标做rl微调之后的结果是一样的'''
        # regular_camera_pose = actions[:, 0:3] * self._scale[:, 0:3] + self._offset[:, 0:3] + self.grasp_point_to_object_center[:, 0:3]
        # quat = actions[:, 3:] * self._scale[:, 3:]
        # quat = normalize(quat)
        # quat = torch.where(quat[:, 0:1] < 0, -quat, quat)
        # regular_quat = quat_mul(quat, self.grasp_point_to_object_center[:, 3:]) 
        # regular_camera_quat = normalize(regular_quat)
        # print(f"中心坐标系下调节完的抓取点是{torch.cat([regular_camera_pose,regular_camera_quat],dim=-1)}")
        
        
        
        # regular_camera_pose = self.grasp_point_to_object[:, 0:3]
        # regular_camera_quat = self.grasp_point_to_object[:, 3:]
        
        # 这里得到调节完之后的抓取点在世界坐标系下的位姿
        regular_grasp_world_pos, regular_grasp_world_quat = combine_frame_transforms(self.camera.data.pos_w, self.camera.data.quat_w_ros, regular_camera_pose, regular_camera_quat)
        # print(f"世界坐标系下的夹爪期望位姿是{torch.cat([raw_grasp_world_pos, raw_grasp_world_quat], dim=-1)}")
        # 这里得到初始抓取点坐标下的物体位姿,也就是物体期望位姿
        regular_object_pos_grasp, regular_object_quat_grasp = subtract_frame_transforms(regular_grasp_world_pos, regular_grasp_world_quat, self.asset.data.root_pos_w, self.asset.data.root_quat_w)
        # print(f"夹爪期望位姿下物体的位姿是{torch.cat([raw_object_pos_grasp, raw_object_quat_grasp], dim=-1)}")
        

        
        # 这里得到调节完之后物体相对于抓取抓取点的位姿
        grasp_pp = torch.cat([regular_object_pos_grasp, regular_object_quat_grasp], dim=-1)
        self.processed_actions = torch.where(
            # self.env.episode_length_buf.unsqueeze(1)<=2,
            self.env.episode_length_buf.unsqueeze(1)<=2+5,
            grasp_pp,
            self.processed_actions
        )
        # self.action111111 = actions if self.camera_wait_time[0]<1 else self.action111111
        # print(f"rl的action是{self.action111111}，环境的步数是{self.camera_wait_time}")
        # print(f"采用的graspgen初始动作是{self.grasp_point_to_object},当前动作轮次是{self.env.episode_length_buf}")
        # print(f"调节完之后，夹爪相对于物体的位姿是{self.processed_actions}")
        # print(f"graspp是{grasp_pp}")

    
    
    def apply_actions(self) -> None:
        # print(f"{ISAAC_NUCLEUS_DIR}/Robots/AllegroHand/allegro_hand_instanceable.usd")
        # print(f"物体的位置是{self.asset.data.root_pos_w}")
        camera_pass = torch.where(
            # self.camera_wait_time>0,
            # self.env.episode_length_buf>2,
            self.env.episode_length_buf>2+5,
            1, 
            0
        )
        
        # 超过15步进入下一个阶段，夹爪闭合，开始测试
        # self.action_true = torch.where(
        #     self.camera_wait_time>25,
        #     1, 
        #     0            
        # )
        # if self.env.episode_length_buf[0]>1:
        #     print(f"开始移动物体---------------------------------------")
      
        # 首先挑选准备阶段并且还没有失败的环境应用动作
        validate_env = torch.where(
            (self.action_true==0) & (self.fail_time==1) & (camera_pass==1),
            1,
            0
        )
        force_activate = torch.nonzero(validate_env, as_tuple=True)[0]



        # 这里是速度阶段的环境
        speed_env = torch.where(
            (self.action_true==1) & (self.fail_time==1) & (camera_pass==1),
            1,
            0
        )
        speed_activate = torch.nonzero(speed_env, as_tuple=True)[0]
        
        # close_joint = torch.tensor([[0.55]],            # (1, 2)  单环境、单关节
        #                             dtype=torch.float32,
        #                             device=self.dev)
        # self.robot.set_joint_position_target(close_joint, joint_ids=joint_ids, env_ids=force_activate)        
        
        # joint_ids, joint_names = self.robot.find_joints(["finger_joint"])
        # close_joint = torch.tensor([[0.8]],            # (1, 2)  单环境、单关节
        #                             dtype=torch.float32,
        #                             device=self.dev)
        # self.robot.set_joint_position_target(close_joint, joint_ids=joint_ids)
        
                    
        # 对于抓取阶段的仿真环境，移动物体到指定的位姿，然后闭合夹爪
        if len(force_activate)!=0:
            
            
            # print(f"移动的地方在这里")

            # print(f"抓取阶段是{force_activate}")
            
            # 这是物体相对于机械爪的局部坐标，需要变成世界坐标系
            # obj_to_grasp_pos, obj_to_grasp_quat=self.transform_inverse(self.processed_actions[:,:3], self.processed_actions[:,3:])
            # print(f"相对坐标逆变换，变成物体相对于夹爪的坐标是{obj_to_grasp_pos}")

            # joint_ids, joint_names = self.robot.find_joints(["finger_joint"])
            # joint_ids, joint_names = self.robot.find_joints(["finger_joint", "right_inner_knuckle_joint"])
            # close_joint = torch.tensor([[-0.9, 0.9]],            # (1, 2)  单环境、单关节
            #                             dtype=torch.float32,
            #                             device=self.dev)
            # self.robot.set_joint_position_target(close_joint, joint_ids=joint_ids)

            zhuan = torch.tensor([[0.707, 0, 0, 0.707]], dtype=torch.float32, device=self.dev).repeat(self.env.num_envs, 1) 
            
            robot_pos = self.robot.data.root_pos_w
            robot_quat = self.robot.data.root_quat_w
            robot_quat = quat_mul(zhuan,robot_quat)
            # 转变成物体在世界坐标系下的全局坐标
            obj_to_world_pos, obj_to_world_quat = combine_frame_transforms(robot_pos, robot_quat, self.processed_actions[:,:3], self.processed_actions[:,3:])
            self.obj_to_world = torch.cat([obj_to_world_pos, obj_to_world_quat],dim=-1)
            # print(f"机械臂在世界坐标系下的位置{self.robot.data.root_pos_w}")
            # print(f"计算出的物体在世界坐标系下的位置是{obj_to_world_pos}")
            
            
            # 将物体瞬移到指定的位姿,并且将速度置为0
            self.asset.write_root_pose_to_sim(
                self.obj_to_world[force_activate], env_ids=force_activate
            )
            zero_velocity = torch.zeros(
                (len(force_activate), 6), 
                device=self.dev,  # 使用正确的设备
                dtype=torch.float32
            )
            self.asset.write_root_velocity_to_sim(zero_velocity, env_ids=force_activate)
            # print(f"物体当前的状态是{self.asset.data.root_com_state_w}!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            '''
            这里需要闭合夹爪
            '''
            # joint_ids, joint_names = self.robot.find_joints(["finger_joint"])
            joint_ids, joint_names = self.robot.find_joints(["finger_joint", "right_inner_knuckle_joint"])
            # joint_ids2, joint_names2 = self.robot.find_joints([".*_inner_finger_pad_joint"])
            close_joint = torch.tensor([[-0.9, 0.9]],            # (1, 2)  单环境、单关节
                                        dtype=torch.float32,
                                        device=self.dev)
            # force_joint = torch.tensor([[1]],            # (1, 2)  单环境、单关节
            #                 dtype=torch.float32,
            #                 device=self.dev)
            # self.robot.write_joint_position_to_sim(close_joint, joint_ids=joint_ids, env_ids=speed_activate)
            self.robot.set_joint_position_target(close_joint, joint_ids=joint_ids, env_ids=force_activate)
            # self.robot.set_joint_effort_target(force_joint, joint_ids=joint_ids, env_ids=force_activate)
      
            contact_force = self.contact_sensor.data.net_forces_w
            contact_true = (contact_force != 0).all(dim=(1, 2))
            # print(f"碰撞传感器的碰撞数据是{contact_true}")
            # self.action_true = torch.where(
            #     ((contact_true==1) & (self.camera_wait_time>4)) | (self.action_true==1) | (self.camera_wait_time>4),
            #     1,
            #     0
            # )
            self.action_true = torch.where(
                # ((contact_true==1) & (self.env.episode_length_buf>3)) | (self.action_true==1) | (self.env.episode_length_buf>3),
                ((contact_true==1) & (self.env.episode_length_buf>3)) | (self.action_true==1) | (self.env.episode_length_buf>3+5),
                1,
                0
            )

            # print(f"抓取阶段是{self.action_true}")
            
            # print(f"夹爪正在夹取, 关节力是{self.robot.data.joint_effort_target}")
        
        
        
        
        # 这里给在提升阶段的环境一个速度
        # v = torch.tensor([0,0,1, 0, 0, 0], dtype=torch.float32, device=self.dev)

        # if len(speed_activate)!=0:
        #     print(f"速度阶段是{speed_activate}")
        #     # forces = torch.zeros(self.num_envs, 1, 3, device=sim.device)
        #     # forces[:, :, 2] = 10
        #     torques = torch.zeros_like(self.forces)
        #     self.robot.set_external_force_and_torque(self.forces, torques, env_ids=speed_activate)
        if len(speed_activate)!=0:
            # print(f"速度阶段是{speed_activate}")
            '''
            这里需要闭合夹爪
            '''
            # joint_ids, joint_names = self.robot.find_joints(["finger_joint"])
            joint_ids, joint_names = self.robot.find_joints(["finger_joint", "right_inner_knuckle_joint"])
            close_joint = torch.tensor([[-0.9, 0.9]],            # (1, 2)  单环境、单关节
                                        dtype=torch.float32,
                                        device=self.dev)

            # force_joint = torch.tensor([[0.5]],            # (1, 2)  单环境、单关节
            #                 dtype=torch.float32,
            #                 device=self.dev)
            self.robot.set_joint_position_target(close_joint, joint_ids=joint_ids, env_ids=speed_activate)
            # self.robot.set_joint_effort_target(force_joint, joint_ids=joint_ids, env_ids=speed_activate)
            # self.robot.write_joint_position_to_sim(close_joint, joint_ids=joint_ids, env_ids=speed_activate)
            # v = torch.tensor([0,0,-1.0, 0, 0, 0], dtype=torch.float32, device=self.dev)
            # self.asset.write_root_com_velocity_to_sim(v, env_ids=speed_activate)
           
            # print(f"物体的速度是{self.asset.data.root_vel_w}")
            # print(f"夹爪已经夹紧,关节力是{self.robot.data.joint_effort_target}")
            
    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        pass

    @property
    def action_dim(self) -> int:
        return 7

    
    # 定义一个坐标变换的函数，负责将基于物体的局部抓取点位姿转换成机械抓局部坐标下物体的位姿
    def transform_inverse(self,t_AB, q_AB):
        """
        反向计算
        
        Args:
            t_AB: A在B中的位置 [x, y, z]
            q_AB: A在B中的姿态 [qw, qx, qy, qz]
        
        Returns:
            t_BA: B在A中的位置 [x, y, z]
            q_BA: B在A中的姿态 [qw, qx, qy, qz]
        """
        q_BA = quat_inv(q_AB)
        t_BA = -quat_apply(q_BA, t_AB)
        return t_BA, q_BA





        
    
@configclass
class GraspActionCfg(ActionTermCfg):
    class_type = GraspAction
    asset_name: str = "object1"
    robot_name: str = "robot"
    scale: tuple[float, ...] = (0.02, 0.02, 0.03, 0.707, 0.41, 0.41, 0.41)
    offset: tuple[float, ...] = (0.0, 0.0, 0.0, 0, 0, 0, 0)