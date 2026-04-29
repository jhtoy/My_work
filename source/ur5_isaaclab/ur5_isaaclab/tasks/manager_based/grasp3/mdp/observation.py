from __future__ import annotations

import torch
from typing import TYPE_CHECKING
import numpy as np
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude, quat_mul, quat_from_matrix, subtract_frame_transforms
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import CameraCfg, ContactSensorCfg
import omni.replicator.core as rep
from .get_pcd import get_pcd_by_name
from .model_pc import model_from_pc
from isaaclab.utils import convert_dict_to_backend
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

# from .get_pcd import get_pcd_by_name
import time

import open3d as o3d
import numpy as np
import cv2
import json

# 添加project路径
import sys
sys.path.append("/workspace/project/")
sys.path.append("/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/tasks/manager_based/grasp2/mdp")
from train_module.rgbd_pcd_tools import get_pcd

def object_point(env:ManagerBasedRLEnv, camera_cfg:SceneEntityCfg) -> torch.Tensor:
    
    camera = env.scene[camera_cfg.name]
    # action_term = env.action_manager.get_term("grasp_action")
    first_graspgen_envs=torch.where(
        env.first_graspgen==0,
        1, 
        0
    )
    first_graspgen_envs_ids = torch.nonzero(first_graspgen_envs, as_tuple=True)[0]

    ################### 打印当前物体的位置
    object_cfg = env.scene["object"]
    # print(f"物体当前轮的位置是{object_cfg.data.root_pos_w}")
    # usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/AllegroHand/allegro_hand_instanceable.usd"
    # print(f"路劲是{usd_path}！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！")
    
    
    # 打印夹爪信息
    # robot = env.scene["robot"]
    # print(f"夹爪当前的目标角度{robot.data.joint_pos_target}")
    # print(f"夹爪当前的目标速度{robot.data.joint_vel_target}")
    # print(f"夹爪当前的目标力{robot.data.joint_effort_target}")
    # print(f"-------------------------------------------------------------------------------------------------------------------------------------------------------------------------")
    
    
    if len(first_graspgen_envs_ids)!=0:
        
        start_time = time.time()
        # print(f"+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
        rgb_output = camera.data.output["rgb"]
        depth_output = camera.data.output["distance_to_image_plane"]
        instance_output = camera.data.output["instance_segmentation_fast"]
        # id2labels = camera.data.info[i]["instance_segmentation_fast"]["idToLabels"]
        # print(f"mapping是{id2labels}")
        # print(f"深度图是{depth_output}")
        # print(f"rgb图是{rgb_output}")
        # if len(id2labels)<=2:
        #     return torch.zeros(env.num_envs,7,dtype=torch.float32, device=env.device)
        '''
        这里使用一个循环，每轮循环第一次使用graspgen计算初始抓取点的信息，rgb_output[i]访问特定仿真环境中的相机图像
        '''
        for i in first_graspgen_envs_ids:


            
            
            
            # 以下是相机拍照输出的数据
            # rep_writer = rep.BasicWriter(
            #     output_dir="/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/tasks/manager_based/grasp2/output",  # 数据保存目录
            #     frame_padding=0,  # 帧编号的位数填充（如0001.png，0表示不填充）
            #     # 以下参数与相机配置一致，确保分割图保存时保持颜色化
            #     colorize_instance_id_segmentation=True,
            #     colorize_instance_segmentation=True,
            #     colorize_semantic_segmentation=True,
            #     )

            # single_cam_data = convert_dict_to_backend({k: v[i] for k, v in camera.data.output.items()}, backend="numpy")

            # # 提取该相机的信息（如内参、渲染参数）
            # single_cam_info = camera.data.info[i]

            # # 重构数据格式为Replicator要求的结构（annotators -> 数据类型 -> render_product -> 数据+信息）
            # rep_output = {"annotators": {}}
            # # 循环遍历每个数据类型，封装到Replicator输出结构中
            # for key, data, info in zip(single_cam_data.keys(), single_cam_data.values(), single_cam_info.values()):
            #     if info is not None:
            #         # 如果有额外信息（如内参），一起封装
            #         rep_output["annotators"][key] = {"render_product": {"data": data, **info}}
            #     else:
            #         # 无额外信息时，仅封装数据
            #         rep_output["annotators"][key] = {"render_product": {"data": data}}
            # # 添加帧时间戳（相机的当前帧号），确保Replicator按帧保存
            # rep_output["trigger_outputs"] = {"on_time": camera.frame[i]}
            # # 调用Replicator写入器保存数据（自动生成对应文件夹和文件命名）
            # rep_writer.write(rep_output)

            
            # 随机生成的抓取姿态和抓取得分
            ramdom_grasp = np.array([[[-0.9641076326370239, 0.2641802430152893, 0.026562852784991264, 0.06883805990219116], [0.21034008264541626, 0.8209909200668335, -0.5307834148406982, 1.3483589887619019], [-0.16203032433986664, -0.5061450004577637, -0.8470913171768188, 0.3042129874229431], [0.0, 0.0, 0.0, 0.0]]])
            random_conf = np.array([0.72939133644104])
            
            
            id2labels = camera.data.info[i]["instance_segmentation_fast"]["idToLabels"]
            # print(f"mapping是{id2labels}")
            if not any("Object" in v for v in id2labels.values()):
                continue
            # 通过模型得到初始的抓取点，这里的动作是关于目标物体坐标系的，需要转坐标
            pcd_points, pcd_colors, down_pcd = get_pcd_by_name(depth_output[i].cpu().numpy(), rgb_output[i].cpu().numpy(), instance_output[i].cpu().numpy(), id2labels, f"env_{i.item()}/Object", __is_debug=False)
            
            # print(f"点云{pcd_points.shape}")
            # print(f"点云颜色{pcd_colors.shape}")
            # print(f"获取点云成功")
            
            
            # target_points = 2000
            # downsampled_pcd = pcd_points.farthest_point_down_sample(target_points)
            # print(f"下采样之后的点云是{type(downsampled_pcd)}")
            env.Down_points[i] = torch.cat([torch.tensor(down_pcd).flatten(), torch.zeros(3*(500-len(down_pcd)))], dim=-1)
            
            if len(pcd_points)<=100:
                continue
            grasp_point = model_from_pc(pcd_points, pcd_colors, ramdom_grasp, random_conf)
            # grasp_point = torch.tensor([[[-0.9641076326370239, 0.2641802430152893, 0.026562852784991264, 0.06883805990219116], [0.21034008264541626, 0.8209909200668335, -0.5307834148406982, 1.3483589887619019], [-0.16203032433986664, -0.5061450004577637, -0.8470913171768188, 0.3042129874229431], [0.0, 0.0, 0.0, 0.0]]])
            # print(f"graspgen生成抓取点的信息是{grasp_point}")
            
            env.first_grasp_gen[i] = torch.tensor(grasp_point, device=env.device)
            
                
                
                
            # # 这里再每轮前10步都是graspgen生成抓取点的时间，做一个延时，避免因为仿真生成的时候，仿真渲染延迟导致相机拍不到物体
            # if env.camera_graspgen_time[i]:
            #     env.first_graspgen[i] = 1
            
            end_time = time.time()
            # print(f"生成抓取点的时间是{end_time-start_time}")
            # print(f"这里是拍照的地方!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    
    # graspgen生成的4*4矩阵
    pose_b = env.first_grasp_gen[:, 0:3, -1]
    quat_b = env.first_grasp_gen[:, 0:3, 0:3]

    # 转换成(num_envs,7)相对于物体的抓取姿态，这里是局部坐标
    quat_b = quat_from_matrix(quat_b)
    regular_grasp_ju = torch.cat([pose_b, quat_b], dim=-1)

    # 获取动作实例，并且赋值给其中的初始抓取动作， 
    grasp_class = env.action_manager._terms["grasp_action"]
    grasp_class.grasp_point_to_object = regular_grasp_ju    
    
    # print(f"graspgen生成抓取点的位置(pos+quat)是{regular_grasp_ju}")
    # grasp_pos_quat = torch.where(
    #     env.task_phrase.unsqueeze(1) == 0,
    #     regular_grasp_ju,
    #     torch.tensor([0, 0, 0,0,0,0,0], dtype=torch.float32, device=env.device).unsqueeze(0).expand_as(regular_grasp_ju)
    # )
    # print(f"物体的点云信息是{env.Down_points * (1-env.task_phrase.unsqueeze(-1))}")
    # print(f"点云信息是{env.Down_points}")
    return env.Down_points 



def grasppoint(env:ManagerBasedEnv):
    grasp_class = env.action_manager._terms["grasp_action"]
    # grasp_pos_quat = torch.where(
    #     env.task_phrase.unsqueeze(1) == 0,
    #     grasp_class.grasp_point_to_object,
    #     torch.tensor([0, 0, 0,0,0,0,0], dtype=torch.float32, device=env.device).unsqueeze(0).expand_as(grasp_class.grasp_point_to_object)
    # )
    # print(f"抓取的姿态是{grasp_class.grasp_point_to_object}")
    
    return grasp_class.grasp_point_to_object






def task_phrase(env:GraspEnv1):
    # print(f"当前仿真阶段是{env.task_phrase.unsqueeze(1) if len(env.task_phrase) else torch.zeros(env.num_envs, 1,dtype=torch.float32, device=env.device)}")
    return env.task_phrase.unsqueeze(1) if len(env.task_phrase) else torch.zeros(env.num_envs, 1,dtype=torch.float32, device=env.device)


def task_episode(env:GraspEnv1):
    # print(f"轮次是{env.episode_length_buf}")
    return env.episode_length_buf.unsqueeze(-1)


def object_height(env:GraspEnv1, object_cfg:SceneEntityCfg):
    object = env.scene[object_cfg.name]
    # print(f"物体的高度是{object.data.root_pos_w[:,2:3]}")
    return object.data.root_pos_w[:, 2:3]

def joint_position(env:GraspEnv1):
    robot = env.scene["robot"]
    joint_ids, joint_names = robot.find_joints(["finger_joint"])
    all_joint_positions = robot.data.joint_pos
    specific_joint_angle = all_joint_positions[:, joint_ids]
    # print(f"关节角度是{specific_joint_angle}")
    return specific_joint_angle


def object_to_grasp(env:GraspEnv1, object_cfg:SceneEntityCfg, robot_cfg:SceneEntityCfg):
    object = env.scene[object_cfg.name]
    robot = env.scene[robot_cfg.name]
    obj_pos_to_rob, obj_quat_to_rob = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, object.data.root_pos_w, object.data.root_quat_w)
    return torch.cat([obj_pos_to_rob, obj_quat_to_rob], dim=-1)
    