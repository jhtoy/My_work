"""
    脚本作用：用于Isaac LAB内生成目标点云
"""
import open3d as o3d
import numpy as np
import cv2
import json

# 添加project路径
import sys
sys.path.append("/workspace/project/")
sys.path.append("/home/nfs-share/docker_sim/workspace/project/")
from train_module.rgbd_pcd_tools import get_pcd

current_data_path = "/workspace/data/vision_data/pcd_data"
choose_kind = "Obj_02"

# 相机的参数是tensor([[[732.9993,   0.0000, 320.0000],
#          [  0.0000, 732.9993, 240.0000],
#          [  0.0000,   0.0000,   1.0000]]], device='cuda:0')

__IS_DEBUG = False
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


# 根据值获取所有对应的键
def get_keys_by_value(dictionary, target_value):
    return [key for key, value in dictionary.items() if value == target_value]


def read_data(data_path, __is_debug=False):
    # 读取 isaac-lab 内输出的基础数据
    # 深度图读取
    depth_path = "/distance_to_image_plane_100_0.npy"
    depth_array = np.load(data_path + depth_path)
    if __is_debug:
        print("Depth array :", depth_array)
        print("Depth array shape :", depth_array.shape)
    
    # 彩图读取
    rgb_path = "/rgb_100_0.png"
    rgb_frame = cv2.imread(data_path + rgb_path)
    if __is_debug:
        print("Rgb array :", rgb_frame)
        print("Rgb array shape :", rgb_frame.shape)
    
    # 实例图读取
    instance_path = "/instance_segmentation_100_0.png"
    instance_frame = cv2.imread(data_path + instance_path)
    if __is_debug:
        print("Instance shape :", instance_frame.shape)
    
    # 实例图map读取
    instance_map_path = "/instance_segmentation_mapping_100_0.json"
    with open(data_path + instance_map_path, 'r', encoding='utf-8') as map1:
        instance_map = json.load(map1)
        if __is_debug:
            print('Instance map :', instance_map)
        
    # print("Instance map kind :", type(instance_map))
    # for item in instance_map.items():
    #     print(item)
        
    return depth_array, rgb_frame, instance_frame, instance_map


def get_choosen_pcd(depth_array, rgb_frame, instance_frame, instance_map, choose_kind, __is_debug=False):
    # 转换map数据，找到对应颜色：
    mh, mw, _ = rgb_frame.shape
    if __is_debug:
        print("mh, mw is :", mh, mw)
    full_choose_kind = "/World/envs/" + choose_kind
    if __is_debug:
        print("选择的对象：", full_choose_kind)
    choosen_color = get_keys_by_value(instance_map, full_choose_kind)
    if __is_debug:
        print("选择的颜色：", choosen_color[0])
    # print(f"choosen_color是{choosen_color}")
    
    # print(f"choosen_color是{type(choosen_color)}")
    color_list = str(choosen_color[0])[1:-1].split(", ")
    if __is_debug:
        print("Color list :", color_list)
    choosen_color_array = np.array((int(color_list[0]), int(color_list[1]), int(color_list[2])), dtype=np.uint8)
    if __is_debug:
        print("Choosen color :", choosen_color_array)
    
    # 根据颜色找到对应的图像：
    # 需要注意数据是BGR 或 RGB的格式，BGR为opencv读取数据，很多情况下代码输出的都是RGB的格式
    mask = (instance_frame[:,:,0]==choosen_color_array[0])&(instance_frame[:,:,1]==choosen_color_array[1])&(instance_frame[:,:,2]==choosen_color_array[2])    
    if __is_debug:
        print("Mask here is :", mask)
    
    # 保存图像：
    mask_color = np.array((255, 255, 255))
    mask_frame = mask.reshape(mh, mw, 1)*mask_color.reshape(1, 1, -1).astype(np.uint8)
    # cv2.imwrite("/workspace/project/test/test_mask_frame.jpg", mask_frame)
    
    return mask, mh, mw
    pass


def get_pcd_by_name(depth_array, rgb_frame, instance_frame, instance_map, choose_kind=choose_kind, max_distance=5, __is_debug=False):
    # 根据类别名获取到对应点云数据：
    # print()
    
    # print(f"输入的深度图{depth_array}")
    # print(f"输入的rgb{rgb_frame}")
    # print(f"输入的instance{instance_frame}")
    # print(f"输入的mapping{instance_map}")
  
    lab_camera_intrinsic = np.array([[732.9993,   0.0000, 320.0000],
                                    [  0.0000, 732.9993, 240.0000],
                                    [  0.0000,   0.0000,   1.0000]])
    mask, frame_h, frame_w = get_choosen_pcd(depth_array, rgb_frame, instance_frame, instance_map, choose_kind=choose_kind, __is_debug=__is_debug)
    
    # print(f"处理之后的mask{mask}")
    # print(f"处理之后的frame{frame_h}")
    # 获取点云：
    pcd_masked_box_pcd = get_pcd(rgb_frame, depth_array, mask, frame_h, frame_w, max_distance=max_distance, o3d_intrinsic=lab_camera_intrinsic, depth_scale=1)
    # print(f"点云信息是{np.array(pcd_masked_box_pcd.points)}")
    # print(f"点云信息是{np.round(np.array(pcd_masked_box_pcd.colors)*255).astype(int)}")
    # print(f"点云信息维度是{pcd_masked_box_pcd.scale}")
    # 保存点云：用于查看
    # o3d.io.write_point_cloud(supple_path + "/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/tasks/manager_based/grasp2/pcd/test_pcd.pcd", pcd_masked_box_pcd)
    # o3d.io.write_point_cloud("/workspace/project/test/test_pcd/test_pcd.pcd", pcd_masked_box_pcd)
    if (len(pcd_masked_box_pcd.points)<100):
    #     downsampled_pcd = pcd_masked_box_pcd.farthest_point_down_sample(100)
    # else:
    #     downsampled_pcd = pcd_masked_box_pcd
        print("点云数目少于100 False")
    # o3d.io.write_point_cloud(supple_path + "/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/tasks/manager_based/grasp1/pcd/test_pcd.pcd", downsampled_pcd)
    # print(f"下采样的点云是{np.array(downsampled_pcd.points)}")
    # print(f"下采样点云的数量是{len(np.array(downsampled_pcd.points))}")
    return np.array(pcd_masked_box_pcd.points), np.round(np.array(pcd_masked_box_pcd.colors)*255).astype(int)
    # , np.array(downsampled_pcd.points)


def get_pcd_by_name_in_scene(depth_array, rgb_frame, instance_frame, instance_map, choose_kind=choose_kind, max_distance=5, __is_debug=False):
    # 根据类别名获取到对应点云数据：
    # print()
    
    # print(f"输入的深度图{depth_array}")
    # print(f"输入的rgb{rgb_frame}")
    # print(f"输入的instance{instance_frame}")
    # print(f"输入的mapping{instance_map}")
  
    lab_camera_intrinsic = np.array([[732.9993,   0.0000, 320.0000],
                                    [  0.0000, 732.9993, 240.0000],
                                    [  0.0000,   0.0000,   1.0000]])
    mask, frame_h, frame_w = get_choosen_pcd(depth_array, rgb_frame, instance_frame, instance_map, choose_kind=choose_kind, __is_debug=__is_debug)
    
    # print(f"处理之后的mask{mask}")
    # print(f"处理之后的frame{frame_h}")
    # 获取点云：
    pcd_masked_box_pcd = get_pcd(rgb_frame, depth_array, None, frame_h, frame_w, max_distance=max_distance, o3d_intrinsic=lab_camera_intrinsic, depth_scale=1)

    # 保存点云：用于查看
    o3d.io.write_point_cloud(supple_path + "/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/tasks/manager_based/grasp7/pcd/test_pcd.pcd", pcd_masked_box_pcd)
    # o3d.io.write_point_cloud("/workspace/project/test/test_pcd/test_pcd.pcd", pcd_masked_box_pcd)
    if (len(pcd_masked_box_pcd.points)<100):
    #     downsampled_pcd = pcd_masked_box_pcd.farthest_point_down_sample(100)
    # else:
    #     downsampled_pcd = pcd_masked_box_pcd
        print("点云数目少于100 False")
    # o3d.io.write_point_cloud(supple_path + "/workspace/lib/ur5_isaaclab/source/ur5_isaaclab/ur5_isaaclab/tasks/manager_based/grasp1/pcd/test_pcd.pcd", downsampled_pcd)
    # print(f"下采样的点云是{np.array(downsampled_pcd.points)}")
    # print(f"下采样点云的数量是{len(np.array(downsampled_pcd.points))}")
    return np.array(pcd_masked_box_pcd.points), np.round(np.array(pcd_masked_box_pcd.colors)*255).astype(int), mask


if __name__ == '__main__':
    depth_array, rgb_frame, instance_frame, instance_map = read_data(current_data_path, __is_debug=__IS_DEBUG)
    get_pcd_by_name(depth_array, rgb_frame, instance_frame, instance_map, choose_kind=choose_kind, __is_debug=__IS_DEBUG)
    
    # mask, frame_h, frame_w = get_choosen_pcd(depth_array, rgb_frame, instance_frame, instance_map, choose_kind=choose_kind)
    
    # lab_camera_intrinsic = np.array([[732.9993,   0.0000, 320.0000],
    #                                 [  0.0000, 732.9993, 240.0000],
    #                                 [  0.0000,   0.0000,   1.0000]])
    
    # # 获取点云：
    # pcd_masked_box_pcd = get_pcd(rgb_frame, depth_array, mask, frame_h, frame_w, o3d_intrinsic=lab_camera_intrinsic)
    # o3d.io.write_point_cloud("/workspace/project/test/test_pcd.pcd", pcd_masked_box_pcd)