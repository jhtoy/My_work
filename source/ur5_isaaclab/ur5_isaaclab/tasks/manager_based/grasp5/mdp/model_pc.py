# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# 版权声明：本代码归属NVIDIA CORPORATION所有，保留所有知识产权和专有权利
# 未经NVIDIA CORPORATION书面许可，禁止任何形式的使用、复制、披露或分发本软件及相关文档

# 导入命令行参数解析模块，用于解析用户输入的运行参数
import argparse
# 导入文件路径匹配模块，用于查找指定目录下的JSON文件
import glob
# 导入JSON处理模块，用于读取点云数据文件
import json
# 导入操作系统模块，用于路径处理和文件存在性判断
import os
# 导入配置文件处理模块，用于加载GraspGen的配置文件
import omegaconf

# 导入数值计算模块，用于数组运算和数据处理
import numpy as np
# 再次导入omegaconf（可能是冗余导入，保留原代码结构）
import omegaconf
# 导入PyTorch深度学习框架，用于张量运算和模型推理
import torch

# 导入trimesh的变换模块，用于三维空间中的平移、旋转等变换计算
import trimesh.transformations as tra
# 导入IPython的embed函数，用于交互式调试（运行时可进入调试模式）
from IPython import embed

import time



from grasp_gen.models.grasp_gen import GraspGen

# from grasp_gen.models.discriminator import GraspGenDiscriminator

# from grasp_gen.models.generator import GraspGenGenerator

from grasp_gen.models.model_utils import (
    PointNetPlusPlus,
    # SinusoidalPosEmb,
    # compute_grasp_loss,
    # convert_to_ptv3_pc_format,
    # load_pretrained_checkpoint_to_dict,
    # offset2batch,
)


# 从grasp_gen模块导入抓取生成采样器和配置加载函数
from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
# print(f"graspgen文件路径: {GraspGenSampler.__file__}-----------------------------------------------------------")
# 从可视化工具模块导入meshcat相关的可视化函数
from grasp_gen.utils.meshcat_utils import (
    create_visualizer,  # 创建meshcat可视化器
    get_color_from_score,  # 根据抓取置信度生成对应的颜色（用于可视化区分）
    get_normals_from_mesh,  # 从网格获取法向量（本脚本未使用，保留原导入）
    make_frame,  # 创建坐标系框架（本脚本未使用，保留原导入）
    visualize_grasp,  # 可视化抓取姿态
    visualize_mesh,  # 可视化网格模型（本脚本未使用，保留原导入）
    visualize_pointcloud,  # 可视化点云
)
# 从点云工具模块导入离群点移除函数
from grasp_gen.utils.point_cloud_utils import point_cloud_outlier_removal

# 是否可视化开关：
__IS_VIS = False


def parse_args():
    """
    解析命令行输入参数的函数
    返回解析后的参数对象，包含用户指定的所有运行配置
    """
    # 创建参数解析器实例，指定脚本描述信息
    parser = argparse.ArgumentParser(
        description="Visualize grasps on a single object point cloud after GraspGen inference"
    )
    # 添加点云数据目录参数
    parser.add_argument(
        "--sample_data_dir",
        type=str,
        default="/workspace/lib/GraspGen/models/sample_data/real_object_pc/",
        help="Directory containing JSON files with point cloud data"  # 说明：存储点云数据JSON文件的目录
    )
    # 添加夹爪配置文件路径参数
    parser.add_argument(
        "--gripper_config",
        type=str,
        default="/workspace/lib/GraspGen/models/checkpoints/graspgen_robotiq_2f_140.yml",
        help="Path to gripper configuration YAML file"  # 说明：夹爪配置YAML文件的路径（必需参数）
    )
    # 添加抓取置信度阈值参数
    parser.add_argument(
        "--grasp_threshold",
        type=float,
        default=0.8,
        help="Threshold for valid grasps. If -1.0, then the top 100 grasps will be ranked and returned"  # 说明：有效抓取的置信度阈值；若为-1.0则返回排名前100的抓取
    )
    # 添加生成抓取数量参数
    parser.add_argument(
        "--num_grasps",
        type=int,
        default=200,
        help="Number of grasps to generate"  # 说明：需要生成的抓取姿态数量
    )
    # 添加是否返回Top-K抓取的布尔参数
    parser.add_argument(
        "--return_topk",
        action="store_true",
        help="Whether to return only the top k grasps"  # 说明：是否只返回排名前K的抓取姿态
    )
    # 添加Top-K抓取数量参数
    parser.add_argument(
        "--topk_num_grasps",
        type=int,
        default=-1,
        help="Number of top grasps to return when return_topk is True"  # 说明：当return_topk为True时，返回的Top-K抓取数量（默认100）
    )

    # 解析命令行参数并返回
    return parser.parse_args()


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


def process_point_cloud(pc, grasps, grasp_conf):
    """
    处理点云和抓取姿态的函数：将点云和抓取姿态进行中心化（消除平移偏移）
    参数：
        pc: 原始点云数据（N×3数组，N为点云数量）
        grasps: 原始抓取姿态（M×4×4数组，M为抓取数量，4×4为齐次变换矩阵）
        grasp_conf: 抓取置信度（M维数组，对应每个抓取的置信度分数）
    返回：
        pc_centered: 中心化后的点云
        grasps_centered: 中心化后的抓取姿态
        scores: 基于置信度生成的颜色值（用于可视化）
    """
    # 根据抓取置信度生成对应的颜色（255尺度，RGB格式），用于可视化时区分不同置信度的抓取
    scores = get_color_from_score(grasp_conf, use_255_scale=True)
    # 打印置信度的最小值和最大值，用于调试和结果分析
    # print(f"Scores with min {grasp_conf.min():.3f} and max {grasp_conf.max():.3f}")

    # 确保抓取姿态的齐次变换矩阵最后一个元素为1（齐次矩阵标准形式：[R t; 0 1]，t为平移向量）
    grasps[:, 3, 3] = 1

    # 计算点云的均值（重心），生成平移矩阵：将点云重心移至坐标系原点
    T_subtract_pc_mean = tra.translation_matrix(-pc.mean(axis=0))
    T_subtract_pc_mean_inv = tra.translation_matrix(pc.mean(axis=0))
    # 对点云应用平移变换，得到中心化后的点云
    pc_centered = tra.transform_points(pc, T_subtract_pc_mean)
    # 对每个抓取姿态应用相同的平移变换，确保抓取姿态与中心化后的点云对齐
    grasps_centered = np.array(
        [T_subtract_pc_mean @ np.array(g) for g in grasps.tolist()]
    )

    # 返回中心化后的点云、抓取姿态和置信度对应的颜色
    return pc_centered, grasps_centered, scores, T_subtract_pc_mean_inv


def model_from_pc(pc_data, pc_color_data, random_grasp, random_confg):
    """
    脚本主函数：执行点云加载、处理、抓取推理和可视化的完整流程
    """
    # 解析命令行参数，获取用户配置
    # args = parse_args()
    # args.return_topk = True
    return_topk = True
    topk_num_grasps=-1
    topk_num_grasps = 5
    gripper_config = supple_path+"/workspace/lib/GraspGen/models/checkpoints/graspgen_robotiq_2f_140.yml"
    # # 检查夹爪配置文件是否提供，未提供则抛出错误
    # if args.gripper_config == "":
    #     raise ValueError("Gripper config is required")

    # # 检查夹爪配置文件是否存在，不存在则抛出错误
    # if not os.path.exists(args.gripper_config):
    #     raise ValueError(f"Gripper config {args.gripper_config} does not exist")

    # 处理return_topk参数逻辑：若启用且未指定topk_num_grasps，则默认返回前100个抓取
    # if args.return_topk and args.topk_num_grasps == -1:
    #     args.topk_num_grasps = 5
    if return_topk and topk_num_grasps == -1:
        topk_num_grasps = 5

    # # 查找指定目录下所有的JSON点云数据文件
    # json_files = glob.glob(os.path.join(args.sample_data_dir, "*.json"))
    
    if __IS_VIS:
        # 创建meshcat可视化器实例（用于实时可视化点云和抓取姿态）
        vis = create_visualizer()

    # 加载夹爪配置文件，获取GraspGen模型的完整配置
    # grasp_cfg = load_grasp_cfg(args.gripper_config)
    grasp_cfg = load_grasp_cfg(gripper_config)
    # 从配置中获取夹爪名称（用于可视化时加载对应的夹爪模型）
    gripper_name = grasp_cfg.data.gripper_name

    # 初始化GraspGen抓取采样器（只初始化一次，避免重复加载模型，提升效率）
    grasp_sampler = GraspGenSampler(grasp_cfg)






    if __IS_VIS:
        # 删除可视化器中之前的所有元素，避免不同物体的可视化结果相互干扰
        vis.delete()

    # 读取JSON文件中的点云数据：以二进制只读模式打开文件，加载JSON数据
    # data = json.load(open(json_file, "rb"))
    # 提取点云数据（N×3数组）
    # pc = np.array(data["pc"])
    pc = np.array(pc_data)
    # print(f"pc shape is : {pc.shape}")
    # print(f"pc是{type(pc)}")
    # 提取点云颜色（N×3数组，RGB格式）
    # pc_color = np.array(data["pc_color"])
    pc_color = np.array(pc_color_data)
    # print(f"pc_color是{pc_color.shape}")
    # 提取原始抓取姿态（M×4×4数组）
    # grasps = np.array(data["grasp_poses"])
    grasps = np.array(random_grasp)
    # 提取原始抓取置信度（M维数组）
    # grasp_conf = np.array(data["grasp_conf"])
    grasp_conf = np.array(random_confg)

    # 调用process_point_cloud函数，对点云和抓取姿态进行中心化处理
    pc_centered, grasps_centered, scores, grasp_inv = process_point_cloud(
        pc, grasps, grasp_conf
    )

    if __IS_VIS:
        # 可视化中心化后的原始点云：指定可视化名称"pc"，点大小0.0025（单位：米）
        visualize_pointcloud(vis, "pc", pc_centered, pc_color, size=0.0025)

    # print(f"pc_centered shape is : {pc_centered.shape}")
    # removal_start = time.perf_counter()
    # 对点云进行离群点移除：输入为PyTorch张量，返回过滤后的点云和被移除的离群点
    pc_filtered, pc_removed = point_cloud_outlier_removal(
        torch.from_numpy(pc_centered)
    )
    # removal_use = time.perf_counter() - removal_start
    # print(f"removal outlier points use time : {removal_use}")
    
    # 将过滤后的点云和离群点转换为numpy数组（方便后续处理）
    pc_filtered = pc_filtered.numpy()
    pc_removed = pc_removed.numpy()
    
    if __IS_VIS:
        # 可视化被移除的离群点：用红色（[255,0,0]）标记，点大小0.003，名称"pc_removed"
        visualize_pointcloud(vis, "pc_removed", pc_removed, [255, 0, 0], size=0.003)

    
    # start_time = time.time()
    # 对过滤后的点云运行GraspGen推理，生成抓取姿态和对应的置信度
    grasps_inferred, grasp_conf_inferred = GraspGenSampler.run_inference(
        pc_filtered,  # 输入：过滤后的干净点云
        grasp_sampler,  # 传入初始化好的抓取采样器
        # grasp_threshold=args.grasp_threshold,  # 抓取置信度阈值
        grasp_threshold=0.8,  # 抓取置信度阈值
        # num_grasps=args.num_grasps,  # 生成的抓取数量
        num_grasps=200,  # 生成的抓取数量
        min_grasps = 2,
        # topk_num_grasps=args.topk_num_grasps,  # Top-K抓取数量（仅return_topk为True时生效）
        topk_num_grasps=topk_num_grasps,  # Top-K抓取数量（仅return_topk为True时生效）

    )
    # end_time=time.time()
    # print(f"获取抓取点时间是{end_time-start_time}")
    # print(f"抓取总的结果是{grasps_inferred}")

    # 判断是否生成了有效的抓取姿态（长度>0）
    if len(grasps_inferred) > 0:
        # print(f"生成{len(grasps_inferred)}个有效抓取点")
        # print(f"生成的抓取点得分是{grasp_conf_inferred}")
        # 将PyTorch张量格式的置信度转换为numpy数组（CPU上运行，避免GPU依赖）
        grasp_conf_inferred = grasp_conf_inferred.cpu().numpy()
        # 将PyTorch张量格式的抓取姿态转换为numpy数组
        grasps_inferred = grasps_inferred.cpu().numpy()
        # 确保推断出的抓取姿态齐次矩阵最后一个元素为1（符合齐次矩阵标准）
        grasps_inferred[:, 3, 3] = 1
        
        if __IS_VIS:
            # 根据推断的抓取置信度生成对应的颜色（用于可视化区分）
            scores_inferred = get_color_from_score(
                grasp_conf_inferred, use_255_scale=True
            )
        # 打印推断结果：抓取数量、置信度范围（保留3位小数）
        # print(
        #     f"Inferred {len(grasps_inferred)} grasps, with scores ranging from {grasp_conf_inferred.min():.3f} - {grasp_conf_inferred.max():.3f}"
        # )

        
        # 遍历每个推断出的抓取姿态，逐个可视化
        for j, grasp in enumerate(grasps_inferred):
            if __IS_VIS:
                visualize_grasp(
                    vis,  # 可视化器实例
                    f"grasps_objectpc_filtered/{j:03d}/grasp",  # 可视化名称（按索引命名，方便区分）
                    grasp,  # 当前抓取姿态（4×4齐次矩阵）
                    color=scores_inferred[j],  # 对应的颜色（基于置信度）
                    gripper_name=gripper_name,  # 夹爪名称（用于加载对应夹爪模型）
                    linewidth=0.6,  # 可视化线宽（0.6像素，保证清晰可见）
                )
            # 打印当前抓取姿态的齐次矩阵（用于调试和结果记录）
            # print(f"抓取结果是{grasp}")
        grasps_camera = np.array(
            [grasp_inv @ np.array(g) for g in grasps_inferred.tolist()]
        )
        # print(f"逆变换4*4矩阵是{grasp_inv}")
        # print(f"初始抓取点是{grasps_inferred[0]}111111111111111111111111")
        # print(f"逆变换之后的抓取点是{grasps_centered[0]}222222222222222222222222")
        return grasps_camera[0], grasps_inferred[0], pc_centered
        # return grasps_inferred[0]
    # 若未生成有效抓取姿态，打印提示信息
    else:
        print(f"没有有效抓取姿态")
        return torch.zeros(4,4)

    

if __name__ == "__main__":
    json_file = "/workspace/lib/GraspGen/models/sample_data/real_object_pc/111.json"
    data = json.load(open(json_file, "rb"))
    pc_data = np.array(data["pc"])
    pc_color = np.array(data["pc_color"])
    grasps = np.array(data["grasp_poses"])
    grasp_conf = np.array(data["grasp_conf"])
    result = model_from_pc(pc_data, pc_color, grasps, grasp_conf)
    # print(f"结果是{result}")