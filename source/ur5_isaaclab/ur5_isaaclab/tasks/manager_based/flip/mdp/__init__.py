# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""This sub-module contains the functions that are specific to the locomotion environments."""


'''
首先将 IsaacLab 框架中mdp模块的所有内容（如基础函数、类）导入到当前模块中；
然后将reach/mdp/rewards.py中自定义的奖励函数（如position_command_error、orientation_command_error等）也导入到当前模块中。
它合并后的 mdp 模块本质上是 ur5_isaaclab.tasks.manager_based.reach.mdp 这个完整路径下的模块， 或者路径 from ur5_isaaclab.tasks.manager_based.reach import mdp
其他文件夹可以通过路径导入reach文件夹中独立的合并模块mdp，这两个路径指向同一个模块
'''

from isaaclab.envs.mdp import *  # noqa: F401, F403

from .rewards import *  # noqa: F401, F403
from .event import * 
from .commands import *
from .observation import * 
from .termination import * 

# from .action import * 

# from .model_pc import *