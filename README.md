
![UR5 Isaac Lab](images/wallpaper.png)
# UR5 Isaac Lab


[![IsaacSim](https://img.shields.io/badge/IsaacSim-4.5.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![IsaacLab](https://img.shields.io/badge/IsaacLab-main-silver.svg)](https://isaac-sim.github.io/IsaacLab/main/index.html)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://docs.python.org/3/whatsnew/3.10.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![Windows platform](https://img.shields.io/badge/platform-windows--64-orange.svg)](https://www.microsoft.com/en-us/)
[![License](https://img.shields.io/badge/license-Apache--2.0-yellow.svg)](https://opensource.org/license/apache-2-0)



This repository contains the implementation of the UR5 robot with the gripper robotiq 2f 85 in Isaac lab. It contains the simulated of the robot and examples on how to interact with it inside Isaac Lab enviroment. Also is included the implementation of diferent RL algorithms. 

## Requirements

- Conda environment with Python 3.10
- Isaac Lab installed (see [Isaac Lab installation](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html))

## How to Run the Code

1. **Clone the repository:**
    ```bash
    git clone https://github.com/inaki1111/UR5_IsaacLab.git
    ```

2. **Access the repository:**
    ```bash
    cd UR5_IsaacLab
    ```

3. **Activate the conda environment:**
    ```bash
    conda activate isaacsim
    ```

4. **Run the code:**
    ```bash
    python scripts/examples/main.py --enable_cameras
    ```

5. **Run the controller:**
    Test of the Differential IK Controller given by the example in isaac lab with the UR5
    ```bash
    python scripts/examples/diff_ik.py --enable_cameras
    ```

6. **Watch the robot camera**
    ![UR5 Isaac Lab](images/1.png)
    ![UR5 Isaac Lab](images/2.png)

7. **To run the cube**
    ```bash
    python scripts/examples/grab_cube.py

    ```

8. **To train the reinforcement learning lift cube enviroment**
    ```bash
    python scripts/rsl_rl/train.py --task=Isaac-Lift-Cube-UR5-v0 --headless
    ```

9. **To play the reinforcement learning lift cube enviroment**
    ```bash
    python scripts/rsl_rl/play.py --task=Isaac-Lift-Cube-UR5-v0 --num_envs=1
    ```

10. **To play in livestream mode**
    ```bash
    python scripts/rsl_rl/play.py --task=Isaac-Lift-Cube-UR5-v0 --num_envs=1 --headless --livestream 2
    ```
