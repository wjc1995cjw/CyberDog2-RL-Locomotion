# 🤖 CyberDog2-RL-Locomotion

![Status](https://img.shields.io/badge/Status-Work_in_Progress-orange)
![License](https://img.shields.io/badge/License-MIT-blue)
![Platform](https://img.shields.io/badge/Platform-ROS2_Humble-brightgreen)
![Sim](https://img.shields.io/badge/Simulation-Isaac_Lab%20%7C%20Gazebo-lightgrey)

基于强化学习的小米铁蛋 2 (CyberDog 2) 四足机器人全链路运动控制与 Sim-to-Real 预研项目。

## 📢 声明与致谢 (Acknowledgements)

本项目的核心强化学习训练框架基于优秀的开源项目 **[legged-loco](https://github.com/yang-zj1026/legged-loco.git)** 进行二次开发与深度定制。
感谢原作者在四足机器人强化学习领域做出的杰出开源贡献！本项目在此框架基础上，针对特定硬件模型和部署场景进行了针对性的重构与优化。

## 🚀 主要修改与新增特性 (Modifications & Features)

与原始 `legged-loco` 框架相比，本项目完成了以下核心适配与重构工作：

* **🤖 硬件模型深度适配 (Hardware Integration):**
  * 导入并清洗了 CyberDog 2 的 URDF/MJCF 动力学模型。
  * 重新标定并对齐了各个关节的物理限位、质量惯量矩阵以及电机力矩约束，确保训练环境与真机物理特性高度一致。
* **🧠 Reward 体系重构 (Reward Function Shaping):**
  * 针对 CyberDog 2 的步态特性，对原本的奖励函数（Reward Function）进行了二次调参。
  * 调整了包括平滑度惩罚、接触力惩罚、以及横滚/俯仰角姿态约束的权重，提升粗糙地形下的运动稳定性。
* **🌉 工程全链路打通 (Pipeline Bridge):**
  * 重构了部分模型导出接口，为后续无缝接入 `rl_sar` 框架及 Gazebo 高保真仿真测试提供标准化的 ONNX/PT 模型输出格式。

## 🗺️ 开发路线图 (Roadmap)

本项目致力于实现从 `Isaac Lab 训练 -> Gazebo 仿真 -> 真机闭环` 的完整链路。目前正处于仿真调优阶段：

- [x] 强化学习训练环境搭建与 `legged-loco` 框架梳理
- [x] CyberDog 2 动力学模型导入与动作/状态空间对齐
- [x] 跑通基础 PPO 算法，完成 Reward 函数初步重构
- [ ] **(WIP)** 平地环境下的常规步态训练，接收速度指令移动
- [ ] **(WIP)** 复杂粗糙地形环境下的策略微调 (Fine-tuning) 与鲁棒性测试
- [ ] 将策略下发至 `rl_sar` 框架，完成 Gazebo 全链路仿真测试
- [ ] ROS 2 (Humble) 节点通讯重构与底层控制指令适配
- [ ] 真机 Sim-to-Real 部署与调试

## 📝 技术沉淀与专栏连载

关于本项目的从 0 到 1 架构选型、踩坑记录以及强化学习调参心得，正在知乎专栏同步连载中。欢迎交流探讨：
👉 **[知乎专栏：具身智能实战：强化学习与落地全路线](https://www.zhihu.com/column/c_2050968357055341530)**

## ⚙️ 快速开始 (Quick Start)

*(注：核心代码仍在整理与打磨中，待仿真效果达到 Release 标准后将逐步开放源码。以下为环境依赖预留说明。)*

### 依赖环境
* Ubuntu 22.04
* ROS 2 Humble
* Python 3.8+ / PyTorch
* Isaac Lab / Isaac Gym

### 训练启动 (Preview)
```bash
# 激活环境
conda activate cyberdog_rl

# 启动 PPO 训练脚本 (参数正在迭代中)
python scripts/train.py --task CyberDog2-RoughTerrain
