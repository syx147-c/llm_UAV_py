# 无人机全自主可控研发 — 项目方案

> **版本**: v1.0 | **日期**: 2026-05-23 | **作者**: 技术调研

---

## 目录

1. [项目概述](#1-项目概述)
2. [系统整体架构](#2-系统整体架构)
3. [分模块技术选型与算法](#3-分模块技术选型与算法)
4. [仿真环境方案](#4-仿真环境方案)
5. [硬件平台方案](#5-硬件平台方案)
6. [数据流与接口设计](#6-数据流与接口设计)
7. [开发阶段与里程碑](#7-开发阶段与里程碑)
8. [关键开源项目清单](#8-关键开源项目清单)
9. [风险评估与对策](#9-风险评估与对策)

---

## 1. 项目概述

### 1.1 目标

实现一个**全自主无人机系统**，核心能力包括：

- 地面控制台通过**自然语言**向无人机发送任务指令
- 无人机机载摄像头实时采集视频数据，传输给大模型
- 大模型进行视频关键帧切片、目标检测、目标跟踪和避障推理
- 推理结果转化为飞控指令，闭环执行

### 1.2 核心设计原则

| 原则 | 说明 |
|---|---|
| **全开源** | 所有算法/框架使用开源方案，技术自主可控 |
| **边云协同** | 机载边缘计算（Jetson）做实时感知，地面站/云端做大模型推理 |
| **模块解耦** | 感知、推理、控制三層分离，通过 ROS2 通信，可独立迭代 |
| **仿真先行** | 所有算法先在 Gazebo 仿真中验证，再迁移实机 |

### 1.3 你的当前环境

| 组件 | 状态 |
|---|---|
| 操作系统 | Windows 11 + WSL2 Ubuntu |
| PX4 飞控 | 已有（WSL 中） |
| Gazebo 仿真 | 已有（WSL 中） |
| Docker | 已安装 |
| Python | 3.x 已安装 |
| ROS2 | 待安装 |

---

## 2. 系统整体架构

```
                           ┌─────────────────────────────────────┐
                           │         地面控制台 (Web UI)           │
                           │   • 自然语言输入: "飞到仓库A，跟踪红色车辆" │
                           │   • 实时视频回传 & 检测结果叠加显示      │
                           │   • 飞控状态监控 & 紧急接管             │
                           └──────────────┬──────────────────────┘
                                          │ REST / WebSocket
                                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                    大模型推理 (地面站 GPU 服务器)                     │
│                                                                   │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐ │
│  │ 指令解析 VLM  │    │ 视觉推理 VLM  │    │ 任务规划 LLM          │ │
│  │ Qwen3-VL-8B   │    │ Qwen3-VL-8B   │    │ Qwen3-32B            │ │
│  │ (NL→结构化任务)│    │ (关键帧分析)   │    │ (任务分解→MAVSDK指令)  │ │
│  └──────────────┘    └──────────────┘    └──────────────────────┘  │
│         │                   ▲                    │                 │
└─────────┼───────────────────┼────────────────────┼─────────────────┘
          │                   │                    │
          │          关键帧切片上传           MAVSDK 任务指令
          │                   │                    │
          ▼                   │                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                   机载计算机 (NVIDIA Jetson Orin NX)               │
│                                                                   │
│  ┌───────────┐    ┌──────────────┐    ┌──────────────────────┐   │
│  │ YOLO26m   │───▶│ ByteTrack/   │───▶│ 关键帧筛选策略         │   │
│  │ 目标检测   │    │ OC-SORT 跟踪  │    │ (事件触发 + 固定频率)   │   │
│  └───────────┘    └──────────────┘    └───────┬──────────────┘   │
│                                                │                 │
│  ┌───────────────────┐    ┌──────────────────┐ │                 │
│  │ Depth Anything 3   │    │ EGO-Planner v2   │ │                 │
│  │ 单目深度估计 → 点云  │───▶│ 局部实时避障规划   │◀┘                 │
│  └───────────────────┘    └──────────────────┘                   │
│                                                                   │
│  ┌──────────────────────────────────────────┐                    │
│  │  边缘端小型 VLM (轻量指令兜底)               │                    │
│  │  SmolVLM2-2B / Qwen3-VL-2B (TensorRT 量化)│                    │
│  │  用途: 简单指令本地决策，降低通信延迟          │                    │
│  └──────────────────────────────────────────┘                    │
└─────────────────────────────────────────────────────────────────┘
          │
          │ MAVLink v2 (via MAVSDK-Python)
          ▼
┌──────────────────────┐
│    PX4 飞控 (Pixhawk)  │
│    姿态/位置/速度控制   │
└──────────────────────┘
          │
          ▼
┌──────────────────────┐
│    Gazebo 仿真  /  实机  │
│    Iris Quadcopter     │
└──────────────────────┘
```

---

## 3. 分模块技术选型与算法

### 3.1 目标检测 — YOLO26m

| 属性 | 详情 |
|---|---|
| **首选模型** | **YOLO26m** (Ultralytics, 2025.09) |
| **备选模型** | DEIMv2-S, RF-DETR |
| **参数量** | 20.4M |
| **TensorRT 延迟** | 4.7ms |
| **COCO mAP** | 53.1 |
| **许可证** | AGPL-3.0（研究免费） |
| **部署** | ONNX → TensorRT FP16 量化 (Jetson Orin) |

**选型理由**：

YOLO26 是截至 2026 年 5 月最强的 CNN 实时检测器，相比上一代的核心突破：

- **NMS-Free**：去除了非极大值抑制后处理，推理延迟更确定，端到端部署更简单
- **DFL 移除**：去掉了 Distribution Focal Loss，导出 INT8/FP16 更友好
- **ProgLoss + STAL**：渐进式损失 + 小目标感知标签分配，**无人机航拍场景小目标检测效果显著提升**
- **MuSGD 优化器**：混合 SGD+Muon（借鉴 Kimi K2），训练更快更稳定
- **CPU 推理快 43%**：边缘端优势明显

> **为什么不用 RT-DETRv2？** Transformer 检测器在复杂遮挡场景有优势，但参数更大、延迟更高、边缘部署更难。无人机实时感知场景（30FPS+）对延迟敏感，优先选 CNN。后续可对比测试 DEIMv2-S（50.9 AP / 9.71M 参数）作为轻量化替代。

**参考**：
- [YOLO26 Paper](https://huggingface.co/papers/2509.25164)
- [Ultralytics Docs](https://docs.ultralytics.com/)

---

### 3.2 单目深度估计 — Depth Anything 3

| 属性 | 详情 |
|---|---|
| **首选模型** | **Depth Anything 3 (DA3-Base)** (字节跳动, 2025.11) |
| **备选模型** | Depth Anything v2, Depth Pro (Apple) |
| **核心创新** | 单一 Transformer 架构，从任意视角恢复视觉空间 |
| **输出** | 相对深度图 + 伪点云（无需双目相机或 LiDAR） |
| **部署** | ONNX → TensorRT (Jetson Orin) |
| **许可证** | Apache 2.0 |

**选型理由**：

Depth Anything 3 是 DAv2 的重大升级，核心变化：

- **单一 Transformer 架构**（DAv2 是 CNN encoder + DPT decoder），统一处理深度估计、度量深度、多视图几何
- **任意视角重建**：不仅估计深度，还能恢复完整视觉空间，这对无人机 3D 避障至关重要
- **零样本泛化**：在未见过的场景（城市/森林/室内/夜间）深度估计质量显著优于 DAv2
- DA3-Small 适合 Jetson Orin 实时推理（~15FPS）

> **关键用途**：将单目 RGB → 深度图 → 伪点云 → 输入 EGO-Planner 做 3D 避障。替代了传统的双目相机或昂贵 LiDAR。

**参考**：
- [Depth Anything 3 GitHub](https://github.com/ByteDance-Seed/Depth-Anything-3)
- [DA3-BASE HuggingFace](https://huggingface.co/depth-anything/DA3-BASE)

---

### 3.3 多目标跟踪 — OC-SORT (主) + ByteTrack (备)

| 属性 | OC-SORT | ByteTrack |
|---|---|---|
| **HOTA** | 66.44 | 67.68 |
| **MOTA** | 74.55 | 78.04 |
| **FPS (CPU)** | ~1,483 | ~1,265 |
| **状态空间** | 7D Kalman [x,y,scale,ar,vx,vy,vs] | 8D Kalman [x,y,ar,h,vx,vy,va,vh] |
| **核心机制** | 观测中心恢复 (OCR) + 速度方向一致性 | 两阶段 BYTE 关联 |
| **无人机场景优势** | 处理双运动问题（相机运动+目标运动）| 检测质量高时跟踪最稳定 |
| **推荐库** | BoxMOT (8 种 tracker) | BoxMOT / Ultralytics 内置 |

**选型理由**：

无人机跟踪的核心挑战是**双运动问题**——无人机自身在移动，目标也在移动，传统 Kalman 匀速模型失效。

OC-SORT 的 **Observation-Centric Recovery (OCR)** 在目标被遮挡后，利用历史观测而非 Kalman 预测来恢复轨迹——这对无人机场景（俯拍遮挡、视角快速变化）效果显著。

> **策略**：默认使用 OC-SORT，在无人机悬停/缓慢巡航时切换 ByteTrack。两者都在 BoxMOT 库中，切换只需改一行配置。

**关键调参**（无人机场景）：
- `delta_t=3`：速度估计窗口，快速运动可降至 2
- `Q_xy_scaling=0.05`：调大让 Kalman 更信任观测而非运动预测
- `max_age=15`：缩短轨迹保留帧数，防止拖尾残留

**参考**：
- [BoxMOT GitHub](https://github.com/mikel-brostrom/boxmot) (支持 CMC 相机运动补偿)
- [Roboflow Trackers](https://github.com/roboflow/trackers) (Apache 2.0 许可证)

---

### 3.4 语义分割 — YOLO26-seg（统一框架）

| 属性 | 详情 |
|---|---|
| **首选模型** | **YOLO26m-seg** |
| **备选模型** | SegFormer B2, ViT-Adapter |
| **用途** | 场景理解（道路/建筑物/植被/水域/行人区域识别） |
| **部署** | ONNX → TensorRT, 与检测模型共用一个推理框架 |

**选型理由**：

YOLO26 原生支持 instance segmentation，与检测共用一个 runtime，减少部署复杂度。无人机场景不需要高精度全景分割（如 Cityscapes 级），YOLO26-seg 的实例分割足够。

---

### 3.5 局部避障路径规划 — EGO-Planner v2

| 属性 | 详情 |
|---|---|
| **首选算法** | **EGO-Planner v2** (浙大 FAST Lab) |
| **备选算法** | FASTER, Bubble-Planner, Agilicious |
| **输入** | 深度估计生成的 3D 点云 / ESDF 地图 |
| **输出** | 局部轨迹 (position/velocity/yaw setpoints) |
| **频率** | 50-100Hz (实时规划) |
| **许可证** | GPL-3.0 |

**选型理由**：

EGO-Planner 专为无人机高速避障设计，核心优势：

- **基于梯度的局部规划**：无需建立全局地图，在 ESDF（欧几里德符号距离场）中梯度下降生成光滑轨迹
- **实时性强**：规划周期 < 10ms，适合 30km/h+ 的无人机飞行
- **ROS2 原生**：与 PX4 + Gazebo 生态深度集成
- **支持动态障碍物**：EGO-Planner v2 引入障碍物速度预测，可避让移动障碍物

> **与 FASTER 对比**：FASTER 在全景高速飞行的安全性上更优（加入可达性约束），但计算开销更大。EGO-Planner 在中等速度（<15m/s）场景下延迟更低且更成熟。初期用 EGO-Planner，后期根据速度需求评估 FASTER。

**参考**：
- [EGO-Planner GitHub](https://github.com/ZJU-FAST-Lab/ego-planner)
- [FASTER GitHub](https://github.com/ZJU-FAST-Lab/FASTER)

---

### 3.6 大模型（VLM/LLM）— 云端 Qwen3-VL + 边缘端 SmolVLM2

#### 3.6.1 地面站：主要推理

| 属性 | 视觉语言模型 (VLM) | 大语言模型 (LLM) |
|---|---|---|
| **首选模型** | **Qwen3-VL-8B** (阿里通义, 2026) | **Qwen3-32B** (阿里通义, 2026) |
| **备选模型** | InternVL3-8B, Qwen2.5-VL-7B | DeepSeek-V3, Qwen3-14B |
| **部署** | vLLM + GPU (RTX 4090/ A6000) | vLLM + GPU |
| **精度** | MMBench 84.5, VideoMME 65.4 | MMLU-Pro 76.8 (Qwen3-32B) |
| **延迟目标** | <500ms (8B 模型) | <1s (32B 模型) |
| **许可证** | Apache 2.0 | Apache 2.0 |

**Qwen3-VL 核心能力**（对无人机场景的关键价值）：
- **动态分辨率**：支持任意分辨率输入，适配不同摄像头画幅
- **长视频理解**：VideoMME 65.4，可处理多帧连续视频流，理解时序事件
- **中英文双语**：自然语言指令兼容中英文
- **视觉定位 (Grounding)**：可输出目标的 bounding box 坐标，直接传给跟踪器
- **数学推理**：可估算目标距离/速度（配合深度估计验证）

#### 3.6.2 机载边缘端：轻量兜底

| 属性 | 详情 |
|---|---|
| **首选模型** | **SmolVLM2-2B** (HuggingFace, 2025) 或 **Qwen3-VL-2B** |
| **部署** | TensorRT-LLM INT4 量化 → Jetson Orin NX (16GB) |
| **用途** | 简单指令本地决策（"悬停"、"返航"、"规避左侧障碍物"） |
| **延迟** | <100ms (本地推理) |
| **触发条件** | 通信中断 / 低延迟需求 / 紧急避障 |

**为什么需要边缘 VLM？**
- 通信链路不可靠时，无人机不能完全依赖地面站
- 本地轻量 VLM 处理简单指令（"切换到跟踪模式"），减少往返延迟
- 复杂场景才回传关键帧到地面站做深度推理

**参考**：
- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)
- [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)

---

### 3.7 通信中间件 — ROS2 Humble + MAVSDK-Python

| 组件 | 版本 | 用途 |
|---|---|---|
| **ROS2** | Humble (LTS) | 机载各节点通信（检测→跟踪→规划→控制） |
| **MAVSDK-Python** | v2.x | 地面站 ↔ PX4 飞控 MAVLink 通信 |
| **px4_ros2** | main | PX4 官方 ROS2 接口库（替代传统 MAVROS） |
| **GStreamer** | 1.24 | 视频流低延迟推流 (RTSP/WebRTC) |

**ROS2 节点设计**：
```
/detector       →  /tracker        →  /keyframe_selector
/estimator      →  /planner        →  /mavlink_bridge
                                    →  /video_streamer
```

> **为什么用 px4_ros2 替代 MAVROS？** MAVROS 已进入维护模式，PX4 官方推荐 `px4_ros2` 库，基于 uXRCE-DDS 协议，延迟更低。

---

### 3.8 视频传输 — GStreamer + RTSP/WebRTC

| 组件 | 详情 |
|---|---|
| **机载推流** | GStreamer pipeline: `nvarguscamerasrc → nvv4l2h264enc → rtspclientsink` |
| **传输协议** | RTSP (低延迟) / WebRTC (NAT 穿透) |
| **分辨率** | 1080p@30FPS（检测）/ 4K@15FPS（关键帧） |
| **带宽** | ~4-8 Mbps (H.264) |

---

## 4. 仿真环境方案

### 4.1 核心仿真栈

| 层级 | 组件 | 用途 |
|---|---|---|
| **仿真引擎** | Gazebo Classic 11 (现有) / Gazebo Ignition (Fortress) | 物理仿真：重力、碰撞、传感器噪声 |
| **飞控 SITL** | PX4-Autopilot (main branch) | 飞控软件在环仿真，运行真实 PX4 代码 |
| **无人机模型** | Iris Quadcopter (3DR) | 默认四旋翼，带 IMU/气压计/GPS/磁力计 |
| **视觉传感器** | Gazebo Camera Plugin + 自定义噪声模型 | 仿真 RGB 相机 + 深度相机 |
| **ROS2 桥接** | `ros_gz` (ros_gz_bridge) | Gazebo ↔ ROS2 消息双向转换 |

### 4.2 高级仿真（可选第二阶段）

| 平台 | 用途 | 何时引入 |
|---|---|---|
| **NVIDIA Isaac Sim** | 高质量视觉数据生成、域随机化、合成训练数据 | 需要大量标注数据时 |
| **AirSim** | 超逼真视觉仿真（虚幻引擎渲染） | 视觉算法验证阶段 |

### 4.3 仿真场景设计

| 场景 | 难度 | 验证目标 |
|---|---|---|
| 空旷场地 + 静态障碍物 | ★ | 基础目标检测 + 简单避障 |
| 城市街区 + 行人/车辆 | ★★ | 多目标跟踪 + 动态避障 |
| 森林/楼宇间 + GPS 丢失 | ★★★ | 视觉导航 + 深度估计鲁棒性 |
| 夜间/雨雾 | ★★★★ | 低能见度感知 + 传感器融合 |
| 多机协同 | ★★★★★ | 多无人机任务分配（远期） |

---

## 5. 硬件平台方案

### 5.1 开发阶段（当前 — 仿真为主）

| 组件 | 推荐配置 | 你当前状态 |
|---|---|---|
| CPU | Intel i7/i9 或 AMD Ryzen 7+ | ✅ Windows PC |
| GPU | NVIDIA RTX 4090 (24GB) 或 RTX 4070+ | 待确认（用于大模型推理） |
| RAM | 64GB | 待确认 |
| 存储 | 2TB NVMe SSD | 待确认 |
| OS | Windows 11 + WSL2 Ubuntu 22.04 | ✅ 已有 |

### 5.2 实机阶段（仿真验证完成后）

| 层级 | 硬件 | 预计成本 (CNY) |
|---|---|---|
| **飞控** | Pixhawk 6X / Cube Orange+ | 2,000 - 4,000 |
| **机载计算机** | NVIDIA Jetson Orin NX 16GB 开发套件 | 5,000 - 7,000 |
| **机载相机** | Intel RealSense D455 (RGB-D) 或 OAK-D Pro | 2,000 - 3,500 |
| **机架** | 450mm 轴距碳纤维四旋翼机架 | 500 - 1,000 |
| **动力系统** | T-Motor F60 + 40A ESC + 10寸桨 | 1,500 - 2,500 |
| **电池** | 6S 6000mAh LiPo x2 | 800 - 1,200 |
| **数传/图传** | Holybro Telemetry Radio + 5.8G 图传模块 | 500 - 1,000 |
| **GPS/RTK** | Here4 / CUAV NEO 3 Pro (带 RTK) | 1,000 - 2,000 |
| **地面站电脑** | 带 RTX 4090 的笔记本/工作站 | 已有 |
| **总计** | | **~15,000 - 25,000** |

---

## 6. 数据流与接口设计

### 6.1 自然语言指令 → 飞控任务（核心链路）

```
用户输入: "飞到仓库A，搜索红色车辆并跟踪"

                    ┌─────────────────────────────┐
Step 1: VLM 指令解析  │ Prompt:                       │
                    │ "你是一个无人机任务解析器。       │
                    │  将自然语言指令转为结构化 JSON:   │
                    │  {                              │
                    │    'action': 'search_and_track',│
                    │    'waypoints': [[lat,lon,alt]],│
                    │    'target_desc': '红色车辆',    │
                    │    'priority': 'track > avoid', │
                    │    'constraints': ['min_alt_5m']│
                    │  }"                             │
                    └─────────────┬───────────────┘
                                  ▼
Step 2: LLM 任务规划    结构化 JSON → MAVSDK Mission
                                  │
                                  ▼
Step 3: MAVSDK 执行     Mission → px4_ros2 → PX4 飞控
```

### 6.2 视频流 → 关键帧 → VLM 推理（感知链路）

```
机载相机 (30FPS)
    │
    ▼
目标检测 (YOLO26m, 每帧)
    │
    ├──→ 目标跟踪 (OC-SORT, 每帧)
    │
    └──→ 关键帧筛选策略:
         触发条件:
         ├── 检测到新目标出现
         ├── 目标丢失 / 被遮挡 > 1s
         ├── 检测到潜在碰撞风险 (TTC < 3s)
         ├── 当前帧与上一关键帧的视觉差异 > 阈值
         └── 固定频率: 每 2 秒一张（兜底）
              │
              ▼
        关键帧 (JPEG, 1080p) → GStreamer RTSP → 地面站 VLM
              │
              ▼
地面站 VLM Prompt:
┌─────────────────────────────────────────────┐
│ [System] 你是一个无人机视觉分析系统。         │
│ 你需要分析当前帧中的:                         │
│ 1. 目标是否仍在视野中？位置方向？              │
│ 2. 是否有碰撞风险？最近的障碍物距离/方向？      │
│ 3. 是否需要调整飞行策略？                     │
│                                              │
│ [上一帧上下文] 上次检测到红色车辆在画面右上区域  │
│ [当前帧] <image>                              │
│                                              │
│ 请以 JSON 格式输出分析结果。                   │
└─────────────────────────────────────────────┘
    │
    ▼
VLM 输出 → 融合到 EGO-Planner 代价函数 / 更新跟踪器目标
```

### 6.3 避障规划链路

```
RGB 帧 (30FPS)
    │
    ▼
Depth Anything 3 (10FPS)
    │
    ▼
深度图 → 伪点云 (Open3D)
    │
    ▼
ESDF 地图更新 (Voxblox / FIESTA)
    │
    ▼
EGO-Planner v2
    │
    ├── 全局参考路径 (waypoints from VLM/LLM)
    ├── 局部避障轨迹 (gradient-based B-spline)
    └── 输出: position/velocity/yaw setpoints (50Hz)
              │
              ▼
         PX4 offboard mode
```

---

## 7. 开发阶段与里程碑

### Phase 1: 仿真基础设施搭建 (2-3 周)

| 周次 | 任务 | 产出 |
|---|---|---|
| W1 | WSL2 中搭建 PX4 + Gazebo SITL 环境 | 仿真无人机可起飞/悬停/降落 |
| W1 | 安装 ROS2 Humble + px4_ros2 + MAVSDK-Python | 环境配置文档 |
| W2 | 实现 offboard 模式基本控制 | 航点飞行 Demo |
| W2 | 打通 `地面端 Python → MAVSDK → PX4 SITL` 链路 | 端到端控制验证 |
| W3 | 集成 Gazebo RGB 相机插件 + 地面端视频流接收 | 仿真视频流打通 |

### Phase 2: 视觉感知管道 (3-4 周)

| 周次 | 任务 | 产出 |
|---|---|---|
| W4 | 部署 YOLO26m (Python, ONNX) 到仿真环境 | 目标检测节点运行 |
| W5 | 集成 OC-SORT / ByteTrack 多目标跟踪 | 检测+跟踪数据流 |
| W6 | 部署 Depth Anything 3-Small + Open3D 生成伪点云 | 深度估计节点运行 |
| W7 | 集成 EGO-Planner v2 + ESDF 地图 | 仿真中无人机可自主避障 |

### Phase 3: 大模型集成 (2-3 周)

| 周次 | 任务 | 产出 |
|---|---|---|
| W8 | 部署 Qwen3-VL-8B (vLLM) 到地面站 GPU | VLM API 服务 |
| W9 | 设计 VLM Prompt 模板 + 关键帧切片策略 | Prompt 模板库 + 切片逻辑 |
| W10 | 实现 VLM JSON 输出 → MAVSDK 任务映射 | 自然语言 → 飞控指令 |
| W10 | 边缘端部署 SmolVLM2-2B (TensorRT-LLM) | 本地指令兜底 |

### Phase 4: 端到端集成与测试 (2-3 周)

| 周次 | 任务 | 产出 |
|---|---|---|
| W11 | 全链路集成测试（Gazebo 仿真） | 仿真全闭环 Demo |
| W12 | 多场景测试（静态/动态障碍物/目标丢失/通信中断） | 测试报告 |
| W13 | 性能优化（模型量化、延迟优化、ROS2 QoS 调优） | 优化报告 |
| W13 | 撰写项目文档 | 完整技术文档 |

### Phase 5: 实机迁移（仿真验证通过后, 4-6 周）

| 周次 | 任务 |
|---|---|
| W14-15 | Jetson Orin 硬件部署 + 相机标定 |
| W16-17 | 实机飞行测试（开阔场地） |
| W18-19 | 多场景实机测试 + 调参 |

---

## 8. 关键开源项目清单

| 模块 | 项目 | 版本/分支 | 许可证 | 优先级 |
|---|---|---|---|---|
| 飞控固件 | [PX4-Autopilot](https://github.com/PX4/PX4-Autopilot) | main | BSD-3 | **必须** |
| 仿真 | [PX4-gazebo-models](https://github.com/PX4/PX4-gazebo-models) | main | BSD-3 | **必须** |
| 中间件 | [ROS2 Humble](https://docs.ros.org/en/humble/) | Humble LTS | Apache 2.0 | **必须** |
| 飞控通信 | [px4_ros2](https://github.com/PX4/px4_ros2) | main | BSD-3 | **必须** |
| 飞控SDK | [MAVSDK-Python](https://github.com/mavlink/MAVSDK-Python) | v2.x | BSD-3 | **必须** |
| 目标检测 | [ultralytics](https://github.com/ultralytics/ultralytics) | YOLO26 | AGPL-3.0 | **必须** |
| 多目标跟踪 | [boxmot](https://github.com/mikel-brostrom/boxmot) | latest | MIT | **必须** |
| 深度估计 | [Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) | main | Apache 2.0 | **必须** |
| 避障规划 | [ego-planner](https://github.com/ZJU-FAST-Lab/ego-planner) | v2 | GPL-3.0 | **必须** |
| ESDF地图 | [FIESTA](https://github.com/HKUST-Aerial-Robotics/FIESTA) | latest | GPL-3.0 | 推荐 |
| 点云处理 | [Open3D](https://github.com/isl-org/Open3D) | latest | MIT | 推荐 |
| 视频推流 | [GStreamer](https://gstreamer.freedesktop.org/) | 1.24 | LGPL-2.1 | 推荐 |
| 大模型推理 | [vLLM](https://github.com/vllm-project/vllm) | latest | Apache 2.0 | **必须** |
| VLM模型 | [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) | latest | Apache 2.0 | **必须** |
| 轻量VLM | [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct) | latest | Apache 2.0 | 推荐 |
| 边缘推理 | [TensorRT](https://developer.nvidia.com/tensorrt) | 10.x | NVIDIA EULA | **必须** |
| 边缘推理 | [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | latest | Apache 2.0 | 推荐 |
| 高质量仿真 | [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim) | 2024.2+ | NVIDIA EULA | 可选 |

---

## 9. 风险评估与对策

| 风险 | 概率 | 影响 | 对策 |
|---|---|---|---|
| VLM 推理延迟过高（>2s） | 中 | 高 | ① 模型量化（FP16/INT8）② 关键帧稀疏化（事件触发而非固定频率）③ 边缘 VLM 处理简单场景 |
| 仿真→实机迁移效果差 (Sim2Real Gap) | 高 | 高 | ① 域随机化（Gazebo 中变化光照/纹理/视角）② Isaac Sim 合成训练数据③ 实机少量微调 |
| 深度估计在户外强光/低光下失效 | 中 | 中 | ① DA3 多场景训练已覆盖② 补充 RGB-D 相机 (RealSense) 作为传感器融合备份 |
| 通信中断导致无人机失联 | 低 | 极高 | ① 边缘 VLM 本地兜底② PX4 内置 failsafe (返航/悬停/降落)③ 4G/5G 备份通信链路 |
| YOLO26 AGPL 许可证商业限制 | 低 | 中 | ① 研究阶段无影响② 如需商用，替换为 DEIMv2-S (MIT) 或 RF-DETR (Apache 2.0) |
| 多模块集成复杂度高 | 中 | 中 | ① 每个模块独立 Docker 容器② ROS2 标准化接口③ Phase 3-4 预留充足集成测试时间 |

---

## 附录 A：ROS2 工作空间结构（建议）

```
~/uav_ws/
├── src/
│   ├── uav_bringup/              # 启动脚本 & 参数
│   ├── uav_perception/
│   │   ├── detector/             # YOLO26 检测节点
│   │   ├── tracker/              # OC-SORT/ByteTrack 跟踪节点
│   │   ├── depth_estimator/      # Depth Anything 3 节点
│   │   └── keyframe_selector/    # 关键帧筛选节点
│   ├── uav_planning/
│   │   ├── ego_planner/          # EGO-Planner v2 节点
│   │   └── mission_manager/      # 任务管理器 (VLM 指令→航点)
│   ├── uav_bridge/
│   │   ├── px4_ros2_bridge/      # PX4 通信桥接
│   │   └── video_streamer/       # GStreamer 视频推流
│   ├── uav_vlm/
│   │   ├── vlm_client/           # 地面站 VLM API 客户端
│   │   └── edge_vlm/             # 边缘端 VLM 节点
│   └── uav_ground_control/       # 地面控制台 Web UI (FastAPI + React)
├── config/                       # 全局配置文件
├── scripts/                      # 部署/构建脚本
└── docker/                       # Docker 构建文件
```

## 附录 B：推荐的每周会议检查点

1. **环境验证**：PX4 SITL + Gazebo 起飞成功
2. **视觉链路**：仿真视频流 → 检测 → 跟踪可视化
3. **避障验证**：无人机在仿真中自主避开障碍物飞抵目标点
4. **VLM 闭环**：自然语言指令 → 仿真无人机执行相应任务
5. **端到端 Demo**：完整流程《说一句话 → 无人机执行完任务并返回》

---

> **下一步建议**：如果你确认方案方向可行，我可以帮你从 Phase 1 开始——先搭建 WSL2 中的 PX4 + Gazebo + ROS2 仿真环境，验证基本的起飞和航点飞行。
