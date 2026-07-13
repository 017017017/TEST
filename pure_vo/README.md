# pure_vo —— 纯视觉、无 ROS 的轻量级局部滑窗 VO

`pure_vo` 是把原 VINS-Mono（视觉惯性 SLAM）**彻底重构**后得到的纯视觉局部滑窗视觉里程计。

## 主要变化

| 维度 | 原 VINS-Mono | pure_vo |
|---|---|---|
| ROS 依赖 | 全部（topic / cv_bridge / nodelet） | **完全拔除** |
| IMU | 预积分、bias、velocity、td | **完全拔除** |
| 线程通信 | ROS topic / message_filters | `std::queue + std::mutex + std::condition_variable` |
| 三维参数化 | 1 维逆深度（per-point） | **3 维世界系 XYZ** |
| 边缘化 | 舒尔补 Schur complement | **完全拔除**（物理断舍离） |
| 后端线程 | 独立 ROS 节点 | `std::thread` |
| Ceres 因子 | 手写偏导 | `ceres::AutoDiffCostFunction` |
| 核心类 | 多节点（feature_tracker / estimator / pose_graph） | **两个**：`FrontendTracker` + `BackendEstimator` |

## 架构

```
                   ┌──────────────────────┐
   Video / Image ─▶│     main (主线程)    │
                   └──────────┬───────────┘
                              │ cv::Mat + timestamp
                              ▼
                   ┌──────────────────────┐
                   │   FrontendTracker    │ ─ 输出：id / 归一化坐标 / 像素
                   └──────────┬───────────┘
                              │ FrameFeature
                              ▼  Queue<FrameFeature>
                   ┌──────────────────────┐
                   │  BackendEstimator    │ 维护 Ps[11]/Qs[11] / feature_pool
                   │  (独立 std::thread)  │   - 相对位姿估计（窗口未满）
                   │                      │   - PnP 当前帧（窗口已满）
                   │                      │   - 显式三角化（视差 + 基线门控）
                   │                      │   - Ceres BA（xyz 参数化）
                   │                      │   - 滑窗滚动 MARGIN_OLD/SECOND_NEW
                   └──────────┬───────────┘
                              │ 当前位姿
                              ▼
                       std::cout 打印
```

## 目录结构

```
pure_vo/
├── CMakeLists.txt
├── README.md
├── config/
│   └── default.yaml
├── include/pure_vo/
│   ├── BackendEstimator.h
│   ├── FeaturePoint.h
│   ├── FrameFeature.h
│   ├── FrontendTracker.h
│   ├── Queue.h
│   ├── ReprojectionFactor.h
│   └── TicToc.h
└── src/
    ├── BackendEstimator.cpp
    ├── FrontendTracker.cpp
    ├── ReprojectionFactor.cpp
    └── main.cpp
```

## 依赖

- **OpenCV** (>= 3.0, 推荐 4.x)
- **Eigen3** (>= 3.3)
- **Ceres Solver** (>= 1.14；注意 Ceres >= 2.0.0 在编译上需更新 API)
- **yaml-cpp**
- **camera_model**（camodocal，仓库内 `../camera_model/`，已剥离 ROS）
- **pthread**（`find_package(Threads REQUIRED)`）

## 编译

```bash
cd /media/sangfor/vdb/2/pure_vo
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j
```

## 运行

### 视频模式
```bash
./pure_vo ../config/default.yaml
```
默认 `dataset.source: "video"`，编辑 `default.yaml` 中的 `dataset.video: "<path>"`。

### 图像序列模式（EuRoC）
```yaml
dataset:
  source: "image_dir"
  image_dir: "/path/to/MH_01_easy/mav0/cam0/data"
  image_ext: ".png"
  fps: 20.0
```
```bash
./pure_vo ../config/euroc.yaml
```

## 数据格式要求

### 相机内参 yaml（camodocal 格式）
任意 camodocal 支持的相机模型（pinhole / MEI / atan / 等距鱼眼）。示例见 `config/camera_euroc.yaml`：
```yaml
model_type: PINHOLE
distortion_parameters:
  k1: -2.9e-04
  k2: 7.8e-05
  p1: 0.0
  p2: 0.0
projection_parameters:
  fx: 458.654
  fy: 457.296
  cx: 367.215
  cy: 248.375
image_width: 752
image_height: 480
```

## 关键实现要点

### 三维绝对坐标参数化
不再使用 VINS 的"1 维逆深度"。`FeaturePoint::world_pos` 直接存储世界系下 `(X, Y, Z)`，Ceres 残差因子 `ReprojectionFactor` 把该点用观测帧位姿投影到归一化平面：
```cpp
X_c = q_i^{-1} * (X_w - t_i)
u   = X_c.x() / X_c.z()
v   = X_c.y() / X_c.z()
res = obs - (u, v)
```

### 显式三角化（视差 + 基线门控）
```cpp
pixel_parallax >= min_parallax_pixel   // 默认 20 像素
baseline        >= min_baseline         // 默认 0.05（归一化尺度）
cheirality      : X_c.z() > 0 in both frames
reproj_err      <= reproj_err_thresh   // 默认 5 像素
```

### 滑窗"断舍离"
抛弃舒尔补边缘化先验，纯物理"断舍离"：
- **MARGIN_OLD**（视差足够）：`Ps[1..10] ← Ps[0..9]`，所有特征观测 erase(begin()) + push_back(-1)
- **MARGIN_SECOND_NEW**（视差不足）：`Ps[9] ← Ps[10]`，抹除 9 号位的观测

## 已知限制

- **单目尺度漂移**：固定首帧位姿（`SetParameterBlockConstant`）只解决 6 DoF 中的 6 DoF，仍有 1 个尺度自由度缓慢漂移；用户需外部提供尺度（如与 IMU、立体、已知基线等融合）。**纯单目 7-DoF 漂移是不可避免的**。
- **首帧无深度**：单目第一帧不参与任何 PnP / 三角化，作为世界系原点。
- **PnP 失败保护**：当已三角化点数不足以稳定 PnP 时，保留上一帧位姿并跳过 BA。

## 测试数据集

- EuRoC MAV Dataset（推荐 MH_01_easy 入门）
- KITTI Odometry（需要 yaml 适配）

## 许可

- `pure_vo` 新代码：见 LICENSE（如未提供，默认继承原 VINS-Mono GPLv3）
- `camera_model/`（camodocal）：BSD 3-Clause
- 第三方依赖遵循各自许可证
