# 数据集说明（Zenodo 开源 / 大疆 Livox 厂家数据）

## 1. Livox Mid-360 Driving SLAM（主实验数据）

- **Zenodo 记录**：https://zenodo.org/records/14841855
- **文件**：`rosbag2_2024_04_16-14_17_01.zip`（494 MB，解压 1.4 GB）
- **传感器**：Livox Mid-360（`/livox/lidar` 2772 帧）+ IMU（55435 帧）
- **时长**：277 秒（本实验取前 30 秒）
- **真值**：❌ 无 GT 位姿（只有 LiDAR+IMU）→ 故 ATE/RPE 无法计算，见 `docs/01` 诚实边界
- **下载**：
  ```bash
  curl -L -o rosbag2_2024_04_16-14_17_01.zip \
    https://zenodo.org/api/records/14841855/files/rosbag2_2024_04_16-14_17_01.zip/content
  ```
- **解析**：`python scripts/extract_zenodo_livox.py`（纯 numpy 解析 rosbag2 sqlite3 + CDR PointCloud2）

## 2. Livox Avia Flatwall（几何退化实验）

- **Zenodo 记录**：https://zenodo.org/records/7641866
- **文件**：`flatwall_06.bag`（84 MB）
- **传感器**：Livox Avia + 刚性连接相机（观测视觉标志）+ `gt.tar.gz` 真值
- **用途**：几何退化场景（对着平面墙移动），验证"语义补偿"路径
- **下载**：
  ```bash
  curl -L -o flatwall_06.bag \
    https://zenodo.org/api/records/7641866/files/flatwall_06.bag/content
  ```
- **状态**：已下载，ROS1 bag 解析需 rosbag 库，当前仅作元数据标注与场景说明

## 3. 为什么没用 FAST-LIVO2 官方数据

官方数据集（RGB+LiDAR+IMU+真值，最适合完整评测）托管在 Google Drive：
https://drive.google.com/drive/folders/1bf5LQ8iSxw-fD8BObZmouw7lRxNacfrA

本机实测：直连超时、`127.0.0.1:7890` 代理 `CONNECT aborted`，均不可达。
故改用 Zenodo 可达的 Livox 数据，并诚实标注 ATE/RPE 缺口。

## 4. 为什么没用其域 LCC 数据

其域创新（XGRIDS）开源了 LCC/LCC2 **格式与 SDK**（github.com/xgrids/LCCWhitepaper），
但公开仓库只有格式白皮书、Unity/UE/Web SDK 和示例工程，**没有可下载的训练场景原图/点云**。
故本项目不声称在其域数据上做了实验，仅在 `docs/02` 课程适配里讲格式与工程化思路。
