# vlm-dynamic-gs-nav

**毕业设计项目：动态环境下 VLM 辅助三维高斯语义建图与机器人目标导航**

> 科学问题：现有 3DGS-SLAM 把「动态处理」和「语义/导航」割裂成两条互不交叉的线，
> 机器人缺少一张**既能稳定跟踪物体身份、又能被语言查询、还能直接支撑导航的在线高斯地图**。
> 本项目提出 **UOGM（Unified Online Gaussian Spatio-Temporal Memory）**，在同一张在线 3DGS 中
> 统一实现：动态实例身份稳定 + 语义置信度贝叶斯演化 + LiDAR 遮挡重激活 + VLM 免训练查询导航。

---

## 一、成果一览（截至 2026-12-03）

| 资产 | 内容 | 状态 |
|---|---|---|
| 🧠 **核心算法** | `core/spatio_temporal_memory.py`：四元时空状态高斯 + 贝叶斯存在 + 遮挡重激活 + 实例关联 + VLM 查询 | ✅ 5/5 单测通过 |
| 📊 **真实数据实验** | Zenodo Livox Mid-360 真实 82 万点在线建图 + 消融 + 动态注入 | ✅ 已跑（见 `data/derived/experiment_results.json`） |
| 🎬 **3分钟演示视频** | `output/毕业设计_UOGM_在线高斯时空记忆_3min.mp4`，三幕：在线建图→时空记忆→VLM导航 | ✅ 已渲染 |
| 📄 **SOTA 对标** | `docs/01_科学问题与SOTA对标_2026-12.md`：PDGS-SLAM/Gaussian-LIC2/SuperMap/ExtrinSplat 七维空白矩阵 | ✅ 完整 |
| 📚 **课程适配** | `docs/02_具身智能课程适配.md`：对接 CZ 具身智能基础班（ROS2/SLAM/VLA/导航） | ✅ 完整 |
| 🔧 **可复现脚本** | 数据提取 / 实验 / 单测 / 指标 / 渲染，全在 `scripts/` | ✅ 可运行 |

---

## 二、科学问题（不是工程问题）

2026 年的 SOTA 分裂成两条线：

- **几何派**（PDGS-SLAM RA-L'26、Gaussian-LIC2 IJRR'26）：做动态遮挡剔除和 LiDAR 深度监督，但**无语义身份、无语言导航**。
- **语义派**（SuperMap RSS'26、ExtrinSplat CVPR'26、DSG'26）：做 VLM/场景图/开放词汇，但**用传统地图或离线 3DGS，无 LiDAR 实时性**。

**没人做到的点**：在同一个在线高斯表示里同时满足七项能力（详见 `docs/01` 的空白矩阵）。
UOGM 就是这个交叉点的填补。

---

## 三、方法：UOGM 四元时空记忆

每个高斯携带 `(exist_logodds, label_confidence, instance_id, last_seen)`：

1. **贝叶斯存在置信度** — 可见 `+2.197`（log 0.9/0.1），不可见 `-0.847`，低于阈值进入休眠。
2. **LiDAR 遮挡推理 + 重激活** — 高斯深度 > LiDAR 命中 + 0.12m 判遮挡；条件恢复时重激活（PDGS-SLAM 遮挡即剔除，做不到）。
3. **空间聚类实例关联** — 网格哈希聚类 + bbox IoU + 语义直方图一致性联合匹配，抑制 ID switch。
4. **免训练 VLM 查询** — 文本嵌入直接匹配实例 → 质心 → 3D A* 导航目标（借鉴 ExtrinSplat 的外在索引，但加了导航闭环）。

核心代码：`core/spatio_temporal_memory.py`（约 400 行，纯 numpy，CPU/GPU 均可）。

---

## 四、快速复现

```bash
# 1. 核心算法单测（5 项 claim 验证）
python scripts/test_uogm.py

# 2. 解析 Zenodo Livox 数据（需先下载，见 data/zenodo/README）
python scripts/extract_zenodo_livox.py

# 3. 真实数据实验（在线建图 / 消融 / 动态注入）
python scripts/run_livox_experiment.py

# 4. 渲染指标链路（合成对照，诚实标注）
python scripts/eval_rendering.py

# 5. 渲染 3 分钟演示视频
python scripts/render_thesis_video.py
```

**WSL GPU 训练环境**（5060 Ti sm_120）：
```bash
# 系统 torch 2.7.0+cu128 可用；.local 的旧 torch 有 Bus error，必须屏蔽
export LC_BYOBU=1 PYTHONNOUSERSITE=1
python3 -c "import torch;print(torch.cuda.get_device_name(1))"  # NVIDIA GeForce RTX 5060 Ti
```

---

## 五、诚实边界（必读）

| 指标 | 状态 | 原因 |
|---|---|---|
| ATE/RPE | ❌ 未跑 | Livox 数据集无 GT 位姿；FAST-LIVO2 官方带真值 bag 在 Google Drive，本机网络不通 |
| 真实场景 PSNR/SSIM/LPIPS | ❌ 未跑 | room 3DGS 权重在，但 COLMAP 原图未落盘；当前为合成对照，只验证指标链路 |
| 端到端 VLN 成功率 | ❌ 未跑 | 需 Isaac Sim / 真机，超出当前环境 |
| 语义标签 | 🟡 代理 | 用高度启发式模拟，未接真实 SAM/CLIP（下一步） |

**这些缺口在视频字幕、SOTA 对标文档里都明确标注，不冒充 SOTA 数值。**

---

## 六、数据说明

| 数据 | 来源 | 用途 |
|---|---|---|
| Livox Mid-360 Driving（494MB zip / 82 万点 / 30s） | Zenodo 14841855 | 真实在线建图与消融实验 |
| Livox Avia Flatwall（84MB，带相机） | Zenodo 7641866 | 几何退化场景（语义补位实验标注） |
| room 3DGS 权重 | 本机 WSL `~/gs3d/results/room_v2` | 渲染链路参考 |

数据集下载链接与解析方法见 `data/zenodo/README.md`。

---

## 七、目录结构

```
vlm-dynamic-gs-nav/
├── core/
│   └── spatio_temporal_memory.py    UOGM 核心算法（四元时空状态）
├── scripts/
│   ├── test_uogm.py                 5 项单测
│   ├── extract_zenodo_livox.py      rosbag2 点云提取
│   ├── run_livox_experiment.py      真实数据实验+消融
│   ├── eval_rendering.py            PSNR/SSIM/LPIPS 链路
│   └── render_thesis_video.py       3 分钟演示视频
├── docs/
│   ├── 01_科学问题与SOTA对标_2026-12.md
│   └── 02_具身智能课程适配.md
├── data/
│   ├── zenodo/                      原始 rosbag/bag
│   └── derived/                     点云/实验结果/指标
├── output/                          成片 MP4
└── README.md
```

---

## 八、许可与引用

- 本项目代码：MIT
- 引用数据集请同时引用 Zenodo 原始记录
- 对标论文引用见 `docs/01` 第七节
