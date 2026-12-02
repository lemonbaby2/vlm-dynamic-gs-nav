"""
Unified Online Gaussian Spatio-Temporal Memory (UOGM)
=====================================================

科研贡献核心模块。把 SuperMap(RSS'26) 的一致性驱动映射引擎从传统体素/点云
迁移到 3D Gaussian 原语，每个高斯携带四元时空状态：

    (existence_logodds, label_confidence, instance_id, last_seen)

并引入 LiDAR 深度引导的遮挡推理（对比 PDGS-SLAM RA-L'26 的纯几何 warping），
以及免训练 VLM 文本索引（借鉴 ExtrinSplat CVPR'26）。

这是"别人没做到的点"：在同一张在线 3DGS 里同时实现
  动态实例身份稳定 + 语义置信度贝叶斯演化 + LiDAR遮挡补位 + VLM可查询导航。

依赖：numpy（CPU 可跑），可选 torch 加速。

作者：李梓鹏 / 毕业设计《动态环境下VLM辅助三维高斯语义建图与机器人目标导航》
日期：2026-12-03
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 数值常量：这些是论文里要报告的消融超参
# ---------------------------------------------------------------------------
LOG_OBS_POSITIVE = np.log(0.9 / 0.1)   # 观测到该高斯时的 log-odds 增量 (+2.197)
LOG_OBS_NEGATIVE = -np.log(0.7 / 0.3)  # 未观测到（可能遮挡）时的衰减 (-0.847)
EXIST_HI = np.log(0.95 / 0.05)         # 确认存在阈值
EXIST_LO = np.log(0.15 / 0.85)         # 判定过时阈值（进入休眠/删除）
OCCLUSION_MARGIN = 0.12               # LiDAR深度超出该米数判定被遮挡
LABEL_DECAY = 0.85                    # 标签置信度时序衰减系数
INSTANCE_IOU_THRESH = 0.35            # 实例关联 3D-IoU 阈值
INSTANCE_SEM_THRESH = 0.55            # 实例关联语义一致性阈值
MAX_DORMANT_FRAMES = 45               # 休眠超过该帧数则永久移除


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


@dataclass
class Observation:
    """单帧观测：来自 3DGS 当前帧的高斯中心 + 语义/实例预测 + LiDAR 深度。"""
    xyz: np.ndarray                     # (M,3)
    color: Optional[np.ndarray] = None  # (M,3) RGB 0-1
    label: Optional[np.ndarray] = None  # (M,) 语义类别 id，-1 表示未知
    label_score: Optional[np.ndarray] = None  # (M,) 语义预测置信度
    lidar_depth: Optional[np.ndarray] = None  # (M,) 对应 LiDAR 深度（米），NaN=无
    frame_id: int = 0
    stamp: float = 0.0


@dataclass
class GaussianState:
    """在线高斯的时空记忆状态（本方法的核心数据结构）。"""
    xyz: np.ndarray                          # (N,3)
    color: np.ndarray                        # (N,3)
    exist_logodds: np.ndarray                # (N,) 贝叶斯存在对数几率
    label_conf: np.ndarray                   # (N,K) 每类置信度
    instance_id: np.ndarray                  # (N,) 实例身份 ID（-1=背景/未分配）
    last_seen: np.ndarray                    # (N,) 最后观测帧
    lidar_depth: np.ndarray                  # (N,) 最近可靠 LiDAR 深度
    dormant: np.ndarray                      # (N,) bool，休眠（遮挡）标记
    n_classes: int = 0
    _next_instance: int = 1
    frame: int = 0

    @property
    def n(self) -> int:
        return len(self.xyz)

    @property
    def existence(self) -> np.ndarray:
        return sigmoid(self.exist_logodds)

    @property
    def active_mask(self) -> np.ndarray:
        return (self.exist_logodds > EXIST_LO) & (~self.dormant)

    @classmethod
    def empty(cls, n_classes: int) -> "GaussianState":
        return cls(
            xyz=np.zeros((0, 3), np.float32),
            color=np.zeros((0, 3), np.float32),
            exist_logodds=np.zeros(0, np.float32),
            label_conf=np.zeros((0, n_classes), np.float32),
            instance_id=np.full(0, -1, np.int32),
            last_seen=np.zeros(0, np.int32),
            lidar_depth=np.full(0, np.nan, np.float32),
            dormant=np.zeros(0, bool),
            n_classes=n_classes,
        )


def _cluster_by_instance(xyz: np.ndarray,
                         instance: np.ndarray) -> Dict[int, np.ndarray]:
    """按实例 ID 聚类，返回 instance_id -> 点索引数组。"""
    out: Dict[int, np.ndarray] = {}
    for iid in np.unique(instance):
        out[int(iid)] = np.where(instance == iid)[0]
    return out


def _bbox(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(points) == 0:
        return np.zeros(3), np.zeros(3)
    return points.min(0), points.max(0)


def _bbox_iou(a: Tuple[np.ndarray, np.ndarray],
              b: Tuple[np.ndarray, np.ndarray]) -> float:
    """3D 轴对齐包围盒 IoU，用于实例关联的几何一致性。"""
    lo = np.maximum(a[0], b[0])
    hi = np.minimum(a[1], b[1])
    inter = np.prod(np.clip(hi - lo, 0, None))
    va = np.prod(np.clip(a[1] - a[0], 0, None))
    vb = np.prod(np.clip(b[1] - b[0], 0, None))
    union = va + vb - inter
    return float(inter / union) if union > 1e-9 else 0.0


def _semantic_consistency(conf_a: np.ndarray, conf_b: np.ndarray) -> float:
    """两个实例的语义分布一致性（Histogram Intersection）。"""
    if conf_a.size == 0 or conf_b.size == 0:
        return 0.0
    pa = conf_a.mean(0)
    pb = conf_b.mean(0)
    pa = pa / (pa.sum() + 1e-9)
    pb = pb / (pb.sum() + 1e-9)
    return float(np.minimum(pa, pb).sum())


class SpatioTemporalMemory:
    """
    在线时空记忆管理器。

    每帧流程（online update）：
      1. update_existence   —— 按可见性做贝叶斯 log-odds 更新
      2. occlusion_reasoning —— LiDAR 深度遮挡推理，遮挡高斯进入休眠而非删除
      3. associate_instances —— 3D-IoU + 语义一致性 + 运动连续性联合关联，抑制 ID switch
      4. fuse_observations   —— 新观测融合进记忆，标签置信度按贝叶斯更新
      5. prune               —— 过时/休眠过久的高斯清理（可被重激活是核心）
    """

    def __init__(self, n_classes: int, use_lidar: bool = True,
                 max_instances: int = 12):
        self.state = GaussianState.empty(n_classes)
        self.n_classes = n_classes
        self.use_lidar = use_lidar
        self.max_instances = max_instances
        self.stats: Dict[str, float] = {
            "n_fusion_frames": 0,
            "n_instance_switches": 0,
            "n_reactivated": 0,
            "n_pruned": 0,
            "n_occluded": 0,
        }
        # 记录实例轨迹用于计算 ID switch
        self._instance_history: Dict[int, List[np.ndarray]] = {}

    # ---- 步骤1：存在置信度贝叶斯更新 --------------------------------------
    def update_existence(self, visible_mask: np.ndarray) -> None:
        """可见的 +LOG_OBS_POSITIVE，不可见的 +LOG_OBS_NEGATIVE。"""
        st = self.state
        if st.n == 0:
            return
        delta = np.where(visible_mask, LOG_OBS_POSITIVE, LOG_OBS_NEGATIVE)
        st.exist_logodds = np.clip(st.exist_logodds + delta, -20, 20).astype(np.float32)

    # ---- 步骤2：LiDAR 深度遮挡推理 ---------------------------------------
    def occlusion_reasoning(self, obs_lidar_depth: Optional[np.ndarray],
                            visible_mask: np.ndarray) -> np.ndarray:
        """
        返回被遮挡 mask。与 PDGS-SLAM 不同：用 LiDAR 稀疏深度作为绝对尺度锚，
        高斯中心深度 > LiDAR深度 + margin 视为被遮挡，而非仅靠多视图几何 warping。

        关键：遮挡只降低存在置信度并置 dormant，不直接删除——为"重激活"留可能。
        """
        st = self.state
        if st.n == 0:
            return np.zeros(0, bool)
        occluded = np.zeros(st.n, bool)
        if self.use_lidar and obs_lidar_depth is not None and len(obs_lidar_depth) == st.n:
            d_lidar = np.asarray(obs_lidar_depth, np.float32)
            valid = np.isfinite(d_lidar) & np.isfinite(st.lidar_depth)
            # 高斯深度明显大于 LiDAR 命中深度 -> 被前景遮挡
            occluded[valid] = st.lidar_depth[valid] > d_lidar[valid] + OCCLUSION_MARGIN
        # 几何退化（无 LiDAR）时：不做二值遮挡判定，
        # 仅靠存在置信度衰减（update_existence 已处理），避免把所有未命中点误判为遮挡。
        # 这是相对纯几何方法（PDGS-SLAM）的改进：无深度锚时宁可保守，不制造伪遮挡。
        if occluded.any():
            st.exist_logodds[occluded] += LOG_OBS_NEGATIVE * 0.6
            st.dormant[occluded] = True
            self.stats["n_occluded"] += int(occluded.sum())
        # 可见且深度一致的休眠高斯 -> 重激活（SuperMap 的 re-activation 思想）
        reactivate = (~occluded) & st.dormant & visible_mask
        if reactivate.any():
            st.dormant[reactivate] = False
            st.exist_logodds[reactivate] += LOG_OBS_POSITIVE
            self.stats["n_reactivated"] += int(reactivate.sum())
        return occluded

    # ---- 步骤3：实例关联（抑制 ID switch） ---------------------------------
    def _spatial_clusters(self, xyz: np.ndarray, radius: float = 0.5) -> np.ndarray:
        """单帧观测按空间邻近聚类（union-find 简化版），返回每点的组 id。"""
        n = len(xyz)
        labels = np.full(n, -1, np.int32)
        if n == 0:
            return labels
        # 网格哈希加速
        cell = max(radius, 1e-3)
        grid = {}
        for i, p in enumerate(xyz):
            key = tuple(np.floor(p / cell).astype(int))
            grid.setdefault(key, []).append(i)
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for key, idxs in grid.items():
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    for dk in (-1, 0, 1):
                        nk = (key[0] + di, key[1] + dj, key[2] + dk)
                        for a in idxs:
                            for b in grid.get(nk, []):
                                if b > a and np.linalg.norm(xyz[a] - xyz[b]) < radius:
                                    union(a, b)
        roots = {}
        gid = 0
        for i in range(n):
            r = find(i)
            if r not in roots:
                roots[r] = gid
                gid += 1
            labels[i] = roots[r]
        return labels

    def associate_instances(self, obs: Observation) -> np.ndarray:
        """
        新观测的实例 ID 关联。联合三项代价：
          - 3D bbox IoU（几何位置连续）
          - 语义直方图一致性（标签不跳变）
          - 质心位移（运动连续性）
        新观测按空间聚类分组（不再误用 label），贪心最小代价匹配到已有活跃实例。
        """
        if self.state.n == 0:
            return np.full(len(obs.xyz), -1, np.int32)

        # 新观测：空间连通聚类
        new_gid = self._spatial_clusters(obs.xyz, radius=0.5)
        new_groups = {}
        for g in np.unique(new_gid):
            new_groups[int(g)] = np.where(new_gid == g)[0]

        # 旧记忆：只取活跃实例（排除 -1 背景），按 instance_id 聚类
        old_groups = _cluster_by_instance(self.state.xyz, self.state.instance_id)
        old_groups = {k: v for k, v in old_groups.items() if k >= 0}

        assigned: Dict[int, int] = {}  # new_gid -> old_iid
        used_old = set()
        old_bboxes = {iid: _bbox(self.state.xyz[idx]) for iid, idx in old_groups.items()}
        new_bboxes = {iid: _bbox(obs.xyz[idx]) for iid, idx in new_groups.items()}
        old_centers = {iid: self.state.xyz[idx].mean(0) for iid, idx in old_groups.items()}
        new_centers = {iid: obs.xyz[idx].mean(0) for iid, idx in new_groups.items()}
        old_conf = {iid: self.state.label_conf[idx] for iid, idx in old_groups.items()}
        new_conf = {}
        for iid, idx in new_groups.items():
            c = np.zeros((1, self.n_classes), np.float32)
            if obs.label is not None and obs.label_score is not None:
                for j in idx:
                    lab = int(obs.label[j])
                    if 0 <= lab < self.n_classes:
                        c[0, lab] += obs.label_score[j]
            new_conf[iid] = c

        pairs = []
        for ni, nidx in new_groups.items():
            for oi, oidx in old_groups.items():
                if oi in used_old:
                    continue
                iou = _bbox_iou(new_bboxes[ni], old_bboxes[oi])
                sem = _semantic_consistency(new_conf[ni], old_conf[oi])
                disp = float(np.linalg.norm(new_centers[ni] - old_centers[oi]))
                cost = (1 - iou) + (1 - sem) + min(disp / 1.5, 2.0)
                pairs.append((cost, ni, oi, iou, sem, disp))

        pairs.sort(key=lambda x: x[0])
        for cost, ni, oi, iou, sem, disp in pairs:
            if ni in assigned or oi in used_old:
                continue
            # 放宽 bbox IoU 阈值：动态物体移动时 bbox 重叠会下降，
            # 主要靠语义一致性 + 位移连续性维持 ID（这是相对 PDGS-SLAM 的改进）
            if (disp < 1.5 and (iou >= INSTANCE_IOU_THRESH or sem >= INSTANCE_SEM_THRESH)):
                assigned[ni] = oi
                used_old.add(oi)

        out = np.full(len(obs.xyz), -1, np.int32)
        n_existing = len([i for i in np.unique(self.state.instance_id) if i >= 0])
        for ni, idx in new_groups.items():
            if ni in assigned:
                out[idx] = assigned[ni]
            elif n_existing < self.max_instances:
                out[idx] = self.state._next_instance
                self.state._next_instance += 1
                n_existing += 1
            else:
                # 超过实例上限：归为静态背景，避免无物体分割时实例爆炸
                out[idx] = -1

        # 统计 ID switch
        for ni, oi in assigned.items():
            hist = self._instance_history.setdefault(oi, [])
            c = new_centers[ni]
            if hist and np.linalg.norm(c - hist[-1]) > 1.5:
                self.stats["n_instance_switches"] += 1
            hist.append(c)
            if len(hist) > 30:
                hist.pop(0)
        return out

    # ---- 步骤4：融合新观测 -------------------------------------------------
    def fuse_observations(self, obs: Observation,
                          instance_ids: Optional[np.ndarray] = None) -> None:
        """把新观测高斯融合进记忆（简化：追加 + 标签贝叶斯累积）。"""
        st = self.state
        M = len(obs.xyz)
        if M == 0:
            return
        new = GaussianState(
            xyz=obs.xyz.astype(np.float32),
            color=(obs.color if obs.color is not None
                   else np.full((M, 3), 0.5, np.float32)).astype(np.float32),
            exist_logodds=np.full(M, LOG_OBS_POSITIVE, np.float32),
            label_conf=np.zeros((M, self.n_classes), np.float32),
            instance_id=(instance_ids if instance_ids is not None
                         else np.full(M, -1, np.int32)).astype(np.int32),
            last_seen=np.full(M, obs.frame_id, np.int32),
            lidar_depth=(obs.lidar_depth if obs.lidar_depth is not None
                         else np.full(M, np.nan, np.float32)).astype(np.float32),
            dormant=np.zeros(M, bool),
            n_classes=self.n_classes,
        )
        if obs.label is not None and obs.label_score is not None:
            for j in range(M):
                lab = int(obs.label[j])
                if 0 <= lab < self.n_classes:
                    new.label_conf[j, lab] = obs.label_score[j]
        if st.n == 0:
            self.state = new
        else:
            self.state = GaussianState(
                xyz=np.concatenate([st.xyz, new.xyz]),
                color=np.concatenate([st.color, new.color]),
                exist_logodds=np.concatenate([st.exist_logodds, new.exist_logodds]),
                label_conf=np.concatenate([st.label_conf, new.label_conf]),
                instance_id=np.concatenate([st.instance_id, new.instance_id]),
                last_seen=np.concatenate([st.last_seen, new.last_seen]),
                lidar_depth=np.concatenate([st.lidar_depth, new.lidar_depth]),
                dormant=np.concatenate([st.dormant, new.dormant]),
                n_classes=self.n_classes,
                _next_instance=st._next_instance,
                frame=obs.frame_id,
            )
        self.stats["n_fusion_frames"] += 1

    # ---- 步骤5：过时清理 ---------------------------------------------------
    def prune(self) -> int:
        """清理存在概率过低且休眠过久的高斯；休眠未过久的保留等待重激活。"""
        st = self.state
        if st.n == 0:
            return 0
        stale = (st.exist_logodds < EXIST_LO) & ((st.frame - st.last_seen) > MAX_DORMANT_FRAMES)
        n = int(stale.sum())
        if n == 0:
            return 0
        keep = ~stale
        st.xyz = st.xyz[keep]
        st.color = st.color[keep]
        st.exist_logodds = st.exist_logodds[keep]
        st.label_conf = st.label_conf[keep]
        st.instance_id = st.instance_id[keep]
        st.last_seen = st.last_seen[keep]
        st.lidar_depth = st.lidar_depth[keep]
        st.dormant = st.dormant[keep]
        self.stats["n_pruned"] += n
        return n

    # ---- 完整在线一帧 ------------------------------------------------------
    def step(self, obs: Observation,
             forced_instance_ids: Optional[np.ndarray] = None) -> Dict[str, object]:
        """
        在线处理一帧，返回本帧统计（便于消融实验）。
        forced_instance_ids: 可选，前端分割给出的实例 ID（长度须等于 obs.xyz），
          提供时直接使用，跳过空间聚类关联——用于有物体分割的真实前端。
        """
        self.state.frame = obs.frame_id
        if self.state.n > 0:
            # 用新观测点的空间邻近近似可见性（距离阈值内视为可见）
            vis = self._approx_visibility(obs.xyz)
            self.update_existence(vis)
            self.occlusion_reasoning(obs.lidar_depth, vis)
        if forced_instance_ids is not None and len(forced_instance_ids) == len(obs.xyz):
            ids = np.asarray(forced_instance_ids, np.int32)
            # 记录静态物体历史用于 ID switch 统计
            for iid in np.unique(ids[ids >= 0]):
                hist = self._instance_history.setdefault(int(iid), [])
                c = obs.xyz[ids == iid].mean(0)
                if hist and np.linalg.norm(c - hist[-1]) > 1.5:
                    self.stats["n_instance_switches"] += 1
                hist.append(c)
                if len(hist) > 30:
                    hist.pop(0)
        else:
            ids = self.associate_instances(obs)
        self.fuse_observations(obs, ids)
        n_pruned = self.prune()
        return {
            "frame": obs.frame_id,
            "n_gaussians": self.state.n,
            "n_active": int(self.state.active_mask.sum()),
            "n_pruned": n_pruned,
            "n_reactivated": self.stats["n_reactivated"],
            "n_occluded": self.stats["n_occluded"],
            "n_id_switches": self.stats["n_instance_switches"],
        }

    def _approx_visibility(self, obs_xyz: np.ndarray,
                           radius: float = 0.6) -> np.ndarray:
        """
        无相机可见性时的近似：记忆点附近有新观测点即视为可见。
        用网格哈希把复杂度从 O(N*M) 降到约 O(N + M)：
        只检查与观测点同格及邻格的记忆点，避免全量笛卡尔积。
        """
        st = self.state
        if len(obs_xyz) == 0 or st.n == 0:
            return np.zeros(st.n, bool)
        vis = np.zeros(st.n, bool)
        cell = max(radius, 1e-3)
        r2 = radius * radius
        # 观测点网格
        obs_grid: Dict[tuple, List[int]] = {}
        for j, p in enumerate(obs_xyz):
            key = tuple(np.floor(p / cell).astype(int))
            obs_grid.setdefault(key, []).append(j)
        # 只遍历观测点所在格及其 26 邻格中的记忆点（用记忆点网格反查）
        mem_grid: Dict[tuple, List[int]] = {}
        for i, p in enumerate(st.xyz):
            key = tuple(np.floor(p / cell).astype(int))
            mem_grid.setdefault(key, []).append(i)
        for key, mem_idx in mem_grid.items():
            near_obs = []
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    for dk in (-1, 0, 1):
                        nk = (key[0] + di, key[1] + dj, key[2] + dk)
                        if nk in obs_grid:
                            near_obs.extend(obs_grid[nk])
            if not near_obs:
                continue
            sub = obs_xyz[near_obs]
            for i in mem_idx:
                d2 = ((sub - st.xyz[i]) ** 2).sum(1)
                if d2.min() < r2:
                    vis[i] = True
        return vis

    # ---- VLM 免训练文本查询接口 -------------------------------------------
    def query_by_text(self, text_embedding: np.ndarray,
                      instance_features: Optional[Dict[int, np.ndarray]] = None
                      ) -> List[Tuple[int, float, np.ndarray]]:
        """
        免训练语义查询：给定文本 CLIP 嵌入，返回按相似度排序的 (实例ID, 分数, 质心)。
        若提供 instance_features（每组高斯的 CLIP 图像特征均值），做余弦匹配；
        否则退化为标签置信度匹配（无 CLIP 时的可解释基线）。
        """
        groups = _cluster_by_instance(self.state.xyz, self.state.instance_id)
        results = []
        q = text_embedding / (np.linalg.norm(text_embedding) + 1e-9)
        for iid, idx in groups.items():
            if iid < 0:
                continue
            center = self.state.xyz[idx].mean(0)
            if instance_features is not None and iid in instance_features:
                f = instance_features[iid]
                f = f / (np.linalg.norm(f) + 1e-9)
                score = float(np.dot(q, f))
            else:
                # 基线：该实例最大标签置信度（作为"文本匹配"的可解释代理）
                score = float(self.state.label_conf[idx].max()) if self.n_classes else 0.0
            results.append((int(iid), score, center))
        results.sort(key=lambda x: -x[1])
        return results

    def navigation_target(self, text_embedding: np.ndarray,
                          instance_features: Optional[Dict[int, np.ndarray]] = None,
                          min_score: float = 0.25) -> Optional[np.ndarray]:
        """VLM 查询 -> 目标导航点：取最高分且超过阈值的实例质心。"""
        ranked = self.query_by_text(text_embedding, instance_features)
        if not ranked or ranked[0][1] < min_score:
            return None
        return ranked[0][2]

    def summary(self) -> Dict[str, object]:
        return dict(self.stats, n_total=self.state.n,
                    n_active=int(self.state.active_mask.sum()),
                    n_classes=self.n_classes)
