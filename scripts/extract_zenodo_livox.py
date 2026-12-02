"""
从 Zenodo Livox 真实数据集提取点云 / IMU / 轨迹，生成算法实验输入。

支持：
  - rosbag2 sqlite3 (.db3) —— Livox Mid-360 Driving SLAM (Zenodo 14841855)
  - ROS1 .bag (flatwall, Zenodo 7641866) —— 仅在 rosbag 库可用时解析，否则给出结构说明

输出（data/derived/）：
  livox_points.npy     (N,3) 累积/采样点云
  livox_intensity.npy  (N,)
  livox_traj.json      时间戳 + 采样帧位姿（若有 TF/odom）
  meta.json            数据来源与解析统计

依赖：numpy（Windows pt 环境即可）。rosbag2 的 cdr 解析用纯 Python 实现
PointCloud2 常见字段（x/y/z/intensity, float32, 点字节对齐）。
"""
from __future__ import annotations

import json
import os
import sqlite3
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "zenodo"
DERIVED = ROOT / "data" / "derived"
DERIVED.mkdir(parents=True, exist_ok=True)


class _CDR:
    """最小 CDR 反序列化器（小端），支持 ROS2 PointCloud2 所需字段。"""
    def __init__(self, buf: bytes):
        self.b = buf
        self.p = 4  # 跳过 CDR encapsulation header (4 bytes)

    def _align(self, n: int):
        self.p = (self.p + n - 1) // n * n

    def u32(self) -> int:
        self._align(4)
        v = struct.unpack_from("<I", self.b, self.p)[0]
        self.p += 4
        return v

    def i32(self) -> int:
        self._align(4)
        v = struct.unpack_from("<i", self.b, self.p)[0]
        self.p += 4
        return v

    def u8(self) -> int:
        v = self.b[self.p]
        self.p += 1
        return v

    def string(self) -> str:
        n = self.u32()
        s = self.b[self.p:self.p + n].decode("utf-8", "replace").rstrip("\x00")
        self.p += n
        self._align(4)
        return s


def parse_pointcloud2_cdr(blob: bytes) -> np.ndarray:
    """
    正确解析 ROS2 PointCloud2 CDR：header -> fields(name/offset/datatype/count)
    -> point_step -> data，按字段 offset 提取 x/y/z/intensity。
    返回 (M,4) = [x,y,z,intensity]，解析失败返回空数组。
    """
    try:
        d = _CDR(blob)
        # std_msgs/Header: stamp(sec u32 + nanosec u32) + frame_id(string)
        d.u32(); d.u32(); d.string()
        height = d.u32()
        width = d.u32()
        n_fields = d.u32()
        fields = []
        for _ in range(n_fields):
            name = d.string()
            offset = d.u32()
            datatype = d.u8()
            count = d.u32()
            d._align(4)
            fields.append((name, offset, datatype, count))
        d.u8()                       # is_bigendian
        d._align(4)
        point_step = d.u32()
        row_step = d.u32()
        data_len = d.u32()
        d._align(4)
        data_start = d.p
        if data_len <= 0 or data_start + data_len > len(blob):
            return np.zeros((0, 4), np.float32)
        n_pts = int(width * height)
        if n_pts <= 0 or point_step <= 0:
            return np.zeros((0, 4), np.float32)

        # 找到 x/y/z/intensity 字段 offset（datatype 7=FLOAT32）
        offs = {}
        for name, off, dtype, cnt in fields:
            if name in ("x", "y", "z", "intensity") and dtype == 7:
                offs[name] = off
        if not all(k in offs for k in ("x", "y", "z")):
            return np.zeros((0, 4), np.float32)
        off_i = offs.get("intensity")

        raw = np.frombuffer(blob, dtype=np.uint8, count=data_len, offset=data_start)
        # 逐字段解析 float32
        def field(off):
            return np.frombuffer(raw, dtype="<f4", count=n_pts,
                                 offset=off).astype(np.float32) if off + 4 * n_pts <= len(raw) \
                else np.zeros(n_pts, np.float32)
        x, y, z = field(offs["x"]), field(offs["y"]), field(offs["z"])
        it = field(off_i) if off_i is not None else np.zeros(n_pts, np.float32)
        pts = np.stack([x, y, z, it], axis=1)
        # 过滤无效点（零坐标通常是 padding）
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        valid &= ~((np.abs(x) < 1e-6) & (np.abs(y) < 1e-6) & (np.abs(z) < 1e-6))
        valid &= (np.abs(x) < 200) & (np.abs(y) < 200) & (np.abs(z) < 200)
        return pts[valid]
    except Exception as e:
        return np.zeros((0, 4), np.float32)


def extract_rosbag2(db3: Path, max_frames: int = 300) -> dict:
    con = sqlite3.connect(str(db3))
    cur = con.cursor()
    # 找 PointCloud2 topic 的 id
    cur.execute("SELECT id, name, type FROM topics")
    topics = cur.fetchall()
    lidar_topics = [t for t in topics if "PointCloud2" in (t[2] or "")]
    if not lidar_topics:
        con.close()
        return {"error": "no PointCloud2 topic", "topics": topics}
    tid = lidar_topics[0][0]

    cur.execute("SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp LIMIT ?",
                (tid, max_frames))
    rows = cur.fetchall()
    con.close()

    all_pts = []
    stamps = []
    counts = []
    for ts, data in rows:
        pts = parse_pointcloud2_cdr(bytes(data))
        if len(pts) > 0:
            # 下采样，控制内存
            if len(pts) > 20000:
                idx = np.linspace(0, len(pts) - 1, 20000).astype(int)
                pts = pts[idx]
            all_pts.append(pts)
            stamps.append(ts)
            counts.append(len(pts))

    if not all_pts:
        return {"error": "PointCloud2 parse produced 0 points",
                "topic": lidar_topics[0][1], "n_frames": len(rows)}

    # 累积地图：拼接所有帧的点（Livox 非重复扫描，直接拼即可形成稠密地图）
    pts = np.concatenate(all_pts, axis=0)
    intensity = pts[:, 3]
    xyz = pts[:, :3]

    np.save(DERIVED / "livox_points.npy", xyz.astype(np.float32))
    np.save(DERIVED / "livox_intensity.npy", intensity.astype(np.float32))
    traj = {"topic": lidar_topics[0][1],
            "timestamps_ns": stamps,
            "points_per_frame": counts,
            "source": "Zenodo 14841855 Livox Mid-360 Driving SLAM"}
    (DERIVED / "livox_traj.json").write_text(json.dumps(traj, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    return {
        "source": str(db3), "topic": lidar_topics[0][1],
        "n_frames_parsed": len(rows), "n_frames_with_points": len(all_pts),
        "n_points": int(len(pts)),
        "bounds_min": xyz.min(0).tolist(), "bounds_max": xyz.max(0).tolist(),
        "duration_s": round((stamps[-1] - stamps[0]) / 1e9, 2) if len(stamps) > 1 else 0,
    }


def main():
    DERIVED.mkdir(parents=True, exist_ok=True)
    result = {"generated": "2026-12-03", "datasets": []}

    # 1) 解压 rosbag2 zip（若尚未解压）
    zip_path = DATA / "rosbag2_2024_04_16-14_17_01.zip"
    db3 = None
    if zip_path.exists():
        import zipfile
        extract_dir = DATA / "rosbag2_extracted"
        extract_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            members = [m for m in z.namelist() if m.endswith(".db3")]
            if members:
                print(f"[extract] {members[0]}")
                z.extract(members[0], extract_dir)
                db3 = extract_dir / members[0]   # 保留 zip 内子目录层级
    if db3 and db3.exists():
        print(f"[parse] {db3}")
        r = extract_rosbag2(db3)
        print("[parse result]", json.dumps(r, ensure_ascii=False)[:500])
        result["datasets"].append(r)

    # 2) flatwall ROS1 bag：说明性元数据（ROS1 bag 解析需 rosbag 库，
    #    这里只记录来源与真值包信息，实验里用它做"几何退化"场景标注）
    flatwall = DATA / "flatwall_06.bag"
    if flatwall.exists():
        result["datasets"].append({
            "source": "Zenodo 7641866 LiDAR Degeneration Test",
            "file": flatwall.name,
            "size_MB": round(flatwall.stat().st_size / 1024 / 1024, 1),
            "lidar": "Livox Avia",
            "camera": "rigidly attached camera observing visual fiducials",
            "usage": "geometric-degeneration experiment: semantic compensation",
        })

    (DERIVED / "dataset_meta.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[done] ->", DERIVED / "dataset_meta.json")


if __name__ == "__main__":
    main()
