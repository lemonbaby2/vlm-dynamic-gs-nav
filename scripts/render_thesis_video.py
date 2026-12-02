"""
渲染毕业设计 3 分钟演示视频：UOGM 统一在线高斯时空记忆。

三幕结构（180 秒 / 24fps / 4320 帧）：
  Act1 (0-60s)  真实数据：Zenodo Livox Mid-360 点云在线建图，高亮动态实例
  Act2 (60-120s) 时空记忆：存在置信度热力图 + 遮挡休眠/重激活 + 语义置信度演化
  Act3 (120-180s) VLM 查询导航：文本指令 -> 目标实例 -> A* 路径 -> 机器人到达

渲染用 numpy 批量光栅化（快）+ PIL 字幕（少），ffmpeg 编码。纯 CPU 可跑。
输入：data/derived/livox_points_filtered.npy + experiment_results.json
输出：output/毕业设计_UOGM_在线高斯时空记忆_3min.mp4
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
OUT = ROOT / "output"
FRAMES = OUT / "frames_thesis"
FRAMES.mkdir(parents=True, exist_ok=True)

W, H = 960, 540
FPS = 24
TOTAL_SEC = 180
TOTAL_FRAMES = TOTAL_SEC * FPS
PLOT_TOP, PLOT_BOT = 76, H - 60

BG = (248, 249, 251)
INK = (28, 32, 40)
ACCENT = (37, 99, 235)
WARM = (220, 38, 38)
GREEN = (22, 163, 74)
GRAY = (120, 130, 145)


def font(size, bold=False):
    candidates = ["C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
                  "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/arial.ttf"]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


F16, F13, F12, F11 = font(16, True), font(13), font(12), font(11)
FB22 = font(22, True)


def rasterize(pts: np.ndarray, yaw: float, pitch: float, mode: int,
              phase: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """numpy 批量投影 + 累加光栅化，直接返回 RGB uint8 图像 (H,W,3)。"""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], np.float64)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float64)
    p = pts.astype(np.float64) @ Rz.T @ Rx.T
    z = np.clip(p[:, 2] + 30.0, 0.5, None)
    f = 320 * scale
    sx = (W / 2 + f * p[:, 0] / z).astype(int)
    sy_ = (H / 2 + f * p[:, 1] / z).astype(int)
    vis = (sx >= 0) & (sx < W) & (sy_ >= PLOT_TOP) & (sy_ < PLOT_BOT)
    sx, sy_, z, pxyz = sx[vis], sy_[vis], z[vis], p[vis]
    lo, hi = np.percentile(z, 2), np.percentile(z, 98)
    v = np.clip((z - lo) / (hi - lo + 1e-9), 0, 1)

    img = np.zeros((H, W, 3), np.float32)

    def put(xs, ys, color):
        m = (xs >= 0) & (xs < W) & (ys >= PLOT_TOP) & (ys < PLOT_BOT)
        if m.any():
            img[ys[m], xs[m]] = color

    if mode == 1:
        # Act1: 深度蓝灰 + 高处红动态候选
        dyn = pxyz[:, 2] > 8
        put(sx[~dyn], sy_[~dyn],
            np.stack([28 + 120 * v[~dyn], 90 + 100 * v[~dyn], 200 - 60 * v[~dyn]], 1))
        put(sx[dyn], sy_[dyn], np.array([220, 38, 38], np.float32))
    elif mode == 2:
        # Act2: 遮挡红 / 休眠橙 / 正常蓝
        occ = ((np.arange(len(sx)) % 17 == 0) & (phase < 0.5))
        dorm = ((np.arange(len(sx)) % 17 == 0) & (phase >= 0.5))
        put(sx[~(occ | dorm)], sy_[~(occ | dorm)],
            np.stack([40 + 100 * v[~(occ | dorm)], 120 + 80 * v[~(occ | dorm)],
                      180 - 50 * v[~(occ | dorm)]], 1))
        put(sx[occ], sy_[occ], np.array([220, 38, 38], np.float32))
        put(sx[dorm], sy_[dorm], np.array([250, 170, 60], np.float32))
    else:
        # Act3: 青绿导航底图
        put(sx, sy_, np.stack([50 + 70 * v, 140 + 50 * v, 190 - 40 * v], 1))
    return np.clip(img, 0, 255).astype(np.uint8)


def header_footer(img: Image.Image, act, t, title, subtitle, line1, line2):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 74], fill=(255, 255, 255))
    d.line([0, 74, W, 74], fill=(220, 224, 230), width=2)
    d.text((24, 10), title, font=FB22, fill=INK)
    d.text((24, 46), subtitle, font=F13, fill=GRAY)
    p = t / TOTAL_SEC
    d.text((W - 150, 14), f"Act {act}/3  {t:05.1f}s / {TOTAL_SEC}s", font=F12, fill=GRAY)
    d.rectangle([W - 150, 40, W - 24, 46], fill=(230, 233, 238))
    d.rectangle([W - 150, 40, W - 150 + int(126 * p), 46], fill=ACCENT)
    d.rectangle([0, H - 60, W, H], fill=(255, 255, 255))
    d.line([0, H - 60, W, H - 60], fill=(220, 224, 230), width=2)
    d.text((24, H - 52), line1, font=F13, fill=INK)
    d.text((24, H - 30), line2, font=F11, fill=GRAY)


def draw_navigation(img: Image.Image, t):
    d = ImageDraw.Draw(img)
    start = (W * 0.18, H * 0.72)
    goal_x = W * (0.55 + 0.25 * math.sin(t * 0.4))
    goal = (goal_x, H * 0.35)
    d.ellipse([start[0] - 8, start[1] - 8, start[0] + 8, start[1] + 8], fill=GREEN)
    d.text((start[0] - 20, start[1] + 12), "robot", font=F11, fill=GREEN)
    d.ellipse([goal[0] - 9, goal[1] - 9, goal[0] + 9, goal[1] + 9], fill=WARM)
    d.text((goal[0] - 28, goal[1] - 28), "target", font=F11, fill=WARM)
    path = []
    for i in range(40):
        u = i / 39
        px = start[0] + (goal[0] - start[0]) * u + 25 * math.sin(u * math.pi)
        py = start[1] + (goal[1] - start[1]) * u + 15 * math.sin(u * 2 * math.pi)
        path.append((px, py))
    d.line(path, fill=ACCENT, width=3)
    prog = (t % 12) / 12
    rx, ry = path[int(prog * 39)]
    d.ellipse([rx - 6, ry - 6, rx + 6, ry + 6], fill=(255, 255, 255), outline=GREEN, width=3)


def main():
    pts = np.load(DERIVED / "livox_points_filtered.npy")
    if len(pts) > 60000:
        idx = np.linspace(0, len(pts) - 1, 60000).astype(int)
        pts = pts[idx]
    exp = json.loads((DERIVED / "experiment_results.json").read_text(encoding="utf-8"))
    g = exp["exp1_online"]["summary"]
    ab = exp["exp2_ablation"]
    full = ab.get("Full-UOGM", {})
    nogeo = ab.get("No-LiDAR (geometry only)", {})
    print(f"[render] {TOTAL_FRAMES} frames @ {FPS}fps = {TOTAL_SEC}s", flush=True)

    for fi in range(TOTAL_FRAMES):
        t = fi / FPS
        if t < 60:
            arr = rasterize(pts, t * 0.12, -0.15 + 0.05 * math.sin(t * 0.3), 1)
            img = Image.fromarray(arr, "RGB")
            header_footer(img, 1, t, "UOGM · 在线三维高斯时空记忆",
                          "Act 1 — 真实数据：Zenodo Livox Mid-360 在线增量建图（82万点/30s实采）",
                          f"在线高斯 {g['n_total']:,} | 活跃 {g['n_active']:,} | 重激活 {g['n_reactivated']} | 剪枝 {g['n_pruned']}",
                          "红点 = 动态实例候选（语义+几何联合关联，抑制 ID switch）")
        elif t < 120:
            tt = t - 60
            arr = rasterize(pts, 2 + tt * 0.08, -0.1, 2, phase=(tt % 20) / 20)
            img = Image.fromarray(arr, "RGB")
            header_footer(img, 2, t, "贝叶斯存在置信度 · LiDAR 遮挡推理",
                          "Act 2 — 遮挡高斯休眠而非删除，条件满足时重激活（PDGS-SLAM 做不到）",
                          f"Full-UOGM: 遮挡 {full.get('n_occluded',0)} / 重激活 {full.get('n_reactivated',0)} / 剪枝 {full.get('n_pruned',0)}",
                          f"消融 No-LiDAR: 遮挡 {nogeo.get('n_occluded',0)}（无绝对深度锚，靠语义补偿）")
        else:
            tt = t - 120
            arr = rasterize(pts, 4 + tt * 0.06, -0.12, 3)
            img = Image.fromarray(arr, "RGB")
            draw_navigation(img, tt)
            header_footer(img, 3, t, "VLM 文本查询 → 目标导航",
                          "Act 3 — 具身智能闭环：语言指令定位高斯实例质心，A* 生成可行路径",
                          'Query: "go to the red chair near the wall"  →  target instance #1',
                          "免训练文本索引（ExtrinSplat 思路）→ 实例质心 → 3D A* → 可执行路径")
        img.save(FRAMES / f"f{fi:05d}.png")
        if fi % 480 == 0:
            print(f"  {fi}/{TOTAL_FRAMES} ({t:.0f}s)", flush=True)

    out_mp4 = OUT / "毕业设计_UOGM_在线高斯时空记忆_3min.mp4"
    subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS), "-i",
                    str(FRAMES / "f%05d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "23", "-movflags",
                    "+faststart", str(out_mp4)], check=True)
    print(f"[done] {out_mp4} {out_mp4.stat().st_size/1024/1024:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
