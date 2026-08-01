import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from pyquaternion import Quaternion
import json
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmcv.parallel import MMDataParallel

from mmdet3d.datasets import build_dataset
from projects.mmdet3d_plugin.datasets.builder import build_dataloader
from mmdet3d.models import build_model
from mmdet3d.apis import single_gpu_test


# =========================
# 1. pose
# =========================
def build_ego2global(info):
    t = np.array(info['ego2global_translation'])
    R = Quaternion(info['ego2global_rotation']).rotation_matrix

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# =========================
# 2. transform
# =========================
def transform_polyline(polyline, T):
    N = polyline.shape[0]

    homo = np.concatenate([
        polyline,
        np.zeros((N, 1)),
        np.ones((N, 1))
    ], axis=1)

    global_pts = (T @ homo.T).T
    return global_pts[:, :2]


# =========================
# 3. 提取预测
# =========================
def extract_maptr(result, score_thresh=0.5):
    data = result['pts_bbox']

    pts = data['pts_3d'].cpu().numpy()
    scores = data['scores_3d'].cpu().numpy()

    lines = []

    for i in range(len(pts)):
        if scores[i] < score_thresh:
            continue

        line = pts[i]

        # ✅ 只保留前方 + 限制距离（关键）
        line = line[(line[:, 1] > 0) & (line[:, 1] < 30)]

        if len(line) < 5:
            continue

        lines.append(line)

    return lines


# =========================
# 4. 方向
# =========================
def line_direction(line):
    vec = line[-1] - line[0]
    norm = np.linalg.norm(vec)
    if norm < 1e-3:
        return np.array([0, 0])
    return vec / norm


# =========================
# 5. 聚类（带方向约束）
# =========================
def cluster_lines(lines, dist_thresh=2.0, angle_thresh_deg=15):
    clusters = []
    visited = [False] * len(lines)

    directions = [line_direction(l) for l in lines]

    for i in range(len(lines)):
        if visited[i]:
            continue

        queue = [i]
        visited[i] = True
        cluster = [lines[i]]

        while queue:
            curr = queue.pop(0)

            for j in range(len(lines)):
                if visited[j]:
                    continue

                # 距离
                dist = cdist(lines[curr], lines[j]).min()

                # 方向
                dot = np.dot(directions[curr], directions[j])
                angle = np.arccos(np.clip(dot, -1, 1)) * 180 / np.pi

                if dist < dist_thresh and angle < angle_thresh_deg:
                    visited[j] = True
                    queue.append(j)
                    cluster.append(lines[j])

        clusters.append(cluster)

    return clusters


# =========================
# 6. 融合（去掉 PCA！）
# =========================
def fuse_cluster(cluster):
    all_points = np.vstack(cluster)

    # 按 y 排序（车前方向）
    sorted_points = all_points[np.argsort(all_points[:, 1])]

    # 轻微下采样（防噪）
    return sorted_points[::2]


# =========================
# 7. 可视化
# =========================
def visualize(lines, save_path="global_map.png"):
    plt.figure(figsize=(10, 10))

    for line in lines:
        plt.plot(line[:, 0], line[:, 1], linewidth=2)

    plt.axis("equal")
    plt.title("Global Map (Improved)")
    plt.savefig(save_path, dpi=300)

    print(f"✅ Saved to {save_path}")




def save_json(lines, save_path="global_map.json"):
    """
    lines: List[np.ndarray], 每条线 shape = (N,2)
    """

    json_data = []

    for i, line in enumerate(lines):
        line_dict = {
            "id": i,
            "points": line.tolist()  # numpy -> list
        }
        json_data.append(line_dict)

    with open(save_path, "w") as f:
        json.dump(json_data, f, indent=2)

    print(f"✅ JSON saved to {save_path}")

# =========================
# 主流程
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("checkpoint")
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)

    dataset = build_dataset(cfg.data.test)

    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=2,
        dist=False,
        shuffle=False
    )

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')

    model = MMDataParallel(model, device_ids=[0])
    model.eval()

    print("🚀 Running inference...")
    outputs = single_gpu_test(model, data_loader)

    print(f"Frames: {len(outputs)}")

    # =========================
    # 收集
    # =========================
    all_lines = []

    for i, result in enumerate(outputs):
        info = dataset.data_infos[i]
        T = build_ego2global(info)

        lines = extract_maptr(result)

        for line in lines:
            line = line[::2]
            line_global = transform_polyline(line, T)

            all_lines.append(line_global)

    print(f"Raw lines: {len(all_lines)}")

    # =========================
    # 聚类
    # =========================
    clusters = cluster_lines(all_lines)

    fused_lines = []

    for cluster in clusters:
        if len(cluster) < 3:
            continue

        fused = fuse_cluster(cluster)

        # 去掉异常长线
        xmin, xmax = fused[:, 0].min(), fused[:, 0].max()
        ymin, ymax = fused[:, 1].min(), fused[:, 1].max()
        length = np.sqrt((xmax - xmin)**2 + (ymax - ymin)**2)

        if length > 100:
            continue

        fused_lines.append(fused)

    print(f"Fused lines: {len(fused_lines)}")
    save_json(fused_lines, "global_map.json")

    visualize(fused_lines)


if __name__ == "__main__":
    main()