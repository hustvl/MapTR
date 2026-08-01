#!/usr/bin/env python3
"""
MapTR 逐帧输出 → 连续完整全局地图 (最终稳版)

用法:
  python merge_map_v2.py \
    --nusc-path ./data/nuscenes/v1.0-mini \
    --maptr-json test/.../nuscmap_results.json \
    --output global_map.geojson \
    --vis global_map.png \
    --score-thresh 0.3
"""

import json, os, argparse
import numpy as np
from collections import defaultdict
from pyquaternion import Quaternion
from tqdm import tqdm

CLASS_COLORS = {
    'divider':       '#FF7F00',
    'ped_crossing':  '#0000FF',
    'boundary':      '#00FF00',
}

def load_json(path):
    with open(path) as f:
        return json.load(f)

def build_nuscenes_index(nusc_path):
    print("构建 nuScenes 索引 ...")
    samples      = {s['token']: s for s in load_json(os.path.join(nusc_path, 'sample.json'))}
    sample_datas = {s['token']: s for s in load_json(os.path.join(nusc_path, 'sample_data.json'))}
    ego_poses    = {e['token']: e for e in load_json(os.path.join(nusc_path, 'ego_pose.json'))}
    scenes       = {s['token']: s for s in load_json(os.path.join(nusc_path, 'scene.json'))}

    sample_to_sd = defaultdict(list)
    for sd_token, sd in sample_datas.items():
        sample_to_sd[sd['sample_token']].append(sd_token)

    scene_samples = defaultdict(list)
    for token, sample in samples.items():
        scene_samples[sample['scene_token']].append(token)

    scene_sample_order = {}
    for scene_token, tokens in scene_samples.items():
        first_token = scenes[scene_token]['first_sample_token']
        ordered = []
        cur = first_token
        while cur != '':
            if cur in samples:
                ordered.append(cur)
            cur = samples[cur].get('next', '')
        scene_sample_order[scene_token] = ordered

    print(f"  场景数: {len(scene_sample_order)}")
    print(f"  总帧数: {sum(len(v) for v in scene_sample_order.values())}")
    return samples, sample_datas, ego_poses, scene_sample_order, sample_to_sd

def get_ego_pose(sample_token, sample_datas, ego_poses, sample_to_sd):
    for sd_token in sample_to_sd.get(sample_token, []):
        ep_token = sample_datas[sd_token].get('ego_pose_token')
        if ep_token and ep_token in ego_poses:
            return ego_poses[ep_token]
    return None

def local_to_global(local_pts, ego_pose):
    """MapTR: x=右, y=前 → Ego: x=前, y=左 → 世界"""
    q = Quaternion(ego_pose['rotation'])
    t = np.array(ego_pose['translation'])
    global_pts = []
    for pt in local_pts:
        p_ego = np.array([pt[1], -pt[0], 0.0])
        p_glb = q.rotate(p_ego) + t
        global_pts.append(p_glb[:2].tolist())
    return global_pts

def resample_line(pts, resolution=0.5):
    """沿折线等距重采样"""
    if len(pts) < 2:
        return pts
    pts = np.asarray(pts)
    dists = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cumdist = np.insert(np.cumsum(dists), 0, 0)
    total = cumdist[-1]
    if total < resolution:
        return pts.tolist()
    n_samples = max(2, int(np.ceil(total / resolution)))
    sample_dists = np.linspace(0, total, n_samples)
    new_pts = []
    idx = 0
    for d in sample_dists:
        while idx < len(cumdist)-1 and cumdist[idx+1] < d:
            idx += 1
        if idx >= len(cumdist)-1:
            new_pts.append(pts[-1])
        else:
            seg_start = cumdist[idx]
            seg_end = cumdist[idx+1]
            t = (d - seg_start) / (seg_end - seg_start + 1e-9)
            pt = pts[idx] + t * (pts[idx+1] - pts[idx])
            new_pts.append(pt)
    return np.array(new_pts).tolist()

def smooth_line(pts, window=3):
    """简单滑动平均平滑"""
    if len(pts) < 3:
        return pts
    pts = np.asarray(pts)
    kernel = np.ones(window) / window
    smoothed = np.convolve(pts[:,0], kernel, mode='same')
    smooty = np.convolve(pts[:,1], kernel, mode='same')
    return np.column_stack([smoothed, smooty]).tolist()

def line_direction(pts):
    """起点→终点单位方向，带符号"""
    if len(pts) < 2:
        return np.array([1.0, 0.0])
    v = np.array(pts[-1]) - np.array(pts[0])
    norm = np.linalg.norm(v)
    if norm < 1e-6:
        return np.array([1.0, 0.0])
    return v / norm

def pts_bbox(pts):
    pts = np.array(pts)
    return pts.min(axis=0), pts.max(axis=0)

def endpoints_close(pts_a, pts_b, th=2.0):
    """判断两条线是否首尾相接（任意端点距离 < th 或端点到线片段距离 < th）"""
    a = np.array(pts_a)
    b = np.array(pts_b)
    # 端点直接距离
    d = [np.linalg.norm(a[0]-b[0]), np.linalg.norm(a[0]-b[-1]),
         np.linalg.norm(a[-1]-b[0]), np.linalg.norm(a[-1]-b[-1])]
    if min(d) < th:
        return True
    # 端点靠近对方线段
    for pt in [a[0], a[-1]]:
        for j in range(len(b)-1):
            if np.linalg.norm(np.cross(b[j+1]-b[j], pt-b[j])) / np.linalg.norm(b[j+1]-b[j]) < 1.0 \
               and np.linalg.norm(pt - b[j]) < th * 2:
                return True
    for pt in [b[0], b[-1]]:
        for j in range(len(a)-1):
            if np.linalg.norm(np.cross(a[j+1]-a[j], pt-a[j])) / np.linalg.norm(a[j+1]-a[j]) < 1.0 \
               and np.linalg.norm(pt - a[j]) < th * 2:
                return True
    return False

def direction_similar(dir_a, dir_b, dot_th=0.9):
    """方向相似（允许反向）"""
    sim = abs(np.dot(dir_a, dir_b))
    return sim >= dot_th

def merge_lines_in_class(lines, dist_th=2.0, angle_th=10.0, res=0.5):
    """
    基于端点邻接 + 方向相似的合并，
    合并后等距重采样 + 平滑。
    """
    if len(lines) <= 1:
        return lines

    # 建立并查集
    n = len(lines)
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # 预计算方向
    dirs = [line_direction(ln['pts']) for ln in lines]

    for i in range(n):
        for j in range(i+1, n):
            if find(i) != find(j):
                if direction_similar(dirs[i], dirs[j], dot_th=np.cos(np.radians(angle_th))):
                    if endpoints_close(lines[i]['pts'], lines[j]['pts'], th=dist_th):
                        union(i, j)

    # 合并各组
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    merged = []
    for indices in groups.values():
        if len(indices) == 1:
            merged.append(lines[indices[0]])
            continue
        # 收集所有点
        all_pts = []
        best_score = 0
        samples = []
        for idx in indices:
            all_pts.extend(lines[idx]['pts'])
            best_score = max(best_score, lines[idx]['score'])
            samples.append(lines[idx]['sample_token'])

        # 计算合并后的方向（平均）
        avg_dir = np.mean([dirs[i] for i in indices], axis=0)
        avg_dir = avg_dir / np.linalg.norm(avg_dir)

        # 将所有点沿平均方向投影排序
        all_pts_np = np.array(all_pts)
        proj = all_pts_np.dot(avg_dir)
        order = np.argsort(proj)
        sorted_pts = all_pts_np[order]

        # 去除过近点
        filtered = [sorted_pts[0]]
        for p in sorted_pts[1:]:
            if np.linalg.norm(p - filtered[-1]) > 0.1:
                filtered.append(p)
        if len(filtered) < 2:
            filtered = sorted_pts  # 回退

        # 重采样 + 平滑
        merged_pts = resample_line(filtered, res)
        merged_pts = smooth_line(merged_pts, window=min(5, max(3, len(merged_pts)//2)))
        if len(merged_pts) < 2:
            merged_pts = filtered.tolist()

        merged.append({
            'pts': merged_pts,
            'score': best_score,
            'class': lines[indices[0]]['class'],
            'sample_tokens': samples,
        })
    return merged

def visualize(all_lines, output_png, title="Global Map"):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if not all_lines:
        print("⚠️ 没有数据可画")
        return
    plt.figure(figsize=(14, 10))
    for ln in all_lines:
        pts = np.array(ln['pts'])
        color = CLASS_COLORS.get(ln['class'], '#888888')
        plt.plot(pts[:,0], pts[:,1], color=color, linewidth=0.6,
                 alpha=max(0.2, min(1.0, ln['score'])))
    class_counts = defaultdict(int)
    for ln in all_lines:
        class_counts[ln['class']] += 1
    legend_elements = [Line2D([0],[0], color=c, lw=3, label=f'{n} ({class_counts[n]})')
                       for n,c in CLASS_COLORS.items() if class_counts[n]>0]
    plt.legend(handles=legend_elements, loc='upper right')
    plt.axis('equal')
    plt.title(f'{title}\n{len(all_lines)} lines')
    plt.tight_layout()
    plt.savefig(output_png, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"可视化已保存: {output_png}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nusc-path', required=True)
    parser.add_argument('--maptr-json', required=True)
    parser.add_argument('--output', default='global_map.geojson')
    parser.add_argument('--output-json', default=None)
    parser.add_argument('--vis', default=None)
    parser.add_argument('--score-thresh', type=float, default=0.3)
    parser.add_argument('--no-merge', action='store_true')
    parser.add_argument('--merge-dist', type=float, default=2.0)
    parser.add_argument('--merge-angle', type=float, default=10.0)
    args = parser.parse_args()

    samples, sample_datas, ego_poses, scene_sample_order, sample_to_sd = \
        build_nuscenes_index(args.nusc_path)

    print(f"加载 MapTR 结果: {args.maptr_json}")
    with open(args.maptr_json) as f:
        raw = json.load(f)
    maptr_results = raw.get('results', raw)
    if isinstance(maptr_results, dict):
        maptr_results = [{'sample_token': k, 'vectors': v if isinstance(v, list) else v.get('vectors', [])}
                         for k, v in maptr_results.items()]
    elif not isinstance(maptr_results, list):
        raise ValueError("无法识别的 MapTR 结果格式")
    frame_map = {f['sample_token']: f for f in maptr_results if f.get('sample_token')}

    all_lines = []
    total_frames = 0
    skipped_no_pose = 0
    skipped_no_pred = 0
    skipped_low_conf = 0

    for scene_token, ordered_tokens in tqdm(list(scene_sample_order.items()), desc="处理场景"):
        scene_lines = []
        for sample_token in ordered_tokens:
            total_frames += 1
            frame = frame_map.get(sample_token)
            if frame is None:
                skipped_no_pred += 1
                continue
            ego_pose = get_ego_pose(sample_token, sample_datas, ego_poses, sample_to_sd)
            if ego_pose is None:
                skipped_no_pose += 1
                continue

            for vec in frame.get('vectors', []):
                conf = vec.get('confidence_level', vec.get('score', 0))
                try:
                    conf = float(conf)
                except (TypeError, ValueError):
                    conf = 0.0
                if conf < args.score_thresh:
                    skipped_low_conf += 1
                    continue
                pts = vec.get('pts', [])
                if len(pts) < 2:
                    continue
                cls_name = vec.get('cls_name', 'unknown')
                global_pts = local_to_global(pts, ego_pose)
                scene_lines.append({
                    'pts': global_pts,
                    'score': conf,
                    'class': cls_name,
                    'sample_token': sample_token,
                })

        if not args.no_merge and scene_lines:
            by_class = defaultdict(list)
            for ln in scene_lines:
                by_class[ln['class']].append(ln)
            merged_scene = []
            for cls_name, class_lines in by_class.items():
                merged_scene.extend(
                    merge_lines_in_class(class_lines,
                                         dist_th=args.merge_dist,
                                         angle_th=args.merge_angle,
                                         res=0.5)
                )
            scene_lines = merged_scene

        all_lines.extend(scene_lines)

    # 输出 GeoJSON
    print(f"\n写入 GeoJSON: {args.output}")
    geojson = {"type": "FeatureCollection", "features": []}
    for i, ln in enumerate(all_lines):
        geojson["features"].append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": ln['pts']},
            "properties": {
                "id": i,
                "class": ln['class'],
                "score": round(ln['score'], 4),
                "stroke": CLASS_COLORS.get(ln['class'], '#FFFFFF'),
                "num_source_frames": len(ln.get('sample_tokens', [ln.get('sample_token', '')]))
            }
        })
    with open(args.output, 'w') as f:
        json.dump(geojson, f, indent=2)

    json_out = args.output_json or args.output.replace('.geojson', '.json')
    print(f"写入简易 JSON: {json_out}")
    simple = [{'pts': ln['pts'], 'class': ln['class'], 'score': ln['score']} for ln in all_lines]
    with open(json_out, 'w') as f:
        json.dump(simple, f, indent=2)

    if args.vis:
        visualize(all_lines, args.vis, title=f'MapTR Global Map (score>{args.score_thresh})')

    print("\n" + "="*55)
    print(f"  总帧数        : {total_frames}")
    print(f"  无预测        : {skipped_no_pred}")
    print(f"  无 pose       : {skipped_no_pose}")
    print(f"  低分过滤      : {skipped_low_conf}")
    print(f"  最终线段数    : {len(all_lines)}")
    print("="*55)

if __name__ == '__main__':
    main()