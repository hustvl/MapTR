#!/usr/bin/env python3
#!/usr/bin/env python3
"""
MapTR 逐帧输出 → 连续完整全局地图 (NMS 去重 + 端点平滑缝合版)

用法:
  python merge_map_depress.py \
    --nusc-path ./data/nuscenes/v1.0-trainval \
    --maptr-json my_results.json \
    --output global_map.geojson \
    --vis global_map.png \
    --show-scene-labels \
    --scene-token SCENE_TOKEN_A SCENE_TOKEN_B
"""
from shapely.geometry import LineString, Polygon, GeometryCollection
import json, os, argparse
import numpy as np
from collections import defaultdict
from pyquaternion import Quaternion
from tqdm import tqdm

CLASS_COLORS = {
    'divider':       '#FF7F00',
    'boundary':      '#00FF00',
    'ped_crossing':  '#3399FF',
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

    return samples, sample_datas, ego_poses, scene_sample_order, sample_to_sd

def get_ego_pose(sample_token, sample_datas, ego_poses, sample_to_sd):
    for sd_token in sample_to_sd.get(sample_token, []):
        ep_token = sample_datas[sd_token].get('ego_pose_token')
        if ep_token and ep_token in ego_poses:
            return ego_poses[ep_token]
    return None

def local_to_global(local_pts, ego_pose):
    q = Quaternion(ego_pose['rotation'])
    t = np.array(ego_pose['translation'])
    global_pts = []
    for pt in local_pts:
        p_ego = np.array([pt[1], -pt[0], 0.0])
        p_glb = q.rotate(p_ego) + t
        global_pts.append(p_glb[:2].tolist())
    return global_pts

def pts_bbox(pts):
    pts = np.array(pts)
    return pts.min(axis=0), pts.max(axis=0)

def create_valid_geom(pts, cls_name):
    if len(pts) < 2:
        return None
    try:
        return LineString(pts)
    except Exception as e:
        return None

def calc_geom_iou(geom1, geom2, cls_name, line_buffer=0.8):
    if geom1 is None or geom2 is None or geom1.is_empty or geom2.is_empty:
        return 0.0
    try:
        buf1 = geom1.buffer(line_buffer)
        buf2 = geom2.buffer(line_buffer)
        inter_area = buf1.intersection(buf2).area
        union_area = buf1.union(buf2).area
        return inter_area / union_area if union_area > 0 else 0.0
    except:
        return 0.0

def _resample(pts, spacing=0.5):
    """按弧长统一采样，避免不同预测点密度影响融合。"""
    p = np.asarray(pts, dtype=float)
    if len(p) < 2:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    if cum[-1] < 1e-6:
        return p[:1]
    n = max(2, int(np.ceil(cum[-1] / spacing)) + 1)
    target = np.linspace(0.0, cum[-1], n)
    return np.column_stack((np.interp(target, cum, p[:, 0]),
                            np.interp(target, cum, p[:, 1])))


def _bbox_gap(a, b):
    amin, amax = np.min(a, axis=0), np.max(a, axis=0)
    bmin, bmax = np.min(b, axis=0), np.max(b, axis=0)
    gap = np.maximum(0.0, np.maximum(amin - bmax, bmin - amax))
    return float(np.linalg.norm(gap))


def _chamfer(a, b, samples=48):
    """方向不敏感的对称 Chamfer，比 buffer IoU 更适合部分重叠线段。"""
    aa, bb = _resample(a), _resample(b)
    if len(aa) > samples:
        aa = _resample(aa, np.linalg.norm(aa[-1] - aa[0]) / (samples - 1))
    if len(bb) > samples:
        bb = _resample(bb, np.linalg.norm(bb[-1] - bb[0]) / (samples - 1))
    def one(x, y):
        d = np.linalg.norm(x[:, None] - y[None, :], axis=2)
        return d.min(axis=1).mean() + d.min(axis=0).mean()
    return min(one(aa, bb), one(aa, bb[::-1])) / 2.0


def _orient_to(ref, pts):
    direct = np.linalg.norm(ref[0] - pts[0]) + np.linalg.norm(ref[-1] - pts[-1])
    reverse = np.linalg.norm(ref[0] - pts[-1]) + np.linalg.norm(ref[-1] - pts[0])
    return pts if direct <= reverse else pts[::-1]


def _source_scene_tokens(lines):
    """合并观测的 scene token，保持稳定排序以便可视化和 GeoJSON 追溯。"""
    return sorted({token for line in lines for token in line.get('source_scene_tokens', []) if token})


def _fuse_cluster(cluster, spacing=0.5):
    """置信度加权平均重复观测，保留多帧证据而非只留最高分。"""
    anchor = max(cluster, key=lambda x: float(x.get('score', 0)))
    ref = _resample(anchor['pts'], spacing)
    grid = np.linspace(0.0, 1.0, len(ref))
    acc = np.zeros_like(ref)
    total = 0.0
    tokens = set()
    for line in cluster:
        cur = _resample(line['pts'], spacing)
        cur = _orient_to(ref, cur)
        u = np.linspace(0.0, 1.0, len(cur))
        cur = np.column_stack((np.interp(grid, u, cur[:, 0]), np.interp(grid, u, cur[:, 1])))
        weight = max(0.05, float(line.get('score', 0))) ** 2
        acc += weight * cur
        total += weight
        if line.get('sample_token'):
            tokens.add(line['sample_token'])
    return {'pts': (acc / max(total, 1e-6)).tolist(),
            'score': max(float(x.get('score', 0)) for x in cluster),
            'class': anchor['class'], 'sample_tokens': sorted(tokens),
            'source_scene_tokens': _source_scene_tokens(cluster),
            'observation_count': len(cluster)}


def nms_filter_lines(lines, overlap_ratio_th=0.5, line_buffer=0.8, chamfer_th=None):
    """bbox 预筛后用 IoU 或 Chamfer 聚类，再进行加权几何融合。"""
    if not lines:
        return []
    chamfer_th = max(0.45, line_buffer * 1.25) if chamfer_th is None else chamfer_th
    ordered = sorted(lines, key=lambda x: float(x.get('score', 0)), reverse=True)
    clusters, representatives = [], []
    for line in ordered:
        pts = np.asarray(line['pts'], dtype=float)
        match = -1
        for index, rep in enumerate(representatives):
            rpts = np.asarray(rep['pts'], dtype=float)
            if _bbox_gap(pts, rpts) > line_buffer * 2.5:
                continue
            iou = calc_geom_iou(create_valid_geom(pts, line),
                                create_valid_geom(rpts, rep), line['class'], line_buffer)
            if iou >= overlap_ratio_th or _chamfer(pts, rpts) <= chamfer_th:
                match = index
                break
        if match < 0:
            clusters.append([line])
            representatives.append(line)
        else:
            clusters[match].append(line)
            if line['score'] > representatives[match]['score']:
                representatives[match] = line
    return [_fuse_cluster(cluster) for cluster in clusters]


def _tangent(pts, at_end):
    p = np.asarray(pts, dtype=float)
    v = p[-1] - p[-2] if at_end else p[1] - p[0]
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-6 else np.zeros(2)


def _principal_axis(pts):
    """PCA 主方向；返回中心、主轴、法向和沿主轴的投影区间。"""
    p = np.asarray(pts, dtype=float)
    center = p.mean(axis=0)
    _, _, vh = np.linalg.svd(p - center, full_matrices=False)
    axis = vh[0]
    if axis[0] < 0 or (abs(axis[0]) < 1e-8 and axis[1] < 0):
        axis = -axis
    projection = (p - center) @ axis
    return center, axis, np.array([-axis[1], axis[0]]), (projection.min(), projection.max())


def regularize_road_geometry(lines, lateral_tol=1.2, max_gap=5.0,
                              angle_cos=0.94, straight_residual=0.45):
    """以道路几何模型合并重复碎片，并将近直道路规整为单一中心线。

    只有方向相近、法向偏移小且纵向投影连续的片段才进入同一车道簇；
    因而不会将相邻平行车道或路口交叉线错误压成同一条直线。
    """
    if len(lines) < 2:
        return lines
    parents = list(range(len(lines)))
    models = [_principal_axis(line['pts']) for line in lines]

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i, j):
        i, j = find(i), find(j)
        if i != j:
            parents[j] = i

    for i in range(len(lines)):
        ci, ai, ni, ri = models[i]
        for j in range(i + 1, len(lines)):
            cj, aj, _, rj = models[j]
            if abs(float(np.dot(ai, aj))) < angle_cos:
                continue
            # 用 i 的法向和主轴比较，消除方向正反带来的不稳定性。
            lateral = abs(float(np.dot(cj - ci, ni)))
            pj = (np.asarray(lines[j]['pts']) - ci) @ ai
            gap = max(0.0, ri[0] - pj.max(), pj.min() - ri[1])
            if lateral <= lateral_tol and gap <= max_gap:
                union(i, j)

    groups = defaultdict(list)
    for index, line in enumerate(lines):
        groups[find(index)].append(line)

    result = []
    for group in groups.values():
        if len(group) == 1:
            result.extend(group)
            continue
        pts = np.concatenate([np.asarray(line['pts'], dtype=float) for line in group])
        center, axis, normal, interval = _principal_axis(pts)
        normal_offsets = (pts - center) @ normal
        residual = float(np.sqrt(np.mean((normal_offsets - np.median(normal_offsets)) ** 2)))
        tokens = sorted({line.get('sample_token', '') for line in group if line.get('sample_token')})
        if residual <= straight_residual:
            # TLS/PCA 是对噪声、端点缺失最稳健的直线拟合，端点取全组覆盖范围。
            offset = float(np.median(normal_offsets))
            origin = center + offset * normal
            projected = (pts - center) @ axis
            endpoints = [origin + projected.min() * axis, origin + projected.max() * axis]
            fused_pts = [p.tolist() for p in endpoints]
            geometry_model = 'tls_straight'
        else:
            # 曲线不强行拉直；保留方向约束拼接所得的轨迹，并作 Douglas-Peucker 清理。
            merged = connect_segments(group, max_dist=max_gap, angle_cos=angle_cos)
            best = max(merged, key=lambda x: LineString(x['pts']).length)
            fused_pts = list(LineString(best['pts']).simplify(0.25, preserve_topology=False).coords)
            geometry_model = 'simplified_curve'
        result.append({
            'pts': fused_pts, 'score': max(line['score'] for line in group),
            'class': group[0]['class'], 'sample_tokens': tokens,
            'source_scene_tokens': _source_scene_tokens(group),
            'observation_count': sum(line.get('observation_count', 1) for line in group),
            'geometry_model': geometry_model,
        })
    return result


def _closed_crossing_polygon(pts, close_dist=4.0):
    """将路口预测首先解释为闭环面；不接受无法闭合或退化的开放线。"""
    p = np.asarray(pts, dtype=float)
    if len(p) < 3 or np.linalg.norm(p[0] - p[-1]) > close_dist:
        p = np.vstack([p, p[0]])
    try:
        polygon = Polygon(p).buffer(0)
        if polygon.is_empty or polygon.area < 0.5:
            return None
        # 凸包去除自交/锯齿；保持一个干净且必然闭合的几何轮廓。
        return polygon.convex_hull
    except Exception:
        return None


def select_best_ped_crossings(lines, association_dist=7.0, min_area=0.5):
    """路口闭环提取：允许较大偏移关联，但每簇只输出最高分的干净闭环。"""
    candidates = []
    for line in lines:
        polygon = _closed_crossing_polygon(line['pts'])
        if polygon is not None and polygon.area >= min_area:
            candidates.append((line, polygon))
    candidates.sort(key=lambda item: float(item[0].get('score', 0)), reverse=True)
    kept = []
    for line, polygon in candidates:
        # 闭环面之间的距离/中心距离可关联有偏移的同一路口预测。
        if any(polygon.distance(other) <= association_dist or
               polygon.centroid.distance(other.centroid) <= association_dist
               for _, other in kept):
            continue
        closed = list(polygon.exterior.coords)
        kept.append((dict(line, pts=closed, observation_count=1,
                          sample_tokens=[line.get('sample_token', '')],
                          source_scene_tokens=_source_scene_tokens([line]),
                          geometry_model='closed_intersection_hull'), polygon))
    return [line for line, _ in kept]


def suppress_nearby_road_ghosts(lines, lateral_tol=1.8, angle_cos=0.94):
    """最终道路层去重：压制仍然紧贴的共线双线，不影响明显分离的相邻车道。"""
    if len(lines) < 2:
        return lines
    kept = []
    for line in sorted(lines, key=lambda item: (item.get('observation_count', 1), item['score']), reverse=True):
        pts = np.asarray(line['pts'], dtype=float)
        center, axis, normal, interval = _principal_axis(pts)
        replacement = None
        for index, other in enumerate(kept):
            opt = np.asarray(other['pts'], dtype=float)
            oc, oa, on, oi = _principal_axis(opt)
            if abs(float(np.dot(axis, oa))) < angle_cos:
                continue
            # 要求纵向覆盖确实重叠，防止连接前后连续但不同的道路。
            projected = (pts - oc) @ oa
            overlap = max(0.0, min(projected.max(), oi[1]) - max(projected.min(), oi[0]))
            short_length = min(projected.max() - projected.min(), oi[1] - oi[0])
            lateral = abs(float(np.dot(center - oc, on)))
            if short_length > 1e-3 and overlap / short_length >= 0.55 and lateral <= lateral_tol:
                replacement = index
                break
        if replacement is None:
            kept.append(line)
        else:
            # 两条紧贴重影压为同一条，优先保留多帧支持/高置信几何。
            winner, loser = kept[replacement], line
            if (line.get('observation_count', 1), line['score']) > \
                    (winner.get('observation_count', 1), winner['score']):
                winner, loser = line, winner
            winner = dict(winner)
            winner['sample_tokens'] = sorted(set(winner.get('sample_tokens', [])) |
                                            set(loser.get('sample_tokens', [])))
            winner['source_scene_tokens'] = _source_scene_tokens([winner, loser])
            winner['observation_count'] = winner.get('observation_count', 1) + \
                                          loser.get('observation_count', 1)
            winner['geometry_model'] = 'collinear_ghost_suppressed'
            kept[replacement] = winner
    return kept


def clip_roads_at_intersections(lines, crossings, clearance=0.35):
    """以路口闭环为拓扑节点裁断道路，杜绝道路线穿过/嵌入路口内部。"""
    if not crossings:
        return lines
    masks = []
    for crossing in crossings:
        polygon = _closed_crossing_polygon(crossing['pts'])
        if polygon is not None:
            masks.append(polygon.buffer(clearance))
    if not masks:
        return lines
    clipped = []
    for line in lines:
        geom = LineString(line['pts'])
        for mask in masks:
            geom = geom.difference(mask)
        for pts in flatten_to_points(geom):
            if len(pts) >= 2 and LineString(pts).length >= 0.25:
                piece = dict(line, pts=pts)
                piece['geometry_model'] = '{}+intersection_clipped'.format(
                    line.get('geometry_model', 'raw_or_stitched'))
                clipped.append(piece)
    return clipped


def connect_segments(lines, max_dist=2.5, angle_cos=0.75):
    """全局最近邻、端点切线一致才缝合，避免平行/交叉线误串。"""
    pending = [dict(line, pts=list(line['pts'])) for line in lines]
    merged = []
    while pending:
        current = pending.pop(0)
        while True:
            best = None
            for index, candidate in enumerate(pending):
                for current_end in (0, -1):
                    for candidate_end in (0, -1):
                        a = np.asarray(current['pts'], dtype=float)
                        b = np.asarray(candidate['pts'], dtype=float)
                        if current_end == 0: a = a[::-1]
                        if candidate_end == -1: b = b[::-1]
                        dist = np.linalg.norm(a[-1] - b[0])
                        ta, tb = _tangent(a, True), _tangent(b, False)
                        cosine = float(np.dot(ta, tb))
                        proposal = (dist, -cosine, index, a, b)
                        if dist <= max_dist and cosine >= angle_cos and (best is None or proposal[:3] < best[:3]):
                            best = proposal
            if best is None:
                break
            _, _, index, a, b = best
            candidate = pending.pop(index)
            seam = ((a[-1] + b[0]) * 0.5).tolist()
            current['pts'] = a[:-1].tolist() + [seam] + b[1:].tolist()
            current['score'] = max(current['score'], candidate['score'])
            current['sample_tokens'] = sorted(set(current.get('sample_tokens', [])) | set(candidate.get('sample_tokens', [])))
            current['source_scene_tokens'] = _source_scene_tokens([current, candidate])
            current['observation_count'] = current.get('observation_count', 1) + candidate.get('observation_count', 1)
        merged.append(current)
    return merged

def visualize(all_lines, output_png, title="Global Map", annotate_scene_tokens=True):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if not all_lines:
        print(" 没有数据可画")
        return
        
    print(" 正在计算地图边界并动态调整画布...")
    
    all_pts = []
    for ln in all_lines:
        all_pts.extend(ln['pts'])
    all_pts = np.array(all_pts)
    
    x_min, y_min = all_pts.min(axis=0)
    x_max, y_max = all_pts.max(axis=0)
    x_span = max(x_max - x_min, 1.0)
    y_span = max(y_max - y_min, 1.0)

    scale_factor = 0.02
    fig_w = max(15, min(60, x_span * scale_factor))
    fig_h = max(15, min(60, y_span * scale_factor))
    
    if x_span > y_span:
        fig_h = fig_w * (y_span / x_span)
    else:
        fig_w = fig_h * (x_span / y_span)

    bg_color = 'black' 
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor=bg_color)
    ax.set_facecolor(bg_color)

    labeled_scene_tokens = set()
    for ln in all_lines:
        pts = np.array(ln['pts'])
        color = CLASS_COLORS.get(ln['class'], '#888888')
        ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=1.0,
                 alpha=max(0.6, min(1.0, ln['score'])))
        if annotate_scene_tokens and len(pts) >= 2:
            # 对每个完整 scene token 仅在其首次出现的合成要素旁标注一次。
            pending_tokens = [token for token in ln.get('source_scene_tokens', [])
                              if token not in labeled_scene_tokens]
            if pending_tokens:
                center = pts[len(pts) // 2]
                for token_offset, token in enumerate(pending_tokens):
                    ax.annotate(token, xy=center, xytext=(3, 3 + token_offset * 8),
                                textcoords='offset points', color='white', fontsize=4.5,
                                alpha=0.9,
                                bbox=dict(boxstyle='round,pad=0.12', fc='black', ec='none', alpha=0.55))
                    labeled_scene_tokens.add(token)

    class_counts = defaultdict(int)
    for ln in all_lines:
        class_counts[ln['class']] += 1
        
    legend_elements = [Line2D([0], [0], color=c, lw=3, label=f'{n} ({class_counts[n]})')
                       for n, c in CLASS_COLORS.items() if class_counts[n] > 0]
    
    text_color = 'white' if bg_color == 'black' else 'black'
    leg = ax.legend(handles=legend_elements, loc='upper right', 
                    facecolor=bg_color, edgecolor=text_color)
    for text in leg.get_texts():
        text.set_color(text_color)

    ax.axis('equal')
    ax.set_title(f'{title}\nTotal: {len(all_lines)} lines', color=text_color, fontsize=16)
    
    ax.axis('off')
    plt.tight_layout()
    
    plt.savefig(output_png, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f" 巨幅超高清可视化已保存: {output_png}")

def get_temporal_crop_poly(ego_pose_curr, ego_pose_next, width=20.0, buffer=0.0, default_dist=10.0):
    t_curr = np.array(ego_pose_curr['translation'])
    q_curr = Quaternion(ego_pose_curr['rotation'])
    
    if ego_pose_next is not None:
        t_next = np.array(ego_pose_next['translation'])
        dist = np.linalg.norm(t_next[:2] - t_curr[:2])
    else:
        dist = default_dist

    local_corners = [
        [-buffer,       -width, 0.0],  
        [dist + buffer, -width, 0.0],  
        [dist + buffer,  width, 0.0],  
        [-buffer,        width, 0.0]   
    ]
    
    global_corners = []
    for corner in local_corners:
        g_corner = q_curr.rotate(np.array(corner)) + t_curr
        global_corners.append(g_corner[:2])
        
    return Polygon(global_corners)

def flatten_to_points(geom):
    if geom.is_empty:
        return []
    pts_list = []
    if geom.geom_type in ('LineString', 'LinearRing'):
        pts_list.append(list(geom.coords))
    elif geom.geom_type == 'Polygon':
        pts_list.append(list(geom.exterior.coords))
    elif geom.geom_type in ('MultiLineString', 'MultiPolygon', 'GeometryCollection'):
        for g in geom.geoms:
            pts_list.extend(flatten_to_points(g))
    return pts_list

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nusc-path', required=True)
    parser.add_argument('--maptr-json', required=True)
    parser.add_argument('--output', default='global_map.geojson')
    parser.add_argument('--output-json', default=None)
    parser.add_argument('--vis', default=None)
    parser.add_argument('--score-thresh', type=float, default=0.25)
    parser.add_argument('--no-merge', action='store_true')
    parser.add_argument('--nms-dist', type=float, default=1.2)
    parser.add_argument('--nms-overlap', type=float, default=0.5)
    parser.add_argument('--chamfer-th', type=float, default=None, help='重复线最大 Chamfer 距离')
    parser.add_argument('--connect-dist', type=float, default=2.5, help='端点缝合吸附的最大距离')
    parser.add_argument('--connect-angle', type=float, default=0.75, help='缝合处切线余弦阈值')
    parser.add_argument('--crop-width', type=float, default=15.0, help='沿车行方向裁剪的横向半宽')
    parser.add_argument('--road-lateral-tol', type=float, default=1.8,
                        help='道路 PCA 聚类的最大横向偏移，抑制紧贴重影')
    parser.add_argument('--road-max-gap', type=float, default=5.0,
                        help='道路 PCA 聚类的最大纵向间隙')
    parser.add_argument('--road-straight-residual', type=float, default=0.45,
                        help='拟合残差不超过该值时输出 TLS 直线')
    parser.add_argument('--intersection-clearance', type=float, default=0.35,
                        help='路口闭环周围的道路裁切安全距离，消除道路嵌入')
    parser.add_argument('--show-scene-labels', action='store_true',
                        help='在 --vis 输出中于合成道路旁标注来源 scene token')
    parser.add_argument('--scene-token', nargs='+', default=None,
                        help='仅合成指定 scene token；支持唯一前缀和完整 token，可一次传入多个')
    parser.add_argument('--ped-crossing-dist', type=float, default=7.0,
                        help='同一路口闭环的最大偏移关联距离')
    parser.add_argument('--ped-crossing-min-area', type=float, default=0.5,
                        help='保留路口闭环的最小面积')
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

    selected_scene_tokens = None
    if args.scene_token is not None:
        available_scene_tokens = sorted(scene_sample_order)
        resolved_tokens = []
        for query in args.scene_token:
            matches = [token for token in available_scene_tokens if token.startswith(query)]
            if not matches:
                parser.error('未找到以 {} 开头的 scene token'.format(query))
            if len(matches) > 1:
                parser.error('scene token 前缀 {} 存在歧义: {}'.format(
                    query, ', '.join(matches)))
            resolved_tokens.append(matches[0])
        selected_scene_tokens = set(resolved_tokens)
        scene_items = [(token, tokens) for token, tokens in scene_sample_order.items()
                       if token in selected_scene_tokens]
        print('仅合成 {} 个指定场景: {}'.format(
            len(scene_items), ', '.join(sorted(selected_scene_tokens))))
    else:
        scene_items = list(scene_sample_order.items())

    all_lines = []
    total_frames = 0
    skipped_no_pose = 0
    skipped_no_pred = 0
    skipped_low_conf = 0
    for scene_token, ordered_tokens in tqdm(scene_items, desc="处理场景"):
        scene_lines = []
        num_samples = len(ordered_tokens)

        for idx, sample_token in enumerate(ordered_tokens):
            total_frames += 1
            frame = frame_map.get(sample_token)
            if frame is None:
                skipped_no_pred += 1
                continue
            
            ego_pose = get_ego_pose(sample_token, sample_datas, ego_poses, sample_to_sd)
            if ego_pose is None:
                skipped_no_pose += 1
                continue
                
            ego_pose_next = None
            if idx + 1 < num_samples:
                next_sample_token = ordered_tokens[idx + 1]
                ego_pose_next = get_ego_pose(next_sample_token, sample_datas, ego_poses, sample_to_sd)
                
            temporal_crop_poly = get_temporal_crop_poly(ego_pose, ego_pose_next, width=args.crop_width, buffer=1.0)

            for vec in frame.get('vectors', []):
                conf = float(vec.get('confidence_level', vec.get('score', 0)))
                if conf < args.score_thresh:
                    skipped_low_conf += 1
                    continue
                
                pts = vec.get('pts', [])
                if len(pts) < 2:
                    continue
                    
                cls_name = vec.get('cls_name', 'unknown')
                name_fix = {'car': 'divider', 'truck': 'ped_crossing', 'construction_vehicle': 'boundary'}
                cls_name = name_fix.get(cls_name, cls_name)
                
                # 恢复路口类别。其质量较差，后处理时采用保守的单帧最高分策略。
                global_pts = local_to_global(pts, ego_pose)
                
                geom = create_valid_geom(global_pts, cls_name)
                if geom is None or geom.is_empty:
                    continue

                # 车道线策略：几何裁剪
                final_geoms = []
                cropped_geom = geom.intersection(temporal_crop_poly)
                if not cropped_geom.is_empty:
                    final_geoms.append(cropped_geom)
                        
                for fg in final_geoms:
                    for flat_pts in flatten_to_points(fg):
                        if len(flat_pts) >= 2:
                            scene_lines.append({
                                'pts': flat_pts,
                                'score': conf,
                                'class': cls_name,
                                'sample_token': sample_token,
                                'source_scene_tokens': [scene_token],
                            })

        # ================= 几何去重 + 端点缝合 =================
        if not args.no_merge and scene_lines:
            by_class = defaultdict(list)
            for ln in scene_lines:
                by_class[ln['class']].append(ln)
                
            filtered_scene = []
            for cls_name, class_lines in by_class.items():
                if cls_name == 'ped_crossing':
                    # 路口先闭环化，再以大偏移容忍度聚类；每簇仅保留最佳闭环。
                    filtered_scene.extend(select_best_ped_crossings(
                        class_lines, association_dist=args.ped_crossing_dist,
                        min_area=args.ped_crossing_min_area))
                    continue

                nms_lines = nms_filter_lines(
                    class_lines,
                    overlap_ratio_th=args.nms_overlap,
                    line_buffer=args.nms_dist / 2.0,
                    chamfer_th=args.chamfer_th
                )
                stitched_lines = connect_segments(nms_lines, max_dist=args.connect_dist,
                                                   angle_cos=args.connect_angle)
                # 在完成保守拼接后，按 PCA/TLS 道路模型进一步去重并规整直道。
                regularized = regularize_road_geometry(
                    stitched_lines, lateral_tol=args.road_lateral_tol,
                    max_gap=args.road_max_gap, angle_cos=args.connect_angle,
                    straight_residual=args.road_straight_residual)
                filtered_scene.extend(suppress_nearby_road_ghosts(
                    regularized, lateral_tol=args.road_lateral_tol,
                    angle_cos=args.connect_angle))

            # 全类别处理完成后，将道路以路口闭环作为拓扑节点裁断。
            crossings = [line for line in filtered_scene if line['class'] == 'ped_crossing']
            roads = [line for line in filtered_scene if line['class'] != 'ped_crossing']
            scene_lines = clip_roads_at_intersections(
                roads, crossings, clearance=args.intersection_clearance) + crossings

        all_lines.extend(scene_lines)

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
                "num_observations": ln.get('observation_count', 1),
                "num_source_frames": len(ln.get('sample_tokens', [ln.get('sample_token', '')])),
                "sample_token": ln.get('sample_token', ''),
                "source_scene_tokens": ln.get('source_scene_tokens', []),
                "geometry_model": ln.get('geometry_model', 'raw_or_stitched')
            }
        })
    with open(args.output, 'w') as f:
        json.dump(geojson, f, indent=2)

    if args.output_json:
        print(f"写入简易 JSON: {args.output_json}")
        with open(args.output_json, 'w') as f:
            json.dump([
                {'pts': ln['pts'], 'class': ln['class'], 'score': ln['score'],
                 'num_observations': ln.get('observation_count', 1),
                 'num_source_frames': len(ln.get('sample_tokens', [ln.get('sample_token', '')])),
                 'source_scene_tokens': ln.get('source_scene_tokens', [])}
                for ln in all_lines
            ], f, indent=2)

    if args.vis:
        visualize(all_lines, args.vis, title=f'MapTR Global Map (score>{args.score_thresh})',
                  annotate_scene_tokens=args.show_scene_labels)

    print("\n" + "="*55)
    print(f"  总帧数        : {total_frames}")
    print(f"  无预测        : {skipped_no_pred}")
    print(f"  低分过滤      : {skipped_low_conf}")
    print(f"  最终长连线数  : {len(all_lines)}")
    print(f"  平均观测数    : {np.mean([ln.get('observation_count', 1) for ln in all_lines]):.2f}" if all_lines else "  平均观测数    : 0")
    print("="*55)

if __name__ == '__main__':
    main()