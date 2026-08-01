import json
import os
import numpy as np
from pyquaternion import Quaternion
from tqdm import tqdm

# ================= 配置路径 (请确保路径正确) =================
NUSC_PATH = 'data/nuscenes/v1.0-mini'
MAPTR_PATH = 'test/maptr_tiny_r50_24e/Thu_Apr_30_03_38_42_2026/pts_bbox/nuscmap_results.json'
OUTPUT_FILE = 'global_map_final.json'

def load_json(name):
    path = os.path.join(NUSC_PATH, f'{name}.json')
    if not os.path.exists(path):
        print(f"警告：找不到文件 {path}")
        return []
    with open(path, 'r') as f:
        return json.load(f)

def main():
    print("正在建立 nuScenes 索引...")
    # 加载必要的索引文件
    samples = {s['token']: s for s in load_json('sample')}
    sample_datas = {sd['token']: sd for sd in load_json('sample_data')}
    ego_poses = {ep['token']: ep for ep in load_json('ego_pose')}

    print("加载 MapTR 结果文件...")
    with open(MAPTR_PATH, 'r') as f:
        raw_data = json.load(f)
    
    # 兼容结果读取
    maptr_results = raw_data.get('results', [])
    if isinstance(maptr_results, dict):
        maptr_results = [{"sample_token": k, "vectors": v} for k, v in maptr_results.items()]

    merged_map = []
    skipped_frames = 0

    print(f"开始处理 {len(maptr_results)} 帧数据...")
    for frame in tqdm(maptr_results):
        token = frame.get('sample_token')
        pose_record = None

        # --- 1. 寻找位姿 (多路径探测) ---
        if token in sample_datas:
            ep_token = sample_datas[token].get('ego_pose_token')
            pose_record = ego_poses.get(ep_token)
        elif token in samples:
            sd_dict = samples[token].get('data', {})
            sd_token = sd_dict.get('LIDAR_TOP') or (list(sd_dict.values())[0] if sd_dict else None)
            if sd_token in sample_datas:
                ep_token = sample_datas[sd_token].get('ego_pose_token')
                pose_record = ego_poses.get(ep_token)

        if not pose_record:
            skipped_frames += 1
            continue

        # --- 2. 准备变换矩阵 ---
        q = Quaternion(pose_record['rotation'])
        t = np.array(pose_record['translation'])

        # --- 3. 遍历矢量线段 ---
        vectors = frame.get('vectors', [])
        for vec in vectors:
            # 兼容字段名: 有的叫 confidence_level, 有的叫 score
            conf = vec.get('confidence_level') or vec.get('score') or 0
            
            # 将阈值降到最低，先确保能输出东西
            if conf < 0.1:
                continue
            
            # 获取点集
            local_pts = vec.get('pts') or vec.get('points')
            if not local_pts:
                continue
                
            local_pts = np.array(local_pts)
            global_pts = []
            
            for pt in local_pts:
                # 转换到全局
                # MapTR pts 是 (x, y)，补齐 z=0
                p_local = np.array([pt[0], pt[1], 0.0])
                p_global = q.rotate(p_local) + t
                global_pts.append(p_global[:2].tolist())

            merged_map.append({
                'pts': global_pts,
                'class': vec.get('cls_name', 'unknown'),
                'score': float(conf)
            })

    # --- 4. 保存结果 ---
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(merged_map, f)
    
    print("\n" + "="*30)
    print(f"整合报告:")
    print(f"成功处理帧数: {len(maptr_results) - skipped_frames}")
    print(f"跳过(无位姿)帧数: {skipped_frames}")
    print(f"输出矢量线段总数: {len(merged_map)}")
    print(f"结果已保存至: {OUTPUT_FILE}")
    print("="*30)

if __name__ == "__main__":
    main()