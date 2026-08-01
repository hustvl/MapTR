"""诊断 merge_map_v2 拼接问题：逐帧检查坐标变换"""
import json
import sys
import numpy as np
from pyquaternion import Quaternion

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def diagnose(nusc_path, maptr_json, max_frames=5):
    # 加载索引
    samples = {s['token']: s for s in load_json(f'{nusc_path}/sample.json')}
    sample_datas = {s['token']: s for s in load_json(f'{nusc_path}/sample_data.json')}
    ego_poses = {e['token']: e for e in load_json(f'{nusc_path}/ego_pose.json')}
    scenes = {s['token']: s for s in load_json(f'{nusc_path}/scene.json')}

    with open(maptr_json) as f:
        raw = json.load(f)

    results = raw.get('results', raw)
    if isinstance(results, dict):
        results = [{'sample_token': k, 'vectors': v if isinstance(v, list) else v.get('vectors', [])} for k, v in results.items()]

    count = 0
    for frame in results:
        if count >= max_frames:
            break
        token = frame.get('sample_token')
        if not token:
            print("⚠️ frame 缺少 sample_token，跳过")
            continue

        vectors = frame.get('vectors', [])
        if not vectors:
            continue

        count += 1
        print(f"\n{'='*60}")
        print(f"帧 {count}: sample_token = {token}")

        # 查 sample
        sample = samples.get(token)
        if sample:
            scene_name = scenes.get(sample['scene_token'], {}).get('name', '?')
            print(f"  场景: {scene_name}")
        else:
            print(f"  ❌ sample 表中找不到这个 token!")

        # 查 ego_pose (方法1: 直接通过 sample_data token)
        has_pose = False
        if token in sample_datas:
            ep_token = sample_datas[token].get('ego_pose_token')
            print(f"  路径1: token 在 sample_datas 中, ego_pose_token={ep_token}")
            if ep_token and ep_token in ego_poses:
                pose = ego_poses[ep_token]
                print(f"  ✅ 路径1 成功: translation={pose['translation']}, rotation={pose['rotation']}")
                has_pose = True
        else:
            print(f"  路径1: token 不在 sample_datas 中")

        # 查 ego_pose (方法2: 通过 sample.data)
        if not has_pose and sample:
            data = sample.get('data', {})
            print(f"  sample.data 的 keys: {list(data.keys())}")
            sd_token = data.get('LIDAR_TOP')
            if not sd_token and data:
                sd_token = list(data.values())[0]
            print(f"  路径2: 使用 sd_token={sd_token}")
            if sd_token and sd_token in sample_datas:
                ep_token = sample_datas[sd_token].get('ego_pose_token')
                print(f"  epoch_pose_token={ep_token}")
                if ep_token and ep_token in ego_poses:
                    pose = ego_poses[ep_token]
                    print(f"  ✅ 路径2 成功: translation={pose['translation']}, rotation={pose['rotation']}")
                    has_pose = True
                else:
                    print(f"  ❌ epoch_pose_token 不在 ego_poses 中")
            else:
                print(f"  ❌ sd_token 不在 sample_datas 中")

        if not has_pose:
            print(f"  ❌❌❌ 该帧没有找到 ego_pose！")
            continue

        # 展示第一条线的坐标变换
        vec = vectors[0]
        pts = vec.get('pts', vec.get('points', []))
        if pts:
            print(f"\n  第一条线 (class={vec.get('cls_name','?')}, score={vec.get('confidence_level',0):.3f}):")
            print(f"    本地起终点: {pts[0]}, {pts[-1]}")
            q = Quaternion(pose['rotation'])
            t = np.array(pose['translation'])
            p_local = np.array([pts[0][0], pts[0][1], 0.0])
            p_global = q.rotate(p_local) + t
            print(f"    Rotation: {pose['rotation']}")
            print(f"    Translation: {pose['translation']}")
            print(f"    起点 local {p_local[:2]} → global {p_global[:2]}")
            # 验证首尾点是否也在合理范围
            p_last_local = np.array([pts[-1][0], pts[-1][1], 0.0])
            p_last_global = q.rotate(p_last_local) + t
            print(f"    终点 local {p_last_local[:2]} → global {p_last_global[:2]}")
            print(f"    线段长度变化: local={np.linalg.norm(np.array(pts[-1])-np.array(pts[0])):.1f}m, "
                  f"global={np.linalg.norm(p_last_global[:2]-p_global[:2]):.1f}m")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--nusc-path', required=True)
    parser.add_argument('--maptr-json', required=True)
    parser.add_argument('--max-frames', type=int, default=5)
    args = parser.parse_args()
    diagnose(args.nusc_path, args.maptr_json, args.max_frames)