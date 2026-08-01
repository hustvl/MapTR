#!/usr/bin/env python3
"""Run exactly one cold MapTR decoder pass from one cached BEV frame.

This is the comparison baseline for atlas tile slicing: there is no feature
fusion, no atlas resampling, no tile halo, and no temporal query propagation.
"""

import argparse
import json
import os
import os.path as osp

import numpy as np
import torch
from mmcv import Config, DictAction

from projects.mmdet3d_plugin.maptr.offline.feature_cache import SceneFeatureCache
from projects.mmdet3d_plugin.maptr.offline.geometry import (
    GlobalVector, denormalize_ego_points, ego_points_to_global)
from tools.maptr.offline_atlas_common import (
    build_loaded_model, configure_test_dataset, import_plugin,
    save_scene_visualization)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Decode exactly one cached BEV frame as the atlas tile-cut baseline.')
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('cache_root')
    parser.add_argument('out_dir')
    parser.add_argument('--scene-token', required=True)
    parser.add_argument('--frame-idx', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--score-threshold', type=float, default=None)
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def _vectors(outputs, ego2global, pc_range, threshold, frame_idx):
    logits = outputs['all_cls_scores'][-1][0]
    normalized = outputs['all_pts_preds'][-1][0]
    scores, labels = logits.sigmoid().max(dim=-1)
    points = denormalize_ego_points(normalized, pc_range).detach().cpu().numpy()
    result = []
    for polyline, label, score in zip(points, labels.detach().cpu().numpy(),
                                      scores.detach().cpu().numpy()):
        if score < threshold:
            continue
        result.append(GlobalVector(
            points=ego_points_to_global(polyline, ego2global).astype(np.float32),
            label=int(label), score=float(score),
            source_frames=('frame:{:06d}'.format(frame_idx),)))
    return result, scores.detach().cpu().numpy()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    import_plugin(args.config, cfg)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; select an available CUDA device.')
    dataset = configure_test_dataset(cfg)
    model = build_loaded_model(cfg, args.checkpoint, args.device, dataset)
    head = model.pts_bbox_head
    cache = SceneFeatureCache(args.cache_root, args.scene_token)
    manifest = cache.load_manifest()
    if args.frame_idx not in manifest.get('completed_frame_indices', []):
        raise ValueError('Frame {} is not present in scene cache.'.format(args.frame_idx))
    frame = cache.read_frame(args.frame_idx, manifest)
    if frame.bev_embed.shape != (head.bev_h, head.bev_w, head.embed_dims):
        raise ValueError('Cached frame feature contract does not match decoder.')
    threshold = (args.score_threshold if args.score_threshold is not None
                 else cfg.get('offline_feature_atlas', {}).get('output_score_threshold', 0.3))
    bev_embed = torch.as_tensor(frame.bev_embed.reshape(1, -1, head.embed_dims),
                                dtype=torch.float32, device=args.device)
    outputs = model.offline_decode_bev(
        bev_embed, [dict(can_bus=np.zeros(18, dtype=np.float32), prev_bev_exists=False)])
    features, scores = _vectors(outputs, frame.ego2global, head.pc_range, threshold,
                                args.frame_idx)
    output = dict(
        scene_token=args.scene_token,
        frame_idx=args.frame_idx,
        baseline='single_cached_bev_no_atlas_no_tile',
        score_threshold=float(threshold),
        decoder_query_count=int(scores.size),
        score_min=float(scores.min()), score_mean=float(scores.mean()), score_max=float(scores.max()),
        features=[dict(label=item.label, coordinates=item.points.tolist(),
                       confidence=item.score, source_frames=list(item.source_frames),
                       observation_count=item.observation_count) for item in features])
    os.makedirs(args.out_dir, exist_ok=True)
    stem = '{}_frame_{:06d}_single_bev'.format(args.scene_token, args.frame_idx)
    output_path = osp.join(args.out_dir, '{}.json'.format(stem))
    with open(output_path, 'w', encoding='utf-8') as output_file:
        json.dump(output, output_file, ensure_ascii=False, indent=2)
    if args.visualize:
        save_scene_visualization(args.scene_token, features,
                                 osp.join(args.out_dir, '{}.png'.format(stem)))
    print('Wrote {} single-frame baseline vectors to {}'.format(len(features), output_path))


if __name__ == '__main__':
    main()
