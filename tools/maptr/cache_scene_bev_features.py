#!/usr/bin/env python3
"""Extract and persist decoder-input MapTR BEV features for selected scenes."""

import argparse
import copy
import os

import numpy as np
import torch
from mmcv import Config, DictAction

from projects.mmdet3d_plugin.maptr.offline.feature_cache import (
    CachedBEVFrame, SceneFeatureCache, build_manifest_metadata)
from tools.maptr.offline_atlas_common import (
    build_loaded_model, configure_test_dataset, import_plugin,
    prepare_frame_data, unwrap_img_metas, unwrap_single)


def parse_args():
    parser = argparse.ArgumentParser(description='Cache per-frame MapTR BEV embeddings.')
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('cache_root')
    parser.add_argument('--scene-token', action='append', dest='scene_tokens')
    parser.add_argument('--max-scenes', type=int)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def _feature_to_hwc(bev_embed, height, width):
    if bev_embed.shape != (1, height * width, bev_embed.shape[-1]):
        raise ValueError('Unexpected extracted BEV shape {}.'.format(tuple(bev_embed.shape)))
    return bev_embed[0].reshape(height, width, -1).detach().cpu().numpy()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    import_plugin(args.config, cfg)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; select an available CUDA device.')
    dataset = configure_test_dataset(cfg)
    if not hasattr(dataset, 'iter_scene_frames'):
        raise TypeError('Test dataset must implement iter_scene_frames().')
    model = build_loaded_model(cfg, args.checkpoint, args.device, dataset)
    options = cfg.get('offline_feature_tiling', {})
    head = model.pts_bbox_head
    metadata = build_manifest_metadata(
        args.config, args.checkpoint, head.pc_range, (head.bev_h, head.bev_w),
        head.embed_dims, options.get('storage_dtype', 'float16'),
        options.get('valid_mask_mode', 'footprint'))
    scene_count = 0
    for frames in dataset.iter_scene_frames():
        if not frames:
            continue
        scene_token = frames[0]['scene_token']
        if args.scene_tokens and scene_token not in args.scene_tokens:
            continue
        cache = SceneFeatureCache(args.cache_root, scene_token)
        manifest = cache.initialize(metadata, overwrite=not args.resume)
        for frame in sorted(frames, key=lambda item: (item['frame_idx'], item.get('timestamp', 0))):
            if args.resume and int(frame['frame_idx']) in manifest.get('completed_frame_indices', []):
                continue
            data = prepare_frame_data(dataset, frame['dataset_index'], args.device)
            img_metas = copy.deepcopy(unwrap_img_metas(data.pop('img_metas')))
            img_metas[0]['prev_bev_exists'] = False
            if 'can_bus' in img_metas[0]:
                img_metas[0]['can_bus'][:3] = 0
                img_metas[0]['can_bus'][-1] = 0
            image = unwrap_single(data.pop('img'))
            points = data.pop('points', None)
            if points is not None:
                points = unwrap_single(points)
            bev_embed = model.offline_extract_bev(image, img_metas, points)
            feature = _feature_to_hwc(bev_embed, head.bev_h, head.bev_w)
            # Conservative first-version visibility contract: all cells inside
            # the configured local BEV footprint are valid observations.
            cache.write_frame(CachedBEVFrame(
                bev_embed=feature,
                valid_mask=np.ones(feature.shape[:2], dtype=np.uint8),
                ego2global=np.asarray(frame['lidar2global']),
                frame_idx=int(frame['frame_idx']),
                timestamp=int(frame.get('timestamp', 0)),
                sample_idx=str(frame['sample_idx'])), head.pc_range,
                storage_dtype=options.get('storage_dtype', 'float16'))
            cache.mark_frame_complete(frame['frame_idx'])
        cache.finish([frame['frame_idx'] for frame in frames])
        print('Completed BEV feature cache for {}'.format(scene_token))
        scene_count += 1
        if args.max_scenes is not None and scene_count >= args.max_scenes:
            break
    if scene_count == 0:
        raise ValueError('No scenes matched the requested selection.')


if __name__ == '__main__':
    main()
