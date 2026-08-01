#!/usr/bin/env python3
"""Decode continuous atlas tiles with unique, non-overlapping output cores."""

import argparse
import json
import os
import os.path as osp

import numpy as np
import torch
from mmcv import Config, DictAction

from projects.mmdet3d_plugin.maptr.offline.geometry import (
    DeterministicSceneFusion, GlobalVector, denormalize_ego_points,
    ego_points_to_global)
from projects.mmdet3d_plugin.maptr.offline.feature_atlas import (
    SceneFeatureAtlas, plan_non_overlapping_atlas_tiles, sample_atlas_tile)
from tools.maptr.offline_atlas_common import (
    build_loaded_model, configure_test_dataset, import_plugin,
    save_scene_visualization)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Decode global atlas tiles with non-overlapping output cores.')
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('atlas_root')
    parser.add_argument('out_dir')
    parser.add_argument('--scene-token', action='append', dest='scene_tokens')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def _fusion_from_config(cfg):
    options = cfg.get('offline_scene_mapping', {}).get('fusion', {})
    return DeterministicSceneFusion(
        chamfer_threshold=options.get('chamfer_threshold', 1.0),
        bbox_margin=options.get('bbox_margin', 2.0),
        num_resample_points=options.get('num_resample_points', 64),
        min_score=options.get('min_score', 0.05),
        endpoint_connect_threshold=options.get('endpoint_connect_threshold', 2.5),
        endpoint_cosine_threshold=options.get('endpoint_cosine_threshold', 0.8))


def _vectors_owned_by_core(outputs, tile, pc_range, core_size, score_threshold):
    logits = outputs['all_cls_scores'][-1][0]
    normalized = outputs['all_pts_preds'][-1][0]
    scores, labels = logits.sigmoid().max(dim=-1)
    local_points = denormalize_ego_points(normalized, pc_range).detach().cpu().numpy()
    score_values, label_values = scores.detach().cpu().numpy(), labels.detach().cpu().numpy()
    lower, upper = tile.center_xy - core_size * 0.5, tile.center_xy + core_size * 0.5
    result, above_threshold, outside_core = [], 0, 0
    for polyline, label, score in zip(local_points, label_values, score_values):
        if score < score_threshold:
            continue
        above_threshold += 1
        global_points = ego_points_to_global(polyline, tile.tile2global).astype(np.float32)
        midpoint = global_points[len(global_points) // 2]
        if not np.all((midpoint >= lower) & (midpoint < upper)):
            outside_core += 1
            continue
        result.append(GlobalVector(
            points=global_points, label=int(label), score=float(score),
            source_frames=('atlas_tile:{:06d}'.format(tile.tile_id),)))
    return result, dict(
        query_count=int(len(score_values)), score_min=float(score_values.min()),
        score_mean=float(score_values.mean()), score_max=float(score_values.max()),
        above_score_threshold=above_threshold,
        rejected_outside_unique_core=outside_core, retained=len(result))


def _scene_json(scene_token, features):
    return dict(scene_token=scene_token, features=[dict(
        label=feature.label, coordinates=feature.points.tolist(),
        confidence=feature.score, source_tiles=list(feature.source_frames),
        observation_count=feature.observation_count) for feature in features])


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
    head, options = model.pts_bbox_head, cfg.get('offline_feature_atlas', {})
    scene_tokens = args.scene_tokens or sorted(
        item for item in os.listdir(args.atlas_root)
        if osp.isdir(osp.join(args.atlas_root, item)))
    if not scene_tokens:
        raise ValueError('No atlas scene directories selected.')
    os.makedirs(args.out_dir, exist_ok=True)
    for scene_token in scene_tokens:
        atlas = SceneFeatureAtlas(args.atlas_root, scene_token)
        manifest, layout, feature, _weight, valid_mask, _count = atlas.load()
        if layout.channels != head.embed_dims or not np.allclose(manifest['pc_range'], head.pc_range):
            raise ValueError('Atlas contract does not match loaded decoder.')
        halo_m = options.get('tile_halo_m', 6.0)
        tiles, core_size = plan_non_overlapping_atlas_tiles(layout, head.pc_range, halo_m)
        observations, diagnostics = [], []
        for tile in tiles:
            tile_feature, tile_mask, core_coverage, context_coverage, halo_cells = sample_atlas_tile(
                feature, valid_mask, layout, tile, head.pc_range,
                (head.bev_h, head.bev_w), halo_m=halo_m)
            record = dict(tile_id=tile.tile_id, center_xy=tile.center_xy.tolist(),
                          core_size_m=core_size.tolist(), core_coverage=core_coverage,
                          context_coverage=context_coverage, halo_cells=halo_cells)
            if core_coverage < options.get('core_coverage_threshold', 0.30):
                record['status'] = 'skipped_low_core_coverage'
                diagnostics.append(record)
                continue
            bev_embed = torch.as_tensor(tile_feature.reshape(1, -1, layout.channels),
                                        dtype=torch.float32, device=args.device)
            outputs = model.offline_decode_bev(
                bev_embed, [dict(can_bus=np.zeros(18, dtype=np.float32), prev_bev_exists=False)])
            vectors, prediction = _vectors_owned_by_core(
                outputs, tile, head.pc_range, core_size,
                options.get('output_score_threshold', 0.05))
            observations.extend(vectors)
            record.update(status='decoded', atlas_tile_valid_ratio=float(tile_mask.mean()),
                          prediction=prediction)
            diagnostics.append(record)
        fusion_diagnostics = {}
        features = _fusion_from_config(cfg).fuse(observations, diagnostics=fusion_diagnostics)
        with open(osp.join(args.out_dir, '{}.json'.format(scene_token)), 'w', encoding='utf-8') as output_file:
            json.dump(_scene_json(scene_token, features), output_file, ensure_ascii=False, indent=2)
        with open(osp.join(args.out_dir, '{}_atlas_tile_diagnostics.json'.format(scene_token)), 'w', encoding='utf-8') as output_file:
            json.dump(dict(tiles=diagnostics, fusion=fusion_diagnostics), output_file,
                      ensure_ascii=False, indent=2)
        if args.visualize:
            save_scene_visualization(scene_token, features, osp.join(args.out_dir, '{}.png'.format(scene_token)))
        print('Wrote {} fused atlas-core vectors for {}'.format(len(features), scene_token))


if __name__ == '__main__':
    main()
