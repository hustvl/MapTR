#!/usr/bin/env python3
"""Build one continuous global MapTR BEV feature atlas from frame cache."""
import argparse
import os

from mmcv import Config, DictAction

from projects.mmdet3d_plugin.maptr.offline.feature_atlas import (
    SceneFeatureAtlas, build_global_feature_atlas)
from projects.mmdet3d_plugin.maptr.offline.feature_cache import SceneFeatureCache


def parse_args():
    parser = argparse.ArgumentParser(description='Fuse cached frame BEVs once into a global feature atlas.')
    parser.add_argument('config')
    parser.add_argument('cache_root')
    parser.add_argument('atlas_root')
    parser.add_argument('--scene-token', action='append', dest='scene_tokens')
    parser.add_argument('--frame-idx', type=int,
                        help='Build an atlas from exactly one cached frame for tile-cut baselines.')
    parser.add_argument('--resolution', type=float, default=None)
    parser.add_argument('--margin-m', type=float, default=None)
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    options = cfg.get('offline_feature_atlas', {})
    scene_tokens = args.scene_tokens
    if not scene_tokens:
        scene_tokens = sorted(name for name in os.listdir(args.cache_root)
                              if os.path.isdir(os.path.join(args.cache_root, name)))
    if not scene_tokens:
        raise ValueError('No scene cache directories found.')
    for scene_token in scene_tokens:
        cache = SceneFeatureCache(args.cache_root, scene_token)
        manifest = cache.load_manifest()
        if not manifest.get('complete'):
            raise RuntimeError('Frame cache is incomplete: {}'.format(scene_token))
        frame_indices = manifest['completed_frame_indices']
        if args.frame_idx is not None:
            if args.frame_idx not in frame_indices:
                raise ValueError('Frame {} is not present in cache {}.'.format(
                    args.frame_idx, scene_token))
            frame_indices = [args.frame_idx]
        cached = [cache.read_frame(index, manifest) for index in frame_indices]
        resolution = args.resolution or options.get('resolution_m', 0.3)
        margin = args.margin_m if args.margin_m is not None else options.get('margin_m', 6.0)
        layout, feature, weight, valid, count = build_global_feature_atlas(
            cached, manifest['pc_range'], resolution=resolution, margin_m=margin,
            center_weight_floor=options.get('center_weight_floor', 0.1),
            center_weight_power=options.get('center_weight_power', 2.0))
        atlas = SceneFeatureAtlas(args.atlas_root, scene_token)
        atlas.write(layout, feature, weight, valid, count, manifest['pc_range'], manifest,
                    storage_dtype=options.get('storage_dtype', 'float16'))
        print('Wrote atlas {} from frame indices {}: {}x{} cells, {:.1f}% valid'.format(
            scene_token, frame_indices, layout.height, layout.width, 100.0 * valid.mean()))


if __name__ == '__main__':
    main()
