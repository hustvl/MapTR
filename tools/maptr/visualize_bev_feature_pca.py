#!/usr/bin/env python3
"""Render shared-PCA RGB visualizations for one cached BEV and one scene atlas.

The PCA basis is fitted on the union of valid single-frame and atlas feature
cells, so the two RGB panels use the same feature-space coordinate system.

Example:
  /home2/lie/anaconda3/envs/maptr/bin/python \
    tools/maptr/visualize_bev_feature_pca.py \
    work_dirs/scene_bev_cache \
    work_dirs/scene_feature_atlas \
    0ac05652a4c44374998be876ba5cd6fd \
    --frame-idx 0 \
    --output work_dirs/feature_debug/frame0_vs_scene_pca.png
"""

import argparse
import os
import os.path as osp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description='Visualize one cached BEV and one global feature atlas with shared PCA RGB.')
    parser.add_argument('cache_root', help='Root containing per-scene frame feature caches.')
    parser.add_argument('atlas_root', help='Root containing per-scene global feature atlases.')
    parser.add_argument('scene_token')
    parser.add_argument('--frame-idx', type=int, default=0)
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-pca-samples', type=int, default=100000,
                        help='Maximum valid cells sampled before fitting shared PCA.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dpi', type=int, default=180)
    return parser.parse_args()


def read_cached_frame(cache_root, scene_token, frame_idx):
    path = osp.join(cache_root, scene_token, 'frames', '{:06d}.npz'.format(frame_idx))
    if not osp.isfile(path):
        raise FileNotFoundError('Cached frame does not exist: {}'.format(path))
    with np.load(path, allow_pickle=False) as archive:
        return (archive['bev_embed'].astype(np.float32),
                archive['valid_mask'].astype(bool),
                archive['pc_range'].astype(np.float32))


def read_atlas(atlas_root, scene_token):
    path = osp.join(atlas_root, scene_token, 'atlas.npz')
    if not osp.isfile(path):
        raise FileNotFoundError('Atlas does not exist: {}'.format(path))
    with np.load(path, allow_pickle=False) as archive:
        return (archive['feature'].astype(np.float32),
                archive['valid_mask'].astype(bool),
                archive['weight_sum'].astype(np.float32),
                archive['observation_count'].astype(np.uint16),
                archive['origin_xy'].astype(np.float64),
                float(archive['resolution']))


def sample_rows(feature, mask, limit, rng):
    rows = feature[mask]
    if len(rows) == 0:
        raise ValueError('Feature map has no valid cells.')
    if len(rows) > limit:
        rows = rows[rng.choice(len(rows), size=limit, replace=False)]
    return rows


def fit_pca(features):
    mean = features.mean(axis=0, keepdims=True)
    _, singular_values, right_vectors = np.linalg.svd(features - mean, full_matrices=False)
    components = right_vectors[:3]
    variance = singular_values ** 2
    explained = variance[:3] / max(variance.sum(), 1e-12)
    return mean, components, explained


def project_rgb(feature, mask, mean, components, lower, upper):
    projected = (feature.reshape(-1, feature.shape[-1]) - mean) @ components.T
    rgb = (projected - lower) / np.maximum(upper - lower, 1e-6)
    rgb = np.clip(rgb, 0.0, 1.0).reshape(feature.shape[0], feature.shape[1], 3)
    rgb[~mask] = 0.0
    return rgb


def robust_limits(feature_sets, mean, components):
    projected = np.concatenate([
        (feature[mask] - mean) @ components.T for feature, mask in feature_sets], axis=0)
    return np.percentile(projected, 1.0, axis=0), np.percentile(projected, 99.0, axis=0)


def main():
    args = parse_args()
    if args.max_pca_samples < 3:
        raise ValueError('max-pca-samples must be at least 3.')
    frame_feature, frame_mask, pc_range = read_cached_frame(
        args.cache_root, args.scene_token, args.frame_idx)
    atlas_feature, atlas_mask, weight_sum, observation_count, atlas_origin, resolution = read_atlas(
        args.atlas_root, args.scene_token)
    if frame_feature.shape[-1] != atlas_feature.shape[-1]:
        raise ValueError('Cached frame and atlas channel counts differ.')

    rng = np.random.default_rng(args.seed)
    fit_samples = np.concatenate([
        sample_rows(frame_feature, frame_mask, args.max_pca_samples // 2, rng),
        sample_rows(atlas_feature, atlas_mask, args.max_pca_samples // 2, rng),
    ], axis=0)
    mean, components, explained = fit_pca(fit_samples)
    lower, upper = robust_limits(
        [(frame_feature, frame_mask), (atlas_feature, atlas_mask)], mean, components)
    frame_rgb = project_rgb(frame_feature, frame_mask, mean, components, lower, upper)
    atlas_rgb = project_rgb(atlas_feature, atlas_mask, mean, components, lower, upper)

    frame_norm = np.linalg.norm(frame_feature, axis=-1)
    atlas_norm = np.linalg.norm(atlas_feature, axis=-1)
    frame_norm[~frame_mask] = np.nan
    atlas_norm[~atlas_mask] = np.nan
    atlas_extent = [atlas_origin[0], atlas_origin[0] + atlas_feature.shape[1] * resolution,
                    atlas_origin[1], atlas_origin[1] + atlas_feature.shape[0] * resolution]

    figure, axes = plt.subplots(2, 3, figsize=(20, 13))
    axes[0, 0].imshow(frame_rgb, origin='lower')
    axes[0, 0].set_title('Cached frame {}: shared PCA RGB'.format(args.frame_idx))
    axes[0, 0].set_xlabel('BEV column')
    axes[0, 0].set_ylabel('BEV row')
    image = axes[0, 1].imshow(frame_norm, origin='lower', cmap='magma')
    axes[0, 1].set_title('Cached frame {}: feature L2 norm'.format(args.frame_idx))
    figure.colorbar(image, ax=axes[0, 1], fraction=0.046)
    axes[0, 2].imshow(frame_mask, origin='lower', cmap='gray', vmin=0, vmax=1)
    axes[0, 2].set_title('Cached frame {}: valid mask'.format(args.frame_idx))

    axes[1, 0].imshow(atlas_rgb, origin='lower', extent=atlas_extent, aspect='equal')
    axes[1, 0].set_title('Scene atlas: shared PCA RGB')
    axes[1, 0].set_xlabel('Global X (m)')
    axes[1, 0].set_ylabel('Global Y (m)')
    image = axes[1, 1].imshow(atlas_norm, origin='lower', extent=atlas_extent,
                              aspect='equal', cmap='magma')
    axes[1, 1].set_title('Scene atlas: feature L2 norm')
    axes[1, 1].set_xlabel('Global X (m)')
    axes[1, 1].set_ylabel('Global Y (m)')
    figure.colorbar(image, ax=axes[1, 1], fraction=0.046)
    image = axes[1, 2].imshow(observation_count, origin='lower', extent=atlas_extent,
                              aspect='equal', cmap='viridis')
    axes[1, 2].set_title('Scene atlas: source observation count')
    axes[1, 2].set_xlabel('Global X (m)')
    axes[1, 2].set_ylabel('Global Y (m)')
    figure.colorbar(image, ax=axes[1, 2], fraction=0.046)

    for axis in axes.flat:
        axis.grid(False)
    figure.suptitle(
        'Shared PCA: PC explained variance = {:.1%}, {:.1%}, {:.1%}; '
        'frame valid {:.1%}; atlas valid {:.1%}'.format(
            *explained, frame_mask.mean(), atlas_mask.mean()), fontsize=14)
    figure.tight_layout(rect=[0, 0, 1, 0.96])
    output_dir = osp.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    figure.savefig(args.output, dpi=args.dpi)
    plt.close(figure)
    print('Wrote shared-PCA frame/atlas visualization to {}'.format(args.output))


if __name__ == '__main__':
    main()
