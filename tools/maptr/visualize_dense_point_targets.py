#!/usr/bin/env python3
"""Render fixed-grid dense point ground truth for one nuScenes MapTR frame.

Example:
  bash -lc 'source /home2/lie/anaconda3/etc/profile.d/conda.sh && conda activate maptr && \
  python tools/maptr/visualize_dense_point_targets.py \
    projects/configs/maptr/maptr_tiny_r50_24e.py 0 \
    work_dirs/dense_point_gt/frame_000000.png --dataset train'
"""

import argparse
import importlib
import os
import os.path as osp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from mmcv import Config, DictAction
from mmdet3d.datasets import build_dataset
from pyquaternion import Quaternion

from projects.mmdet3d_plugin.datasets.map_utils.dense_graph_targets import (
    build_dense_point_targets,
)


COLORS = ('#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Visualize fixed-grid Detect-then-Connect point GT for one frame.')
    parser.add_argument('config', help='MapTR config with data.*.dense_point_target enabled.')
    parser.add_argument('index', type=int, help='Dataset-frame index to render.')
    parser.add_argument('output', help='Output PNG file.')
    parser.add_argument('--dataset', choices=('train', 'val', 'test'), default='train')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction,
                        help='Override configuration values using key=value pairs.')
    parser.add_argument('--tangent-stride', type=int, default=8,
                        help='Draw one visible unoriented tangent axis every N interpolated points.')
    parser.add_argument('--tangent-length-m', type=float, default=1.2,
                        help='Total metric length of every displayed tangent axis.')
    parser.add_argument('--dpi', type=int, default=180)
    return parser.parse_args()


def import_plugin(config_path, cfg):
    if not cfg.get('plugin', False):
        return
    plugin_dir = cfg.get('plugin_dir', osp.dirname(config_path))
    importlib.import_module(osp.normpath(plugin_dir).replace(os.sep, '.').strip('.'))


def make_dataset(cfg, split):
    dataset_cfg = cfg.data[split].copy()
    dataset_cfg.pop('samples_per_gpu', None)
    dataset_cfg.test_mode = True
    return build_dataset(dataset_cfg)


def get_frame_targets(dataset, index):
    if index < 0 or index >= len(dataset):
        raise IndexError('index {} is outside dataset length {}.'.format(index, len(dataset)))
    if dataset.dense_point_target_spec is None:
        raise ValueError('dense_point_target.enabled must be True in the selected config.')
    info = dataset.get_data_info(index)
    lidar2ego = np.eye(4, dtype=np.float64)
    lidar2ego[:3, :3] = Quaternion(info['lidar2ego_rotation']).rotation_matrix
    lidar2ego[:3, 3] = info['lidar2ego_translation']
    ego2global = np.eye(4, dtype=np.float64)
    ego2global[:3, :3] = Quaternion(info['ego2global_rotation']).rotation_matrix
    ego2global[:3, 3] = info['ego2global_translation']
    lidar2global = ego2global @ lidar2ego
    anns = dataset.vector_map.gen_vectorized_samples(
        info['map_location'], lidar2global[:3, 3].tolist(),
        list(Quaternion(matrix=lidar2global).q))
    instances = anns['gt_vecs_pts_loc'].instance_list
    return info, anns, build_dense_point_targets(
        instances, anns['gt_vecs_label'], dataset.dense_point_target_spec)


def plot_lines_and_points(axis, instances, labels, targets, title, tangent_stride,
                          tangent_length_m):
    labels = np.asarray(labels, dtype=np.int64)
    drawn = set()
    for line, label in zip(instances, labels):
        points = np.asarray(line.coords, dtype=np.float64)
        if len(points) < 2:
            continue
        color = COLORS[int(label) % len(COLORS)]
        axis.plot(points[:, 0], points[:, 1], color=color, linewidth=1.1,
                  alpha=0.65, label='class {}'.format(label) if label not in drawn else None)
        drawn.add(label)
    points = targets['points']
    if len(points):
        for label in np.unique(points[:, 2].astype(np.int64)):
            subset = points[points[:, 2].astype(np.int64) == label]
            axis.scatter(subset[:, 0], subset[:, 1], s=7,
                         color=COLORS[int(label) % len(COLORS)], alpha=0.95)
        stride = max(1, tangent_stride)
        arrows = points[::stride]
        arrows = arrows[arrows[:, 5] > 0.5]
        if len(arrows):
            # A tangent is an axis, not a directed lane-flow vector.  Render a
            # clearly visible line centered at the point plus arrowheads at
            # both ends so the plot cannot be interpreted as directed GT.
            half_length = tangent_length_m * 0.5
            dx, dy = arrows[:, 3] * half_length, arrows[:, 4] * half_length
            axis.quiver(
                arrows[:, 0], arrows[:, 1], dx, dy, angles='xy',
                scale_units='xy', scale=1, pivot='mid', color='#111111',
                width=0.0045, headwidth=4.8, headlength=5.8,
                headaxislength=4.8, alpha=0.95, zorder=5,
                label='unoriented tangent axis')
            axis.quiver(
                arrows[:, 0], arrows[:, 1], -dx, -dy, angles='xy',
                scale_units='xy', scale=1, pivot='mid', color='#111111',
                width=0.0045, headwidth=4.8, headlength=5.8,
                headaxislength=4.8, alpha=0.95, zorder=5)
    axis.set_title(title)
    axis.set_xlabel('Ego X (m)')
    axis.set_ylabel('Ego Y (m)')
    axis.set_aspect('equal', adjustable='box')
    axis.grid(True, linewidth=0.3, alpha=0.45)
    if drawn:
        axis.legend(loc='upper right', fontsize=8)


def render(info, anns, targets, spec, output_path, tangent_stride,
           tangent_length_m, dpi):
    figure, axes = plt.subplots(2, 2, figsize=(15, 13), constrained_layout=True)
    plot_lines_and_points(
        axes[0, 0], anns['gt_vecs_pts_loc'].instance_list, anns['gt_vecs_label'],
        targets, 'Original polylines, points, and double-headed tangent axes',
        tangent_stride, tangent_length_m)

    heatmap = targets['heatmap'].max(axis=0)
    extent = (spec.xmin, spec.xmax, spec.ymin, spec.ymax)
    image = axes[0, 1].imshow(heatmap, origin='lower', extent=extent,
                               interpolation='nearest', cmap='magma', vmin=0, vmax=1)
    axes[0, 1].set_title('Fixed-grid heatmap (max across classes)')
    axes[0, 1].set_xlabel('Ego X (m)')
    axes[0, 1].set_ylabel('Ego Y (m)')
    figure.colorbar(image, ax=axes[0, 1], fraction=0.046, pad=0.04)

    occupancy = targets['cell_occupancy']
    image = axes[1, 0].imshow(occupancy, origin='lower', extent=extent,
                               interpolation='nearest', cmap='viridis')
    axes[1, 0].set_title('Per-cell GT point occupancy (values > 1 are collisions)')
    axes[1, 0].set_xlabel('Ego X (m)')
    axes[1, 0].set_ylabel('Ego Y (m)')
    figure.colorbar(image, ax=axes[1, 0], fraction=0.046, pad=0.04)

    collision = targets['collision_mask']
    axes[1, 1].imshow(collision, origin='lower', extent=extent,
                      interpolation='nearest', cmap='Reds', vmin=0, vmax=1)
    points = targets['points']
    if len(points):
        axes[1, 1].scatter(points[:, 0], points[:, 1], s=5, c='black', alpha=0.25)
    axes[1, 1].set_title('Collision mask with interpolated points')
    axes[1, 1].set_xlabel('Ego X (m)')
    axes[1, 1].set_ylabel('Ego Y (m)')

    stats = targets['stats']
    figure.suptitle(
        'Dense point GT | sample={} | location={} | points={} | regression cells={} | '
        'collision cells={} | dropped={}'.format(
            info['sample_idx'], info['map_location'], stats['sampled_points'],
            stats['regression_cells'], stats['collision_cells'],
            stats['dropped_out_of_range']), fontsize=13)
    os.makedirs(osp.dirname(osp.abspath(output_path)), exist_ok=True)
    figure.savefig(output_path, dpi=dpi)
    plt.close(figure)


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    import_plugin(args.config, cfg)
    dataset = make_dataset(cfg, args.dataset)
    info, anns, targets = get_frame_targets(dataset, args.index)
    render(info, anns, targets, dataset.dense_point_target_spec, args.output,
           args.tangent_stride, args.tangent_length_m, args.dpi)
    print('Wrote {}'.format(args.output))
    print('Dense-point statistics: {}'.format(targets['stats']))


if __name__ == '__main__':
    main()
