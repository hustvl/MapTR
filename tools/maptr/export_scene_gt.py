#!/usr/bin/env python3
"""Export NuScenes vector-map ground truth for one scene in global XY."""

import argparse
import importlib
import json
import os
import os.path as osp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from mmcv import Config, DictAction
from mmdet3d.datasets import build_dataset
from pyquaternion import Quaternion

from projects.mmdet3d_plugin.maptr.offline.geometry import ego_points_to_global


LABEL_NAMES = {0: 'divider', 1: 'ped_crossing', 2: 'boundary'}
LABEL_COLORS = {0: '#1f77b4', 1: '#ff7f0e', 2: '#2ca02c'}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Export one NuScenes scene of vector-map GT in global XY.')
    parser.add_argument('config', help='MapTR configuration file path.')
    parser.add_argument('scene_token', help='NuScenes scene token to export.')
    parser.add_argument('out_dir', help='Output directory for JSON and PNG.')
    parser.add_argument(
        '--dataset', choices=('train', 'val', 'test'), default='val',
        help='Dataset split configured in the MapTR config; defaults to val.')
    parser.add_argument(
        '--cfg-options', nargs='+', action=DictAction,
        help='Override configuration values using key=value pairs.')
    return parser.parse_args()


def import_plugin(config_path, cfg):
    if not cfg.get('plugin', False):
        return
    plugin_dir = cfg.get('plugin_dir', osp.dirname(config_path))
    module_path = osp.normpath(plugin_dir).replace(os.sep, '.').strip('.')
    importlib.import_module(module_path)


def make_dataset(cfg, split):
    dataset_cfg = cfg.data[split].copy()
    # ``samples_per_gpu`` is a dataloader option that some evaluation configs
    # keep inside the dataset dict.  It is not accepted by the dataset class.
    dataset_cfg.pop('samples_per_gpu', None)
    dataset_cfg.test_mode = True
    return build_dataset(dataset_cfg)


def global_gt_vectors(dataset, scene_token):
    """Return raw per-frame GT observations in the global LiDAR-map frame."""
    frames = dataset.get_scene_frames(scene_token)
    if not frames:
        raise ValueError('Scene token {} is absent from the selected split.'.format(scene_token))

    observations = []
    for frame in frames:
        info = dataset.get_data_info(frame['dataset_index'])
        lidar2global = np.asarray(frame['lidar2global'], dtype=np.float64)
        anns = dataset.vector_map.gen_vectorized_samples(
            info['map_location'], lidar2global[:3, 3].tolist(),
            list(Quaternion(matrix=lidar2global).q))
        instances = anns['gt_vecs_pts_loc'].instance_list
        labels = anns['gt_vecs_label']
        global_ids = anns['gt_vecs_global_id']
        if not (len(instances) == len(labels) == len(global_ids)):
            raise RuntimeError(
                'GT contract mismatch for frame {}: instances={}, labels={}, ids={}.'.format(
                    frame['sample_idx'], len(instances), len(labels), len(global_ids)))
        for instance, label, global_id in zip(instances, labels, global_ids):
            local_points = np.asarray(instance.coords, dtype=np.float64)
            if local_points.ndim != 2 or local_points.shape[0] < 2 or local_points.shape[1] < 2:
                continue
            global_points = ego_points_to_global(local_points[:, :2], lidar2global)
            observations.append({
                'label': int(label),
                'label_name': LABEL_NAMES.get(int(label), 'class_{}'.format(label)),
                'coordinates': global_points.tolist(),
                'global_id': str(global_id),
                'source_frame': frame['sample_idx'],
                'frame_idx': int(frame['frame_idx']),
            })
    return frames, observations


def save_visualization(scene_token, observations, output_path):
    figure, axis = plt.subplots(figsize=(12, 12))
    drawn_labels = set()
    for observation in observations:
        points = np.asarray(observation['coordinates'], dtype=np.float64)
        if len(points) < 2:
            continue
        label = observation['label']
        axis.plot(
            points[:, 0], points[:, 1], linewidth=0.7, alpha=0.35,
            color=LABEL_COLORS.get(label, '#7f7f7f'),
            label=observation['label_name'] if label not in drawn_labels else None)
        drawn_labels.add(label)
    axis.set_aspect('equal', adjustable='box')
    axis.set_xlabel('Global X (m)')
    axis.set_ylabel('Global Y (m)')
    axis.set_title('NuScenes vector-map GT scene {}'.format(scene_token))
    axis.grid(True, linewidth=0.3, alpha=0.5)
    if drawn_labels:
        axis.legend(loc='best')
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    import_plugin(args.config, cfg)
    dataset = make_dataset(cfg, args.dataset)
    if not hasattr(dataset, 'get_scene_frames') or not hasattr(dataset, 'vector_map'):
        raise TypeError('The selected dataset must be CustomNuScenesLocalMapDataset.')

    frames, observations = global_gt_vectors(dataset, args.scene_token)
    os.makedirs(args.out_dir, exist_ok=True)
    json_path = osp.join(args.out_dir, '{}_gt.json'.format(args.scene_token))
    png_path = osp.join(args.out_dir, '{}_gt.png'.format(args.scene_token))
    payload = {
        'scene_token': args.scene_token,
        'coordinate_frame': 'global_xy',
        'dataset_split': args.dataset,
        'frame_count': len(frames),
        'observation_count': len(observations),
        'frames': [{
            'sample_idx': frame['sample_idx'],
            'frame_idx': int(frame['frame_idx']),
            'timestamp': int(frame['timestamp']),
        } for frame in frames],
        # These are intentionally raw frame observations, not fused features.
        # Repeated pieces across overlapping local map patches are useful for
        # checking that GT generation and LiDAR-to-global conversion agree.
        'observations': observations,
    }
    with open(json_path, 'w', encoding='utf-8') as output_file:
        json.dump(payload, output_file, ensure_ascii=False, indent=2)
    save_visualization(args.scene_token, observations, png_path)
    print('Wrote {} GT observations from {} frames to {}'.format(
        len(observations), len(frames), json_path))
    print('Wrote GT visualization to {}'.format(png_path))


if __name__ == '__main__':
    main()
