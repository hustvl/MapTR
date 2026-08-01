#!/usr/bin/env python3
"""Visualize DensePointHead checkpoint predictions against fixed-grid GT.

Example:
  bash -lc 'source /home2/lie/anaconda3/etc/profile.d/conda.sh && conda activate maptr && \
  python tools/maptr/visualize_dense_point_predictions.py \
    projects/configs/maptr/maptr_dense_points_one_scene_overfit.py \
    work_dirs/dense_points_overfit_one_scene/epoch_100.pth 0 \
    work_dirs/dense_points_overfit_one_scene/vis/frame_000.png'
"""
import argparse
import importlib
import os
import os.path as osp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config, DictAction
from mmcv.parallel import scatter
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataset, build_dataloader
from mmdet3d.models import build_model


COLORS = ('#1f77b4', '#ff7f0e', '#2ca02c')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Render DensePointHead predictions with GT for one dataset frame.')
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('index', type=int)
    parser.add_argument('output')
    parser.add_argument('--threshold', type=float, default=0.30,
                        help='Minimum per-class heatmap probability for a local peak.')
    parser.add_argument('--topk-per-class', type=int, default=800)
    parser.add_argument('--tangent-stride', type=int, default=3)
    parser.add_argument('--tangent-length-m', type=float, default=1.0)
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    parser.add_argument('--dpi', type=int, default=180)
    return parser.parse_args()


def import_plugin(config_path, cfg):
    if cfg.get('plugin', False):
        module = cfg.get('plugin_dir', osp.dirname(config_path)).rstrip('/')
        importlib.import_module(module.replace('/', '.'))


def decode_peaks(heatmap, offset, tangent, validity, pc_range, threshold, topk):
    """Decode per-class 3x3 local maxima into continuous metric point states."""
    num_classes, height, width = heatmap.shape
    pooled = F.max_pool2d(heatmap.unsqueeze(0), 3, stride=1, padding=1)[0]
    points = []
    xmin, ymin, xmax, ymax = [float(value) for value in (pc_range[0], pc_range[1], pc_range[3], pc_range[4])]
    resolution_x = (xmax - xmin) / width
    resolution_y = (ymax - ymin) / height
    for class_id in range(num_classes):
        score_map = heatmap[class_id]
        mask = (score_map >= threshold) & (score_map == pooled[class_id])
        rows, cols = mask.nonzero(as_tuple=True)
        if len(rows) > topk:
            values = score_map[rows, cols]
            keep = values.topk(topk).indices
            rows, cols = rows[keep], cols[keep]
        for row, col in zip(rows.tolist(), cols.tolist()):
            score = float(score_map[row, col])
            x = xmin + (col + 0.5) * resolution_x + float(offset[0, row, col])
            y = ymin + (row + 0.5) * resolution_y + float(offset[1, row, col])
            direction = tangent[:, row, col]
            norm = float(torch.linalg.norm(direction))
            if norm > 1e-6:
                direction = (direction / norm).cpu().numpy()
            else:
                direction = np.zeros(2, dtype=np.float32)
            points.append((x, y, class_id, score, direction[0], direction[1],
                           float(validity[0, row, col])))
    return np.asarray(points, dtype=np.float32).reshape(-1, 7)


def draw_axes(axis, points, stride, length, alpha=0.9):
    if not len(points):
        return
    visible = points[::max(1, stride)]
    if visible.shape[1] >= 7:
        visible = visible[visible[:, 6] >= 0.3]
    if not len(visible):
        return
    half = length * 0.5
    dx, dy = visible[:, 4] * half, visible[:, 5] * half
    for sign in (1., -1.):
        axis.quiver(visible[:, 0], visible[:, 1], sign * dx, sign * dy,
                    angles='xy', scale_units='xy', scale=1, pivot='mid',
                    color='#111111', width=0.0035, headwidth=4.2,
                    headlength=5.0, headaxislength=4.2, alpha=alpha,
                    zorder=5)


def draw_gt(axis, dataset, index):
    info = dataset.get_data_info(index)
    anns = dataset.vector_map.gen_vectorized_samples(
        info['map_location'], info['lidar2ego_translation'], info['lidar2ego_rotation'])
    # The coordinates above are not map-frame coordinates.  GT used by the
    # training sample is already produced by vectormap_pipeline; caller plots
    # its sparse dense-graph points instead of regenerating lines here.
    return info, anns


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    import_plugin(args.config, cfg)
    dataset_cfg = cfg.data.train.copy()
    dataset_cfg.test_mode = False
    dataset = build_dataset(dataset_cfg)
    if args.index < 0 or args.index >= len(dataset):
        raise IndexError('index outside training dataset.')
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0,
                              dist=False, shuffle=False)
    # Dataset ordering is deterministic here; obtain only the requested sample.
    sample = dataset[args.index]
    from mmcv.parallel import collate
    data = collate([sample], samples_per_gpu=1)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=False)
    model = model.cuda().eval()
    data = scatter(data, [torch.cuda.current_device()])[0]
    with torch.no_grad():
        img = data['img']
        # MMCV's cpu-only collation preserves an outer per-GPU list.  For this
        # single-sample visualization, unwrap it once to obtain [meta_dict].
        img_metas = data['img_metas']
        metas = img_metas[0] if isinstance(img_metas, list) else img_metas
        # ``union2one`` stores temporal metadata as {queue_index: meta}; this
        # overfit config has one queue entry, so recover its sole meta dict.
        if isinstance(metas, dict) and 'can_bus' not in metas:
            metas = [metas[index] for index in sorted(metas)]
        elif isinstance(metas, dict):
            metas = [metas]
        image = img[:, -1] if img.ndim == 6 else img
        features = model.extract_feat(img=image, img_metas=metas)
        outputs = model.pts_bbox_head(features, None, metas, prev_bev=None)

    probability = outputs['heatmap_logits'][0].sigmoid().cpu()
    offset = outputs['offset'][0].cpu()
    tangent = outputs['tangent'][0].cpu()
    validity = outputs['tangent_validity_logits'][0].sigmoid().cpu()
    pc_range = cfg.point_cloud_range
    prediction = decode_peaks(probability, offset, tangent, validity, pc_range,
                              args.threshold, args.topk_per_class)
    # Sparse graph tables are CPU-only NumPy arrays after MMCV collation.
    gt_points = np.asarray(data['gt_dense_graph_points'][0])
    gt_labels = gt_points[:, 2].astype(np.int64) if len(gt_points) else np.zeros(0, dtype=np.int64)
    xmin, ymin, xmax, ymax = pc_range[0], pc_range[1], pc_range[3], pc_range[4]
    extent = (xmin, xmax, ymin, ymax)

    figure, axes = plt.subplots(2, 2, figsize=(15, 13), constrained_layout=True)
    for label in np.unique(gt_labels):
        group = gt_points[gt_labels == label]
        axes[0, 0].scatter(group[:, 0], group[:, 1], s=9, color=COLORS[label % len(COLORS)],
                           label='GT class {}'.format(label), alpha=0.85)
    if len(gt_points):
        gt_axis = np.concatenate([gt_points[:, :2], gt_points[:, 3:6]], axis=1)
        gt_axis = np.concatenate([gt_axis, np.ones((len(gt_axis), 1))], axis=1)
        draw_axes(axes[0, 0], gt_axis, args.tangent_stride, args.tangent_length_m)
    axes[0, 0].set_title('GT interpolated points and unoriented tangent axes')

    if len(prediction):
        for label in range(probability.shape[0]):
            group = prediction[prediction[:, 2] == label]
            if len(group):
                axes[0, 1].scatter(group[:, 0], group[:, 1], s=10 + 40 * group[:, 3],
                                   color=COLORS[label % len(COLORS)], alpha=0.85,
                                   label='Pred class {}'.format(label))
        draw_axes(axes[0, 1], prediction, args.tangent_stride, args.tangent_length_m)
    axes[0, 1].set_title('Decoded local peaks: score ≥ {:.2f} (n={})'.format(args.threshold, len(prediction)))

    gt_heatmap = data['gt_dense_point_heatmap'].detach().cpu().numpy()[0].max(axis=0)
    image = axes[1, 0].imshow(gt_heatmap, origin='lower', extent=extent, cmap='magma', vmin=0, vmax=1)
    axes[1, 0].set_title('GT heatmap (max across classes)')
    figure.colorbar(image, ax=axes[1, 0], fraction=0.046, pad=0.04)
    pred_heatmap = probability.numpy().max(axis=0)
    image = axes[1, 1].imshow(pred_heatmap, origin='lower', extent=extent, cmap='magma', vmin=0, vmax=1)
    axes[1, 1].set_title('Predicted heatmap (max across classes)')
    figure.colorbar(image, ax=axes[1, 1], fraction=0.046, pad=0.04)

    for axis in axes.flat:
        axis.set_xlabel('Ego X (m)')
        axis.set_ylabel('Ego Y (m)')
        axis.set_aspect('equal', adjustable='box')
        axis.grid(True, linewidth=0.3, alpha=0.4)
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(loc='best', fontsize=8)
    os.makedirs(osp.dirname(osp.abspath(args.output)), exist_ok=True)
    figure.suptitle('DensePointHead prediction | checkpoint={} | frame={} | peaks={}'.format(
        osp.basename(args.checkpoint), args.index, len(prediction)), fontsize=14)
    figure.savefig(args.output, dpi=args.dpi)
    plt.close(figure)
    print('Wrote {}'.format(args.output))
    print('Decoded peaks by class:', {class_id: int((prediction[:, 2] == class_id).sum())
                                      for class_id in range(probability.shape[0])} if len(prediction) else {})


if __name__ == '__main__':
    main()
