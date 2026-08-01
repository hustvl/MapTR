#!/usr/bin/env python3
"""Visualize original nuScenes map polyline records, node order, and stable IDs.

This script reads the map expansion JSON directly instead of relying on MapTR's
patch GT pipeline.  It therefore shows the original relation:

    road_divider/lane_divider record token
        -> line_token -> ordered line.node_tokens -> global XY nodes

Example:
  /home2/lie/anaconda3/envs/maptr/bin/python \
    tools/maptr/visualize_nuscenes_map_lines.py \
    data/nuscenes/v1.0-trainval \
    --location boston-seaport \
    --output work_dirs/map_debug/boston_dividers.png \
    --show-nodes --show-direction --label-token-prefix 8
"""

import argparse
import json
import os
import os.path as osp

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


LAYER_COLORS = {
    'road_divider': '#e41a1c',
    'lane_divider': '#377eb8',
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Render original nuScenes divider records with line/node IDs.')
    parser.add_argument('nusc_root', help='nuScenes root containing maps/expansion.')
    parser.add_argument('--location', required=True,
                        help='Map location, e.g. boston-seaport.')
    parser.add_argument('--output', required=True, help='Output PNG path.')
    parser.add_argument('--layers', nargs='+', default=['road_divider', 'lane_divider'],
                        choices=sorted(LAYER_COLORS),
                        help='Divider layers to render.')
    parser.add_argument('--record-token', action='append', default=[],
                        help='Only render record token(s); unique prefixes are accepted.')
    parser.add_argument('--line-token', action='append', default=[],
                        help='Only render line token(s); unique prefixes are accepted.')
    parser.add_argument('--bbox', nargs=4, type=float, metavar=('XMIN', 'YMIN', 'XMAX', 'YMAX'),
                        help='Restrict rendering to global XY bounding box.')
    parser.add_argument('--show-nodes', action='store_true',
                        help='Draw original node positions.')
    parser.add_argument('--show-node-order', action='store_true',
                        help='Annotate each original node index. Implies --show-nodes.')
    parser.add_argument('--show-direction', action='store_true',
                        help='Draw an arrow from the first node toward the second node.')
    parser.add_argument('--label-token-prefix', type=int, default=0,
                        help='Label token prefixes; 0 disables labels.')
    parser.add_argument('--max-token-labels', type=int, default=30,
                        help='Maximum token labels in one figure; use 0 for no limit.')
    parser.add_argument('--label-min-distance-m', type=float, default=15.0,
                        help='Minimum global XY separation between token labels.')
    parser.add_argument('--node-order-stride', type=int, default=1,
                        help='Annotate every Nth node when --show-node-order is enabled.')
    parser.add_argument('--dpi', type=int, default=180)
    return parser.parse_args()


def load_expansion(root, location):
    path = osp.join(root, 'maps', 'expansion', '{}.json'.format(location))
    if not osp.isfile(path):
        raise FileNotFoundError('Map expansion JSON does not exist: {}'.format(path))
    with open(path, 'r', encoding='utf-8') as input_file:
        return json.load(input_file), path


def resolve_tokens(requested, available, kind):
    if not requested:
        return set(available)
    resolved = set()
    for prefix in requested:
        matches = [token for token in available if token.startswith(prefix)]
        if len(matches) == 0:
            raise ValueError('No {} token begins with {}.'.format(kind, prefix))
        if len(matches) > 1:
            raise ValueError('Ambiguous {} token prefix {}: {}'.format(
                kind, prefix, ', '.join(matches[:10])))
        resolved.add(matches[0])
    return resolved


def intersects_bbox(points, bbox):
    if bbox is None:
        return True
    xmin, ymin, xmax, ymax = bbox
    point_min, point_max = points.min(axis=0), points.max(axis=0)
    return not (point_max[0] < xmin or point_min[0] > xmax or
                point_max[1] < ymin or point_min[1] > ymax)


def main():
    args = parse_args()
    payload, source_path = load_expansion(args.nusc_root, args.location)
    line_by_token = {item['token']: item for item in payload['line']}
    node_by_token = {item['token']: item for item in payload['node']}
    all_record_tokens = [item['token'] for layer in args.layers for item in payload[layer]]
    selected_records = resolve_tokens(args.record_token, all_record_tokens, 'record')
    selected_lines = resolve_tokens(args.line_token, line_by_token, 'line')
    if args.show_node_order:
        args.show_nodes = True
    if args.max_token_labels < 0 or args.label_min_distance_m < 0:
        raise ValueError('Token-label limits and spacing must be non-negative.')
    if args.node_order_stride < 1:
        raise ValueError('node-order-stride must be at least 1.')

    records = []
    missing = []
    for layer in args.layers:
        for record in payload[layer]:
            if record['token'] not in selected_records:
                continue
            line_token = record['line_token']
            if line_token not in selected_lines:
                continue
            line = line_by_token.get(line_token)
            if line is None:
                missing.append(('line', line_token))
                continue
            try:
                points = np.asarray(
                    [[node_by_token[token]['x'], node_by_token[token]['y']]
                     for token in line['node_tokens']], dtype=np.float64)
            except KeyError as error:
                missing.append(('node', str(error)))
                continue
            if len(points) < 2 or not intersects_bbox(points, args.bbox):
                continue
            records.append((layer, record, line, points))

    if not records:
        raise ValueError('No polyline records matched the requested filters.')

    all_points = np.concatenate([item[3] for item in records], axis=0)
    if args.bbox is None:
        lower, upper = all_points.min(axis=0), all_points.max(axis=0)
        margin = max(float(np.max(upper - lower)) * 0.03, 2.0)
        bbox = [lower[0] - margin, lower[1] - margin, upper[0] + margin, upper[1] + margin]
    else:
        bbox = args.bbox

    figure, axis = plt.subplots(figsize=(14, 12))
    plotted_layers = set()
    label_positions = []
    label_count = 0
    for layer, record, line, points in records:
        color = LAYER_COLORS[layer]
        axis.plot(points[:, 0], points[:, 1], color=color, linewidth=1.4,
                  alpha=0.9, label=layer if layer not in plotted_layers else None)
        plotted_layers.add(layer)
        if args.show_nodes:
            axis.scatter(points[:, 0], points[:, 1], color=color, s=9, zorder=3)
        if args.show_node_order:
            for index in range(0, len(points), args.node_order_stride):
                point = points[index]
                axis.annotate(str(index), point, xytext=(2, 2), textcoords='offset points',
                              color=color, fontsize=5)
        if args.show_direction and len(points) >= 2:
            delta = points[1] - points[0]
            axis.arrow(points[0, 0], points[0, 1], delta[0], delta[1],
                       color=color, width=0.0, head_width=max(0.3, np.linalg.norm(delta) * 0.12),
                       length_includes_head=True, zorder=4)
        if args.label_token_prefix > 0:
            midpoint = points[len(points) // 2]
            below_limit = args.max_token_labels == 0 or label_count < args.max_token_labels
            far_enough = not label_positions or min(
                np.linalg.norm(midpoint - previous) for previous in label_positions
            ) >= args.label_min_distance_m
            if below_limit and far_enough:
                label = 'rec:{}\nline:{}'.format(
                    record['token'][:args.label_token_prefix],
                    line['token'][:args.label_token_prefix])
                axis.annotate(label, midpoint, xytext=(3, 3), textcoords='offset points',
                              color=color, fontsize=5,
                              bbox=dict(boxstyle='round,pad=0.15', fc='white', ec=color, alpha=0.75))
                label_positions.append(midpoint)
                label_count += 1

    axis.set_xlim(bbox[0], bbox[2])
    axis.set_ylim(bbox[1], bbox[3])
    axis.set_aspect('equal', adjustable='box')
    axis.set_xlabel('nuScenes global X (m)')
    axis.set_ylabel('nuScenes global Y (m)')
    axis.set_title('{}: {} original divider records\n{}'.format(
        args.location, len(records), osp.basename(source_path)))
    axis.grid(True, linewidth=0.3, alpha=0.5)
    axis.legend(loc='best')
    figure.tight_layout()
    output_dir = osp.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    figure.savefig(args.output, dpi=args.dpi)
    plt.close(figure)

    print('Rendered {} original records to {}'.format(len(records), args.output))
    if args.label_token_prefix > 0:
        print('Placed {} token labels (limit {}, minimum spacing {:.1f}m).'.format(
            label_count, args.max_token_labels or 'unlimited', args.label_min_distance_m))
    if missing:
        print('Skipped {} missing geometry references.'.format(len(missing)))
    print('Each rendered line uses: record token -> line_token -> ordered node_tokens.')


if __name__ == '__main__':
    main()
