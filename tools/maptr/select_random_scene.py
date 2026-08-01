#!/usr/bin/env python3
"""Print one reproducibly selected NuScenes scene token from temporal infos."""

import argparse
import pickle
import random
from collections import defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description='Select one random complete NuScenes scene from a temporal info pickle.')
    parser.add_argument(
        'ann_file',
        help='Temporal NuScenes info pickle, e.g. data/nuscenes/nuscenes_infos_temporal_val.pkl')
    parser.add_argument(
        '--seed', type=int, default=0,
        help='Random seed; defaults to 0 so the selected scene is reproducible.')
    parser.add_argument(
        '--min-frames', type=int, default=2,
        help='Only select scenes containing at least this many frames; defaults to 2.')
    return parser.parse_args()


def load_infos(path):
    with path.open('rb') as input_file:
        data = pickle.load(input_file)
    if isinstance(data, dict) and 'infos' in data:
        data = data['infos']
    if not isinstance(data, list):
        raise TypeError('Expected an info list or a dict containing an infos list.')
    return data


def main():
    args = parse_args()
    if args.min_frames < 1:
        raise ValueError('--min-frames must be positive.')

    ann_file = Path(args.ann_file)
    infos = load_infos(ann_file)
    scenes = defaultdict(list)
    for info in infos:
        scene_token = info.get('scene_token')
        if scene_token is None:
            raise KeyError('An info entry is missing scene_token.')
        scenes[scene_token].append(info)

    candidates = []
    for scene_token, frames in scenes.items():
        if len(frames) >= args.min_frames:
            candidates.append((scene_token, len(frames)))
    candidates.sort(key=lambda item: item[0])
    if not candidates:
        raise ValueError(
            'No scene has at least {} frames in {}.'.format(
                args.min_frames, ann_file))

    scene_token, frame_count = random.Random(args.seed).choice(candidates)
    print(scene_token)
    print('frames={}'.format(frame_count))
    print('seed={}'.format(args.seed))
    print('ann_file={}'.format(ann_file))


if __name__ == '__main__':
    main()
