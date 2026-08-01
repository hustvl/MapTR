#!/usr/bin/env python3
"""Compare two MapTR offline scene JSON artifacts deterministically."""

import argparse
import json
import math
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compare two offline MapTR scene JSON files with a fixed absolute tolerance.')
    parser.add_argument('first', type=Path, help='First scene JSON artifact.')
    parser.add_argument('second', type=Path, help='Second scene JSON artifact.')
    parser.add_argument(
        '--atol', type=float, default=1e-6,
        help='Absolute tolerance for confidence and XY coordinates; defaults to 1e-6.')
    return parser.parse_args()


def fail(message):
    raise AssertionError(message)


def compare_float(left, right, description, atol):
    if not (math.isfinite(left) and math.isfinite(right)):
        fail('{} contains a non-finite value: {} vs {}'.format(description, left, right))
    if not math.isclose(left, right, rel_tol=0.0, abs_tol=atol):
        fail('{} differs: {} vs {} (atol={})'.format(description, left, right, atol))


def main():
    args = parse_args()
    if args.atol < 0:
        raise ValueError('--atol must be non-negative.')
    with args.first.open(encoding='utf-8') as input_file:
        first = json.load(input_file)
    with args.second.open(encoding='utf-8') as input_file:
        second = json.load(input_file)

    if first.get('scene_token') != second.get('scene_token'):
        fail('scene_token differs: {} vs {}'.format(
            first.get('scene_token'), second.get('scene_token')))
    first_features = first.get('features')
    second_features = second.get('features')
    if not isinstance(first_features, list) or not isinstance(second_features, list):
        fail('both artifacts must contain a features list.')
    if len(first_features) != len(second_features):
        fail('feature count differs: {} vs {}'.format(
            len(first_features), len(second_features)))

    for feature_index, (left, right) in enumerate(zip(first_features, second_features)):
        for key in ('label', 'source_frames', 'observation_count'):
            if left.get(key) != right.get(key):
                fail('feature {} {} differs: {} vs {}'.format(
                    feature_index, key, left.get(key), right.get(key)))
        compare_float(
            left.get('confidence'), right.get('confidence'),
            'feature {} confidence'.format(feature_index), args.atol)
        left_points = left.get('coordinates')
        right_points = right.get('coordinates')
        if not isinstance(left_points, list) or not isinstance(right_points, list):
            fail('feature {} coordinates must be lists.'.format(feature_index))
        if len(left_points) != len(right_points):
            fail('feature {} coordinate count differs: {} vs {}'.format(
                feature_index, len(left_points), len(right_points)))
        for point_index, (left_xy, right_xy) in enumerate(zip(left_points, right_points)):
            if len(left_xy) != 2 or len(right_xy) != 2:
                fail('feature {} point {} is not XY.'.format(feature_index, point_index))
            compare_float(
                left_xy[0], right_xy[0],
                'feature {} point {} x'.format(feature_index, point_index), args.atol)
            compare_float(
                left_xy[1], right_xy[1],
                'feature {} point {} y'.format(feature_index, point_index), args.atol)

    print('PASS scene_token={} features={} atol={}'.format(
        first['scene_token'], len(first_features), args.atol))


if __name__ == '__main__':
    main()
