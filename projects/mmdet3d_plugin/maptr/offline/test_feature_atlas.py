"""Unit tests for one-shot global atlas fusion and non-overlapping cores."""

import unittest

import numpy as np

from projects.mmdet3d_plugin.maptr.offline.feature_atlas import (
    build_global_feature_atlas, plan_non_overlapping_atlas_tiles,
    sample_atlas_tile)
from projects.mmdet3d_plugin.maptr.offline.feature_cache import CachedBEVFrame


class FeatureAtlasTest(unittest.TestCase):

    def _frame(self, value, translation=(0.0, 0.0), frame_idx=0):
        pose = np.eye(4, dtype=np.float64)
        pose[:2, 3] = translation
        return CachedBEVFrame(
            bev_embed=np.full((4, 4, 2), value, dtype=np.float32),
            valid_mask=np.ones((4, 4), dtype=bool),
            ego2global=pose,
            frame_idx=frame_idx,
            timestamp=frame_idx,
            sample_idx='frame-{}'.format(frame_idx))

    def test_identical_frames_normalize_to_original_feature(self):
        layout, feature, weight, valid, count = build_global_feature_atlas(
            [self._frame(2.0), self._frame(2.0, frame_idx=1)],
            [-2, -2, -1, 2, 2, 1], resolution=1.0, margin_m=0.0)
        self.assertTrue(valid.any())
        self.assertTrue(np.allclose(feature[valid], 2.0, atol=1e-5))
        self.assertTrue(np.all(count[valid] >= 1))

    def test_atlas_slice_is_repeatable(self):
        layout, feature, _weight, valid, _count = build_global_feature_atlas(
            [self._frame(3.0)], [-2, -2, -1, 2, 2, 1], resolution=1.0, margin_m=0.0)
        tiles, _core = plan_non_overlapping_atlas_tiles(
            layout, [-2, -2, -1, 2, 2, 1], halo_m=1.0)
        first = sample_atlas_tile(feature, valid, layout, tiles[0], [-2, -2, -1, 2, 2, 1], (4, 4), halo_m=1.0)
        second = sample_atlas_tile(feature, valid, layout, tiles[0], [-2, -2, -1, 2, 2, 1], (4, 4), halo_m=1.0)
        self.assertTrue(np.array_equal(first[0], second[0]))
        self.assertTrue(np.array_equal(first[1], second[1]))

    def test_planned_core_rectangles_do_not_overlap(self):
        layout, _feature, _weight, _valid, _count = build_global_feature_atlas(
            [self._frame(1.0)], [-10, -10, -1, 10, 10, 1], resolution=1.0, margin_m=0.0)
        tiles, core = plan_non_overlapping_atlas_tiles(
            layout, [-10, -10, -1, 10, 10, 1], halo_m=2.0)
        for index, first in enumerate(tiles):
            first_min, first_max = first.center_xy - core / 2, first.center_xy + core / 2
            for second in tiles[index + 1:]:
                second_min, second_max = second.center_xy - core / 2, second.center_xy + core / 2
                overlap = np.minimum(first_max, second_max) - np.maximum(first_min, second_min)
                self.assertFalse(np.all(overlap > 1e-6))
    def test_center_weighting_prefers_central_observation(self):
        central = self._frame(10.0, frame_idx=0)
        edge = self._frame(0.0, frame_idx=1)
        # Shift the second frame so its local edge overlaps the first frame's
        # local center. The center-weighted atlas must favor the former.
        edge_pose = edge.ego2global.copy()
        edge_pose[0, 3] = -2.0
        edge = CachedBEVFrame(
            bev_embed=edge.bev_embed, valid_mask=edge.valid_mask,
            ego2global=edge_pose, frame_idx=edge.frame_idx,
            timestamp=edge.timestamp, sample_idx=edge.sample_idx)
        _layout, feature, _weight, valid, _count = build_global_feature_atlas(
            [central, edge], [-2, -2, -1, 2, 2, 1], resolution=1.0,
            margin_m=0.0, center_weight_floor=0.1, center_weight_power=2.0)
        overlapping = feature[valid]
        self.assertGreater(float(overlapping.max()), 5.0)

