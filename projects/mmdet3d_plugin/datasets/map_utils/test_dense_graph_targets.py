"""Unit tests for fixed-grid dense map point supervision.

This module imports the builder by file path so it remains executable in a
minimal NumPy environment without the project's MMDetection dependencies.
"""
import importlib.util
from pathlib import Path
import unittest

import numpy as np


_MODULE_PATH = Path(__file__).with_name('dense_graph_targets.py')
_SPEC = importlib.util.spec_from_file_location('dense_graph_targets', _MODULE_PATH)
_TARGETS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TARGETS)
DensePointGridSpec = _TARGETS.DensePointGridSpec
build_dense_point_targets = _TARGETS.build_dense_point_targets
resample_polyline_by_interval = _TARGETS.resample_polyline_by_interval


class DenseGraphTargetsTest(unittest.TestCase):

    def setUp(self):
        self.spec = DensePointGridSpec(
            pc_range=(-2.0, -2.0, -1.0, 2.0, 2.0, 1.0),
            height=4,
            width=4,
            num_classes=2,
            sample_interval=1.0,
            gaussian_sigma=1.0,
            gaussian_radius=0,
        )

    def test_resampling_retains_polyline_endpoints(self):
        points = resample_polyline_by_interval([[0.0, 0.0], [2.5, 0.0]], 1.0)
        np.testing.assert_allclose(points[0], [0.0, 0.0])
        np.testing.assert_allclose(points[-1], [2.5, 0.0])
        self.assertEqual(len(points), 4)

    def test_raster_shapes_offsets_tangents_and_edges(self):
        targets = build_dense_point_targets(
            [np.asarray([[-1.75, -1.75], [-0.25, -1.75]])], [1], self.spec)
        self.assertEqual(targets['heatmap'].shape, (2, 4, 4))
        self.assertEqual(targets['offset'].shape, (2, 4, 4))
        self.assertEqual(targets['tangent'].shape, (2, 4, 4))
        self.assertEqual(targets['regression_mask'].shape, (1, 4, 4))
        self.assertEqual(targets['stats']['sampled_points'], 3)
        self.assertEqual(targets['edges'].shape, (2, 2))
        self.assertEqual(targets['heatmap'][1, 0, 0], 1.0)
        np.testing.assert_allclose(
            targets['offset'][:, 0, 0], [-0.25, -0.25], atol=1e-6)
        np.testing.assert_allclose(targets['tangent'][:, 0, 0], [1.0, 0.0])
        self.assertEqual(targets['tangent_validity'][0, 0, 0], 1.0)

    def test_collision_is_reported_and_nearest_point_owns_regression(self):
        targets = build_dense_point_targets(
            [np.asarray([[-1.9, -1.9], [-1.6, -1.6]])], [0], self.spec)
        self.assertEqual(targets['stats']['collision_cells'], 1)
        self.assertEqual(targets['stats']['collision_points'], 1)
        self.assertEqual(targets['cell_occupancy'][0, 0], 2)
        np.testing.assert_allclose(
            targets['offset'][:, 0, 0], [-0.1, -0.1], atol=1e-6)

    def test_out_of_range_and_invalid_classes_are_accounted_for(self):
        targets = build_dense_point_targets(
            [np.asarray([[3.0, 0.0], [3.5, 0.0]]), np.asarray([[0.0, 0.0], [1.0, 0.0]])],
            [0, 4], self.spec)
        self.assertEqual(targets['stats']['sampled_points'], 0)
        self.assertEqual(targets['stats']['dropped_out_of_range'], 2)
        self.assertEqual(targets['stats']['invalid_labels'], 1)
        self.assertEqual(targets['regression_mask'].sum(), 0)


if __name__ == '__main__':
    unittest.main()
