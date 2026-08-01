"""Dense fixed-grid supervision for Detect-then-Connect map point detection.

The builder keeps the model-facing target shapes fixed even though a frame
contains a variable number of map polylines and interpolated points.  It is
NumPy-only so it can be used by the dataset, offline validators, and unit
tests without importing the detector stack.
"""

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


_EPS = 1e-8


@dataclass(frozen=True)
class DensePointGridSpec:
    """Physical and raster parameters for one BEV supervision grid.

    ``height`` indexes metric Y from ``ymin`` upward; ``width`` indexes metric
    X from ``xmin`` rightward.  This is the same conventional layout as an
    image tensor ``[C, H, W]``.
    """

    pc_range: tuple
    height: int
    width: int
    num_classes: int
    sample_interval: float = 0.75
    gaussian_sigma: float = 1.0
    gaussian_radius: int = 3

    def __post_init__(self):
        if len(self.pc_range) < 5:
            raise ValueError('pc_range must contain xmin, ymin, xmax, ymax.')
        if self.height <= 0 or self.width <= 0 or self.num_classes <= 0:
            raise ValueError('height, width, and num_classes must be positive.')
        if self.sample_interval <= 0:
            raise ValueError('sample_interval must be positive.')
        if self.gaussian_sigma <= 0 or self.gaussian_radius < 0:
            raise ValueError('Invalid Gaussian parameters.')
        if self.xmax <= self.xmin or self.ymax <= self.ymin:
            raise ValueError('pc_range must have positive XY extent.')

    @property
    def xmin(self):
        return float(self.pc_range[0])

    @property
    def ymin(self):
        return float(self.pc_range[1])

    @property
    def xmax(self):
        return float(self.pc_range[3])

    @property
    def ymax(self):
        return float(self.pc_range[4])

    @property
    def resolution_x(self):
        return (self.xmax - self.xmin) / self.width

    @property
    def resolution_y(self):
        return (self.ymax - self.ymin) / self.height


def _as_xy_array(line) -> np.ndarray:
    """Return valid two-dimensional polyline coordinates as float64."""
    if hasattr(line, 'coords'):
        points = np.asarray(line.coords, dtype=np.float64)
    else:
        points = np.asarray(line, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError('Each line must have shape [N, 2+] or expose coords.')
    points = points[:, :2]
    if len(points) == 0:
        return points.reshape(0, 2)
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    if len(points) <= 1:
        return points
    keep = np.concatenate([[True], np.linalg.norm(np.diff(points, axis=0), axis=1) > _EPS])
    return points[keep]


def resample_polyline_by_interval(line, interval: float) -> np.ndarray:
    """Arc-length resample a polyline and retain both endpoints exactly."""
    if interval <= 0:
        raise ValueError('interval must be positive.')
    points = _as_xy_array(line)
    if len(points) <= 1:
        return points
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    total = cumulative[-1]
    if total <= _EPS:
        return points[:1]
    distances = np.arange(0.0, total, interval, dtype=np.float64)
    if not len(distances) or total - distances[-1] > _EPS:
        distances = np.concatenate([distances, [total]])
    x = np.interp(distances, cumulative, points[:, 0])
    y = np.interp(distances, cumulative, points[:, 1])
    return np.stack([x, y], axis=-1)


def compute_axis_tangents(points: np.ndarray) -> tuple:
    """Compute unoriented tangent axes and validity from resampled points.

    Endpoints use one-sided differences.  Degenerate locations receive an all
    zero tangent and validity 0, so callers never infer a fake direction.
    """
    points = np.asarray(points, dtype=np.float64)
    tangents = np.zeros((len(points), 2), dtype=np.float32)
    validity = np.zeros((len(points),), dtype=np.float32)
    if len(points) < 2:
        return tangents, validity
    for index in range(len(points)):
        if index == 0:
            delta = points[1] - points[0]
        elif index == len(points) - 1:
            delta = points[-1] - points[-2]
        else:
            delta = points[index + 1] - points[index - 1]
        norm = np.linalg.norm(delta)
        if norm > _EPS:
            tangents[index] = (delta / norm).astype(np.float32)
            validity[index] = 1.0
    return tangents, validity


def _metric_to_cell(point: np.ndarray, spec: DensePointGridSpec):
    """Map an in-range metric XY point to integer row and column."""
    col = int(np.floor((point[0] - spec.xmin) / spec.resolution_x))
    row = int(np.floor((point[1] - spec.ymin) / spec.resolution_y))
    col = min(max(col, 0), spec.width - 1)
    row = min(max(row, 0), spec.height - 1)
    return row, col


def _cell_center(row: int, col: int, spec: DensePointGridSpec) -> np.ndarray:
    return np.asarray([
        spec.xmin + (col + 0.5) * spec.resolution_x,
        spec.ymin + (row + 0.5) * spec.resolution_y,
    ], dtype=np.float32)


def _draw_gaussian(heatmap: np.ndarray, row: int, col: int,
                   sigma: float, radius: int) -> None:
    """In-place max composition of a truncated 2-D Gaussian."""
    row_min, row_max = max(0, row - radius), min(heatmap.shape[0], row + radius + 1)
    col_min, col_max = max(0, col - radius), min(heatmap.shape[1], col + radius + 1)
    yy, xx = np.ogrid[row_min:row_max, col_min:col_max]
    gaussian = np.exp(-((yy - row) ** 2 + (xx - col) ** 2) / (2.0 * sigma ** 2))
    heatmap[row_min:row_max, col_min:col_max] = np.maximum(
        heatmap[row_min:row_max, col_min:col_max], gaussian.astype(np.float32))


def build_dense_point_targets(lines: Iterable, labels: Sequence[int],
                              spec: DensePointGridSpec) -> dict:
    """Build fixed-grid dense point detection targets from variable polylines.

    Returns heatmaps in ``[C, H, W]``, regression targets in ``[*, H, W]``,
    masks, collision diagnostics, and a variable-length ``points`` table for
    later connector supervision.  A single regression owner is selected per
    cell deterministically: the point nearest to that cell centre wins.  Any
    additional point in an occupied cell is *counted* as a collision rather
    than silently changing the target.
    """
    lines = list(lines)
    labels = np.asarray(labels, dtype=np.int64)
    if len(lines) != len(labels):
        raise ValueError('lines and labels must contain the same number of items.')

    h, w, c = spec.height, spec.width, spec.num_classes
    heatmap = np.zeros((c, h, w), dtype=np.float32)
    offset = np.zeros((2, h, w), dtype=np.float32)
    tangent = np.zeros((2, h, w), dtype=np.float32)
    tangent_validity = np.zeros((1, h, w), dtype=np.float32)
    regression_mask = np.zeros((1, h, w), dtype=np.float32)
    owner_distance = np.full((h, w), np.inf, dtype=np.float64)
    cell_occupancy = np.zeros((h, w), dtype=np.int32)
    point_records = []
    edge_records = []
    dropped_out_of_range = 0
    invalid_labels = 0

    for line_id, (line, label) in enumerate(zip(lines, labels)):
        if label < 0 or label >= c:
            invalid_labels += 1
            continue
        sampled = resample_polyline_by_interval(line, spec.sample_interval)
        tangents, validities = compute_axis_tangents(sampled)
        kept_indices = []
        for point_index, point in enumerate(sampled):
            if not (spec.xmin <= point[0] < spec.xmax and spec.ymin <= point[1] < spec.ymax):
                dropped_out_of_range += 1
                continue
            row, col = _metric_to_cell(point, spec)
            _draw_gaussian(heatmap[label], row, col, spec.gaussian_sigma, spec.gaussian_radius)
            centre = _cell_center(row, col, spec)
            local_offset = (point.astype(np.float32) - centre)
            distance_to_centre = float(np.dot(local_offset, local_offset))
            cell_occupancy[row, col] += 1
            if distance_to_centre < owner_distance[row, col]:
                owner_distance[row, col] = distance_to_centre
                offset[:, row, col] = local_offset
                tangent[:, row, col] = tangents[point_index]
                tangent_validity[0, row, col] = validities[point_index]
                regression_mask[0, row, col] = 1.0
            kept_indices.append((point_index, len(point_records)))
            point_records.append([
                point[0], point[1], int(label), tangents[point_index, 0],
                tangents[point_index, 1], validities[point_index], line_id,
                point_index, row, col,
            ])
        for (_, source_record), (_, target_record) in zip(kept_indices[:-1], kept_indices[1:]):
            edge_records.append([source_record, target_record])

    collision_mask = cell_occupancy > 1
    points = np.asarray(point_records, dtype=np.float32)
    if not len(points):
        points = np.zeros((0, 10), dtype=np.float32)
    edges = np.asarray(edge_records, dtype=np.int64)
    if not len(edges):
        edges = np.zeros((0, 2), dtype=np.int64)

    return dict(
        heatmap=heatmap,
        offset=offset,
        tangent=tangent,
        tangent_validity=tangent_validity,
        regression_mask=regression_mask,
        cell_occupancy=cell_occupancy,
        collision_mask=collision_mask.astype(np.uint8),
        points=points,
        edges=edges,
        stats=dict(
            input_lines=len(lines),
            valid_lines=int(len(lines) - invalid_labels),
            sampled_points=int(len(points)),
            regression_cells=int(regression_mask.sum()),
            collision_cells=int(collision_mask.sum()),
            collision_points=int(np.maximum(cell_occupancy - 1, 0).sum()),
            dropped_out_of_range=int(dropped_out_of_range),
            invalid_labels=int(invalid_labels),
        ),
    )
