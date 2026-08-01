"""Geometry and deterministic fusion utilities for offline scene-level maps.

All public functions use the explicit ``ego_to_global`` convention.  They are
kept independent from model classes so the exact same conversion is used by
inference, fusion, and evaluation.
"""

from dataclasses import dataclass
from typing import Iterable, List, Mapping, Sequence

import numpy as np

try:
    import torch
except ImportError:  # Allows NumPy-only geometry validation environments.
    torch = None


@dataclass(frozen=True)
class GlobalVector:
    """A single global-coordinate vector observation or fused map feature."""

    points: np.ndarray
    label: int
    score: float
    source_frames: tuple
    observation_count: int = 1


def _is_tensor(value):
    return torch is not None and torch.is_tensor(value)


def _as_homogeneous_transform(transform, *, device=None, dtype=None):
    """Return a validated 4x4 transform as either a tensor or ndarray."""
    if _is_tensor(transform):
        if transform.shape != (4, 4):
            raise ValueError('ego_to_global must have shape [4, 4].')
        return transform.to(device=device or transform.device, dtype=dtype or transform.dtype)
    transform = np.asarray(transform, dtype=np.float32 if dtype is None else dtype)
    if transform.shape != (4, 4):
        raise ValueError('ego_to_global must have shape [4, 4].')
    return transform


def ego_points_to_global(points, ego_to_global):
    """Transform ``[..., 2]`` ego-frame points to the global XY frame.

    The operation preserves the input container type and supports arbitrary
    leading dimensions.  Points are represented on the z=0 ground plane.
    """
    if _is_tensor(points):
        transform = _as_homogeneous_transform(
            ego_to_global, device=points.device, dtype=points.dtype)
        zeros = torch.zeros_like(points[..., :1])
        ones = torch.ones_like(points[..., :1])
        homogeneous = torch.cat([points, zeros, ones], dim=-1)
        return torch.matmul(homogeneous, transform.transpose(0, 1))[..., :2]

    points = np.asarray(points)
    transform = _as_homogeneous_transform(ego_to_global, dtype=points.dtype)
    zeros = np.zeros_like(points[..., :1])
    ones = np.ones_like(points[..., :1])
    homogeneous = np.concatenate([points, zeros, ones], axis=-1)
    transformed = homogeneous @ transform.T
    return transformed[..., :2]


def global_points_to_ego(points, ego_to_global):
    """Transform global XY points to ego coordinates using ``ego_to_global``."""
    if _is_tensor(points):
        transform = _as_homogeneous_transform(
            ego_to_global, device=points.device, dtype=points.dtype)
        return ego_points_to_global(points, torch.linalg.inv(transform))
    transform = _as_homogeneous_transform(ego_to_global, dtype=np.asarray(points).dtype)
    return ego_points_to_global(points, np.linalg.inv(transform))


def denormalize_ego_points(points, pc_range):
    """Convert MapTR normalized XY points to metric ego-frame coordinates."""
    if len(pc_range) < 5:
        raise ValueError('pc_range must contain at least xmin, ymin, xmax, ymax.')
    if _is_tensor(points):
        offset = points.new_tensor([pc_range[0], pc_range[1]])
        scale = points.new_tensor([
            pc_range[3] - pc_range[0], pc_range[4] - pc_range[1]])
        return points * scale + offset
    points = np.asarray(points)
    offset = np.asarray([pc_range[0], pc_range[1]], dtype=points.dtype)
    scale = np.asarray([
        pc_range[3] - pc_range[0], pc_range[4] - pc_range[1]], dtype=points.dtype)
    return points * scale + offset


def resample_polyline(points: np.ndarray, num_points: int) -> np.ndarray:
    """Resample a polyline by arc length, retaining endpoints exactly."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError('points must have shape [N, 2] with N >= 2.')
    if num_points < 2:
        raise ValueError('num_points must be at least 2.')
    segments = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segments)])
    if cumulative[-1] == 0:
        return np.repeat(points[:1], num_points, axis=0)
    targets = np.linspace(0.0, cumulative[-1], num_points)
    x = np.interp(targets, cumulative, points[:, 0])
    y = np.interp(targets, cumulative, points[:, 1])
    return np.stack([x, y], axis=-1)


def symmetric_chamfer_distance(first: np.ndarray, second: np.ndarray,
                               num_points: int = 64) -> float:
    """Compute orientation-invariant symmetric Chamfer distance in metres."""
    first = resample_polyline(first, num_points)
    second = resample_polyline(second, num_points)
    distances = np.linalg.norm(first[:, None, :] - second[None, :, :], axis=-1)
    forward = distances.min(axis=1).mean()
    backward = distances.min(axis=0).mean()
    return float((forward + backward) * 0.5)


def _canonical_points(points: np.ndarray) -> np.ndarray:
    """Choose a deterministic direction for a polyline before averaging."""
    points = np.asarray(points, dtype=np.float64)
    start, end = tuple(points[0]), tuple(points[-1])
    return points if start <= end else points[::-1]


def _bbox_distance(first: np.ndarray, second: np.ndarray) -> float:
    first_min, first_max = first.min(axis=0), first.max(axis=0)
    second_min, second_max = second.min(axis=0), second.max(axis=0)
    gap = np.maximum(0.0, np.maximum(first_min - second_max, second_min - first_max))
    return float(np.linalg.norm(gap))


class DeterministicSceneFusion:
    """Class-aware de-duplication followed by conservative endpoint stitching.

    Duplicate observations are first grouped with bounding-box and symmetric
    Chamfer tests, then averaged.  The surviving fragments are subsequently
    joined only when same-class endpoints are close and their local tangents are
    aligned.  This mirrors the NMS-plus-stitching strategy used by
    ``merge_map_depress.py`` while preventing nearby parallel or crossing lines
    from being joined merely because their endpoints are close.
    """

    def __init__(self, chamfer_threshold=1.0, bbox_margin=2.0,
                 num_resample_points=64, min_score=0.05,
                 endpoint_connect_threshold=2.5, endpoint_cosine_threshold=0.8,
                 duplicate_direction_threshold_deg=15.0):
        self.chamfer_threshold = float(chamfer_threshold)
        self.bbox_margin = float(bbox_margin)
        self.num_resample_points = int(num_resample_points)
        self.min_score = float(min_score)
        self.endpoint_connect_threshold = float(endpoint_connect_threshold)
        self.endpoint_cosine_threshold = float(endpoint_cosine_threshold)
        self.duplicate_direction_cosine_threshold = float(np.cos(np.deg2rad(
            duplicate_direction_threshold_deg)))

    @staticmethod
    def _principal_direction(points):
        """Return an orientation-invariant unit direction for a polyline."""
        direction = np.asarray(points[-1], dtype=np.float64) - points[0]
        norm = np.linalg.norm(direction)
        return None if norm <= 1e-6 else direction / norm

    def _directionally_consistent(self, first, second):
        first_direction = self._principal_direction(first.points)
        second_direction = self._principal_direction(second.points)
        if first_direction is None or second_direction is None:
            return False
        return abs(float(np.dot(first_direction, second_direction))) >= \
            self.duplicate_direction_cosine_threshold

    def _matches(self, first: GlobalVector, second: GlobalVector) -> bool:
        if first.label != second.label:
            return False
        if not self._directionally_consistent(first, second):
            return False
        if _bbox_distance(first.points, second.points) > self.bbox_margin:
            return False
        return symmetric_chamfer_distance(
            first.points, second.points, self.num_resample_points) <= self.chamfer_threshold

    @staticmethod
    def _oriented_for_join(points, endpoint_index, join_at_end):
        """Orient a polyline so the selected endpoint is at the requested side."""
        endpoint_is_start = endpoint_index == 0
        if endpoint_is_start == join_at_end:
            return points[::-1].copy()
        return points.copy()

    @staticmethod
    def _join_tangent_cosine(first, second):
        """Return tangent agreement after ``first`` and ``second`` are oriented to join."""
        first_direction = first[-1] - first[-2]
        second_direction = second[1] - second[0]
        first_norm = np.linalg.norm(first_direction)
        second_norm = np.linalg.norm(second_direction)
        if first_norm <= 1e-6 or second_norm <= 1e-6:
            return -1.0
        return float(np.dot(first_direction, second_direction) / (first_norm * second_norm))

    def _stitch_by_endpoints(self, features, diagnostics=None):
        """Greedily join the nearest compatible endpoint pair in stable order."""
        pending = list(features)
        stitch_count = 0
        pending.sort(key=lambda item: (item.label, tuple(item.points[0]), tuple(item.points[-1]), -item.score))
        stitched = []
        while pending:
            current = pending.pop(0)
            best = None
            for index, candidate in enumerate(pending):
                if candidate.label != current.label:
                    continue
                for current_endpoint in (0, -1):
                    for candidate_endpoint in (0, -1):
                        distance = float(np.linalg.norm(
                            current.points[current_endpoint] - candidate.points[candidate_endpoint]))
                        if distance > self.endpoint_connect_threshold:
                            continue
                        first = self._oriented_for_join(
                            current.points, current_endpoint, join_at_end=True)
                        second = self._oriented_for_join(
                            candidate.points, candidate_endpoint, join_at_end=False)
                        cosine = self._join_tangent_cosine(first, second)
                        proposal = (distance, -cosine, index, first, second)
                        if cosine >= self.endpoint_cosine_threshold and (best is None or proposal[:3] < best[:3]):
                            best = proposal
            if best is None:
                stitched.append(current)
                continue
            _, _, index, first, second = best
            stitch_count += 1
            candidate = pending.pop(index)
            seam = ((first[-1] + second[0]) * 0.5).reshape(1, 2)
            points = np.concatenate([first[:-1], seam, second[1:]], axis=0).astype(np.float32)
            source_frames = tuple(sorted(set(current.source_frames) | set(candidate.source_frames)))
            pending.append(GlobalVector(
                points=points,
                label=current.label,
                score=max(current.score, candidate.score),
                source_frames=source_frames,
                observation_count=current.observation_count + candidate.observation_count))
            pending.sort(key=lambda item: (
                item.label, tuple(item.points[0]), tuple(item.points[-1]), -item.score))
        if diagnostics is not None:
            diagnostics['stitch_count'] = stitch_count
            diagnostics['post_stitch_feature_count'] = len(stitched)
        return stitched

    @staticmethod
    def _length_summary(vectors):
        lengths = [float(np.linalg.norm(np.diff(item.points, axis=0), axis=1).sum())
                   for item in vectors if len(item.points) >= 2]
        if not lengths:
            return dict(count=0, p50=0.0, p90=0.0, maximum=0.0)
        return dict(
            count=len(lengths),
            p50=float(np.percentile(lengths, 50)),
            p90=float(np.percentile(lengths, 90)),
            maximum=float(np.max(lengths)))

    def fuse(self, vectors: Iterable[GlobalVector], diagnostics=None) -> List[GlobalVector]:
        """Fuse observations in a stable order and return global map features."""
        observations = [item for item in vectors if item.score >= self.min_score]
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics['input_observation_count'] = len(observations)
            diagnostics['input_lengths_m'] = self._length_summary(observations)
        observations.sort(key=lambda item: (
            item.label, tuple(np.round(_canonical_points(item.points)[0], 3)),
            tuple(np.round(_canonical_points(item.points)[-1], 3)), -item.score))
        parents = list(range(len(observations)))

        def find(index):
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(first, second):
            first, second = find(first), find(second)
            if first != second:
                parents[second] = first

        for first in range(len(observations)):
            for second in range(first + 1, len(observations)):
                if self._matches(observations[first], observations[second]):
                    union(first, second)

        clusters = {}
        for index, observation in enumerate(observations):
            clusters.setdefault(find(index), []).append(observation)
        if diagnostics is not None:
            cluster_sizes = [len(cluster) for cluster in clusters.values()]
            diagnostics['cluster_count'] = len(clusters)
            diagnostics['cluster_size_max'] = max(cluster_sizes) if cluster_sizes else 0
            diagnostics['cluster_size_p90'] = (
                float(np.percentile(cluster_sizes, 90)) if cluster_sizes else 0.0)

        fused = []
        for cluster in clusters.values():
            anchor = max(cluster, key=lambda item: (item.score, -len(item.source_frames)))
            canonical = [_canonical_points(item.points) for item in cluster]
            aligned = []
            anchor_points = resample_polyline(_canonical_points(anchor.points), self.num_resample_points)
            for points in canonical:
                candidate = resample_polyline(points, self.num_resample_points)
                reversed_candidate = candidate[::-1]
                if np.mean(np.linalg.norm(candidate - anchor_points, axis=-1)) > np.mean(
                        np.linalg.norm(reversed_candidate - anchor_points, axis=-1)):
                    candidate = reversed_candidate
                aligned.append(candidate)
            weights = np.asarray([max(item.score, 1e-6) for item in cluster], dtype=np.float64)
            points = np.average(np.stack(aligned), axis=0, weights=weights)
            source_frames = tuple(sorted({frame for item in cluster for frame in item.source_frames}))
            fused.append(GlobalVector(
                points=points.astype(np.float32),
                label=anchor.label,
                score=float(1.0 - np.prod([1.0 - min(item.score, 0.999999) for item in cluster])),
                source_frames=source_frames,
                observation_count=len(cluster)))
        if diagnostics is not None:
            diagnostics['post_cluster_feature_count'] = len(fused)
            diagnostics['post_cluster_lengths_m'] = self._length_summary(fused)
        fused = self._stitch_by_endpoints(fused, diagnostics=diagnostics)
        result = sorted(fused, key=lambda item: (
            item.label, tuple(item.points[0]), tuple(item.points[-1])))
        if diagnostics is not None:
            diagnostics['output_lengths_m'] = self._length_summary(result)
            diagnostics['output_observation_count_max'] = max(
                (item.observation_count for item in result), default=0)
        return result


def frame_predictions_to_global(points, labels, scores, ego_to_global, frame_id):
    """Convert one frame's local vectors into fusion-ready observations."""
    global_points = ego_points_to_global(np.asarray(points), ego_to_global)
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    return [
        GlobalVector(global_points[index].astype(np.float32), int(labels[index]),
                     float(scores[index]), (frame_id,))
        for index in range(len(global_points))
        if len(global_points[index]) >= 2
    ]
