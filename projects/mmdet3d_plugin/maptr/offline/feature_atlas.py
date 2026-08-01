"""One-shot global BEV feature atlas construction and continuous tile slicing.

The atlas is the only feature source consumed by atlas tile decoding.  Frame
features are fused exactly once here, in a shared north-up global raster.
"""

from __future__ import annotations

import json
import os
import os.path as osp
import tempfile
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .feature_cache import CachedBEVFrame
from .geometry import ego_points_to_global


@dataclass(frozen=True)
class TilePose:
    """A cold decoder tile pose in the global atlas coordinate frame."""

    tile_id: int
    center_xy: np.ndarray
    yaw: float
    tile2global: np.ndarray
    global2tile: np.ndarray


def make_tile_transform(center_xy, yaw):
    transform = np.eye(4, dtype=np.float64)
    cosine, sine = np.cos(yaw), np.sin(yaw)
    transform[:2, :2] = [[cosine, -sine], [sine, cosine]]
    transform[:2, 3] = np.asarray(center_xy, dtype=np.float64)
    return transform

ATLAS_VERSION = 1


@dataclass(frozen=True)
class AtlasLayout:
    origin_xy: np.ndarray
    resolution: float
    height: int
    width: int
    channels: int

    @property
    def extent_xy(self):
        return np.asarray([
            self.origin_xy[0], self.origin_xy[1],
            self.origin_xy[0] + self.width * self.resolution,
            self.origin_xy[1] + self.height * self.resolution,
        ], dtype=np.float64)


def _atomic_npz(path, **arrays):
    directory = osp.dirname(path)
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.tmp_', suffix='.npz', dir=directory)
    os.close(descriptor)
    try:
        with open(temporary, 'wb') as output_file:
            np.savez_compressed(output_file, **arrays)
        os.replace(temporary, path)
    finally:
        if osp.exists(temporary):
            os.unlink(temporary)


def _atomic_json(path, value):
    directory = osp.dirname(path)
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.tmp_', suffix='.json', dir=directory)
    os.close(descriptor)
    try:
        with open(temporary, 'w', encoding='utf-8') as output_file:
            json.dump(value, output_file, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(temporary, path)
    finally:
        if osp.exists(temporary):
            os.unlink(temporary)


def _local_grid(pc_range, height, width):
    x = pc_range[0] + (np.arange(width, dtype=np.float64) + 0.5) * (pc_range[3] - pc_range[0]) / width
    y = pc_range[1] + (np.arange(height, dtype=np.float64) + 0.5) * (pc_range[4] - pc_range[1]) / height
    grid_x, grid_y = np.meshgrid(x, y, indexing='xy')
    return np.stack([grid_x, grid_y], axis=-1)


def build_atlas_layout(cached_frames: Sequence[CachedBEVFrame], pc_range,
                       resolution, margin_m=6.0):
    """Return an origin-aligned north-up layout covering all BEV footprints."""
    if not cached_frames:
        raise ValueError('Cannot build an atlas without cached frames.')
    height, width, channels = cached_frames[0].bev_embed.shape
    corners = np.asarray([
        [pc_range[0], pc_range[1]], [pc_range[0], pc_range[4]],
        [pc_range[3], pc_range[1]], [pc_range[3], pc_range[4]],
    ], dtype=np.float64)
    global_corners = np.concatenate([
        ego_points_to_global(corners, frame.ego2global) for frame in cached_frames], axis=0)
    lower = global_corners.min(axis=0) - float(margin_m)
    upper = global_corners.max(axis=0) + float(margin_m)
    origin = np.floor(lower / resolution) * resolution
    extent = np.ceil(upper / resolution) * resolution
    width_cells = int(round((extent[0] - origin[0]) / resolution))
    height_cells = int(round((extent[1] - origin[1]) / resolution))
    return AtlasLayout(origin, float(resolution), height_cells, width_cells, channels)


def _splat_frame(feature_sum, weight_sum, count, frame, layout, pc_range,
                 center_weight_floor=0.1, center_weight_power=2.0):
    """Forward bilinear splat one HWC source feature into the global atlas.

    Feature cells near the source BEV boundary see less stable visual context.
    Retain them for coverage, but downweight them relative to cells near the
    source ego origin before averaging observations from multiple frames.
    """
    if not 0.0 < center_weight_floor <= 1.0:
        raise ValueError('center_weight_floor must be in (0, 1].')
    if center_weight_power < 0.0:
        raise ValueError('center_weight_power must be non-negative.')
    height, width, channels = frame.bev_embed.shape
    local = _local_grid(pc_range, height, width)
    global_xy = ego_points_to_global(local, frame.ego2global).reshape(-1, 2)
    feature = frame.bev_embed.reshape(-1, channels).astype(np.float32, copy=False)
    valid = frame.valid_mask.reshape(-1).astype(np.float32, copy=False)
    normalized_radius = np.sqrt(
        (local[..., 0] / max(abs(pc_range[0]), abs(pc_range[3]))) ** 2
        + (local[..., 1] / max(abs(pc_range[1]), abs(pc_range[4]))) ** 2).reshape(-1)
    center_weight = center_weight_floor + (1.0 - center_weight_floor) * np.maximum(
        0.0, 1.0 - normalized_radius).astype(np.float32) ** center_weight_power
    continuous_x = (global_xy[:, 0] - layout.origin_xy[0]) / layout.resolution - 0.5
    continuous_y = (global_xy[:, 1] - layout.origin_xy[1]) / layout.resolution - 0.5
    x0, y0 = np.floor(continuous_x).astype(np.int64), np.floor(continuous_y).astype(np.int64)
    dx, dy = continuous_x - x0, continuous_y - y0
    flat_feature = feature_sum.reshape(-1, channels)
    flat_weight = weight_sum.reshape(-1)
    flat_count = count.reshape(-1)
    for offset_x, offset_y, coefficient in (
            (0, 0, (1.0 - dx) * (1.0 - dy)),
            (1, 0, dx * (1.0 - dy)),
            (0, 1, (1.0 - dx) * dy),
            (1, 1, dx * dy)):
        x, y = x0 + offset_x, y0 + offset_y
        keep = ((x >= 0) & (x < layout.width) & (y >= 0) & (y < layout.height) & (valid > 0))
        if not np.any(keep):
            continue
        target = y[keep] * layout.width + x[keep]
        weights = (coefficient[keep] * valid[keep] * center_weight[keep]).astype(np.float32)
        np.add.at(flat_feature, target, feature[keep] * weights[:, None])
        np.add.at(flat_weight, target, weights)
        # Count source-frame contribution once per target cell, not per channel.
        np.add.at(flat_count, np.unique(target), 1)


def build_global_feature_atlas(cached_frames: Sequence[CachedBEVFrame], pc_range,
                               resolution=0.3, margin_m=6.0,
                               center_weight_floor=0.1,
                               center_weight_power=2.0):
    """Fuse all frames once, favoring source BEV cells near the ego center."""
    layout = build_atlas_layout(cached_frames, pc_range, resolution, margin_m)
    feature_sum = np.zeros((layout.height, layout.width, layout.channels), dtype=np.float32)
    weight_sum = np.zeros((layout.height, layout.width), dtype=np.float32)
    observation_count = np.zeros((layout.height, layout.width), dtype=np.uint16)
    for frame in cached_frames:
        if frame.bev_embed.shape[2] != layout.channels:
            raise ValueError('Cached frame channel count mismatches atlas layout.')
        _splat_frame(
            feature_sum, weight_sum, observation_count, frame, layout, pc_range,
            center_weight_floor=center_weight_floor,
            center_weight_power=center_weight_power)
    # A cell with any splatted source observation is geometrically valid. The
    # center-distance weight controls only feature averaging, not coverage;
    # otherwise a single valid edge observation could be mistaken for a hole.
    valid_mask = observation_count > 0
    feature = feature_sum / np.maximum(weight_sum[..., None], 1e-6)
    feature[~valid_mask] = 0.0
    return layout, feature, weight_sum, valid_mask, observation_count


class SceneFeatureAtlas:
    """Disk-backed scene atlas; decoder readers never access frame cache files."""

    def __init__(self, root, scene_token):
        self.root = osp.abspath(root)
        self.scene_token = str(scene_token)
        self.scene_dir = osp.join(self.root, self.scene_token)
        self.manifest_path = osp.join(self.scene_dir, 'manifest.json')
        self.atlas_path = osp.join(self.scene_dir, 'atlas.npz')

    def write(self, layout, feature, weight_sum, valid_mask, observation_count,
              pc_range, source_cache_manifest, storage_dtype='float16'):
        dtype = np.float16 if storage_dtype == 'float16' else np.float32
        _atomic_npz(
            self.atlas_path,
            feature=feature.astype(dtype),
            weight_sum=weight_sum.astype(np.float32),
            valid_mask=valid_mask.astype(np.uint8),
            observation_count=observation_count.astype(np.uint16),
            origin_xy=layout.origin_xy.astype(np.float64),
            resolution=np.asarray(layout.resolution, dtype=np.float32),
            grid_shape=np.asarray([layout.height, layout.width], dtype=np.int32),
            embed_dims=np.asarray(layout.channels, dtype=np.int32),
            atlas_version=np.asarray(ATLAS_VERSION, dtype=np.int32),
            pc_range=np.asarray(pc_range, dtype=np.float32))
        manifest = dict(
            atlas_version=ATLAS_VERSION,
            scene_token=self.scene_token,
            origin_xy=layout.origin_xy.tolist(), resolution=layout.resolution,
            grid_shape=[layout.height, layout.width], embed_dims=layout.channels,
            pc_range=[float(item) for item in pc_range], storage_dtype=storage_dtype,
            source_cache_config_sha256=source_cache_manifest.get('config_sha256'),
            source_cache_checkpoint_sha256=source_cache_manifest.get('checkpoint_sha256'),
            source_frame_count=len(source_cache_manifest.get('completed_frame_indices', [])),
            complete=True)
        _atomic_json(self.manifest_path, manifest)

    def load(self):
        with open(self.manifest_path, 'r', encoding='utf-8') as input_file:
            manifest = json.load(input_file)
        if manifest.get('atlas_version') != ATLAS_VERSION or not manifest.get('complete'):
            raise ValueError('Atlas is incomplete or has an unsupported version.')
        with np.load(self.atlas_path, allow_pickle=False) as archive:
            if int(archive['atlas_version']) != ATLAS_VERSION:
                raise ValueError('Atlas archive version mismatch.')
            layout = AtlasLayout(archive['origin_xy'].astype(np.float64), float(archive['resolution']),
                                 int(archive['grid_shape'][0]), int(archive['grid_shape'][1]),
                                 int(archive['embed_dims']))
            return manifest, layout, archive['feature'].astype(np.float32), archive['weight_sum'].astype(np.float32), archive['valid_mask'].astype(bool), archive['observation_count']


def plan_non_overlapping_atlas_tiles(layout, pc_range, halo_m=6.0,
                                     trajectory_frames=None):
    """Plan globally non-overlapping output cores with ego-aligned decoding.

    The atlas remains north-up for deterministic storage.  Decoder tiles do
    not: MapTR BEV features are trained in the LiDAR/ego frame, so each tile
    inherits the yaw of the nearest trajectory frame.  ``trajectory_frames``
    must contain ``lidar2global`` transforms when provided.
    """
    input_width = pc_range[3] - pc_range[0]
    input_height = pc_range[4] - pc_range[1]
    core_width, core_height = input_width - 2 * halo_m, input_height - 2 * halo_m
    if core_width <= 0 or core_height <= 0:
        raise ValueError('Halo leaves no atlas tile output core.')
    frame_centers = None
    frame_yaws = None
    if trajectory_frames:
        transforms = [np.asarray(frame['lidar2global'], dtype=np.float64)
                      for frame in trajectory_frames]
        if any(transform.shape != (4, 4) for transform in transforms):
            raise ValueError('Each trajectory frame lidar2global must have shape [4, 4].')
        frame_centers = np.asarray([transform[:2, 3] for transform in transforms])
        frame_yaws = np.asarray([
            np.arctan2(transform[1, 0], transform[0, 0])
            for transform in transforms], dtype=np.float64)
    tiles, tile_id = [], 0
    for core_y in np.arange(layout.origin_xy[1], layout.extent_xy[3], core_height):
        for core_x in np.arange(layout.origin_xy[0], layout.extent_xy[2], core_width):
            center = np.asarray([core_x + core_width * 0.5, core_y + core_height * 0.5])
            if frame_centers is None:
                yaw = 0.0
            else:
                nearest_index = int(np.argmin(np.sum((frame_centers - center) ** 2, axis=1)))
                yaw = float(frame_yaws[nearest_index])
            transform = make_tile_transform(center, yaw)
            tiles.append(TilePose(tile_id, center, yaw, transform, np.linalg.inv(transform)))
            tile_id += 1
    return tiles, np.asarray([core_width, core_height], dtype=np.float64)


def sample_atlas_tile(feature, valid_mask, layout, tile, pc_range, grid_shape, halo_m=6.0):
    """Read one continuous north-up atlas slice and its tile-local core coverage."""
    height, width = map(int, grid_shape)
    local = _local_grid(pc_range, height, width)
    global_xy = ego_points_to_global(local, tile.tile2global)
    col = np.floor((global_xy[..., 0] - layout.origin_xy[0]) / layout.resolution).astype(np.int64)
    row = np.floor((global_xy[..., 1] - layout.origin_xy[1]) / layout.resolution).astype(np.int64)
    keep = ((row >= 0) & (row < layout.height) & (col >= 0) & (col < layout.width))
    result = np.zeros((height, width, layout.channels), dtype=np.float32)
    mask = np.zeros((height, width), dtype=bool)
    result[keep] = feature[row[keep], col[keep]]
    mask[keep] = valid_mask[row[keep], col[keep]]
    resolution = max((pc_range[3] - pc_range[0]) / width, (pc_range[4] - pc_range[1]) / height)
    halo_cells = int(round(halo_m / resolution))
    core_mask = mask[halo_cells:-halo_cells, halo_cells:-halo_cells]
    return result, mask, float(core_mask.mean()), float(mask.mean()), halo_cells
