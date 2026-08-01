"""Persistent per-frame BEV feature cache for offline MapTR tile mapping."""

from __future__ import annotations

import hashlib
import json
import os
import os.path as osp
import tempfile
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional

import numpy as np

CACHE_VERSION = 1


@dataclass(frozen=True)
class CachedBEVFrame:
    """One decoder-input BEV feature and the geometry required to reuse it."""

    bev_embed: np.ndarray
    valid_mask: np.ndarray
    ego2global: np.ndarray
    frame_idx: int
    timestamp: int
    sample_idx: str


def _atomic_write(path, writer):
    directory = osp.dirname(path)
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix='.tmp_', suffix=osp.splitext(path)[1], dir=directory)
    os.close(descriptor)
    try:
        writer(temporary_path)
        os.replace(temporary_path, path)
    finally:
        if osp.exists(temporary_path):
            os.unlink(temporary_path)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError('Cannot serialize {}.'.format(type(value).__name__))


def file_sha256(path, chunk_size=1024 * 1024):
    """Return a content hash for cache/checkpoint compatibility metadata."""
    digest = hashlib.sha256()
    with open(path, 'rb') as input_file:
        while True:
            block = input_file.read(chunk_size)
            if not block:
                return digest.hexdigest()
            digest.update(block)


class SceneFeatureCache:
    """Atomic scene-local cache with manifest and coarse frame spatial index."""

    def __init__(self, root, scene_token):
        self.root = osp.abspath(root)
        self.scene_token = str(scene_token)
        self.scene_dir = osp.join(self.root, self.scene_token)
        self.frames_dir = osp.join(self.scene_dir, 'frames')
        self.manifest_path = osp.join(self.scene_dir, 'manifest.json')
        self.index_path = osp.join(self.scene_dir, 'spatial_index.json')

    @staticmethod
    def _frame_name(frame_idx):
        return '{:06d}.npz'.format(int(frame_idx))

    def frame_path(self, frame_idx):
        return osp.join(self.frames_dir, self._frame_name(frame_idx))

    def initialize(self, metadata, overwrite=False):
        """Create a cache manifest or validate compatibility with an existing one."""
        metadata = dict(metadata)
        metadata.update(
            cache_version=CACHE_VERSION,
            scene_token=self.scene_token,
            completed_frame_indices=metadata.get('completed_frame_indices', []),
            complete=False)
        if osp.exists(self.manifest_path) and not overwrite:
            existing = self.load_manifest()
            for key in ('cache_version', 'scene_token', 'pc_range', 'grid_shape', 'embed_dims'):
                if existing.get(key) != metadata.get(key):
                    raise ValueError('Existing cache {} has incompatible {}.'.format(
                        self.scene_dir, key))
            return existing
        os.makedirs(self.frames_dir, exist_ok=True)
        self.write_manifest(metadata)
        return metadata

    def write_manifest(self, manifest):
        manifest = dict(manifest)
        manifest['completed_frame_indices'] = sorted(
            {int(index) for index in manifest.get('completed_frame_indices', [])})
        def write(path):
            with open(path, 'w', encoding='utf-8') as output_file:
                json.dump(manifest, output_file, ensure_ascii=False, indent=2,
                          sort_keys=True, default=_json_default)
        _atomic_write(self.manifest_path, write)

    def load_manifest(self):
        with open(self.manifest_path, 'r', encoding='utf-8') as input_file:
            manifest = json.load(input_file)
        if manifest.get('cache_version') != CACHE_VERSION:
            raise ValueError('Unsupported cache version in {}.'.format(self.manifest_path))
        if manifest.get('scene_token') != self.scene_token:
            raise ValueError('Manifest scene token does not match cache directory.')
        return manifest

    def write_frame(self, frame: CachedBEVFrame, pc_range, storage_dtype='float16'):
        """Atomically store one HWC BEV feature and its pose contract."""
        feature = np.asarray(frame.bev_embed)
        mask = np.asarray(frame.valid_mask, dtype=np.uint8)
        pose = np.asarray(frame.ego2global, dtype=np.float64)
        if feature.ndim != 3:
            raise ValueError('bev_embed must have shape [H, W, C].')
        if mask.shape != feature.shape[:2]:
            raise ValueError('valid_mask must have shape [H, W].')
        if pose.shape != (4, 4):
            raise ValueError('ego2global must have shape [4, 4].')
        dtype = np.float16 if storage_dtype == 'float16' else np.float32
        path = self.frame_path(frame.frame_idx)

        def write(temporary_path):
            with open(temporary_path, 'wb') as output_file:
                np.savez_compressed(
                    output_file,
                    bev_embed=feature.astype(dtype, copy=False),
                    valid_mask=mask,
                    ego2global=pose,
                    frame_idx=np.asarray(frame.frame_idx, dtype=np.int32),
                    timestamp=np.asarray(frame.timestamp, dtype=np.int64),
                    sample_idx=np.asarray(frame.sample_idx),
                    pc_range=np.asarray(pc_range, dtype=np.float32),
                    grid_shape=np.asarray(feature.shape[:2], dtype=np.int32),
                    embed_dims=np.asarray(feature.shape[2], dtype=np.int32),
                    cache_version=np.asarray(CACHE_VERSION, dtype=np.int32))
        _atomic_write(path, write)

    def read_frame(self, frame_idx, expected_manifest=None):
        """Load and validate a cached frame; returned feature is float32."""
        path = self.frame_path(frame_idx)
        with np.load(path, allow_pickle=False) as archive:
            if int(archive['cache_version']) != CACHE_VERSION:
                raise ValueError('Unsupported frame cache version: {}'.format(path))
            feature = archive['bev_embed'].astype(np.float32)
            mask = archive['valid_mask'].astype(bool)
            pose = archive['ego2global'].astype(np.float64)
            if expected_manifest is not None:
                if tuple(archive['grid_shape'].tolist()) != tuple(expected_manifest['grid_shape']):
                    raise ValueError('Cached grid shape mismatches manifest: {}'.format(path))
                if int(archive['embed_dims']) != int(expected_manifest['embed_dims']):
                    raise ValueError('Cached embedding dimension mismatches manifest: {}'.format(path))
            return CachedBEVFrame(
                bev_embed=feature,
                valid_mask=mask,
                ego2global=pose,
                frame_idx=int(archive['frame_idx']),
                timestamp=int(archive['timestamp']),
                sample_idx=str(archive['sample_idx'].item()))

    def mark_frame_complete(self, frame_idx):
        manifest = self.load_manifest()
        completed = set(manifest.get('completed_frame_indices', []))
        completed.add(int(frame_idx))
        manifest['completed_frame_indices'] = sorted(completed)
        self.write_manifest(manifest)

    def finish(self, expected_frame_indices):
        manifest = self.load_manifest()
        expected = sorted({int(index) for index in expected_frame_indices})
        completed = sorted({int(index) for index in manifest.get('completed_frame_indices', [])})
        missing = sorted(set(expected) - set(completed))
        manifest['expected_frame_indices'] = expected
        manifest['complete'] = not missing
        manifest['missing_frame_indices'] = missing
        self.write_manifest(manifest)
        if missing:
            raise RuntimeError('Feature cache is incomplete; missing frames: {}'.format(missing))

    def write_spatial_index(self, spatial_index):
        payload = dict(scene_token=self.scene_token, cache_version=CACHE_VERSION,
                       **spatial_index)
        def write(path):
            with open(path, 'w', encoding='utf-8') as output_file:
                json.dump(payload, output_file, ensure_ascii=False, indent=2,
                          sort_keys=True, default=_json_default)
        _atomic_write(self.index_path, write)

    def load_spatial_index(self):
        with open(self.index_path, 'r', encoding='utf-8') as input_file:
            payload = json.load(input_file)
        if payload.get('scene_token') != self.scene_token:
            raise ValueError('Spatial index scene token mismatch.')
        return payload


def build_manifest_metadata(config_path, checkpoint_path, pc_range, grid_shape,
                            embed_dims, storage_dtype, valid_mask_mode):
    """Build reproducibility metadata without loading model/framework objects."""
    return dict(
        config_path=osp.abspath(config_path),
        checkpoint_path=osp.abspath(checkpoint_path),
        config_sha256=file_sha256(config_path),
        checkpoint_sha256=file_sha256(checkpoint_path),
        pc_range=[float(value) for value in pc_range],
        grid_shape=[int(value) for value in grid_shape],
        embed_dims=int(embed_dims),
        storage_dtype=storage_dtype,
        valid_mask_mode=valid_mask_mode)
