"""Offline scene-level mapping utilities for MapTR."""

from .geometry import (
    DeterministicSceneFusion,
    GlobalVector,
    denormalize_ego_points,
    ego_points_to_global,
    frame_predictions_to_global,
    global_points_to_ego,
    symmetric_chamfer_distance,
)
from .feature_cache import CachedBEVFrame, SceneFeatureCache, build_manifest_metadata
from .feature_atlas import (
    AtlasLayout,
    TilePose,
    SceneFeatureAtlas,
    build_global_feature_atlas,
    plan_non_overlapping_atlas_tiles,
    sample_atlas_tile,
)

__all__ = [
    'DeterministicSceneFusion',
    'GlobalVector',
    'denormalize_ego_points',
    'ego_points_to_global',
    'frame_predictions_to_global',
    'global_points_to_ego',
    'symmetric_chamfer_distance',
    'CachedBEVFrame',
    'SceneFeatureCache',
    'build_manifest_metadata',
    'AtlasLayout',
    'TilePose',
    'SceneFeatureAtlas',
    'build_global_feature_atlas',
    'plan_non_overlapping_atlas_tiles',
    'sample_atlas_tile',
]
