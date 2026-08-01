"""Shared single-frame dataset and model helpers for offline BEV atlas tools."""

import importlib
import os
import os.path as osp

import torch
from mmcv.parallel import collate, scatter
from mmcv.runner import load_checkpoint, wrap_fp16_model
from mmdet.datasets import replace_ImageToTensor
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model


def import_plugin(config_path, cfg):
    if not cfg.get('plugin', False):
        return
    plugin_dir = cfg.get('plugin_dir', osp.dirname(config_path))
    module_path = osp.normpath(plugin_dir).replace(os.sep, '.').strip('.')
    importlib.import_module(module_path)


def configure_test_dataset(cfg):
    test_cfg = cfg.data.test.copy()
    if not isinstance(test_cfg, dict):
        raise TypeError('Offline atlas tools require one test dataset.')
    test_cfg.test_mode = True
    samples_per_gpu = test_cfg.pop('samples_per_gpu', 1)
    if samples_per_gpu != 1:
        test_cfg.pipeline = replace_ImageToTensor(test_cfg.pipeline)
    return build_dataset(test_cfg)


def build_loaded_model(cfg, checkpoint_path, device, dataset):
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    if cfg.get('fp16', None) is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, checkpoint_path, map_location='cpu')
    model.CLASSES = checkpoint.get('meta', {}).get('CLASSES', dataset.CLASSES)
    model.to(device)
    model.eval()
    return model


def unwrap_single(value):
    while hasattr(value, 'data') and not torch.is_tensor(value):
        value = value.data
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
        while hasattr(value, 'data') and not torch.is_tensor(value):
            value = value.data
    return value


def unwrap_img_metas(value):
    value = unwrap_single(value)
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], dict):
        return list(value)
    raise TypeError('Could not unpack one frame img_metas from the test pipeline.')


def prepare_frame_data(dataset, dataset_index, device):
    sample = dataset[dataset_index]
    batch = collate([sample], samples_per_gpu=1)
    if isinstance(device, str) and device.startswith('cuda:'):
        target_gpu = int(device.split(':', 1)[1])
    elif isinstance(device, torch.device) and device.type == 'cuda':
        target_gpu = device.index or 0
    else:
        target_gpu = device
    return scatter(batch, [target_gpu])[0]


def save_scene_visualization(scene_token, features, output_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {0: '#1f77b4', 1: '#ff7f0e', 2: '#2ca02c'}
    labels = {0: 'divider', 1: 'ped_crossing', 2: 'boundary'}
    figure, axis = plt.subplots(figsize=(12, 12))
    drawn = set()
    for feature in features:
        if len(feature.points) < 2:
            continue
        label = int(feature.label)
        axis.plot(feature.points[:, 0], feature.points[:, 1], linewidth=1.2,
                  color=colors.get(label, '#7f7f7f'), alpha=0.85,
                  label=labels.get(label, 'class_{}'.format(label)) if label not in drawn else None)
        drawn.add(label)
    axis.set_aspect('equal', adjustable='box')
    axis.set_xlabel('Global X (m)')
    axis.set_ylabel('Global Y (m)')
    axis.set_title('Atlas MapTR scene {}'.format(scene_token))
    axis.grid(True, linewidth=0.3, alpha=0.5)
    if drawn:
        axis.legend(loc='best')
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
