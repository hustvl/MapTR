_base_ = ['./maptr_dense_points_tiny.py']

# Single-scene overfit diagnostic for the fixed-grid DensePointHead.
# This contains 40 ordered train frames from scene 0053e9c440a94c1b84bd9c4223efc4b0.
model = dict(use_grid_mask=False, video_test_mode=False)

train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=False),
    dict(type='ObjectRangeFilter', point_cloud_range=[-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]),
    dict(type='ObjectNameFilter', classes=['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
                                           'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']),
    dict(type='NormalizeMultiviewImage', mean=[123.675, 116.28, 103.53],
         std=[58.395, 57.12, 57.375], to_rgb=True),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(type='DefaultFormatBundle3D', class_names=['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
                                                    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']),
    dict(type='CustomCollect3D', keys=['gt_bboxes_3d', 'gt_labels_3d', 'img'])
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=0,
    train=dict(
        ann_file='data/nuscenes/debug_one_scene/0053e9c440a94c1b84bd9c4223efc4b0_infos_temporal_train.pkl',
        pipeline=train_pipeline,
        queue_length=1,
        dense_point_target=dict(
            enabled=True, height=200, width=100, num_classes=3,
            sample_interval=0.75, gaussian_sigma=1.0, gaussian_radius=3),
    ),
)

optimizer = dict(type='AdamW', lr=2e-4, weight_decay=0.01)
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
lr_config = dict(_delete_=True, policy='fixed')
total_epochs = 100
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
checkpoint_config = dict(interval=10)
log_config = dict(
    interval=10,
    hooks=[dict(type='TextLoggerHook'), dict(type='TensorboardLoggerHook')])
evaluation = None
