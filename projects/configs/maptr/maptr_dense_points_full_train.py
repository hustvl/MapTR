_base_ = ['./maptr_dense_points_tiny.py']

# First full-dataset DensePointHead training run.  This keeps the 24-epoch
# schedule inherited from maptr_tiny_r50_24e.py. Batch size two is the largest
# single-GPU batch that fits the available memory.
data = dict(samples_per_gpu=2, workers_per_gpu=4)

# Preserve the inherited AdamW paramwise configuration: the pretrained image
# backbone uses a 0.1 learning-rate multiplier.
optimizer = dict(
    type='AdamW',
    # Linear scaling from the verified batch-one learning rate (2e-4).
    lr=4e-4,
    paramwise_cfg=dict(custom_keys=dict(img_backbone=dict(lr_mult=0.1))),
    weight_decay=0.01)
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))

# Full-dataset training is epoch-based: one epoch consumes every training
# sample once.  Keep this explicit because config files are evaluated before
# their base configs are merged.
total_epochs = 12
runner = dict(type='EpochBasedRunner', max_epochs=12)

# Save every four epochs and retain only the latest three periodic checkpoints
# (epochs 16, 20, and 24 at completion), while updating latest.pth each time.
checkpoint_config = dict(interval=4, max_keep_ckpts=3)

# Run validation at the same low frequency as checkpointing.  The dataset's
# inherited validation pipeline is retained, so no pipeline reference is needed
# in this child config.
evaluation = dict(interval=4, metric='chamfer')
log_config = dict(
    interval=50,
    hooks=[dict(type='TextLoggerHook'), dict(type='TensorboardLoggerHook')])
