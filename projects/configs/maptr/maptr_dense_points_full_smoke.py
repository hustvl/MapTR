_base_ = ['./maptr_dense_points_tiny.py']

# Full-training smoke test: 500 optimizer steps validate all-scene data,
# dense GT collation, loss stability, memory, and throughput before long runs.
data = dict(samples_per_gpu=1, workers_per_gpu=2)
optimizer = dict(type='AdamW', lr=2e-4, weight_decay=0.01)
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
lr_config = dict(_delete_=True, policy='fixed')
runner = dict(_delete_=True, type='IterBasedRunner', max_iters=500)
checkpoint_config = dict(interval=500)
evaluation = None
log_config = dict(
    interval=20,
    hooks=[dict(type='TextLoggerHook'), dict(type='TensorboardLoggerHook')])
