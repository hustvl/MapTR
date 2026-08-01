
# 后续待办：阶段 4 完整依赖验收与健壮性收尾

> 阶段 4 的实现、静态检查和审查结论已归档至 [`plan.md`](plan.md)。本文只保留尚未完成的后续事项，不重复已完成设计与实施记录。

## 单 Scene 过拟合诊断流水线（2026-07-24）

目的：区分“模型/GT/坐标或 loss 链路错误”与“全量训练尚未收敛、离线融合过度连接”。该流水线只用于 sanity check，产物不得作为 A/B/C 正式指标或最终 checkpoint。

### 已构造的数据

- [`create_one_scene_infos.py`](../tools/maptr/create_one_scene_infos.py) 从原始 temporal info pickle 过滤一个完整 scene，保持 frame 顺序和原始 `prev`/`next` token，不修改源文件。
- 当前调试 scene 是训练 split 的 `0053e9c440a94c1b84bd9c4223efc4b0`，共 40 帧，输出为 [`0053e9c440a94c1b84bd9c4223efc4b0_infos_temporal_train.pkl`](../data/nuscenes/debug_one_scene/0053e9c440a94c1b84bd9c4223efc4b0_infos_temporal_train.pkl)。
- 使用训练 split scene，而不是此前的 val scene `a178a1b5415f45c08d179bd2cacdf284`，避免把验证 scene 泄漏到此训练 debug。

### 已构造的训练配置

[`maptr_tiny_r50_24e_temporal_one_scene_overfit.py`](../projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py) 继承实验 C 配置，但：

- 保持 `queue_length=2`、`samples_per_gpu=1`、query propagation 与 ID matching；
- 指向单 scene info 文件；
- 关闭 GridMask、照片畸变和随机缩放，worker 数设为 0；
- 使用 100 epoch、每 10 epoch 保存 checkpoint；40 帧 scene 对应约 39 个有效两帧训练 queue，因此约 3900 optimizer steps；
- 禁用验证，避免把该过拟合诊断误解为泛化评测。

运行命令：

```bash
python tools/train.py \
  projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py \
  --work-dir work_dirs/debug_temporal_overfit_one_scene \
  --seed 0 --deterministic --no-validate
```

### 诊断输出与判读

在第 10、30、50、100 epoch 选择 checkpoint，使用 [`offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py) 的 `--diagnostic-frames 5` 查看局部 GT/预测叠加图与融合统计。实线表示 GT，虚线表示单帧预测，局部叠加图应先于 scene fusion PNG 判读。

```bash
python tools/maptr/offline_scene_infer.py \
  projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py \
  work_dirs/debug_temporal_overfit_one_scene/epoch_100.pth \
  work_dirs/debug_temporal_overfit_one_scene/offline_epoch100 \
  --scene-token 0053e9c440a94c1b84bd9c4223efc4b0 \
  --max-scenes 1 --device cuda:0 --visualize --diagnostic-frames 5 \
  --cfg-options offline_scene_mapping.score_threshold=0.5 \
    offline_scene_mapping.fusion.min_score=0.5
```

- 若局部虚线仍不贴近实线、类别严重缺失，停止全量训练并检查数据、坐标、loss 与模型链路。
- 若局部预测贴合 GT 而最终 global 图仍有超长交叉线，读取 `<scene>_diagnostics.json`，优先修复 fusion cluster/stitch 规则。
- 若两者均改善，说明此前全量 epoch-1 差效果主要来自训练未收敛；继续按全量训练计划，但定期检查单帧和融合诊断。

## 1. 完整依赖环境验收

当前环境缺少 `mmdet`，以下运行时测试尚未执行。应在安装 MMCV、MMDetection、MMDetection3D 及项目自定义算子的环境中运行：

```bash
python projects/mmdet3d_plugin/maptr/assigners/test_maptr_assigner.py
python projects/mmdet3d_plugin/maptr/dense_heads/test_track_memory.py
python projects/mmdet3d_plugin/maptr/offline/test_scene_mapper.py
```

验收：

- ID-aware assignment 的固定匹配、几何门控与 Hungarian fallback 合同通过。
- track score/reference/patch 过滤、detect 槽位保留和非法 memory 拒绝合同通过。
- 离线 forward/backward 及连续 scene 重建均从独立空 memory 启动。

## 2. 实验 C smoke

使用 [`maptr_tiny_r50_24e_temporal_smoke.py`](../projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py) 运行 100～500 iterations：

- 确认所有 loss 有限，decoder 总 query 数不变。
- 记录 track/detect vector 数、显存峰值、固定 ID 匹配率和 Hungarian fallback 比例。
- 确认 queue 之间、DataLoader iteration 之间及 scene 之间不存在 memory 泄漏。

## 3. 非阻塞健壮性改进

在完成实验 C 后，按实际需求考虑：

1. 为 [`MapTR._compensate_track_memory()`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py) 和 [`OfflineSceneMapper._propagate_memory()`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py) 增加 `lidar2global` 有限性、齐次格式和可逆性校验，并在异常中附带 source/target frame 上下文。
2. 补充 [`MapTRHead.build_track_memory()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py) 的说明：训练使用 `assignment positives ∩ valid mask` 保留 GT identity，离线无 GT 时使用 `valid mask`。
3. 仅在真实 scene profiling 证明瓶颈后，再优化 [`DeterministicSceneFusion._stitch_by_endpoints()`](../projects/mmdet3d_plugin/maptr/offline/geometry.py) 的 O(n²) 匹配。
4. 若要求 CPU 离线推理，明确实现或拒绝 [`offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py) 的非 CUDA device 路径。

## 4. 当前禁止回退

- 不得恢复传播后无条件 `clamp(0.0, 1.0)`：完全出界 vector 必须过滤，边界相交 vector 必须保留。
- 不得将训练 memory 的 assignment-only 候选改为 score-only：这会破坏用于 ID-aware assignment 的 GT identity 合同。
- 不引入 temporal geometry loss、track age/miss/re-identification 或 batch size 大于 1 的独立 memory，直到阶段 4 运行时验收和实验 C smoke 完成。
