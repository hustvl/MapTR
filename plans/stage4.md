# 阶段四：时序训练改造进度、当前状态与后续任务

## 1. 阶段目标

将 MapTR 从逐帧局部地图预测模型逐步改造成具备以下能力的时序地图模型：

1. 从同一 scene 的严格相邻帧读取训练序列。
2. 将历史帧 decoder query 传播至当前帧。
3. 根据车辆运动对历史 reference points 进行 ego-motion 补偿。
4. 使用稳定的跨帧 GT `global_id` 维持地图元素身份。
5. 对 track query 执行受控 ID 匹配，并对剩余 query/GT 保留 Hungarian matching。
6. 对成功追踪的地图元素增加时序几何一致性损失。
7. 使用训练后的 checkpoint 进行 scene 级双向推理和 global 几何融合，最终输出一张融合的大地图。

当前已经完成数据合同和 soft query propagation 训练骨架，但 ID-aware assignment、temporal loss 和完整 track 生命周期仍未完成。

---

## 2. 当前已完成的修改

### 2.1 严格相邻、同 scene 的训练 queue

目标文件：[`nuscenes_map_dataset.py`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py)

已将 [`CustomNuScenesLocalMapDataset.prepare_train_data()`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:1074) 的历史帧选择方式改为沿 NuScenes `prev` token 链回溯：

- 不再随机打乱或随机选择历史索引。
- 每个历史帧必须与当前帧具有相同的 `scene_token`。
- 历史链必须严格沿 `prev` token 相邻连接。
- queue 长度必须达到配置中的 `queue_length`。
- scene 起始位置历史不足时返回 `None`，避免不同样本产生不同长度的时序张量。

数据集初始化时建立 token 到索引的缓存，避免每次准备样本时扫描全部 `data_infos`：

```python
self.token_to_index = {
    info['token']: frame_index
    for frame_index, info in enumerate(self.data_infos)
}
```

当前策略优先保证训练时序合同正确。其代价是每个 scene 最前面的 `queue_length - 1` 帧不会作为当前训练帧使用。

### 2.2 为 GT vector 增加稳定 `global_id`

目标文件：[`nuscenes_map_dataset.py`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py)

已增加基于 SHA-1 的 [`VectorizedLocalMap._stable_global_id()`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:539)，避免使用 Python `hash()`。

不使用 Python `hash()` 的原因：

- Python 默认启用 hash 随机化。
- 同一字符串在不同进程或不同训练启动中可能产生不同整数。
- 分布式训练的不同 worker 之间不能依赖 Python `hash()` 维持身份一致性。

当前 ID 策略：

| 地图类别 | ID 来源 | 当前语义 |
|---|---|---|
| divider | NuScenes map line record token | 同一原始道路分隔线记录跨帧保持一致 |
| ped crossing | 参与 polygon union 的来源 token 集合 | 对来源 token 排序后生成 composite SHA-1 |
| boundary | 参与 road/lane polygon union 的来源 token 集合 | 对来源 token 排序后生成 composite SHA-1 |

MultiLineString 被拆成多个子线段时，子线段继承父 map record 的 ID。

已修改 polygon 几何处理链，使 Shapely 操作只接收 geometry，而不是直接接收 `(geometry, token)` 元组。来源 token 会被单独保留，用于生成稳定 ID。

[`VectorizedLocalMap.gen_vectorized_samples()`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:543) 当前输出：

```python
anns_results = dict(
    gt_vecs_pts_loc=gt_instance,
    gt_vecs_label=gt_labels,
    gt_vecs_global_id=gt_global_ids,
)
```

[`CustomNuScenesLocalMapDataset.vectormap_pipeline()`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:1023) 使用 CPU DataContainer 透传 ID：

```python
example['gt_global_ids'] = DC(list(gt_global_ids), cpu_only=True)
```

当前 `gt_global_ids` 仍为字符串列表。后续进入 assigner 前需要进行 batch-local deterministic integer 编码，或者在 CPU 上建立 ID 相等关系后将匹配约束传入 GPU。

### 2.3 batch 内局部 query memory

目标文件：[`maptr.py`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py)

[`MapTR.forward_train()`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py:252) 当前会在同一个训练 queue 内依次处理历史帧，并从历史输出中建立 query memory。

设计原则：

- 不在模型对象中跨 DataLoader iteration 保留训练 query 状态。
- 不依赖 batch 的全局采样顺序。
- 每个训练样本只使用自身 queue 中的历史帧。
- 历史帧传播过程使用无梯度 memory，当前帧保持正常反向传播。
- 当前第一版仅对 `batch_size=1` 启用 query propagation。

历史帧通过 [`MapTRHead.build_track_memory()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:410) 构造 vector 级 memory，包括：

```python
memory = {
    'query': query,
    'reference_points': reference_points,
    'scores': vector_scores,
}
```

当前历史 memory 选择数量暂时设置为 `self.pts_bbox_head.num_vec`，即最多保留全部 vector。后续需要改为可配置的 `max_track_vectors`，为新的 detect query 保留足够容量。

### 2.4 Ego-motion reference point 补偿

目标文件：[`maptr.py`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py)

新增 [`MapTR._compensate_track_memory()`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py:230)，将历史帧 normalized reference points 转换至下一帧 ego 坐标系。

转换流程：

```text
normalized previous reference
    → previous ego meter coordinates
    → global coordinates
    → target ego meter coordinates
    → normalized target reference
```

相对变换为：

```text
inverse(target_ego2global) @ source_ego2global
```

补偿后的 reference points 会重新写入 track memory，并在送入当前帧 decoder 前切断梯度。

### 2.5 detect query 与 track query 拼接

目标文件：[`maptr_head.py`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py)、[`transformer.py`](../projects/mmdet3d_plugin/maptr/modules/transformer.py)

[`MapTRHead.forward()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:203) 已支持：

- 校验 track memory。
- 减少 detect query 数量。
- 拼接 detect query 与历史 track query。
- 使用补偿后的 reference points 重新生成确定性的 XY Fourier positional encoding。
- 保持 decoder 总 query 数不变。

已经处理两种 query embedding 模式：

1. `all_pts`
2. `instance_pts`

在 `instance_pts` 模式下已经明确区分：

- vector 数量。
- 每条 vector 的 point query 数量。
- decoder 总 point-query 数量。

避免将 vector 数与 point query 数混用。

[`MapTRHead._validate_track_memory()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:384) 当前要求：

```text
query shape = [K, num_pts_per_vec, embed_dims]
reference_points shape = [K, num_pts_per_vec, 2]
```

且第一版 query propagation 要求 `batch_size=1`。

### 2.6 loss 接口已经预留时序参数

目标文件：[`maptr.py`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py)、[`maptr_head.py`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py)

[`MapTR.forward_pts_train()`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py:118) 已向 head loss 透传：

- `gt_global_ids`
- `prev_track_info`

[`MapTRHead.loss()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:730) 已增加对应参数，但尚未将它们传入 target/assigner 调用链。

---

## 3. 当前验证状态

以下文件已经通过 Python 语法编译：

- [`nuscenes_map_dataset.py`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py)
- [`maptr.py`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py)
- [`maptr_head.py`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py)

以上修改文件也已通过针对性的 `git diff --check`。

仓库级完整 `git diff --check` 仍会报告 [`tools/test.py`](../tools/test.py) 中已有的尾随空格，该问题不属于本阶段修改。

当前尚未完成以下真实运行验证：

- 使用完整 PyTorch/MMCV/MMDetection3D 环境执行一个训练 iteration。
- 验证 DataContainer 中的 `gt_global_ids` 能正确到达 detector。
- 验证 history query propagation 的运行时 shape。
- 验证 ego-motion compensation 在 GPU 上的数据类型和 device 一致性。
- 验证 loss 不出现 NaN/Inf。
- 验证显存消耗是否可接受。

---

## 4. 当前是否可以开始训练

### 4.1 可以开始的训练

现在可以开始短时 smoke training，用来验证：

- 严格相邻 queue 是否能被 DataLoader 正确组装。
- history frame 是否能生成 query memory。
- track query 与 detect query 是否能进入 decoder。
- ego-motion compensation 是否能正常运行。
- 原有 MapTR losses 是否保持有限值。

该实验应命名为：

```text
soft_query_propagation_smoke
```

它只代表 soft query propagation 基线，不代表完整的 ID-aware temporal model。

### 4.2 暂时不建议开始的训练

暂时不建议直接运行正式的 24 epoch 或长周期时序训练，因为：

1. [`MapTRAssigner.assign()`](../projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py:90) 仍然是纯 Hungarian matching。
2. `gt_global_ids` 尚未参与 query-to-GT 分配。
3. track query 尚无稳定 `track_id`。
4. temporal geometry consistency loss 尚未实现。
5. track 生命周期尚未完善。
6. 尚未完成真实环境的一次迭代 smoke test。

### 4.3 Smoke training 推荐设置

- `samples_per_gpu=1`。
- `queue_length=2`，跑通后再增加到 3 或 4。
- 运行 100～500 iterations。
- 使用已有 checkpoint 初始化，避免从零训练时同时引入过多变量。
- 暂时固定 `max_track_vectors` 在较小值，例如 10 或 20；当前代码仍需将该值配置化。
- 记录每次迭代的 `loss_cls`、`loss_bbox`、`loss_pts`、`loss_dir` 和显存峰值。
- 发现 NaN、shape mismatch 或 CUDA device mismatch 时立即停止，不进行长周期训练。

训练入口：[`tools/train.py`](../tools/train.py)

建议配置：[`maptr_tiny_r50_24e.py`](../projects/configs/maptr/maptr_tiny_r50_24e.py)

---

## 5. 待完成任务

### 5.1 ID-aware assigner

目标文件：

- [`maptr_head.py`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py)
- [`maptr_assigner.py`](../projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py)

需要打通以下调用链：

```text
gt_global_ids / prev_track_ids / N_detect
    → MapTRHead.loss()
    → MapTRHead.loss_single()
    → MapTRHead.get_targets()
    → MapTRHead._get_target_single()
    → MapTRAssigner.assign()
```

目标分配策略：

1. 对 track query 查找 ID 相同的当前帧 GT。
2. 只有 ID 有效、类别一致且几何门控通过时才执行固定匹配。
3. 一个 GT 最多被一个 track query 固定匹配。
4. 一个 track query 最多匹配一个 GT。
5. 剩余 query 与剩余 GT 继续执行 Hungarian matching。
6. 未匹配 query 设置为背景。

必须避免直接在完整 cost matrix 上先强制赋值、再让 Hungarian 重复占用同一个 GT。

### 5.2 为 track memory 建立 `track_id`

当前 [`MapTRHead.build_track_memory()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:410) 仅根据预测置信度选择 query，不知道其对应的 GT ID。

训练时应利用上一帧 assignment 结果，为被选中的 query 保存：

```python
memory = {
    'query': ...,
    'reference_points': ...,
    'scores': ...,
    'track_ids': ...,
    'prev_pts_preds': ...,
}
```

需要决定 memory 的来源：

- 推荐：上一帧最终 decoder layer 的 assignment 结果。
- 不推荐：仅根据当前帧几何最近邻推测 ID。

### 5.3 Temporal consistency loss

目标文件：

- [`map_loss.py`](../projects/mmdet3d_plugin/maptr/losses/map_loss.py)
- [`maptr_head.py`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py)

loss 只对以下 query 生效：

- 来自历史 track memory。
- 当前帧成功匹配到相同 GT global ID。
- 历史预测已经通过 ego-motion 对齐至当前帧。
- 当前 reference/geometry 位于有效 BEV 范围。

建议第一版使用 normalized point L1 或 ego 米制 Smooth-L1：

```text
L_temporal = SmoothL1(current_track_points, compensated_previous_points)
```

建议配置参数：

- `loss_weight`
- `warmup_epochs`
- `score_threshold`
- `geometry_gate`
- `enabled`

必须先从较小权重开始，例如 `0.05` 或 `0.1`，避免时序约束压制单帧检测学习。

### 5.4 Track 生命周期管理

需要增加：

- `max_track_vectors` 配置。
- 置信度阈值。
- reference point BEV 边界过滤。
- track age。
- 连续低分淘汰。
- 首帧冷启动。
- scene 边界清空。
- 可选的类别一致性门控。

当前训练 memory 暂时保留最多 `num_vec` 条 vector，会使 detect query 容量不足。正式训练前必须将 track 数量限制到 10～30 的可配置范围。

### 5.5 单元测试与 smoke test

需要新增测试，覆盖：

1. 稳定 SHA-1 ID 在不同进程中一致。
2. divider MultiLineString 子段共享父 ID。
3. queue 沿 `prev` 链严格相邻。
4. queue 不跨 scene。
5. scene 起始历史不足时行为明确。
6. `gt_global_ids` 数量与 GT vector 数量一致。
7. ego-motion compensation 的平移、旋转和往返结果。
8. track/detect query 拼接后总 query 数保持不变。
9. `all_pts` 与 `instance_pts` shape 合同。
10. 空 GT、空 track、全部 track 出界等边界情况。
11. ID 固定匹配不会与 Hungarian 重复占用 GT。
12. temporal loss 在无有效 track 时返回有限的零值。

### 5.6 训练和评估 ablation

建议按以下顺序运行：

| 实验 | Query propagation | ID matching | Temporal loss | 用途 |
|---|---|---|---|---|
| A | 否 | 否 | 否 | 原始逐帧 MapTR baseline |
| B | 是 | 否 | 否 | soft query propagation |
| C | 是 | 是 | 否 | 验证稳定身份匹配收益 |
| D | 是 | 是 | 是 | 完整时序模型 |

记录指标：

- 原始 MapTR mAP。
- 各类别 AP。
- Chamfer distance。
- 相邻帧同一元素的点位抖动。
- track 保持率。
- ID switch 数量。
- 重复地图元素比例。
- 离线 fusion 后 feature 数和平均 observation count。

---

## 6. 最终大地图输出路线

时序训练完成后，继续复用现有离线 scene mapper：

- [`scene_mapper.py`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py)
- [`geometry.py`](../projects/mmdet3d_plugin/maptr/offline/geometry.py)
- [`offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py)

最终流程：

```text
训练后的时序 MapTR checkpoint
    → 按 scene 严格时间顺序读取帧
    → 前向 query propagation
    → 后向 query propagation
    → 每帧 ego 预测转换到 global 米制坐标
    → deterministic geometry fusion
    → scene 级 JSON / GeoJSON / PNG 大地图
```

最终验收标准：

- 输出 global 坐标为米制，不是 `[0, 1]` normalized 坐标。
- 同一配置、checkpoint 和 scene 重复运行结果确定。
- 不存在跨 scene query memory 泄漏。
- 相比无 memory 基线，不明显增加平行线误合并和跨线串扰。
- 时序模型相对逐帧 baseline 降低几何抖动和重复预测。

---

## 7. 推荐后续执行顺序

```mermaid
flowchart TD
    SMOKE[soft query propagation smoke training] --> FIX[修复运行时 shape/device/显存问题]
    FIX --> ASSIGN[实现 ID-aware controlled assignment]
    ASSIGN --> TRACKID[从 assignment 构造 track_id memory]
    TRACKID --> TLOSS[实现 ego-aligned temporal loss]
    TLOSS --> LIFE[实现 track 生命周期与配置开关]
    LIFE --> TEST[单元测试和短训练]
    TEST --> ABLATION[四组 ablation 正式训练]
    ABLATION --> SCENE[离线双向 scene 推理]
    SCENE --> MAP[融合输出 global 大地图]
```

当前最优先任务是先运行一次 `batch_size=1`、`queue_length=2` 的短时 smoke training；确认 forward 和 loss 链路稳定后，再实现 ID-aware assigner，避免在尚未跑通的基础上继续叠加 temporal loss。