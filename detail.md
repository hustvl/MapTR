# 当前 MapTR 单场景过拟合与离线建图 Pipeline

本文记录当前实际运行的端到端数据流、配置覆盖、时序 query propagation、离线双向推理与全局融合。当前诊断 scene 为 `0053e9c440a94c1b84bd9c4223efc4b0`，输入 infos 为 [`0053e9c440a94c1b84bd9c4223efc4b0_infos_temporal_train.pkl`](data/nuscenes/debug_one_scene/0053e9c440a94c1b84bd9c4223efc4b0_infos_temporal_train.pkl)。

> 重要：训练使用 [`data.train`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:48)，离线脚本使用 [`data.test`](tools/maptr/offline_scene_infer.py:68)。当前两者都指向上述同一份 40 帧单 scene infos。

```mermaid
flowchart TD
    A[单 scene temporal infos 共 40 帧] --> B[训练数据集]
    B --> C[连续两帧队列]
    C --> D[图像和地图 GT 管线]
    D --> E[当前帧 MapTR]
    C --> F[前帧无梯度 MapTR]
    F --> G[GT ID 约束的 track memory]
    G --> H[位姿补偿]
    H --> E
    E --> I[分类 点回归 方向损失]
    I --> J[epoch 100 checkpoint]
    J --> K[离线单帧前向]
    K --> L[正向和反向 scene runner]
    L --> M[global XY 观测]
    M --> N[去重 融合 端点拼接]
    N --> O[JSON PNG 局部诊断图]
```

## 1. 配置继承与最终实验设置

### 1.1 配置链

当前源配置按如下顺序继承：

1. [`maptr_tiny_r50_24e_temporal_one_scene_overfit.py`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:1)
2. [`maptr_tiny_r50_24e_temporal_smoke.py`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py:1)
3. [`maptr_tiny_r50_24e.py`](projects/configs/maptr/maptr_tiny_r50_24e.py:1)
4. [`custom_nus-3d.py`](projects/configs/datasets/custom_nus-3d.py:1) 与 [`default_runtime.py`](projects/configs/_base_/default_runtime.py:1)

MMCV 会先作为独立 Python 模块执行子配置，再合并父配置。因此子配置内立即求值的变量必须本地定义；这就是 [`img_norm_cfg`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:5)、[`class_names`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:9) 与 [`point_cloud_range`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:13) 都在子配置中重复声明的原因。

训练启动后，MMCV 会向工作目录保存一份**已展开的快照配置**：[`maptr_tiny_r50_24e_temporal_one_scene_overfit.py`](work_dirs/debug_temporal_overfit_one_scene/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:1)。若离线命令使用 `${WORK_DIR}/maptr_tiny_r50_24e_temporal_one_scene_overfit.py`，真正读取的是该快照，而不是 [`projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:1)。目前快照中的 train/test infos 已同步为 `0053...`。

### 1.2 当前核心超参数

| 范围 | 当前设置 | 来源 |
|---|---|---|
| 视觉 backbone | ResNet-50，最后 stage 输出 | [`model.img_backbone`](projects/configs/maptr/maptr_tiny_r50_24e.py:77) |
| 图像 neck | 单层 FPN，256 通道 | [`model.img_neck`](projects/configs/maptr/maptr_tiny_r50_24e.py:86) |
| BEV 尺寸 | 200 × 100 | [`bev_h_`](projects/configs/maptr/maptr_tiny_r50_24e.py:48) 与 [`bev_w_`](projects/configs/maptr/maptr_tiny_r50_24e.py:49) |
| BEV patch | X 为 -15 到 15m，Y 为 -30 到 30m | [`point_cloud_range`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:13) |
| 地图类别 | divider、ped_crossing、boundary，共 3 类 | [`map_classes`](projects/configs/maptr/maptr_tiny_r50_24e.py:27) |
| queries | 50 vectors × 20 points = 1000 point queries | [`num_vec`](projects/configs/maptr/maptr_tiny_r50_24e.py:99) 与 [`num_pts_per_vec`](projects/configs/maptr/maptr_tiny_r50_24e.py:100) |
| decoder | 6 层 | [`decoder.num_layers`](projects/configs/maptr/maptr_tiny_r50_24e.py:151) |
| temporal queue | 2 帧 | [`queue_length`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py:5) 与 [`data.train.queue_length`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:51) |
| batch | 每 GPU 1 个队列 | [`data.samples_per_gpu`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:46) |
| workers | 0 | [`data.workers_per_gpu`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:47) |
| training epochs | 100 | [`total_epochs`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:64) |
| GridMask | 关闭 | [`model.use_grid_mask`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:24) |
| temporal tracking | 最多 20 track vectors，启用 ID matching | [`model`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py:7) |

## 2. 单 scene infos 与数据集合同

### 2.1 infos 生成

[`create_one_scene_infos.py`](tools/maptr/create_one_scene_infos.py:23) 从一个原始 temporal infos pickle 读取 `infos`，按 `scene_token` 过滤、按 `frame_idx` 和 `timestamp` 排序，并把原始容器 metadata 保留到新 pickle。它不重写图像路径、`prev` token、`next` token 或位姿。

当前 scene 有 40 帧。其第一帧无法组成两帧训练队列；对 `queue_length=2` 而言，通常可形成 39 个当前帧训练样本。

### 2.2 train dataset 的两帧组队

数据集 [`prepare_train_data()`](projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:1091) 的逻辑：

1. 对传入的当前 index 追溯 `prev` token。
2. 利用 `token_to_index` 找前帧，并要求前帧与当前帧属于同一个 `scene_token`。
3. 若不能凑足 `queue_length=2`，直接返回 `None`。
4. 对 queue 中每一帧执行图像 pipeline 和 vector-map pipeline。
5. 调用 [`union2one()`](projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:1131)，将两帧图像、GT、global IDs 和 metadata 打包为一个训练样本。
6. 若返回 `None`，[`__getitem__()`](projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:1351) 会随机换 index 重试。

因此，虽然输入是完整 40 帧 scene，优化器每次看到的是**前帧加当前帧**的一个 queue，而非一次性输入整段 40 帧。

## 3. 训练阶段

### 3.1 每帧数据 pipeline

单场景训练配置覆盖了原始随机增强 pipeline，当前的 [`train_pipeline`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:30) 为：

```text
每帧 infos
  -> LoadMultiViewImageFromFiles
  -> LoadAnnotations3D
  -> ObjectRangeFilter
  -> ObjectNameFilter
  -> NormalizeMultiviewImage
  -> PadMultiViewImage
  -> DefaultFormatBundle3D
  -> CustomCollect3D
  -> vectormap_pipeline
```

各步骤职责：

1. [`LoadMultiViewImageFromFiles`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:31)：读取 6 个相机图像，转换为 float32。
2. [`LoadAnnotations3D`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:32)：提供标准 3D annotation 字段。此前遗漏此步骤时，后续采集 `gt_bboxes_3d` 会发生 `KeyError`。
3. [`ObjectRangeFilter`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:37)：使用当前 30m × 60m 的地图 patch 范围过滤对象。
4. [`ObjectNameFilter`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:38)：按照 10 个 detection 类别保留对象；该步骤属于原有框架 pipeline，并不决定 map 的 3 类标签。
5. [`NormalizeMultiviewImage`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:39)：以 ImageNet 风格 mean/std 标准化。
6. [`PadMultiViewImage`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:40)：补齐到 32 的倍数。
7. [`DefaultFormatBundle3D`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:41)：封装 tensor/DataContainer。
8. [`CustomCollect3D`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py:42)：采集 `gt_bboxes_3d`、`gt_labels_3d`、`img` 和 metadata。
9. [`vectormap_pipeline()`](projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:1063)：基于 `map_location` 与 `lidar2global` 从 NuScenes map 生成局部矢量 GT。它将：
   - 3 类标签放入 `gt_labels_3d`
   - `LiDARInstanceLines` 放入 `gt_bboxes_3d`
   - 跨帧全局实例标识放入 `gt_global_ids`

GT polyline 会在 [`LiDARInstanceLines.fixed_num_sampled_points`](projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:138) 中沿弧长重采样为 20 个点，并裁剪到 patch 边界。这与模型的 `num_pts_per_gt_vec=20` 一致。

### 3.2 前帧处理与 query propagation

训练入口为 [`MapTR.forward_train()`](projects/mmdet3d_plugin/maptr/detectors/maptr.py:276)。输入图像形状包含 queue 维度：

```text
img: batch 1 × queue 2 × cameras 6 × channels 3 × height × width
```

其训练时序流为：

```mermaid
flowchart LR
    A[前帧图像] --> B[no_grad 特征与 head forward]
    B --> C[预测 vector 与 decoder state]
    C --> D[使用前帧 GT 的 assignment]
    D --> E[挑选最多 20 个正样本 track vector]
    E --> F[lidar2global 位姿补偿至当前帧]
    F --> G[当前帧 decoder track queries]
    H[当前帧图像] --> I[特征 backbone FPN BEV encoder]
    I --> G
    G --> J[当前帧分类和点预测]
    J --> K[assignment 与 loss]
```

具体过程：

1. [`forward_train()`](projects/mmdet3d_plugin/maptr/detectors/maptr.py:320) 从 queue 中切出 `prev_img` 和最后的当前 `img`。
2. 对前帧，代码在 [`torch.no_grad()`](projects/mmdet3d_plugin/maptr/detectors/maptr.py:344) 作用域内提取图像特征并运行 head。这条前帧路径**没有反向梯度**。
3. [`build_track_memory()`](projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:459) 使用前帧预测和前帧 GT 执行 assigner；训练时只从 assignment positive vectors 中选 track，而不是单纯选高分 vector。
4. memory 保存每个 vector 的 20 个 decoder hidden query、20 个归一化 reference points、score、预测点，以及匹配到的 `track_ids` 与 `track_labels`。
5. [`_compensate_track_memory()`](projects/mmdet3d_plugin/maptr/detectors/maptr.py:240) 按 `inverse target_lidar2global × source_lidar2global` 将前帧 LiDAR 坐标的 reference points 变换到当前帧 LiDAR 坐标，再归一化回 `[0, 1]` patch 坐标。
6. [`_track_memory_valid_mask()`](projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:394) 仅保留有限分数、有限 reference 且至少一个点仍与当前 patch 相交的 vector；完全出界的 vector 会丢弃，边界相交 vector 不会被 clamp。
7. 当前帧仍会计算 `prev_bev`：[`obtain_history_bev()`](projects/mmdet3d_plugin/maptr/detectors/maptr.py:364) 从前帧图像生成 BEV history。随后当前帧在 [`forward_pts_train()`](projects/mmdet3d_plugin/maptr/detectors/maptr.py:376) 中使用该 BEV 和 `prev_track_info`。

### 3.3 模型前向

当前帧的模型骨架：

```text
6 camera images
  -> ResNet-50
  -> FPN 256 channels
  -> BEVFormer encoder
     temporal self-attention
     geometry spatial cross-attention
  -> MapTR decoder 6 layers
     self-attention
     deformable cross-attention
  -> vector classification branch
  -> point regression branch
```

head 的关键行为：

- [`MapTRHead.forward()`](projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:204) 会验证 memory 形状和 patch 有效性。
- 对 `instance_pts` embedding，detect vectors 和 propagated track vectors 都以**完整 vector 单位**组合：每个 vector 始终对应 20 个 point queries，见 [`instance_pts` 分支](projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:241)。
- 不管 track 数量是多少，总 decoder query 数保持 `50 × 20 = 1000`，见 [`object_query_embeds` 断言](projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:263)。
- 6 个 decoder layers 的每层输出 50 个 vector 类别 logits 和 `50 × 20 × 2` 归一化点坐标，输出字段为 [`all_cls_scores`](projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:356) 与 [`all_pts_preds`](projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:360)。

### 3.4 当前帧监督与 loss

对当前帧，[`_get_target_single()`](projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:569) 调用 `MapTRAssigner`：

- classification cost：FocalLossCost，权重 2
- bbox L1 与 GIoU：当前权重为 0
- ordered point L1 cost：权重 5
- ID matching：在 temporal smoke 配置中启用，几何门控为 5m

损失设置来自 [`pts_bbox_head`](projects/configs/maptr/maptr_tiny_r50_24e.py:185)：

| 损失 | 权重 | 实际作用 |
|---|---:|---|
| Focal 分类损失 | 2.0 | 区分 3 个 map 类别与背景 |
| bbox L1 | 0.0 | 关闭 |
| GIoU | 0.0 | 关闭 |
| point L1 | 5.0 | 主几何监督 |
| point 方向余弦损失 | 0.005 | 很弱的几何方向正则 |

前帧路径不计算 loss；优化器只接收**当前帧** loss 的梯度。前帧 prediction 仅作为 detached query memory 条件输入。

此外，每 iteration 会记录 `temporal.memory_present`、`temporal.num_track_vectors`、`temporal.forced_match_count`、`temporal.hungarian_match_count` 等不参与反传的诊断标量，见 [`diagnostic_values`](projects/mmdet3d_plugin/maptr/detectors/maptr.py:392)。

## 4. checkpoint 与离线推理

### 4.1 checkpoint

训练目录中已有 [`epoch_10.pth`](work_dirs/debug_temporal_overfit_one_scene/epoch_10.pth)、[`epoch_20.pth`](work_dirs/debug_temporal_overfit_one_scene/epoch_20.pth) 到 [`epoch_100.pth`](work_dirs/debug_temporal_overfit_one_scene/epoch_100.pth)，且 [`latest.pth`](work_dirs/debug_temporal_overfit_one_scene/latest.pth) 当前对应 epoch 100。

### 4.2 offline entrypoint

离线入口为 [`offline_scene_infer.py`](tools/maptr/offline_scene_infer.py:251)：

1. [`Config.fromfile()`](tools/maptr/offline_scene_infer.py:253) 读取传入的源配置或工作目录快照配置。
2. `--cfg-options` 覆盖配置，例如 score threshold 与 fusion min score。
3. [`configure_test_dataset()`](tools/maptr/offline_scene_infer.py:66) 明确构造 `cfg.data.test`，设为 `test_mode=True`。
4. [`build_loaded_model()`](tools/maptr/offline_scene_infer.py:78) 关闭 pretrained/train_cfg，创建模型，加载 checkpoint，切到 `eval()`。
5. [`dataset.iter_scene_frames()`](tools/maptr/offline_scene_infer.py:279) 按 scene 和严格 `frame_idx` 顺序返回不含图像的 frame contract。
6. `--scene-token` 过滤 scene；其值必须与 `cfg.data.test.ann_file` 中实际 infos 的 scene token 一致。

### 4.3 离线每帧推理

对每一帧，[`prepare_frame_data()`](tools/maptr/offline_scene_infer.py:112) 用 test pipeline 读取图像、collate 后 scatter 到 GPU。[`infer_frame()`](tools/maptr/offline_scene_infer.py:131) 会：

- 解包 `img_metas` 与 image tensor
- 将 `prev_bev_exists=False`
- 清零 `can_bus` 的平移与 yaw 增量
- 调用 [`MapTR.offline_forward_frame()`](projects/mmdet3d_plugin/maptr/detectors/maptr.py:375)

因此，离线运行中不复用普通 `forward_test()` 的模块级 `prev_frame_info`；BEV temporal memory 被禁用，唯一明确传播的时序状态是 OfflineSceneMapper 自己持有的 **decoder query memory**。

## 5. 离线双向 query propagation 与坐标变换

[`OfflineSceneMapper`](projects/mmdet3d_plugin/maptr/offline/scene_mapper.py:18) 对整个 scene 跑两遍：

```text
帧 0 -> 帧 1 -> ... -> 帧 39
帧 39 -> 帧 38 -> ... -> 帧 0
```

每个方向都从 `memory=None` 开始，互不共享状态，见 [`reconstruct_scene()`](projects/mmdet3d_plugin/maptr/offline/scene_mapper.py:147)。

一个方向的循环在 [`_run_direction()`](projects/mmdet3d_plugin/maptr/offline/scene_mapper.py:128)：

1. 若存在上一帧 memory，调用 [`_propagate_memory()`](projects/mmdet3d_plugin/maptr/offline/scene_mapper.py:87) 将 query reference 从 source `lidar2global` 变换到 target `lidar2global`。
2. 对当前帧运行 `infer_frame(frame, memory)`。
3. 对当前帧 logits 取 `sigmoid`，每 vector 取最大类别分数；超过 `offline_scene_mapping.score_threshold` 的 vector 被保留，见 [`_vectors_from_outputs()`](projects/mmdet3d_plugin/maptr/offline/scene_mapper.py:113)。
4. 保留 vector 的 normalized XY 通过 [`denormalize_ego_points()`](projects/mmdet3d_plugin/maptr/offline/geometry.py:79) 变回 LiDAR ego 坐标，公式为：

```text
x_ego = x_norm × 30 + -15
y_ego = y_norm × 60 + -30
```

5. 每个 vector 的全部点利用当前帧 `lidar2global` 转成 global XY，转换实现为 [`ego_points_to_global()`](projects/mmdet3d_plugin/maptr/offline/geometry.py:46)。
6. 用当前 head 输出调用 [`build_track_memory()`](projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:459)。离线没有 GT 输入，因此它按分数与有效 patch reference 选择最多 20 个 track vectors。

## 6. global 融合与 PNG

正向与反向的观测合并后进入 [`DeterministicSceneFusion.fuse()`](projects/mmdet3d_plugin/maptr/offline/geometry.py:245)：

1. 过滤 `score < fusion.min_score` 的 observations。
2. 同类别候选先通过 bbox gap，阈值为 2m。
3. 再计算重采样到 64 点后的方向不变对称 Chamfer distance，阈值为 1m，见 [`_matches()`](projects/mmdet3d_plugin/maptr/offline/geometry.py:158)。
4. 用 Union-Find 把相似 observations 聚类。
5. 每个 cluster 选最高置信 anchor，统一 polyline 方向，按 score 加权平均 64 个重采样点。
6. 以端点距离小于 2.5m、切线 cosine 大于等于 0.8 的条件执行贪心拼接，见 [`_stitch_by_endpoints()`](projects/mmdet3d_plugin/maptr/offline/geometry.py:185)。
7. 输出 JSON，字段包括 class label、global coordinates、confidence、source_frames、observation_count，见 [`scene_features_to_json()`](projects/mmdet3d_plugin/maptr/offline/scene_mapper.py:167)。
8. 若指定 `--visualize`，[`save_scene_visualization()`](tools/maptr/offline_scene_infer.py:214) 将 fusion 后 vectors 画成当前所见的 scene PNG。
9. 若指定 `--diagnostic-frames 5`，[`save_frame_diagnostic()`](tools/maptr/offline_scene_infer.py:160) 保存前 5 个正向帧：实线为 GT，虚线为 threshold 0.5 的本地预测。

## 7. 当前输出为何杂乱

当前 scene PNG 不应直接用于判断网络问题，因为它已经经过：双向推理、每帧阈值筛选、坐标转换、跨帧聚类、重采样平均和端点拼接。

但局部诊断图直接显示 fusion 前的原始单帧预测：

- 首帧局部图 [`000_3481dbfd65864925b4a4b2d6b7256d44_local.png`](work_dirs/debug_temporal_overfit_one_scene/diagnose_epoch1/frame_diagnostics/000_3481dbfd65864925b4a4b2d6b7256d44_local.png) 的少数虚线大体接近 GT。
- 第五帧局部图 [`004_623e58c15be546b39a36796a5b03d18f_local.png`](work_dirs/debug_temporal_overfit_one_scene/diagnose_epoch1/frame_diagnostics/004_623e58c15be546b39a36796a5b03d18f_local.png) 已出现大量跨越 patch 的错误虚线；这些错误在 fusion 前已存在。
- 当前融合诊断 [`0053..._diagnostics.json`](work_dirs/debug_temporal_overfit_one_scene/diagnose_epoch1/0053e9c440a94c1b84bd9c4223efc4b0_diagnostics.json:1) 显示输入 1389 条 observations，中位长度约 59.1m，最大约 449.5m；融合后仍有 170 条 feature，中位长度约 64.8m，最大约 600.2m。这说明输入预测本身含有远超 30m × 60m 局部 patch 预期的长而错乱的 polyline，fusion 只能做去重或错误拼接，不能校正网络输出。

因此当前优先级是：

```text
先检查训练 loss 与 checkpoint 收敛
  -> 再验证单帧预测是否贴合 GT
  -> 再隔离 temporal query propagation
  -> 最后才调 fusion 参数
```

在局部图的虚线能稳定贴合实线之前，单独收紧 `score_threshold`、`min_score`、Chamfer 或 endpoint threshold 只会隐藏部分错误，不会修复根因。

## 8. 当前可复现命令

训练：

```bash
python tools/train.py \
  projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py \
  --work-dir work_dirs/debug_temporal_overfit_one_scene \
  --seed 0 --deterministic --no-validate
```

离线诊断建议显式使用源配置，避免误用旧快照：

```bash
python tools/maptr/offline_scene_infer.py \
  projects/configs/maptr/maptr_tiny_r50_24e_temporal_one_scene_overfit.py \
  work_dirs/debug_temporal_overfit_one_scene/epoch_100.pth \
  work_dirs/debug_temporal_overfit_one_scene/diagnose_epoch100 \
  --scene-token 0053e9c440a94c1b84bd9c4223efc4b0 \
  --max-scenes 1 --device cuda:0 --visualize --diagnostic-frames 5 \
  --cfg-options offline_scene_mapping.score_threshold=0.4 \
    offline_scene_mapping.fusion.min_score=0.4
```
