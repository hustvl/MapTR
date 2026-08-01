# MapTR 离线大地图：BEV Feature 缓存与按需 Tile 融合实施计划

## 1. 目标与边界

目标是在不重复执行每帧 MapTR decoder 的前提下，从一个 NuScenes scene 的多帧多相机输入生成一份全局矢量大地图。

最终流水线分为两个可独立运行、可中断恢复的离线阶段：

1. **特征缓存阶段**：逐帧执行图像 backbone、neck 与 BEV encoder，保存 decoder 前的 `bev_embed` 和几何元数据到磁盘。
2. **全局 atlas 阶段**：将所有缓存帧的 BEV feature 一次性 warp、融合并写入统一 global raster atlas；atlas 是后续唯一 feature 数据源。
3. **地图推理阶段**：从 atlas 按连续、无输出重叠的规则网格切出 decoder tile。tile 可额外读取 halo 作为上下文，但每个 global core cell 只能属于一个 tile；只运行一次 MapTR decoder，转换为 global vector 后输出 scene JSON。

> **2026-07 修正：** 初版曾错误实现为每个 tile 单独从附近 frame cache 重新 warp/融合。这使相邻 tile 虽然局部可用，但并非从同一个连续 atlas 切出，且 decoder tile 之间仍存在大量重叠。该方案已废弃，后续实现必须以本节定义的 atlas-first 路线为准。

不在第一期范围内：

- 端到端重新训练或微调 MapTR；
- 为无任何观测的区域生成地图要素；
- 全局 north-up 的单个连续 dense feature tensor；
- 逐 tile 的 temporal query memory；
- 消除图像 backbone 或 BEV encoder 的逐帧计算。

第一期遵守以下约束：

- 输入 tile 物理范围、分辨率、通道数必须与 checkpoint 训练时相同；
- 复用现有的 `pc_range`、MapTR query、decoder 与预测 head 权重；
- tile 输入没有充分观测时宁可跳过，不用零特征伪造观测；
- 最终地图仅由有有效视觉特征支持的区域构成，并显式输出 coverage 诊断。

## 2. 当前实现与目标架构的对应关系

当前逐帧离线流程的入口是 [`offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py)。它通过 [`MapTR.offline_forward_frame()`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py:492) 完整执行 `extract_feat -> pts_bbox_head -> decoder`。当前输出由 [`OfflineSceneMapper`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py:18) 转为 global vector，再由 [`DeterministicSceneFusion`](../projects/mmdet3d_plugin/maptr/offline/geometry.py:137) 去重与端点拼接。

现有 [`MapTRHead.forward()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:203) 已具有 [`only_bev`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:285) 分支，可在不执行 decoder 的情况下得到 `bev_embed`。当前配置规定：

| 参数 | 当前值 | 来源 |
|---|---:|---|
| 局部 x 范围 | -15m 到 15m | [`maptr_tiny_r50_24e.py`](../projects/configs/maptr/maptr_tiny_r50_24e.py:12) |
| 局部 y 范围 | -30m 到 30m | [`maptr_tiny_r50_24e.py`](../projects/configs/maptr/maptr_tiny_r50_24e.py:12) |
| BEV 高度 | 200 cells | [`maptr_tiny_r50_24e.py`](../projects/configs/maptr/maptr_tiny_r50_24e.py:48) |
| BEV 宽度 | 100 cells | [`maptr_tiny_r50_24e.py`](../projects/configs/maptr/maptr_tiny_r50_24e.py:49) |
| embedding 维度 | 256 | [`maptr_tiny_r50_24e.py`](../projects/configs/maptr/maptr_tiny_r50_24e.py:42) |
| BEV 分辨率 | 0.3m 每 cell | 由范围和尺寸推导 |

目标架构：

```mermaid
flowchart LR
    A[单 scene 的多帧图像] --> B[逐帧图像编码与 BEV encoder]
    B --> C[磁盘 frame feature cache]
    C --> D[轨迹自适应 tile 规划]
    D --> E[按 tile 查询邻近帧]
    C --> E
    E --> F[直接 warp 到 tile 局部坐标并加权融合]
    F --> G{核心区 coverage 合格}
    G -- 否 --> H[跳过并记录 coverage 缺口]
    G -- 是 --> I[MapTR decoder 与 cls/reg 分支]
    I --> J[tile local vectors]
    J --> K[转 global 坐标]
    K --> L[去重与端点拼接]
    L --> M[scene global vector map]
```

## 3. 核心设计决定

### 3.1 使用逐帧 feature cache 构建一次性 global feature atlas

逐帧 cache 仍是 encoder 的可复用中间产物，但**不允许在 tile 推理阶段重新融合 frame feature**。cache builder 完成后，必须单独运行 atlas builder：

1. 为 scene 建立固定 north-up global raster，分辨率固定为原 BEV 的 0.3m。
2. 每帧 feature cell 经 `ego -> global` 变换，按双线性 splat 累加到 atlas 的 `feature_sum` 与 `weight_sum`。
3. 归一化后写入磁盘分块 atlas；每个 global cell 的 feature 在整个 scene 中只融合一次。
4. 推理阶段只读取 atlas，不读取逐帧 feature 文件。

这样所有相邻 decoder tile 从同一张连续 feature map 取值，消除了“每 tile 再融合一次”造成的 feature 不一致；地图空间位置只需要被 decoder 覆盖一次。

atlas 存储采用 fixed north-up block：

```text
<atlas_root>/<scene_token>/
  manifest.json
  blocks/
    block_x_000_y_000.npz
    block_x_000_y_001.npz
```

每个 block 至少保存 `feature_sum`、`weight_sum`、`valid_mask`、`observation_count`、global block origin 与 resolution。构建时使用 FP32 累积；最终 `feature` 可保存 FP16，但 `weight_sum` 与 mask 必须保留。

### 3.2 tile 在 atlas 上连续切分，core 不重叠

atlas tile 不再按轨迹 yaw 排布，而是沿 atlas 的 global X/Y raster 划分连续 core 网格。每个 decoder 输入 tile 的尺寸仍为原模型 30m × 60m，但它由以下两个区域组成：

- **core**：唯一归属区域。core 网格严格不重叠；只接受中点落在本 core 的 vector。
- **halo**：从相邻 atlas block 额外采样的上下文，不拥有输出。halo 可以与相邻 tile 相同，但不触发重复输出。

由于原 MapTR 训练输入是局部 ego-oriented patch，而 global atlas 为 north-up，第一版将 tile yaw 固定为 0。必须新增 north-up tile 校准/微调风险诊断；若冻结 checkpoint 精度不可接受，下一步是随机 yaw atlas tile 微调，而不是恢复每 tile frame 重融合。

初始配置建议：

| 参数 | 建议初值 | 说明 |
|---|---:|---|
| atlas resolution | 0.3m | 严格匹配 encoder 输出 |
| decoder input | 30m × 60m | 严格匹配 checkpoint |
| core 尺寸 | 18m × 48m | 输入减去四周 6m halo |
| core X/Y stride | 18m / 48m | 与 core 完全一致，禁止重叠 |
| tile halo | 6m | 仅作为 decoder 上下文 |
| core coverage 门限 | 0.90 | core 缺失则跳过 tile |
| context coverage 门限 | 0.60 | 记录质量，但不扩大输出所有权 |

### 3.3 coverage 是一等数据

每个 source frame cache 必须存储 `valid_mask` 或可信度 mask。融合后，每个 tile 同时得到：

- `feature_tile`：`[C, H, W]`；
- `weight_tile`：`[1, H, W]`；
- `valid_tile`：`[1, H, W]`；
- `source_frame_ids`：参与该 tile 融合的帧；
- `core_coverage` 与 `context_coverage`。

不允许仅根据 feature 是否为零判断 coverage，因为 encoder 可以在无直接可见证据区域产生非零 feature。

第一版 `valid_mask` 可使用保守的局部 BEV rectangular footprint 作为最小实现；必须在 manifest 标明其为 `footprint` 近似。后续可替换为基于相机投影、深度有效性或 BEV encoder 可见性产生的更精确 mask。

### 3.4 融合发生在 tile 局部坐标系

每个 source BEV cell center 经 source `ego2global` 变换到 global，再经 `inverse(tile2global)` 变换到 tile-local：

```text
source ego XY -> global XY -> tile-local XY
```

feature 以双线性 forward splat 写入 tile-local grid：

```text
feature_sum[target] += source_feature * source_valid * splat_weight * confidence_weight
weight_sum[target] += source_valid * splat_weight * confidence_weight
feature_tile = feature_sum / max(weight_sum, eps)
```

初版 `confidence_weight = 1`。下一步实验项为基于 source cell 到 ego 原点距离的衰减权重。

未覆盖的 cell 保持为 0，同时由 `valid_tile` 指示无效；只有核心 coverage 达门限的 tile 才进入 decoder。输入 decoder 前不扩展 feature channel；coverage 只用于门控、诊断与结果标记，避免改变 checkpoint 输入维度。

## 4. 文件与模块修改计划

### 4.1 新增离线 feature cache 模块

新增目录 [`projects/mmdet3d_plugin/maptr/offline/`](../projects/mmdet3d_plugin/maptr/offline/) 下的模块：

| 新文件 | 职责 |
|---|---|
| `feature_cache.py` | frame cache 的数据合同、序列化、加载、manifest 读写与完整性校验 |
| `tile_geometry.py` | 轨迹重采样、tile pose、tile footprint、坐标变换、coverage 核心区计算 |
| `tile_fusion.py` | spatial index 查询、frame BEV 到 tile-local 的向量化双线性 splat、加权归一化 |
| `tile_mapper.py` | scene tile 推理编排、coverage 门控、local vector 转 global、调用 fusion |
| `test_feature_cache.py` | cache 的 round-trip、dtype/shape/manifest 校验 |
| `test_tile_geometry.py` | pose、弯道 tile 加密、坐标往返、核心区判定测试 |
| `test_tile_fusion.py` | 单帧 identity、平移、旋转、双帧加权与 coverage 测试 |
| `test_tile_mapper.py` | mock decoder 的端到端 scene tile 编排测试 |

保持已有 [`geometry.py`](../projects/mmdet3d_plugin/maptr/offline/geometry.py) 的全局 vector 几何与 [`scene_mapper.py`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py) 的逐帧基线路径不变。新的 tile 路径与旧路径并存，便于 A/B 比较和回归。

### 4.2 拆分模型接口

修改 [`maptr.py`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py)：

1. 新增 `offline_extract_bev(img, img_metas, points=None)`：
   - 复用现有 `extract_feat`；
   - 按 `fusion` modality 提取 lidar feature；
   - 调用 head 的 feature-only 方法；
   - 不修改 `prev_frame_info`；
   - 返回 decoder 前 `bev_embed`，并约定 shape 为 `[B, H*W, C]`。

2. 新增 `offline_decode_bev(bev_embed, img_metas)`：
   - 只调用 head 的外部 BEV decode 接口；
   - 固定 `prev_track_info=None`；
   - `img_metas` 只提供 decoder 仍需要的 batch/坐标合同，不触发 image feature 计算。

修改 [`maptr_head.py`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py)：

1. 从现有 `forward` 拆出私有 helper：
   - `_build_decoder_queries`：生成 detect query 与 reference points；
   - `_decode_bev_embed`：接收 `[B, H*W, C]`，执行 decoder 与 cls/reg branches；
   - `_format_decoder_outputs`：形成与旧路径完全一致的 `outs` 字典。

2. 新增公开 `decode_from_bev(bev_embed, img_metas, prev_track_info=None)`：
   - 校验 batch、dtype、token 数 `H*W` 与 channels；
   - 首版仅支持 `prev_track_info=None`；若非空明确报错以避免错误复用帧级 query memory；
   - 调用 decoder helper。

3. 重构后已有 `forward` 必须继续完整执行 encoder + decoder，并在 `only_bev=True` 时保持当前行为，不改变普通训练、测试和旧离线推理。

修改 [`transformer.py`](../projects/mmdet3d_plugin/maptr/modules/transformer.py)：

- 新增 `decode_from_bev_features`，复用现有 decoder 前后段逻辑；或由 head 直接复用 transformer 内部 decoder 与 reference-point 构造逻辑。
- 选择以**最少复制**为优先：抽取现有 332–370 行的 decoder 逻辑为可由完整 transformer forward 和外部 BEV 路径共同调用的 helper。
- 保证完整 `transformer.forward` 的数值输出在重构后不变。

### 4.3 feature cache 数据合同与磁盘布局

每个 scene 一个目录：

```text
<cache_root>/<scene_token>/
  manifest.json
  spatial_index.json
  frames/
    000000.npz
    000001.npz
  diagnostics/
    extraction_summary.json
```

每个 frame `.npz` 保存：

| 字段 | dtype | shape | 说明 |
|---|---|---|---|
| `bev_embed` | float16 | `[H, W, C]` | decoder 前 feature，磁盘存 FP16 |
| `valid_mask` | uint8 | `[H, W]` | 0 或 1 的可观测性近似 |
| `ego2global` | float64 | `[4,4]` | 明确 source ego 到 global 变换 |
| `frame_idx` | int32 | scalar | scene 内唯一顺序 |
| `timestamp` | int64 | scalar | 原始时间戳 |
| `sample_idx` | string | scalar | NuScenes sample 标识 |
| `pc_range` | float32 | `[6]` | 防止配置不一致读取 |
| `grid_shape` | int32 | `[2]` | `[H,W]` |
| `embed_dims` | int32 | scalar | C |
| `cache_version` | int32 | scalar | 读取兼容性控制 |

`manifest.json` 保存：

- scene token、模型 config 的绝对内容 hash、checkpoint hash；
- `pc_range`、`bev_h`、`bev_w`、`embed_dims`、分辨率；
- frame 数、frame ID 列表、提取状态与失败帧；
- dtype、cache version；
- 生成命令、生成时间；
- `valid_mask_mode` 与所有融合参数；
- cache 是否已完整写入的 completion flag。

`spatial_index.json` 保存 global coarse block 到 frame IDs 的映射：

- block 边长默认 30m；
- 每帧用 transform 后的 BEV 四角 global bbox 计算覆盖 block；
- 查询 tile 时以 tile 四角 bbox 扩展 halo 后检索候选帧；
- index 只是候选预筛，不替代 tile-local 的精确像素 coverage。

写入策略：先写临时文件，再原子 rename；最后才更新 manifest 的 frame completion 状态。支持 `--resume` 跳过经 shape/hash 校验已完成的帧。

### 4.4 新增命令行工具

新增 [`tools/maptr/cache_scene_bev_features.py`](../tools/maptr/)：

```bash
python tools/maptr/cache_scene_bev_features.py \
  projects/configs/maptr/maptr_tiny_r50_24e.py \
  work_dirs/maptr/latest.pth \
  work_dirs/scene_bev_cache \
  --scene-token SCENE_TOKEN \
  --device cuda:0
```

职责：加载 config/checkpoint/dataset，复用 [`prepare_frame_data`](../tools/maptr/offline_scene_infer.py:115) 的单帧数据处理约定，按严格 scene 顺序调用 `offline_extract_bev`，写入 cache 和 spatial index。

新增 [`tools/maptr/infer_scene_from_bev_cache.py`](../tools/maptr/)：

```bash
python tools/maptr/infer_scene_from_bev_cache.py \
  projects/configs/maptr/maptr_tiny_r50_24e.py \
  work_dirs/maptr/latest.pth \
  work_dirs/scene_bev_cache/SCENE_TOKEN \
  work_dirs/tile_scene_maps \
  --device cuda:0 \
  --save-tile-diagnostics
```

职责：读取 manifest，验证 checkpoint/config 兼容性，生成 tiles，动态融合 tile feature，coverage 门控，调用 `offline_decode_bev`，转换 global vectors，调用 scene fusion，写 JSON/PNG/诊断。

不修改 [`offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py) 的现有语义；它继续作为逐帧 decoder baseline。

### 4.5 配置项

在 [`maptr_tiny_r50_24e.py`](../projects/configs/maptr/maptr_tiny_r50_24e.py) 新增独立的 `offline_feature_tiling` 配置块，不与现有 `offline_scene_mapping` 混用：

```python
offline_feature_tiling = dict(
    cache_version=1,
    storage_dtype='float16',
    valid_mask_mode='footprint',
    spatial_index_block_size_m=30.0,
    tile_stride_m=15.0,
    curve_tile_stride_m=8.0,
    curve_heading_threshold_deg=8.0,
    tile_halo_m=6.0,
    core_coverage_threshold=0.90,
    context_coverage_threshold=0.60,
    min_source_frames=1,
    confidence_weight_mode='uniform',
    radial_weight_scale_m=None,
    fusion_eps=1e-6,
    decode_batch_size=1,
    output_score_threshold=0.05,
    save_tile_diagnostics=False,
)
```

所有 CLI 运行时参数均可通过 `--cfg-options` 覆盖。任何 tile 尺寸和分辨率参数都不得允许与 `pts_bbox_head` 的 BEV shape 和 `pc_range` 冲突；启动时显式校验。

## 5. 实施阶段与验收门禁

### 阶段 A：重构模型且保持逐帧结果一致

实施：

1. 添加 `offline_extract_bev` 与 `decode_from_bev`。
2. 从现有 full forward 抽取共享 decoder helper。
3. 使用一帧真实输入比较：
   - `offline_forward_frame(..., track_memory=None)`；
   - `offline_extract_bev -> offline_decode_bev`。

验收门禁：

- `all_cls_scores`、`all_pts_preds` shape 完全一致；
- FP32 条件下最大绝对差小于 `1e-5`，FP16 wrapper 条件下阈值单独记录；
- 原有 [`test_track_memory.py`](../projects/mmdet3d_plugin/maptr/dense_heads/test_track_memory.py) 与 [`test_scene_mapper.py`](../projects/mmdet3d_plugin/maptr/offline/test_scene_mapper.py) 通过；
- 训练/标准评估路径不修改结果。

若该门禁未通过，不进入缓存或 tile 阶段。

### 阶段 B：frame cache 的写盘与读盘回归

实施：

1. 完成 cache 数据结构、manifest、原子写入和 `--resume`。
2. 对一个 frame 写盘后读回。
3. 从 cache 恢复为 GPU tensor，直接调用 `offline_decode_bev`。

验收门禁：

- manifest shape、`pc_range`、checkpoint/config hash 校验有效；
- FP16 cache 的 feature 恢复误差在可接受范围并记录；
- cache decode 与未落盘的 decoder 输出相对 score/point 误差满足预设阈值；
- 同一命令重复运行时不会损坏已完成 frame；
- 缺失或半写入文件能明确失败或自动重建，不静默使用。

### 阶段 C：单帧 identity tile 回归

实施：

1. 对某个原始 frame，构造中心与 yaw 完全等于该 frame ego pose 的 tile。
2. 只选择该 frame 作为 source。
3. 执行 source-to-tile warp，读取 tile 后 decode。

验收门禁：

- identity pose 情况下 warp 不改变有效中心区的 feature；
- tile feature 与原始 `[H,W,C]` 仅有 layout reshape 差异；
- tile decoder 输出与该 frame 的 baseline 输出匹配；
- 该测试固定 BEV 的 H/W 与 x/y 映射，防止轴交换或翻转错误。

### 阶段 D：构建连续 global feature atlas

实施：

1. 使用 cache manifest 计算 scene global bbox、north-up raster origin 与 block 划分；
2. 实现每帧 feature 的一次性 global forward splat；
3. 为 block 写入 FP32 `feature_sum/weight_sum`，完成后归一化为 atlas feature；
4. 写入 atlas `valid_mask`、`observation_count` 和 coverage 可视化；
5. 完成后 tile 推理工具不再加载 frame cache。

验收门禁：

- 平移与纯旋转 toy case 的 global cell 坐标正确；
- 两个相同 feature source 在同一 global cell 融合后 feature 不变；
- 不同权重 source 等于显式加权平均；
- 相邻 atlas block 的共享边界无一 cell gap、无一 cell 重复偏移；
- 同一 global atlas slice 多次读取逐元素一致；
- 无观测 cell 的 mask 必须为 0，不能由零 feature 伪装为有效。

### 阶段 E：无重叠 atlas tile 解码、全局拼接与诊断

实施：

1. 将 north-up atlas slice 的局部预测按 tile `tile2global` 变为 global；
2. tile core 编号作为 `source_tiles`，每一条 vector 按中点只归属一个 core；
3. 仅对 tile 边界的剩余重复做保守 [`DeterministicSceneFusion.fuse`](../projects/mmdet3d_plugin/maptr/offline/geometry.py:245)，不能把它当作解决大面积 tile overlap 的主机制；
4. 输出 scene JSON、global PNG、atlas coverage PNG、core ownership PNG 与 `tile_diagnostics.json`。

验收门禁：

- 所有输出 vector 都带 tile provenance；
- 相邻 tile 重复预测被正确去重；
- 相邻 fragment 仅在同类别、近端点与切线对齐时拼接；
- 任何 global core cell 只被一个 decoder tile 声明拥有；
- 转弯场景无规则大片空洞的伪预测；
- 与旧逐帧 baseline 对同一 scene 输出数量、长度分布、coverage、运行时间和可视化并列比较。

## 6. 关键算法细节

### 6.1 H/W 与局部 XY 的标准化

实现开始时必须建立唯一的 grid 合同：

- `row` 对应局部哪一个物理轴；
- `col` 对应局部哪一个物理轴；
- 坐标原点对应 feature grid 的哪个角；
- tensor 的 y 轴向下是否与 ego y 轴同向；
- source/tile/global 之间使用 row-vector 还是 column-vector 齐次变换。

必须用现有 [`ego_points_to_global`](../projects/mmdet3d_plugin/maptr/offline/geometry.py:46) 作为单点变换黄金基准，并编写以下测试：

- 四个 BEV 角点在 identity pose 下位置正确；
- yaw 为 90° 时四角顺序正确；
- `source -> global -> source` 数值往返正确；
- 从 source BEV 写入同 pose tile 时不存在转置、镜像或一格偏移。

### 6.2 tile pose

每个 tile 数据结构：

```text
TilePose:
  tile_id
  center_global_xy
  yaw_rad
  tile2global 4x4
  global2tile 4x4
  core_bounds_local_xy
  source_frame_ids
  core_coverage
  context_coverage
```

`tile2global` 是使用 tile 中心和轨迹切线 yaw 构造的局部 x-forward/y-left 到 global 变换。它与 frame `ego2global` 同一几何约定。

轨迹 yaw 的估计采用临近平移差分；车辆静止或相邻位置过近时回退到原始 ego yaw。对 yaw 做 unwrap 与局部平滑，防止角度跨 ±π 时 tile 旋转跳变。

### 6.3 vector 核心区筛选

MapTR 输出 normalized local points 后：

1. 按 `pc_range` 反归一化；
2. 对每条 polyline 计算点到 tile 边缘距离；
3. 完全在核心区的 vector 作为稳定观测；
4. 与边界相交但在核心区有长度的 vector 标记为 fragment；
5. 完全在 halo 的 vector 丢弃；
6. 全部通过 tile pose 转到 global，再进入融合器。

首版只使用稳定 vector，确保可解释性。fragment stitching 作为阶段 E 中的可配置扩展；它不应阻塞首个端到端结果。

### 6.4 tile 批处理

不同 tile 读取的 source frame 集合和有效区域不同，第一版采用 `decode_batch_size=1`，降低实现复杂度并保证诊断可追溯。后续仅对 feature shape 相同、coverage 合格且已在 GPU 上准备好的 tile 做 decoder batch 化。

缓存 I/O 先使用 CPU NumPy + pinned-memory + 非阻塞 GPU 上传；不要在初版把所有 frame feature 同时放入 GPU。

## 7. 可视化、日志与评估

新增每 scene 的诊断产物：

```text
<out_dir>/<scene_token>/
  map.json
  global_vectors.png
  tile_coverage.png
  tile_diagnostics.json
  tile_features/
    tile_000123.npz
  overlays/
    tile_000123.png
```

`tile_diagnostics.json` 至少包含：

- tile ID、center、yaw、stride 原因、候选 source 数、实际 source IDs；
- `core_coverage`、`context_coverage`、coverage fail 原因；
- feature/weight 的有限值统计；
- decoder 前后耗时；
- vector 数、分数统计、核心区保留数、fragment 数、丢弃数；
- fusion 前后 vector count。

比较基线：

- 旧 [`offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py) 逐帧 decoder + fusion；
- 新 cache + tile decoder + fusion。

统一报告：

- scene 总 encoder 帧数；
- decoder 调用次数；
- 每 tile source frame 数；
- core/context coverage 分布；
- 输出 vector 数、总长度、类别分布；
- 重复抑制与 stitch 数量；
- cache 磁盘大小、cache 读写耗时、tile 融合耗时、decoder 耗时；
- 若有 GT，报告 MapTR 标准 map 指标及 coverage 分层指标。

## 8. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| learned BEV feature 不严格旋转等变 | 转弯 tile 融合质量下降 | 首先做单帧 identity 与小 yaw 增量验证；tile 朝向跟随轨迹；必要时后续微调 |
| tile 空角或未覆盖区域 | decoder 在伪 feature 上输出 | valid mask、核心 coverage 门控、只输出核心区、跳过未知区域 |
| H/W、轴向、坐标原点不一致 | 地图旋转/镜像/平移错误 | 阶段 C identity 回归是硬门禁；写四角与 90° 旋转单元测试 |
| FP16 feature cache 损失 | 输出与在线不一致 | cache decode 回归；必要时允许 FP32 cache debug 模式 |
| 磁盘占用大 | scene 批量处理受限 | 单帧压缩、可配置 dtype、完成后清理临时文件、可选按 scene 删除 cache |
| frame 数过多导致 tile 融合慢 | 离线效率下降 | spatial index 预筛、tile footprint 精确相交、按 coverage 排序并限制 source 数作为后续优化 |
| 特征融合模糊 | 线要素边界变差 | 初版 uniform；实验距离/视角权重；记录 source count 与 feature variance |
| 旧训练分布不匹配 | 预测精度下降 | 保持 tile 尺寸、分辨率、局部朝向不变；若不可接受再进入 tile-level 微调项目 |

## 9. 实施完成定义

当以下条件同时满足时，本计划视为完成：

1. 可以对指定 scene 成功运行 feature cache 命令，并安全恢复中断任务。
2. 可以由 cache 构建连续、可落盘的 global atlas，且任意相邻 slice 在共享边界上数值连续。
3. 单帧 identity cache/atlas-slice/decode 回归通过，证明模型拆分与坐标/layout 正确。
4. 连续 atlas core tile 能输出 coverage/所有权诊断，且核心 coverage 不合格 tile 不产生地图伪输出。
5. 每一 global core 区域只经历一次 decoder 推理；可输出一份可视化和 JSON 全局矢量地图，并保留 tile provenance。
6. 新路径与旧逐帧 baseline 能在同一 scene 上并行运行和比较。
7. 旧训练、普通测试、现有离线 scene mapper 单测保持通过。

## 10. 建议执行顺序

1. 先完成阶段 A 的 decoder 拆分和逐元素回归。
2. 仅缓存一个 scene 的若干帧，完成阶段 B。
3. 以单帧同 pose identity tile 完成阶段 C，修正全部坐标/layout 问题。
4. 实现 tile planner、spatial index 和动态多帧融合，完成阶段 D。
5. 接入 decoder、core vector 筛选、global fusion 与可视化，完成阶段 E。
6. 与现有帧级离线方案做固定 scene 对比；只在通过基础正确性与 coverage 门禁后才优化速度、权重或进行训练微调。
