# Atlas-first 修正方案：连续 global BEV feature map 与无重叠 decoder tile

> 本文是 [`bev_feature_cache_tile_mapping_plan.md`](bev_feature_cache_tile_mapping_plan.md) 的强制修正。本修正与旧计划冲突时，以本文为准。

## 1. 已确认的目标

用户的目标并不是让每一个 tile 从若干帧 feature 中单独重投影、单独融合；而是：

1. 逐帧抽取 MapTR decoder 前的 BEV feature；
2. 将整个 scene 的帧 feature 在**同一个 global raster 坐标系**中一次性融合成连续大 feature atlas；
3. 在该 atlas 上连续切 decoder tile；
4. tile 的输出核心区严格不重叠，因此每一处地图仅被 decoder 解码一次；
5. halo 仅作为 tile 上下文，不拥有输出；
6. 最终只需轻量边界拼接，避免帧预测重叠带来的大量重影。

当前的 [`tile_mapping.py`](../projects/mmdet3d_plugin/maptr/offline/tile_mapping.py) 实现属于已废弃的过渡方案：每个 tile 从附近 frame cache 再次 warp 融合。它不能满足本目标，后续不应作为正式 pipeline 使用。

## 2. 正确的数据流

```mermaid
flowchart LR
    A[逐帧图像] --> B[BEV encoder]
    B --> C[frame feature cache]
    C --> D[global atlas builder]
    D --> E[连续 north-up feature atlas]
    E --> F[连续无重叠 core tile]
    F --> G[MapTR decoder]
    G --> H[唯一 core 归属 vector]
    H --> I[轻量边界去重与地图输出]
```

## 3. 统一 global atlas 合同

### 3.1 坐标与栅格

- global atlas 使用 NuScenes global XY 的 north-up 坐标系；
- 分辨率固定为 checkpoint 原 BEV 分辨率 `0.3m`；
- scene bbox 由所有 frame BEV footprint 的 global 四角联合确定，并向外扩一个可配置 margin；
- atlas origin 对齐到 `resolution` 的整数格点；
- row 对应 global Y，column 对应 global X；这个约定必须单测固定。

### 3.2 持久化格式

使用固定尺寸的磁盘 block，不创建单一超大 tensor：

```text
work_dirs/scene_feature_atlas/<scene_token>/
  manifest.json
  blocks/
    x_0000_y_0000.npz
    x_0001_y_0000.npz
```

每个 block 保存：

| 字段 | dtype | 含义 |
|---|---|---|
| `feature_sum` | FP32 | 所有 source feature 的一次性累积 |
| `weight_sum` | FP32 | bilinear splat 权重和 |
| `feature` | FP16 或 FP32 | 归一化后的 atlas feature |
| `valid_mask` | uint8 | `weight_sum >= valid_weight_threshold` |
| `observation_count` | uint16 | 覆盖该 cell 的 source frame 数 |
| `origin_xy` | FP64 | block 左下 global 坐标 |
| `resolution` | FP32 | 固定 0.3m |

atlas manifest 必须记录：cache manifest hash、grid 轴定义、block 尺寸、scene bbox、global origin、分辨率、channel 数、构建版本和完成状态。

### 3.3 一次性 fusion

对 frame cache 中每个 BEV cell：

```text
source ego cell center -> ego2global -> atlas fractional row/column
```

采用 forward bilinear splat：

```text
atlas_feature_sum += source_feature × source_valid × bilinear_weight
atlas_weight_sum += source_valid × bilinear_weight
atlas_feature = atlas_feature_sum / clamp(atlas_weight_sum, eps)
```

关键约束：**atlas builder 是唯一允许读取逐帧 feature cache 并做 feature 融合的组件。**

atlas decoder 只能读取 `atlas_feature`、`valid_mask` 和 `weight_sum`，禁止在 decoder tile 阶段回读 frame cache，更不能每 tile 重做 frame 融合。

## 4. 连续无重叠 tile

### 4.1 输入、core、halo

checkpoint 的 decoder 输入仍保持 `30m × 60m`、`200 × 100 × 256`。

将该范围拆为：

- halo：四边各 `6m`，只提供 decoder 上下文；
- core：`18m × 48m`，是输出唯一归属区域；
- core 网格 stride 就是 `18m` 与 `48m`，严格不重叠。

以 global atlas raster 为基础顺序遍历 core cells。每个 decoder tile 的输入范围为 `core + halo`，因此 tile feature 输入可以重叠；但两个 tile 的 core 不可以重叠。

### 4.2 vector 所有权

MapTR vector 从 tile-local 转 global 后，以 polyline 中点（或弧长中点）决定所有权：

- 中点在当前 core：该 tile 唯一保留；
- 中点不在当前 core：丢弃；
- 任何 vector 只可能被一个 core 接收；
- halo 内预测不能变成地图输出。

这样从机制上消除不同 decoder tile 对同一地图位置重复输出的来源，不再依赖事后 Chamfer NMS 来修复大面积重叠。

### 4.3 覆盖门控

- `core_coverage >= 0.90`：允许 decoder；
- 否则跳过 tile 并记录 atlas coverage gap；
- context coverage 仅作为诊断；
- 未覆盖 cell 置零但不作为有效数据。

## 5. 转弯的处理

atlas 是 global 连续平面，转弯不会再由“单个沿轨迹长矩形 tile 的空角”决定。

- 所有弯道附近可见 feature 在 atlas 中按实际 global 坐标连续积累；
- core 网格按 global raster 切分，转弯跨多个相邻 core；
- 因为 core 不重叠，每段弯道只会被一个 tile 的输出所有权覆盖；
- 真正没有 frame coverage 的 atlas cell 保持 invalid，相关 tile 被 coverage 门控跳过，而不是编造 feature。

## 6. north-up 与训练分布风险

该方案的代价是 decoder tile 固定 north-up，与 MapTR 原始 ego-oriented 训练分布不一致。

实施顺序必须先验证：

1. identity atlas：单 frame 使用与其 ego orientation 相同的临时 atlas slice，确认 `offline_extract_bev -> atlas write/read -> offline_decode_bev` 与原始单帧 decoder 等价；
2. fixed yaw atlas：评估 north-up 输入对现有 checkpoint 的影响；
3. 如果 north-up 明显退化，保留“连续 atlas + 无重叠 core”原则，但建立有限 yaw bucket atlas。例如 `0°/45°/90°/135°` 四张预融合 atlas，tile 按固定 bucket 读取；
4. 最终性能路线为以随机 global yaw atlas tile 进行 decoder 微调。

禁止因 north-up 风险而退回到每 tile 从 frame cache 重新融合的旧方案，因为那会违背“连续 feature map 后切 tile”的核心要求。

## 7. 需新增或替换的实现

| 位置 | 修改 |
|---|---|
| `projects/mmdet3d_plugin/maptr/offline/feature_atlas.py` | 新建 atlas layout、block I/O、frame-to-atlas splat、continuous slice、coverage 查询 |
| `tools/maptr/build_scene_feature_atlas.py` | 新建：读取 frame cache，构建一次性 global atlas |
| `tools/maptr/infer_scene_from_feature_atlas.py` | 新建：只读取 atlas，连续无重叠 core tile decode |
| `projects/mmdet3d_plugin/maptr/offline/tile_mapping.py` | 降级为实验性旧实现，禁止正式 CLI 引用 |
| `tools/maptr/infer_scene_from_bev_cache.py` | 标注 deprecated，后续不再作为正式地图命令 |
| `projects/configs/maptr/maptr_tiny_r50_24e.py` | 新增 `offline_feature_atlas` 配置块 |
| `projects/mmdet3d_plugin/maptr/offline/test_feature_atlas.py` | 新建 atlas 坐标、block 边界、融合、连续 slice、core 所有权测试 |

## 8. 验收门禁

1. 两个相同 source frame 对同一 atlas cell 融合后归一化 feature 不变。
2. atlas block 接缝两侧连续，无一 cell gap、轴交换或镜像。
3. 任意 decoder tile 重复读取同一 atlas slice，feature 逐元素一致。
4. 相邻 tile 的 core global region 没有 overlap，tile ownership raster 每个有效 core cell 恰好一次。
5. 不存在 tile 阶段读取 `frames/*.npz` 或执行 source frame fusion 的代码路径。
6. 单帧 identity 回归通过后，才能比较 north-up atlas 与旧逐帧基线。
7. tile raw vector 数、core ownership 前后数、最终 fusion 数均写入 diagnostics；若 core ownership 已正确，最终 fusion 只应处理少量边界重复，不能承担 50% 以上的去重责任。

## 9. 执行顺序

1. 保留当前逐帧 cache 命令，不修改 encoder 缓存合同。
2. 实现并单测 `feature_atlas.py` 与 atlas builder。
3. 使用当前 scene 构建 atlas，输出 feature/weight/coverage 可视化，检查 global 连续性。
4. 实现 atlas-only decoder CLI 与严格无重叠 core 网格。
5. 添加 identity/ownership 回归，确认没有 decoder overlap 后再看地图几何质量。
6. 仅在 atlas/core 机制正确后，处理 north-up 训练分布偏移、checkpoint mismatch、类别特异后处理和微调。
