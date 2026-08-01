# Detect-then-Connect 稀疏增量地图：详细实施计划

## 1. 文档目的与决策边界

本文定义本项目从定长向量回归迁移到 Detect-then-Connect 的实施路线。目标不是在 [`MapTRHead`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:54) 上叠加额外后处理，而是建立可独立训练、评测、逐步接入的新地图重建路径。

本计划已确认的设计决策：

- 第一阶段是 **固定 BEV 网格上的 dense keypoint detector**：每帧从当前 BEV 特征预测固定形状张量 `[B, C, H, W]`，网格单元而非变长点列表是训练和网络输出的基本单位。
- 每个激活网格单元经 heatmap、offset 与阈值/NMS 解码为一个稀疏地图点；因此只有推理后的点集长度可变，网络输入、GT raster 与预测 tensor 的维度始终固定。
- 点状态为坐标、类别、置信度与无向切线；无向切线不表达车道通行方向。
- NMS 使用空间接近度与无向方向相似度 `|d_i·d_j|`，降低显著异向近邻的抑制。
- 第二阶段是共享参数、训练监督的滑动窗口图 Transformer，不是规则连接器，也不预测全局稠密邻接矩阵。
- 连接器第一版只使用点几何、类别、切线和置信度；不使用视觉 feature tile。
- 跨帧只传递稀疏点、边及其置信度证据；不传递、不融合高维 BEV feature。
- 初期数据集刻意排除路口和高分叉区域，优先验证连续曲线连接、平行近邻、缓弯、端点与检测噪声鲁棒性。

## 2. 当前代码基础

### 2.1 需要替换的定长向量范式

[`MapTRHead`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:54) 将总查询数定义为 `num_vec × num_pts_per_vec`，在 [`MapTRHead.__init__()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:66) 固化了向量数量和每条向量的固定采样点数。新路线同样使用固定维度的网络张量，但固定对象从向量 query 槽位变为覆盖物理 BEV 区域的规则网格：`[B, C, H, W]`。这消除了 GT 中线数量、线长度和每线点数变化带来的 padding、Hungarian 匹配与 query 容量限制；可变长度只出现在将有效网格单元解码为稀疏节点之后。

[`MapTRHead.forward()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:203) 已具有由 `only_bev` 路径调用 encoder、取得 BEV feature 的结构。新 dense point head 应从相同 BEV feature 接入，而不是重新实现图像 encoder。

### 2.2 可复用的数据与地图接口

[`LiDARInstanceLines`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:69) 保留地图线实例；数据集在 [`nuscenes_map_dataset.py`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:998) 形成 `gt_vecs_pts_loc` 与 `gt_vecs_label`，后续转换为 `gt_bboxes_3d`、`gt_labels_3d`。新 annotation builder 应从这些原始线实例构建额外的 dense point graph 标签，同时保留旧标签，保证 MapTR 基线可持续训练和 A/B 对比。

### 2.3 可复用的坐标与离线能力

[`ego_points_to_global()`](../projects/mmdet3d_plugin/maptr/offline/geometry.py:46) 提供显式 ego 到 global XY 坐标变换，适合新稀疏节点/边跨帧写入全局图。

[`DeterministicSceneFusion`](../projects/mmdet3d_plugin/maptr/offline/geometry.py:137) 是现有 polyline 级融合和端点拼接基线。新方案不应复用其启发式作为连接器，但应在多帧阶段将它作为融合质量对照。

## 3. 与 CenterLineDet 的关系

CenterLineDet 是重要相关工作，但不应成为直接移植对象。它确认局部窗口可逐步构建大范围地图，同时也揭示我们要避免的架构问题。

| 维度 | CenterLineDet | 本项目目标 |
|---|---|---|
| 点来源 | 初始候选加 next-hop 递归生成 | heatmap、offset、切线、置信度一次性检测 |
| 局部模型任务 | 当前端点的下一跳坐标生成 | 窗口内已检测点之间的并行边预测 |
| 局部输入 | 分割 crop 加 raster history | 首期只使用稀疏点状态 |
| 图构建 | 自回归跟踪与分叉派生 | 重叠滑窗的非自回归图推断 |
| 时序状态 | 历史图栅格和轨迹实例 | global node/edge registry 与空间 tile index |
| 主要风险 | 早期错误写入 history 后递归放大 | 通过窗口责任区、边证据聚合和独立诊断限制影响 |

CenterLineDet 以 ROI crop 和历史图输入驱动下一跳预测，参见 [`CenterLineDetAgent.crop_tensor()`](../../CenterLineDet/CenterLineDet/inference.py:217) 与 [`CenterLineDetAgent.step()`](../../CenterLineDet/CenterLineDet/inference.py:421)。其基础模型仍使用固定数量 DETR query，参见 [`DETR.__init__()`](../../CenterLineDet/model/detr/detr.py:20)。

我们的差异化主张必须是：**dense point detection + direction-aware candidate preservation + parallel window graph inference + sparse-state temporal mapping**，而不是泛称局部 Transformer 地图构建。

## 4. 目标系统

```mermaid
flowchart LR
    A[当前帧多视角图像] --> B[现有BEV编码器]
    B --> C[Dense Point Head]
    C --> D[方向感知NMS]
    D --> E[当前帧稀疏点集]
    E --> F[重叠局部滑窗]
    F --> G[几何图Transformer]
    G --> H[窗口内边概率]
    H --> I[责任区边合并]
    I --> J[单帧稀疏图]
    J --> K[投影至全局坐标]
    K --> L[全局点边注册表]
    L --> M[局部tile增量更新]
```

### 4.1 固定网格预测合同

dense point head 的每帧输出必须以固定的 BEV 网格张量表达。设网格物理分辨率为 `r_x, r_y`，范围为 `pc_range`，网格大小为 `H, W`，则每个 batch 的输出至少包括：

```text
prediction = {
  heatmap:           [B, num_classes, H, W],
  offset:            [B, 2, H, W],
  tangent_axis:      [B, 2, H, W],
  tangent_validity:  [B, 1, H, W],
  z:                 [B, 1, H, W] optional
}
```

GT 使用完全相同的固定 `H × W` 网格：将等弧长插值点渲染为类别 heatmap，并仅在正样本邻域监督 offset、切线、有效性及可选高度。一个激活单元通过其 cell center 加 `offset` 解码为连续物理坐标。训练无需将每帧不同数量的点 padding 到固定长度；推理也无需预先设定地图点数上限。

单个类别通道的一个 grid cell 在首期只能承载一个主导点状态。因此 Phase 0 至 Phase 3 应避开同类别、同 cell 的严格重合交叉点；方向感知 NMS 只能减少已检测近邻之间的抑制，不能凭空从一个标量 heatmap cell 产生两个候选。该表示冲突将在 Phase 5 复杂路口阶段通过提高输出网格分辨率、类别解耦，或按实测需要增加每 cell 多候选分支解决，而不影响当前无路口验证路线。

### 4.2 点状态合同

每个检测点保持以下低维状态：

```text
node = {
  id,
  xy_or_xyz,
  class_id,
  score,
  tangent_axis,
  tangent_validity,
  frame_id,
  coordinate_frame
}
```

- `tangent_axis` 是无向单位切线，建议网络以 `cos 2θ, sin 2θ` 表示，推理时再恢复二维轴向向量。
- `tangent_validity` 表示方向回归是否可信，避免端点、尖角和噪声点以伪方向参与 NMS。
- `coordinate_frame` 必须显式标记为 `ego` 或 `global`，禁止隐式混用。

### 4.3 边状态合同

边是无向稀疏关系：

```text
edge = {
  node_id_low,
  node_id_high,
  local_logit,
  local_probability,
  source_window_id,
  source_frame_id,
  evidence_count,
  status
}
```

`status` 初期使用 `candidate`、`accepted`、`rejected`。多帧阶段再引入 `confirmed` 与 `stale`。边永远以 edge list / COO / CSR 表示，禁止在生产路径构造全局 dense adjacency tensor。

## 5. 核心算法规格

### 5.1 GT 等弧长重采样、固定网格渲染与相邻边

对每条输入 polyline：

1. 清理重复点和近零长度 segment。
2. 计算弧长参数，并以固定物理间距 `s` 进行插值；该步骤只生成用于 raster supervision 与连接 GT 的临时点，不改变网络 tensor 维度。
3. 每个内部点以中心差分计算无向切线；端点使用单边差分并降低 `tangent_validity`。
4. 为重采样点附加原始 `line_instance_id`、点序号和类别。
5. 将每一点量化到固定 `H × W` BEV cell，在其 cell center 周围渲染 Gaussian heatmap；用连续坐标相对 cell center 的差值构造 offset GT。
6. 对相同类别落入同一 cell 的多个 GT 点，记录 collision 计数和冲突类型；首期仅保留可由单点 cell 表达的样本，并禁止静默覆盖标签。
7. 同一条线中相邻序号点生成一条无向正边；连接器训练使用的是 detector 解码后或 GT 模拟解码后的稀疏点集。
8. 初期若线的端点绑定 junction，或窗口邻域中出现多个不同实例的连接关系，则按实验 split 配置筛除该区域。

应新增独立模块，例如 [`dense_graph_targets.py`](../projects/mmdet3d_plugin/datasets/map_utils/dense_graph_targets.py)，避免将复杂标签逻辑散落在 dataset 主类中。

### 5.2 Direction-Aware NMS

对按 score 由高至低遍历的候选点 `i` 与已保留点 `j`，定义：

```text
orientation_similarity = abs(dot(tangent_i, tangent_j))
penalty = spatial_kernel(distance_i_j) * orientation_similarity
```

- `spatial_kernel` 只在小半径内非零；该半径必须低于希望区分的最小平行线间距。
- `orientation_similarity ≈ 1` 时，近邻更强互斥，去除同一曲线的冗余峰。
- `orientation_similarity ≈ 0` 时，抑制弱，允许显著异向的视觉近邻共存。
- 仅当两个点的 `tangent_validity` 都高时使用完整方向惩罚；否则退化为空间去重或保守保留。
- 该机制只控制候选保留，不连接边，也不推断行驶方向。

NMS 实现必须具备 CPU reference 与 GPU vectorized 版本，并通过同向、反向、正交、平行、无效切线、重复检测六组单元测试。

### 5.3 滑动窗口与责任区

在当前 ego 平面或全局平面布置固定物理尺寸窗口：

- 核心窗口边长：`W`。
- 滑动步长：`S`，满足 `S < W` 以形成重叠。
- halo 宽度：`H`，窗口输入范围为核心区外扩 `H`。
- 节点上限：`M`，以中心优先、检测 score 与均匀采样结合截断。

每条候选边只由一个窗口提交：以边中点所在核心区确定责任窗口；若多个核心区覆盖，选择边中点距窗口中心最小的窗口。这确保重叠窗口仅扩展上下文，不重复写边。

### 5.4 滑窗图 Transformer

第一版节点 token 只包含：

- 局部归一化坐标；
- 可选高度；
- 类别 embedding；
- 检测置信度；
- 无向切线表示；
- 切线有效性；
- core / halo 标记；
- mask 标记。

Transformer 使用相对几何 attention bias，包括：

- 点对相对位置；
- 欧氏距离；
- 点对方位角；
- `|d_i·d_j|`；
- 位移方向与两端切线的一致性；
- 类别对。

这些都必须是可学习嵌入或 bias，不能作为硬编码的连接阈值。可以有宽松的候选 attention mask 以控制复杂度，但该 mask 只剔除物理上不可能的超远点对，不替代连接推断。

输出是当前窗口候选边的 `edge_logit`。首期使用无向 BCE / focal BCE，配合正负重加权。可加软度数正则作为辅助 loss，但不引入硬规则解码作为主要性能来源。

### 5.5 窗口边合并

- 责任窗口的 logit 是边的主证据。
- 同一边在邻近窗口有附加预测时，可记录为诊断证据或加权平均，但不得违反责任区唯一写入约定。
- 节点配对以当前帧 node ID 为主；从预测点与 GT 点匹配而来的监督关联仅供训练使用。
- 同一物理边的重复检测需要先经点去重 / frame-local association 规范化后再聚合。

## 6. 分阶段实施路线

### Phase 0：标签、窗口样本与 Oracle 验证

**目的**：先验证局部样本定义没有丢失 GT 连通关系，不引入视觉网络变量。

**代码工作**：

1. 在 [`nuscenes_map_dataset.py`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py) 保留当前向量 GT 的前提下，接入 dense graph target builder。
2. 新增重采样、切线计算、端点标记、线实例 ID、正边构造和路口过滤配置。
3. 新增 window sampler：生成节点 token、padding mask、core/halo mask、正边、hard negative 候选、责任窗口 ID。
4. 新增纯几何 oracle notebook / script：对 GT 点注入位置噪声、方向噪声、漏点、重影点，验证窗口覆盖和边归属。
5. 建立可视化：原线、重采样点、无向切线、窗口边界、halo、责任边。

**验收**：

- 无噪 GT 可由局部窗口责任边完整复原。
- 每条 GT 正边在至少一个窗口中可监督。
- 单窗口点数不超过 `M`，且所有被截断样本都被日志记录。
- 路口过滤和保留样本数量可追踪、可复现。

### Phase 1：单帧 Dense Point Head

**目的**：从现有 BEV encoder 产生支持连接器的点状态，而非固定长度向量。

**代码工作**：

1. 新建 [`dense_point_head.py`](../projects/mmdet3d_plugin/maptr/dense_heads/dense_point_head.py)，使用 registry 接入，不修改旧 [`MapTRHead`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:54) 的语义。
2. 将输出固定为 `[B, C, H, W]`：类别 heatmap、二维 offset、可选 z、无向切线和切线有效性；`H/W` 与 BEV 范围和分辨率由配置唯一确定。
3. 新建 dense target rasterizer，将 Phase 0 插值点渲染到固定 BEV 网格，并显式报告同 cell GT collision，禁止以输入 padding 或丢弃告警的方式处理变长点。
4. 实现训练 loss 与指标，包含 heatmap、offset、方向、有效性损失及节点 precision/recall、位置误差、无向角误差、类别准确率。
5. 实现 peak extraction、sub-pixel decode 和 direction-aware NMS；只有该步骤之后形成变长稀疏点集并传给连接器。
6. 新增最小配置文件，例如 [`maptr_dense_points_tiny.py`](../projects/configs/maptr/maptr_dense_points_tiny.py)，共用现有图像/BEV backbone 设置。

**验收**：

- 旧 MapTR 配置与训练路径不发生行为变化。
- 新 head 单帧输出是变长点集，无 vector query 数上限。
- NMS 合成测试满足同向抑制、异向保留合同。
- 真实验证集中 NMS 后点召回、定位与无向方向误差可独立报告。

### Phase 2：GT 点上的滑窗连接器

**目的**：隔离检测误差，验证纯几何点状态能否学习连续曲线连接。

**代码工作**：

1. 新建 [`window_graph_connector.py`](../projects/mmdet3d_plugin/maptr/modules/window_graph_connector.py)。
2. 实现带 padding 和相对几何 bias 的图 Transformer，窗口大小和节点上限由配置控制。
3. 新建 [`window_graph_dataset.py`](../projects/mmdet3d_plugin/datasets/window_graph_dataset.py) 或 dataset transform，将 Phase 0 局部样本供 connector 单独训练。
4. 实现候选边抽样：正边、近距离跨实例 hard negatives、平行近邻 hard negatives、曲线内非相邻 negatives、随机 negatives。
5. 实现 edge BCE/focal loss、窗口级 edge F1、召回、精度、component error 和 degree error。
6. 实现窗口责任边合并及图到 polyline 转换，仅作为评测输出。

**验收**：

- GT 点输入时，连接器优于距离阈值、端点拼接与纯方向阈值基线。
- 不同窗口 / 场景长度下，峰值显存被 `M` 限制。
- 随面积增大，窗口数量与累计计算近似线性，不出现全局 `N²` tensor。

### Phase 3：检测点闭环与单帧端到端评估

**目的**：从 oracle 几何转到真实检测点，分离检测和连接的失败模式。

**代码工作**：

1. 实现预测点到 GT 点的训练期匹配：距离、类别和无向切线联合门控，输出 matched / unmatched 状态。
2. 采用 curriculum：GT 点、合成噪声点、混合 GT/预测点、纯预测点。
3. 把 detector 和 connector 接入同一 detector 推理路径；初期可以独立训练再串联，后续再评估是否联合微调。
4. 输出诊断包：原始点、NMS 点、GT 点匹配、窗口输入、候选边、edge logits、责任区提交边、最终图。
5. 扩展现有向量 mAP 评测，新增图拓扑指标。

**验收**：

- 每个错误可归因为漏点、重影点、方向误差、窗口覆盖、边分类或聚合。
- 单帧折线 mAP 与 edge F1 同时提升，避免仅通过过度连接提高连通率。
- 平行近邻的错连率、断裂率和重复率单独报告。

### Phase 4：跨帧稀疏增量地图

**目的**：只积累点和边证据，避免 temporal BEV feature collapse 与 ghosting。

**代码工作**：

1. 新建 [`sparse_global_mapper.py`](../projects/mmdet3d_plugin/maptr/offline/sparse_global_mapper.py)。
2. 复用 [`ego_points_to_global()`](../projects/mmdet3d_plugin/maptr/offline/geometry.py:46)，将每帧点与边变换到 global frame。
3. 按空间 tile 建立 node registry 与 edge registry，维护观测次数、置信度、来源帧和最后观测时间。
4. 新帧到达时，仅关联覆盖 tile 与相邻 tile；只刷新受影响的局部窗口。
5. 将多帧边证据聚合为 accepted / confirmed 状态，不将当前预测结果渲染为下一轮连接器视觉输入。
6. 对照 [`DeterministicSceneFusion`](../projects/mmdet3d_plugin/maptr/offline/geometry.py:137)，评估 polyline 级融合与 node-edge 级融合。

**验收**：

- 不保存任何跨帧高维 BEV memory。
- 地图规模增长时，常驻状态为稀疏 node/edge/tile 数据。
- 每次 frame 更新仅处理局部空间范围。
- 相比旧融合基线，重复、重影和错误跨线受控或下降。

### Phase 5：路口与局部 feature tile 扩展

**目的**：在基础连续性被验证后处理真正复杂拓扑。

**代码工作**：

1. 解除 Phase 0 的路口过滤，建立十字、Y 型、汇入、相交和视觉重叠点的专项测试集。
2. 量化 direction-aware NMS 对异向近邻召回和错误互斥的收益。
3. 仅从当前帧当前窗口按坐标采样 local BEV feature tile，作为 connector token 的可选增强。
4. 设计 junction-specific token、局部多假设边预测或图一致性辅助任务，仅在 failure analysis 证明需要后引入。
5. 严禁 local feature tile 成为跨帧传播状态。

**验收**：

- 复杂路口指标与普通道路指标分开报告。
- 局部 feature tile 的收益通过严格消融证明，不掩盖纯几何 connector 的贡献。
- 不引入全局 attention 或全图稠密邻接。

## 7. 评测矩阵

### 7.1 点检测指标

- 按类别的 node precision、recall、F1。
- 匹配点定位误差。
- 无向角误差，使用 `acos(|d_pred·d_gt|)`。
- NMS 前后召回、重复率和异向近邻保留率。

### 7.2 连接与图指标

- Edge precision、recall、F1。
- 正边候选覆盖率：GT edge 是否至少被某个窗口看见。
- 每类 hard negative 的 false-positive rate。
- 节点度数误差、连通分量数量误差、断裂率、错连率。
- 图转 polyline 后的既有 vector mAP。

### 7.3 扩展性指标

- 每窗口节点数分布、截断次数、候选边数量。
- 单窗口峰值显存、单窗口延迟、单位面积 / 单位节点累计耗时。
- 地图长度增加时的吞吐与常驻内存。
- 多帧 state 中 node / edge / tile 数及其增长曲线。

## 8. 必须实现的测试与诊断

- [`test_dense_graph_targets.py`](../projects/mmdet3d_plugin/datasets/map_utils/test_dense_graph_targets.py)：重采样、切线、端点、退化线和正边。
- [`test_direction_aware_nms.py`](../projects/mmdet3d_plugin/maptr/modules/test_direction_aware_nms.py)：同向、反向、正交、平行、低有效性和重复点。
- [`test_window_sampler.py`](../projects/mmdet3d_plugin/maptr/modules/test_window_sampler.py)：窗口覆盖、halo、责任区、边唯一归属和节点截断。
- [`test_window_graph_connector.py`](../projects/mmdet3d_plugin/maptr/modules/test_window_graph_connector.py)：padding、相对 bias、candidate mask、loss 和边输出 shape。
- [`test_sparse_global_mapper.py`](../projects/mmdet3d_plugin/maptr/offline/test_sparse_global_mapper.py)：ego/global 变换、tile 局部更新、点关联、边证据和跨帧隔离。

所有阶段必须输出静态可视化及 JSON 诊断，不能仅以单个总损失或 mAP 判断。尤其要检查窗口边界、责任区、候选边覆盖和错误类别分布。

## 9. 代码组织建议

```text
projects/mmdet3d_plugin/
├── datasets/
│   ├── map_utils/
│   │   ├── dense_graph_targets.py
│   │   └── window_graph_samples.py
│   └── window_graph_dataset.py
└── maptr/
    ├── dense_heads/
    │   └── dense_point_head.py
    ├── modules/
    │   ├── direction_aware_nms.py
    │   ├── window_sampler.py
    │   └── window_graph_connector.py
    └── offline/
        └── sparse_global_mapper.py

projects/configs/maptr/
├── maptr_dense_points_tiny.py
├── maptr_window_connector_gt.py
├── maptr_detect_connect_single_frame.py
└── maptr_detect_connect_temporal.py

tools/maptr/
├── build_dense_graph_targets.py
├── train_window_connector.py
├── visualize_window_graph.py
└── offline_sparse_graph_infer.py
```

文件名为拟议路径，实施时应遵循项目已有 registry、配置继承和测试习惯；不要为了新模型破坏现有 temporal MapTR 实验配置。

## 10. 阶段门槛与禁止事项

### 10.1 进入下一阶段的门槛

- 未证明 GT 局部窗口覆盖完整性前，不训练 connector。
- 未在 GT 点上超过规则基线前，不将 connector 的失败归咎于 detector。
- 未完成预测点匹配和诊断前，不进行多帧集成。
- 未完成无路口基础路线前，不引入 junction token、局部视觉 tile 或复杂全局图优化。

### 10.2 禁止事项

- 不构建全局 `N × N` adjacency matrix。
- 不把上一窗口或上一帧预测边渲染为视觉 history map 后再喂给连接器。
- 不通过硬方向阈值直接决定边存在；切线应主要作为 NMS 先验和可学习模型特征。
- 不在未做独立消融时向 connector 注入高维 BEV/image feature。
- 不删除旧 MapTR head 与评测路径，直到新路线在固定数据、配置和指标下通过 A/B 验收。

## 11. 当前建议的实施顺序

1. 完成 Phase 0 标签与 oracle 验证。
2. 完成 Phase 1 点检测器和方向感知 NMS。
3. 完成 Phase 2 的 GT 点滑窗 connector，作为最重要的技术可行性里程碑。
4. 完成 Phase 3 检测点闭环与单帧评价。
5. 完成 Phase 4 的稀疏跨帧增量地图。
6. 最后推进 Phase 5 路口和局部视觉 tile 扩展。

该顺序使每个实验只验证一个关键假设：标签与窗口是否完整、点能否可靠检测、纯几何连接是否可学习、检测噪声是否可承受、稀疏多帧状态是否可扩展、复杂路口与视觉证据是否真正必要。
