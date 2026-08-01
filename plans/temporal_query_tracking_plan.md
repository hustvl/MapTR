# MapTR 查询级时序追踪改造 — 完整实施方案

## 一、可行性分析总结

### 1.1 已有基础设施（可直接复用）

| 已有能力 | 位置 | 复用方式 |
|---|---|---|
| `prev_frame_info` 缓存结构 | [`maptr.py:52-58`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py#L52) | 扩展字段，增加 query 级缓存 |
| 多帧队列读取 (`queue_length`) | [`nuscenes_map_dataset.py:1018-1045`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py#L1018) | 改为顺序相邻帧读取（非随机采样） |
| `prev_idx`/`next_idx` 信息 | [`nuscenes_map_dataset.py:1110-1111`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py#L1110) | 数据集中已自带前后帧索引 |
| `ego2global` 矩阵 | [`nuscenes_map_dataset.py:1106-1107`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py#L1106) | 用于计算参考点 ego-motion 补偿 |
| can_bus 增量计算 | [`maptr.py:305-312`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py#L305) | 可直接复用于参考点变换 |
| `MapTRDecoder` | [`decoder.py:20`](../projects/mmdet3d_plugin/maptr/modules/decoder.py#L20) | **无需修改** — Self-Attention 天然支持任意数量查询交互 |

### 1.2 核心瓶颈及解决方案

**瓶颈**: NuScenes 地图元素（divider、boundary）无跨帧一致的实例 ID。

**解决方案**: 高精地图是连续的物理世界表示。在数据转换阶段（[`nuscenes_converter.py`](../tools/data_converter/nuscenes_converter.py)），利用 NuScenesMap API 为每条车道线/边界线分配全局唯一 ID，然后在每帧裁剪时携带此 ID。这样跨帧 GT 匹配直接通过 ID 相等判定即可。

---

## 二、架构总览

```mermaid
flowchart TD
    subgraph DataPrep[阶段零: 数据预处理]
        CONVERTER[nuscenes_converter.py<br/>为每条 HD map lane 分配 global_line_id]
        DATASET[CustomNuScenesLocalMapDataset<br/>vectormap_pipeline 携带 global_line_id]
        CONVERTER --> DATASET
    end

    subgraph ModelCtrl[阶段一: 模型总控 - maptr.py]
        CACHE[prev_frame_info 扩展<br/>prev_query / prev_ref_pts / prev_scores / prev_track_ids]
        EGO[ego_motion_compensate<br/>参考点坐标系变换]
        CACHE --> EGO
    end

    subgraph Transformer[阶段二: Transformer - maptr_head.py]
        CONCAT[拼接 detect_queries + track_queries]
        DECODER[MapTRDecoder<br/>Self-Attention 交互]
        CONCAT --> DECODER
    end

    subgraph Lifecycle[阶段三/四/五: 生命周期控制]
        ASSIGN[MapTRAssigner<br/>track_id 强制匹配]
        LOSS[map_loss.py<br/>时序平滑 L2 Loss]
        FILTER[maptr_head.py<br/>低分淘汰]
    end

    DATASET --> CACHE
    CACHE --> CONCAT
    DECODER --> ASSIGN
    ASSIGN --> LOSS
    DECODER --> FILTER
```

---

## 三、各阶段详细实施方案

### 阶段零: 数据预处理 — 跨帧 GT ID 分配

#### ⚠️ 前置纠正: 地图 GT 不是在 converter 中生成的

通过追踪调用链确认:
- [`tools/create_data.py`](../tools/create_data.py) → `nuscenes_converter.create_nuscenes_infos()` 只生成基础 info（token、prev、next、ego_pose、can_bus 等），**不涉及地图矢量数据**
- 地图 GT 标注是在训练时**动态**生成的: [`vectormap_pipeline()` L969](projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:969) → [`VectorizedLocalMap.gen_vectorized_samples()` L537](projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:537) → [`get_divider_line()` L818](projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:818)

#### 关键发现: `record['token']` 存在但被丢弃

在 [`get_divider_line()` L831-842](projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:831) 中:

```python
records = getattr(self.map_explorer[location].map_api, layer_name)  # L831
for record in records:
    line = self.map_explorer[location].map_api.extract_line(record['line_token'])
    # ... 裁剪、旋转、平移 ...
    line_list.append(new_line)  # L842 ← 只返回几何对象，丢弃了 record['token']！
```

`record['token']` 是 NuScenesMap 为每条 lane marker 分配的唯一 UUID，**跨帧、跨场景全局唯一**。同一个物理车道线在所有帧中 `token` 不变。

#### 精确修改路径 (全部在 [`nuscenes_map_dataset.py`](projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py))

**步骤 0a**: 修改 `get_divider_line()` (L818) — 返回 `(geom, token)` 元组

```python
def get_divider_line(self, patch_box, patch_angle, layer_name, location):
    # ... 前面不变 ...
    line_list = []
    for record in records:
        line = self.map_explorer[location].map_api.extract_line(record['line_token'])
        if line.is_empty:
            continue
        new_line = line.intersection(patch)
        if not new_line.is_empty:
            new_line = affinity.rotate(new_line, -patch_angle, origin=(patch_x, patch_y), use_radians=False)
            new_line = affinity.affine_transform(new_line, [1.0, 0.0, 0.0, 1.0, -patch_x, -patch_y])
            line_list.append((new_line, record['token']))  # ← 返回 (geom, token)
    return line_list
```

**步骤 0b**: 修改 `get_contour_line()` (L774) — 同理返回 `(geom, token)`

```python
# L802 附近: polygon_list.append((new_polygon, record['token']))
```

**步骤 0c**: 修改 `get_ped_crossing_line()` (L846) — 同理返回 `(geom, token)`

```python
# L864 附近: polygon_list.append((new_polygon, record['token']))
```

**步骤 0d**: 修改 `_one_type_line_geom_to_instances()` (L616) — 解包 token 并一并返回

```python
def _one_type_line_geom_to_instances(self, line_geom):
    line_instances = []
    for line, token in line_geom:  # ← 解包
        if not line.is_empty:
            if line.geom_type == 'MultiLineString':
                for single_line in line.geoms:
                    line_instances.append(single_line)
            elif line.geom_type == 'LineString':
                line_instances.append(line)
    return line_instances
```

等等，这里有个问题：`MultiLineString` 展开后，所有子线段共享同一个 token？实际上它们来自同一条高精地图记录，应该共享同一个 ID。但如果后续 `line_geoms_to_instances()` 只返回 instance 不返回 token，需要重新设计。

**更好的方案**: 修改 `get_map_geom()` (L588) 返回结构，让 token 信息沿调用链传递。

实际上最干净的方案是：

1. `get_divider_line()` 返回 `[(geom, token), ...]`
2. `get_map_geom()` 保持返回 `[(layer_name, [(geom, token), ...]), ...]`
3. 新增 `_one_type_line_geom_to_instances_with_ids()` 返回 `(instances, ids)`
4. `gen_vectorized_samples()` 中使用新函数

**步骤 0d 修订**: 修改 `get_map_geom()` 的返回解析

实际上我们需要追踪的是: `gen_vectorized_samples()` → `line_geoms_to_instances()`。看 L550-554:

```python
line_geom = self.get_map_geom(patch_box, patch_angle, self.line_classes, location)
line_instances_dict = self.line_geoms_to_instances(line_geom)
for line_type, instances in line_instances_dict.items():
    for instance in instances:
        vectors.append((instance, self.CLASS2LABEL.get(line_type, -1)))
```

`line_geoms_to_instances()` (L746) 调用 `_one_type_line_geom_to_instances()` (L616)，只返回几何列表，丢失了 token。

**最简修改（推荐）**:

直接在 `gen_vectorized_samples()` 中，将 token 通过 Python 的 `hash()` 转为整数 ID:

```python
# 修改 get_divider_line: 返回 [(geom, token), ...]
# 修改 get_map_geom: 透传 token
# 新增辅助函数:
def _one_type_line_geom_to_instances_with_ids(self, line_geom_with_tokens):
    """返回 (instances, ids)"""
    instances = []
    ids = []
    for line, token in line_geom_with_tokens:
        if not line.is_empty:
            if line.geom_type == 'MultiLineString':
                for single_line in line.geoms:
                    instances.append(single_line)
                    ids.append(hash(token))  # 子线段共享父 token
            elif line.geom_type == 'LineString':
                instances.append(line)
                ids.append(hash(token))
    return instances, ids
```

然后在 `gen_vectorized_samples()` 中:

```python
# L549-554 替换为:
if vec_class == 'divider':
    line_geom = self.get_map_geom(patch_box, patch_angle, self.line_classes, location)
    for line_type, geoms_with_tokens in line_geom:
        instances, ids = self._one_type_line_geom_to_instances_with_ids(geoms_with_tokens)
        for instance, gid in zip(instances, ids):
            vectors.append((instance, self.CLASS2LABEL.get(line_type, -1), gid))
```

`vectors` 从 `[(instance, label)]` 变为 `[(instance, label, global_id)]`。

然后在 L568-585 解析时:

```python
gt_labels = []
gt_instance = []
gt_global_ids = []
for instance, type, gid in vectors:
    if type != -1:
        gt_instance.append(instance)
        gt_labels.append(type)
        gt_global_ids.append(gid)

anns_results = dict(
    gt_vecs_pts_loc=gt_instance,
    gt_vecs_label=gt_labels,
    gt_vecs_global_id=gt_global_ids,  # 新增
)
```

**步骤 0e**: 修改 `vectormap_pipeline()` (L969) — 透传 ID 到 example

```python
# L1003 附近增加:
gt_vecs_global_id = to_tensor(anns_results['gt_vecs_global_id'])
# L1014 附近修改:
example['gt_labels_3d'] = DC(gt_vecs_label, cpu_only=False)
example['gt_bboxes_3d'] = DC(gt_vecs_pts_loc, cpu_only=True)
example['gt_global_ids'] = DC(gt_vecs_global_id, cpu_only=False)  # 新增
```

#### 验证: token 唯一性确认

NuScenesMap 中每个 record 的 `token` 是 32 字符的十六进制 UUID。例如 `"8b0b7e1b38094993b5e5c2b45f2abcfc"`。`hash()` 函数在 Python 进程中稳定（同进程同字符串 → 同整数），足以作为训练时的跨帧匹配 key。

#### 同样需要修改 `poly_geoms_to_instances()` 和 `ped_poly_geoms_to_instances()`

这两个函数处理 boundary 和 ped_crossing，但它们的几何来自 `ops.unary_union()` 合并后的多边形轮廓，**天然没有 token**（多个原始 record 被合并了）。解决方案:
- 对于 boundary: 几何来自多边形轮廓，本身就是合成的，可以用轮廓坐标的 hash 作为近似 ID（同一物理轮廓 → 同 hash → 跨帧稳定）
- 对于 ped_crossing: 同理

```python
def poly_geoms_to_instances_with_ids(self, polygon_geom):
    # ... union + intersection 逻辑不变 ...
    # 返回时附加: 对每个 LineString 坐标做 hash
    results = []
    ids = []
    for ext in exteriors:
        # ... 处理 ...
        results.append(lines)
        ids.append(hash(tuple(lines.coords)))  # 坐标 hash 作为 ID
    return results, ids
```

---

### 阶段一: 模型总控 — 查询级缓存 + Ego-Motion 补偿

#### 目标文件: [`projects/mmdet3d_plugin/maptr/detectors/maptr.py`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py)

#### 3.1 扩展 `prev_frame_info`

在 `__init__` 中（L52-58 附近）:

```python
self.prev_frame_info = {
    # 原有 BEV 级缓存（保留兼容）
    'prev_bev': None,
    'scene_token': None,
    'prev_pos': 0,
    'prev_angle': 0,
    # 新增查询级缓存
    'prev_query': None,          # [N_track, embed_dims]
    'prev_query_pos': None,      # [N_track, embed_dims]
    'prev_reference_points': None, # [N_track, 2] (normalized)
    'prev_cls_scores': None,     # [N_track, num_classes]
    'prev_track_ids': None,      # [N_track] - 跨帧一致的 GT line ID
    'prev_ego2global': None,     # 4x4 matrix - 用于参考点坐标变换
}
```

#### 3.2 Ego-Motion 补偿函数

新增方法 `_compensate_reference_points()`:

```python
def _compensate_reference_points(self, prev_ref_pts, prev_ego2global, curr_ego2global):
    """
    将上一帧参考点变换到当前帧车体坐标系
    prev_ref_pts: [N_track, 2] - 归一化坐标 [0,1]
    prev_ego2global: 4x4 matrix
    curr_ego2global: 4x4 matrix
    
    步骤:
    1. 反归一化 -> 车辆坐标系物理坐标
    2. 上一帧车辆坐标 -> 全局坐标 (via prev_ego2global)
    3. 全局坐标 -> 当前帧车辆坐标 (via inv(curr_ego2global))
    4. 归一化 -> [0,1]
    """
    # 反归一化
    pc_range = self.pts_bbox_head.pc_range
    ref_pts_ego = prev_ref_pts * torch.tensor([pc_range[3]-pc_range[0], pc_range[4]-pc_range[1]]) + torch.tensor([pc_range[0], pc_range[1]])
    
    # 坐标变换: prev_ego -> global -> curr_ego
    ones = torch.ones(N_track, 1)
    pts_ego_homo = torch.cat([ref_pts_ego, torch.zeros(N_track, 1), ones], dim=-1)  # [N, 4], z=0
    rel_transform = torch.inverse(curr_ego2global) @ prev_ego2global
    pts_curr_ego = (rel_transform @ pts_ego_homo.T).T[:, :2]
    
    # 重新归一化
    ref_pts_normalized = (pts_curr_ego - torch.tensor([pc_range[0], pc_range[1]])) / torch.tensor([pc_range[3]-pc_range[0], pc_range[4]-pc_range[1]])
    return ref_pts_normalized
```

#### 3.3 修改 `forward_train`

在 [`forward_train` L226-285](../projects/mmdet3d_plugin/maptr/detectors/maptr.py#L226) 中:

1. 保留原有 BEV 时序逻辑（`obtain_history_bev`）
2. 在调用 `forward_pts_train` 时，额外传入 `prev_track_info` 字典
3. 从 `pts_bbox_head` 的返回值中提取当前帧的 track 信息，更新 `self.prev_frame_info`

```python
# 核心伪代码 diff:
prev_track_info = {
    'prev_query': self.prev_frame_info['prev_query'],
    'prev_query_pos': self.prev_frame_info['prev_query_pos'],
    'prev_reference_points': compensated_ref_pts,  # 已补偿
    'prev_cls_scores': self.prev_frame_info['prev_cls_scores'],
    'prev_track_ids': self.prev_frame_info['prev_track_ids'],
} if self.prev_frame_info['prev_query'] is not None else None

outs = self.pts_bbox_head(
    pts_feats, lidar_feat, img_metas, prev_bev, prev_track_info)

# 从 outs 中提取新的 track 信息并更新缓存
self.prev_frame_info['prev_query'] = outs['track_query']
self.prev_frame_info['prev_reference_points'] = outs['track_ref_pts']
# ... etc
```

---

### 阶段二: Transformer — 新旧探针融合

#### 目标文件: [`projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py)

#### 修改 `forward` 函数 (L203)

```python
def forward(self, mlvl_feats, lidar_feat, img_metas, prev_bev=None, prev_track_info=None, only_bev=False):
    bs, num_cam, _, _, _ = mlvl_feats[0].shape
    dtype = mlvl_feats[0].dtype
    
    # 原有: 生成全部检测探针
    if self.query_embed_type == 'all_pts':
        detect_query_embeds = self.query_embedding.weight[:self.num_query].to(dtype)
    # ...
    
    # 新增: 如果有 track queries，则拼接
    if prev_track_info is not None:
        N_track = prev_track_info['prev_query'].shape[0]
        # 减少 detect queries 数量
        N_detect = self.num_query - N_track
        detect_query_embeds = self.query_embedding.weight[:N_detect].to(dtype)
        
        # 拼接: [N_detect + N_track, embed_dims*2]
        # track_query_embeds 需要包含 query_pos 分量
        track_query_embeds = torch.cat([
            prev_track_info['prev_query_pos'],  # embed_dims
            prev_track_info['prev_query'],       # embed_dims
        ], dim=-1)  # [N_track, embed_dims*2]
        
        object_query_embeds = torch.cat([detect_query_embeds, track_query_embeds], dim=0)
    else:
        object_query_embeds = detect_query_embeds
        N_detect = self.num_query
    
    # ... 后续逻辑不变
```

#### 目标文件: [`projects/mmdet3d_plugin/maptr/modules/transformer.py`](../projects/mmdet3d_plugin/maptr/modules/transformer.py)

在 `forward` 函数 (L267) 中，需要同时处理 detect 和 track 的 `reference_points`:

```python
# L333 附近修改
if prev_track_info is not None:
    track_ref_pts = prev_track_info['prev_reference_points']  # [N_track, 2], 已补偿+归一化
    detect_ref_pts = self.reference_points(query_pos[:N_detect]).sigmoid()
    reference_points = torch.cat([detect_ref_pts, track_ref_pts.unsqueeze(0).expand(bs, -1, -1)], dim=1)
else:
    reference_points = self.reference_points(query_pos).sigmoid()
```

**注意**: `MapTRDecoder` ([`decoder.py`](../projects/mmdet3d_plugin/maptr/modules/decoder.py)) **无需修改** — Self-Attention 天然支持任意数量 query 的交互。

---

### 阶段三: 强行标签分配

#### 目标文件: [`projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py`](../projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py)

修改 `assign` 函数 (L90):

```python
def assign(self, bbox_pred, cls_pred, pts_pred,
           gt_bboxes, gt_labels, gt_pts,
           gt_bboxes_ignore=None, eps=1e-7,
           gt_global_ids=None,      # 新增: GT 的全局 ID
           prev_track_ids=None,     # 新增: track queries 的历史 ID
           N_detect=None):          # 新增: detect query 数量
    """
    prev_track_ids: [N_track] - 上一帧匹配到的 GT 全局 ID
    gt_global_ids: [num_gts] - 当前帧 GT 的全局 ID
    """
    num_gts, num_bboxes = gt_bboxes.size(0), bbox_pred.size(0)
    
    assigned_gt_inds = bbox_pred.new_full((num_bboxes,), -1, dtype=torch.long)
    assigned_labels = bbox_pred.new_full((num_bboxes,), -1, dtype=torch.long)
    
    if num_gts == 0 or num_bboxes == 0:
        if num_gts == 0:
            assigned_gt_inds[:] = 0
        return AssignResult(num_gts, assigned_gt_inds, None, labels=assigned_labels), None
    
    # 第一步: 对 track queries 做 ID 强制匹配
    if prev_track_ids is not None and gt_global_ids is not None:
        N_track = len(prev_track_ids)
        for t_idx in range(N_track):
            track_id = prev_track_ids[t_idx]
            # 查找当前帧是否有相同 global_id 的 GT
            match_gt_idx = (gt_global_ids == track_id).nonzero(as_tuple=True)[0]
            if len(match_gt_idx) > 0:
                gt_idx = match_gt_idx[0].item()
                # track query 在拼接后的位置: N_detect + t_idx
                query_idx = N_detect + t_idx
                assigned_gt_inds[query_idx] = gt_idx + 1
                assigned_labels[query_idx] = gt_labels[gt_idx]
    
    # 第二步: 剩余未分配的 detect queries 继续用匈牙利算法
    # 只对 assigned_gt_inds == -1 的 query 和未被 track 占用的 GT 做匈牙利匹配
    unmatched_query_mask = (assigned_gt_inds == -1)
    unmatched_gt_mask = ...  # 未被 track 匹配的 GT
    
    if unmatched_query_mask.sum() > 0 and unmatched_gt_mask.sum() > 0:
        # 构造 cost matrix (只包含未匹配部分)
        # ... 匈牙利算法 ...
        pass
    
    # 第三步: 其余全部设为背景
    assigned_gt_inds[assigned_gt_inds == -1] = 0
    
    return AssignResult(num_gts, assigned_gt_inds, None, labels=assigned_labels), order_index
```

**关键变更**: `assign` 函数签名需要额外接收 `gt_global_ids`、`prev_track_ids`、`N_detect` 三个参数。这些参数需要从 head 的 `_get_target_single` -> `get_targets` -> `loss_single` 链路一路传递下来。

---

### 阶段四: 时序平滑 Loss

#### 目标文件: [`projects/mmdet3d_plugin/maptr/losses/map_loss.py`](../projects/mmdet3d_plugin/maptr/losses/map_loss.py)

新增 `TemporalSmoothLoss` 类:

```python
@LOSSES.register_module()
class TemporalSmoothLoss(nn.Module):
    """约束前后帧相同 ID 车道线的起止点位移"""
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super().__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction
    
    def forward(self, pred_pts, prev_pred_pts, track_mask):
        """
        pred_pts: [N_track, num_pts, 2] - 当前帧预测的起止点
        prev_pred_pts: [N_track, num_pts, 2] - 上一帧同一 track 的预测
        track_mask: [N_track] - 哪些 track 在两帧间成功匹配
        """
        if track_mask.sum() == 0:
            return torch.tensor(0.0, device=pred_pts.device)
        
        # 只对成功追踪的 track 计算 Loss
        valid_pred = pred_pts[track_mask]      # [M, num_pts, 2]
        valid_prev = prev_pred_pts[track_mask]  # [M, num_pts, 2]
        
        # L2 约束起止点位移
        loss = F.mse_loss(valid_pred, valid_prev, reduction='none').sum(dim=(1,2))
        loss = loss.mean() * self.loss_weight
        return loss
```

#### 目标文件: [`projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py)

在 `loss_single` (L487) 或 `loss` (L613) 函数中，增加 temporal loss 计算:

```python
# 在 loss 函数中
if prev_track_info is not None and 'prev_pts_preds' in prev_track_info:
    # 找到那些在 assigner 中被强制匹配的 track queries
    # 构造 track_mask: 哪些 track 在当前帧成功匹配到 GT
    loss_temporal = self.loss_temporal(
        current_pts_preds_for_tracks,
        prev_track_info['prev_pts_preds'],
        track_mask
    )
    losses['loss_temporal'] = loss_temporal
```

---

### 阶段五: 分数过滤淘汰

#### 目标文件: [`projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py)

在 `get_bboxes` 或后处理部分:

```python
def _filter_track_queries(self, cls_scores, track_mask, score_thr=0.2, pc_range=None):
    """
    淘汰低置信度或跑出 BEV 边界的 track query
    
    cls_scores: [N_track, num_classes]
    track_mask: [N_track] bool
    
    Returns:
        keep_mask: [N_track] - 更新后的 track_mask
    """
    max_scores = cls_scores.sigmoid().max(dim=-1)[0]
    score_keep = max_scores > score_thr
    return track_mask & score_keep
```

对于跑出 BEV 边界的检查，在 decoder 迭代更新 reference_points 后判断是否超出 `[0, 1]` 范围。

---

## 四、实施顺序与依赖关系

```
阶段零 (数据预处理)
   ↓
阶段一 (模型总控缓存) ──→ 阶段二 (探针融合)
                              ↓
                         阶段三 (强制分配) ──→ 阶段四 (时序 Loss)
                              ↓
                         阶段五 (分数过滤)
```

**建议先做阶段一+二，不做三/四/五，先用最简单的软方式验证追踪传播是否带来性能提升:**

- 阶段一: 缓存 track queries
- 阶段二: 拼接送入 decoder
- 不做强制分配（让匈牙利算法自由匹配）
- 不做时序 Loss（纯粹靠 Self-Attention 的信息传递）
- 不做分数过滤（先用固定数量 track queries）

如果可以仅靠信息传递（探针融合 + Self-Attention）就带来提升，则说明方向正确，再逐步加入阶段三/四/五。

---

## 五、关键风险与缓解

| 风险 | 影响 | 缓解措施 |
|---|---|---|
| NuScenesMap lane token 跨场景唯一性 | ✅ **已确认**: `record['token']` 是 32 字符 UUID，全局唯一 | 无需缓解 |
| boundary/ped_crossing 经 `unary_union` 合并后丢失原始 token | poly_geoms_to_instances 返回的几何无自然 ID | 使用轮廓坐标 `hash()` 生成 ID（同物理轮廓 → 同坐标 → 同 hash） |
| 当前 `prepare_train_data` 随机采样导致 prev 帧不是 t-1 | 错误的时间关联 | 改为严格顺序采样（`index-1` 而非 `random.shuffle`） |
| `query_pos` 从固定 Embedding 生成，track query 的 query_pos 不反映当前参考点 | 位置编码不正确 | track query 的 query_pos 需从补偿后 reference_points 通过 positional encoding 重新生成 |
| 匈牙利算法 cost matrix 大小变化（部分已强制分配） | 维度不匹配 | cost matrix 只包含未分配部分 |
