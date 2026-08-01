# 阶段一+二: 查询缓存 + 探针融合（软追踪验证方案）

## 策略目标

在不引入数据预处理、强制分配、时序 Loss 的前提下，仅通过**缓存上一帧 query + 拼接送入 Decoder 做 Self-Attention 交互**，验证查询级时序信息传递是否能带来性能提升。

核心假设: track queries 携带了上一帧的几何先验，通过 Self-Attention 可以辅助 detect queries 更快收敛到正确位置。

---

## 涉及文件

| 文件 | 修改类型 | 说明 |
|---|---|---|
| [`maptr.py`](projects/mmdet3d_plugin/maptr/detectors/maptr.py) | 修改 | 扩展 prev_frame_info，增加 ego-motion 补偿，传递 prev_track_info |
| [`maptr_head.py`](projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py) | 修改 | forward 函数中拼接 track+detect queries |
| [`transformer.py`](projects/mmdet3d_plugin/maptr/modules/transformer.py) | 修改 | forward 函数中拼接 reference_points |
| [`decoder.py`](projects/mmdet3d_plugin/maptr/modules/decoder.py) | **不修改** | Self-Attention 天然支持任意数量 query |
| [`nuscenes_map_dataset.py`](projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py) | **不修改** | 数据管线保持不变 |

---

## 一、阶段一: 模型总控 — 查询级缓存 + Ego-Motion 补偿

### 目标文件: [`maptr.py`](projects/mmdet3d_plugin/maptr/detectors/maptr.py)

### 1.1 扩展 `prev_frame_info` (修改 `__init__`, L52-58 附近)

`prev_frame_info` 已有 BEV 级缓存。在此基础上**增加**查询级字段:

```python
# 在 __init__ 中 self.prev_frame_info 字典内增加以下字段:
self.prev_frame_info = {
    # === 原有 BEV 级缓存（保持不变）===
    'prev_bev': None,
    'scene_token': None,
    'prev_pos': 0,
    'prev_angle': 0,
    # === 新增查询级缓存 ===
    'prev_query': None,            # [N_track, embed_dims]
    'prev_query_pos': None,        # [N_track, embed_dims]  
    'prev_reference_points': None, # [N_track, 2] (normalized [0,1])
    'prev_ego2global': None,       # 4x4 np.ndarray — 用于参考点坐标变换
}
```

### 1.2 新增 Ego-Motion 补偿方法 (纯 GPU)

在 `MapTR` 类中新增私有方法 `_compensate_reference_points()`。

**设计原则**: 全 GPU 运算，零 CPU-GPU 数据搬移。`prev_ref_pts` 已在 GPU 上且已 `detach()`，`ego2global` 矩阵从 numpy 转为 Tensor 后也放在同 device。

```python
def _compensate_reference_points(self, prev_ref_pts, prev_ego2global, curr_ego2global):
    """
    纯 PyTorch 实现。将上一帧参考点变换到当前帧车体坐标系下，然后重新归一化。

    Args:
        prev_ref_pts: [N_track, 2] Tensor - 归一化坐标 [0,1] (已 detach)
        prev_ego2global: 4x4 np.ndarray - 上一帧 ego->global 变换矩阵
        curr_ego2global: 4x4 np.ndarray - 当前帧 ego->global 变换矩阵

    Returns:
        [N_track, 2] Tensor - 补偿后重新归一化的参考点
    """
    pc_range = self.pts_bbox_head.pc_range  # [xmin, ymin, zmin, xmax, ymax, zmax]
    patch_w = pc_range[3] - pc_range[0]
    patch_h = pc_range[4] - pc_range[1]

    # 1. 反归一化 (纯 GPU)
    ref_pts = prev_ref_pts.detach()  # 严格切断梯度
    pts_prev_ego = torch.zeros((ref_pts.shape[0], 4), device=ref_pts.device)
    pts_prev_ego[:, 0] = ref_pts[:, 0] * patch_w + pc_range[0]
    pts_prev_ego[:, 1] = ref_pts[:, 1] * patch_h + pc_range[1]
    pts_prev_ego[:, 3] = 1.0

    # 2. 坐标变换: prev_ego -> global -> curr_ego
    prev_e2g = torch.tensor(prev_ego2global, dtype=torch.float32, device=ref_pts.device)
    curr_e2g = torch.tensor(curr_ego2global, dtype=torch.float32, device=ref_pts.device)
    rel_transform = torch.inverse(curr_e2g) @ prev_e2g
    pts_curr_ego = (rel_transform @ pts_prev_ego.T).T

    # 3. 重新归一化 (纯 GPU)
    ref_pts_normalized = torch.zeros_like(ref_pts)
    ref_pts_normalized[:, 0] = (pts_curr_ego[:, 0] - pc_range[0]) / patch_w
    ref_pts_normalized[:, 1] = (pts_curr_ego[:, 1] - pc_range[1]) / patch_h

    return ref_pts_normalized
```

### 1.3 修改 `forward_train` (L226-285) — 含 scene_token 防抖拦截

在现有 BEV 时序逻辑**之后**，增加查询级缓存传递。

**关键**: 必须在构建 `prev_track_info` 前校验 `scene_token`。若跨场景，缓存必须失效。

```python
@force_fp32(apply_to=('img','points','prev_bev'))
def forward_train(self, points=None, img_metas=None, gt_bboxes_3d=None,
                  gt_labels_3d=None, gt_labels=None, gt_bboxes=None,
                  img=None, proposals=None, gt_bboxes_ignore=None,
                  img_depth=None, img_mask=None):
    lidar_feat = None
    if self.modality == 'fusion':
        lidar_feat = self.extract_lidar_feat(points)

    len_queue = img.size(1)
    prev_img = img[:, :-1, ...]
    img = img[:, -1, ...]
    prev_img_metas = copy.deepcopy(img_metas)
    prev_bev = self.obtain_history_bev(prev_img, prev_img_metas) if len_queue > 1 else None
    img_metas = [each[len_queue-1] for each in img_metas]
    if not img_metas[0]['prev_bev_exists']:
        prev_bev = None
    img_feats = self.extract_feat(img=img, img_metas=img_metas)

    # === 新增: scene_token 防抖 + 构建 prev_track_info ===
    curr_scene_token = img_metas[0]['scene_token']
    if self.prev_frame_info['scene_token'] != curr_scene_token:
        # 场景切换或首帧: 清空查询级缓存
        self.prev_frame_info['prev_query'] = None
        self.prev_frame_info['prev_query_pos'] = None
        self.prev_frame_info['prev_reference_points'] = None
        self.prev_frame_info['prev_ego2global'] = None

    prev_track_info = None
    if self.prev_frame_info['prev_query'] is not None:
        curr_ego2global = img_metas[0]['ego2global']  # 4x4 np.ndarray
        compensated_ref_pts = self._compensate_reference_points(
            self.prev_frame_info['prev_reference_points'],
            self.prev_frame_info['prev_ego2global'],
            curr_ego2global
        )
        prev_track_info = {
            'prev_query': self.prev_frame_info['prev_query'],
            'prev_query_pos': self.prev_frame_info['prev_query_pos'],
            'prev_reference_points': compensated_ref_pts,
        }

    losses = dict()
    losses_pts = self.forward_pts_train(
        img_feats, lidar_feat, gt_bboxes_3d,
        gt_labels_3d, img_metas, gt_bboxes_ignore, prev_bev,
        prev_track_info=prev_track_info  # <- 新增参数
    )
    losses.update(losses_pts)

    # === 新增: 更新 scene_token（已有字段，确保一致） ===
    self.prev_frame_info['scene_token'] = curr_scene_token

    return losses
```

> **注意**: `prev_frame_info['scene_token']` 在原有代码中已存在且被 `forward_test` 使用（L294-298）。此处复用同一字段做训练时的 scene 边界检测。

### 1.4 修改 `forward_pts_train` (L118-145)

```python
def forward_pts_train(self, pts_feats, lidar_feat, gt_bboxes_3d,
                      gt_labels_3d, img_metas, gt_bboxes_ignore=None,
                      prev_bev=None, prev_track_info=None):  # <- 新增参数
    outs = self.pts_bbox_head(
        pts_feats, lidar_feat, img_metas, prev_bev,
        prev_track_info=prev_track_info)  # <- 透传
    loss_inputs = [gt_bboxes_3d, gt_labels_3d, outs]
    losses = self.pts_bbox_head.loss(*loss_inputs, img_metas=img_metas)
    return losses
```

### 1.5 修改 `forward_test` (L287-320)

同理在测试时构建 `prev_track_info` 并传入 `simple_test`。

### 1.6 在 `get_data_info` 中暴露 `ego2global` 矩阵

当前已存在 `ego2global_translation` + `ego2global_rotation`。在 L1196-1199 附近增加:

```python
ego2global = np.eye(4, dtype=np.float32)
ego2global[:3, :3] = Quaternion(input_dict['ego2global_rotation']).rotation_matrix
ego2global[:3, 3] = input_dict['ego2global_translation']
input_dict['ego2global'] = ego2global
```

---

## 二、阶段二: Transformer — 新旧探针融合

### 目标文件: [`maptr_head.py`](projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py)

### 2.1 修改 `forward` 函数 (L203)

核心逻辑: 如果有 `prev_track_info`，则将 `object_query_embeds` 构造为 `detect_queries + track_queries` 的拼接。

```python
@force_fp32(apply_to=('mlvl_feats', 'prev_bev'))
def forward(self, mlvl_feats, lidar_feat, img_metas, prev_bev=None,
            prev_track_info=None, only_bev=False):  # <- 新增参数
    bs, num_cam, _, _, _ = mlvl_feats[0].shape
    dtype = mlvl_feats[0].dtype

    if self.query_embed_type == 'all_pts':
        object_query_embeds = self.query_embedding.weight.to(dtype)
    elif self.query_embed_type == 'instance_pts':
        pts_embeds = self.pts_embedding.weight.unsqueeze(0)
        instance_embeds = self.instance_embedding.weight.unsqueeze(1)
        object_query_embeds = (pts_embeds + instance_embeds).flatten(0, 1).to(dtype)

    # === 新增: track query 拼接逻辑 ===
    if prev_track_info is not None:
        N_track = prev_track_info['prev_query'].shape[0]
        N_detect = self.num_query - N_track
        if N_detect > 0:
            if self.query_embed_type == 'all_pts':
                detect_query_embeds = self.query_embedding.weight[:N_detect].to(dtype)
            elif self.query_embed_type == 'instance_pts':
                detect_instance_embeds = self.instance_embedding.weight[:N_detect].unsqueeze(1)
                detect_query_embeds = (pts_embeds + detect_instance_embeds).flatten(0, 1).to(dtype)
            track_query_embeds = torch.cat([
                prev_track_info['prev_query_pos'],
                prev_track_info['prev_query'],
            ], dim=-1).to(dtype)
            object_query_embeds = torch.cat([detect_query_embeds, track_query_embeds], dim=0)
        else:
            track_query_embeds = torch.cat([
                prev_track_info['prev_query_pos'],
                prev_track_info['prev_query'],
            ], dim=-1).to(dtype)
            object_query_embeds = track_query_embeds[:self.num_query]
            N_detect = 0
    else:
        N_detect = self.num_query
    # === 拼接结束 ===

    # ... BEV embedding / positional encoding 不变 ...

    outputs = self.transformer(
        mlvl_feats, lidar_feat, bev_queries,
        object_query_embeds,
        self.bev_h, self.bev_w,
        grid_length=(self.real_h / self.bev_h, self.real_w / self.bev_w),
        bev_pos=bev_pos,
        reg_branches=self.reg_branches if self.with_box_refine else None,
        cls_branches=self.cls_branches if self.as_two_stage else None,
        img_metas=img_metas, prev_bev=prev_bev,
        prev_track_info=prev_track_info,  # <- 新增
        N_detect=N_detect,                 # <- 新增
    )
    # ... 后续不变 ...
```

### 目标文件: [`transformer.py`](projects/mmdet3d_plugin/maptr/modules/transformer.py)

### 2.2 修改 `forward` 函数 (L267)

在 `reference_points` 生成时，track queries 使用补偿后的参考点:

```python
def forward(self, mlvl_feats, lidar_feat, bev_queries, object_query_embed,
            bev_h, bev_w, grid_length=[0.512, 0.512], bev_pos=None,
            reg_branches=None, cls_branches=None, prev_bev=None,
            prev_track_info=None, N_detect=None, **kwargs):  # <- 新增参数

    bev_embed = self.get_bev_features(...)

    bs = mlvl_feats[0].size(0)
    query_pos, query = torch.split(object_query_embed, self.embed_dims, dim=1)
    query_pos = query_pos.unsqueeze(0).expand(bs, -1, -1)
    query = query.unsqueeze(0).expand(bs, -1, -1)

    # === 修改: reference_points 生成 ===
    if prev_track_info is not None and N_detect is not None:
        detect_query_pos = query_pos[:, :N_detect, :]
        detect_ref_pts = self.reference_points(detect_query_pos).sigmoid()
        track_ref_pts = prev_track_info['prev_reference_points']
        track_ref_pts = track_ref_pts.unsqueeze(0).expand(bs, -1, -1)
        reference_points = torch.cat([detect_ref_pts, track_ref_pts], dim=1)
    else:
        reference_points = self.reference_points(query_pos).sigmoid()

    init_reference_out = reference_points
    # ... decoder 调用不变 ...
```

### 2.3 `MapTRDecoder` — 无需修改

Self-Attention 天然支持任意数量 query 的交互。

---

## 三、首帧冷启动与缓存更新策略

### 3.1 首帧

`prev_frame_info['prev_query'] is None` → `prev_track_info=None` → 退化为原始 MapTR。

### 3.2 缓存更新（置信度 Top-K 选择）

每帧结束后选择 cls_score 最高的 K 个 query 作为下一帧 track queries:

```python
def _update_track_cache(self, outs, img_metas):
    K = self.num_track_queries  # 可配参数, 如 20
    cls_scores = outs['all_cls_scores'][-1]  # 最后一层
    max_scores = cls_scores.sigmoid().max(dim=-1)[0]  # [bs, num_query]
    _, topk_indices = torch.topk(max_scores[0], K)
    # 从 hs/inter_references 中提取 top-K 对应的 query 和参考点
```

---

## 四、数据流全景

```
Frame t-1: forward(prev_track_info=None) -> 全 detect queries -> 提取 top-K -> 存入缓存

Frame t: forward(prev_track_info={...})
  1. ego-motion 补偿参考点
  2. 拼接 N_detect 新探针 + N_track 历史探针
  3. Decoder Self-Attention 交互
  4. 提取新的 top-K 更新缓存
```

## 五、实现注意事项

1. **梯度切断**: track query 来自上一帧，必须 `.detach()`

2. **bs=1 起步**: 不同 sample 的 N_track 不同，先限制 bs=1

3. **致命陷阱 — 跨场景随机采样不可容忍**:
   当前 `prepare_train_data` (L1028-1029) 的 `random.shuffle(index_list)` 会导致 frame t-1 和 frame t 来自不同 scene。
   - **后果**: `inv(curr_ego2global) @ prev_ego2global` 成为跨物理时空的乱码矩阵，track queries 的参考点被甩到错误位置
   - **网络反噬**: Transformer Self-Attention 会学到 "track queries 全是噪音"，主动将其注意力权重降为 0
   - **解决方案**: 已在 1.3 节通过 `scene_token` 对比做防抖拦截。跨 scene 时自动清空查询级缓存，退化为纯 detect 模式。无需修改 DataLoader

4. **num_query 总数**: 保持为 `self.num_query`，track 占 K 个，detect 占 `num_query - K` 个

5. **query_pos 与 reference_points 的撕裂风险**:
   V1 直接复用上一帧 decoder 输出的 `query_pos`。但 reference_points 已经过 ego-motion 补偿发生了物理移动，而 query_pos 仍保留旧的位置编码。
   - **V1 容忍**: 先跑通验证整体流程
   - **若收敛困难**: 下一步必须用补偿后的 reference_points 通过 sinusoidal encoding 重新生成 query_pos，消除位置编码撕裂
