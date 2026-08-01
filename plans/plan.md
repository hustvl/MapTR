# MapTR 时序查询追踪与离线大地图主计划


# ！！！！不要管av2数据集！！！！我们只做nuscense


> 本文档是当前唯一执行基准。后续实现、验证、评审和验收均以本文件为准。
>
> [`plans/stage4.md`](stage4.md) 与 [`plans/temporal_query_tracking_plan.md`](temporal_query_tracking_plan.md) 仅作为历史设计记录保留；其中状态、范围和接口描述若与本文冲突，以本文为准。

## 1. 最终目标

在不破坏原始逐帧 MapTR 基线的前提下，完成以下可独立验证的能力：

1. 从同一 scene 的严格相邻帧构造训练队列。
2. 将历史 decoder vector query 及 reference points 传播到当前帧。
3. 使用完整 LiDAR 到 global 变换补偿相邻帧位姿变化。
4. 使用稳定地图要素 ID 约束 track query 与当前 GT 的分配。
5. 保留 detect query 发现新要素，并对未固定匹配部分继续执行 Hungarian matching。
6. 在基础时序链路稳定后，再决定是否加入 temporal geometry loss 和完整 track 生命周期。
7. 按 scene 执行前向、后向离线推理，将局部预测转换为 global 向量并确定性融合。
8. 输出可复现的场景级 JSON；GeoJSON 和 PNG 作为独立交付项验收。

## 2. 当前实现基线

### 2.1 已完成但尚未完成运行时验收

- [`CustomNuScenesLocalMapDataset.prepare_train_data()`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:1091) 已沿 NuScenes `prev` token 构造严格相邻、同 scene、固定长度的训练队列。
- [`VectorizedLocalMap._stable_global_id()`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:537) 已使用 SHA-1 字符串生成跨进程稳定 ID。
- [`CustomNuScenesLocalMapDataset.union2one()`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:1131) 已保留队列内各帧的 GT vectors、labels 和 global IDs。
- [`MapTR.forward_train()`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py:258) 已具备队列内历史帧前向、memory 构造和相邻帧传播骨架，并显式限制 batch size 为 1。
- [`MapTR._compensate_track_memory()`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py:232) 已使用完整 `lidar2global` 矩阵执行 reference point 坐标补偿。
- [`MapTRHead.forward()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:204) 已支持 detect query 与 track query 拼接，并保持 decoder 总 query 数不变。
- [`MapTRHead.build_track_memory()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:420) 已能保存 query、reference points、scores、上一帧 points prediction、track IDs 和 track labels。
- [`MapTRHead.loss()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:809) 到 [`MapTRAssigner.assign()`](../projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py:90) 的 GT ID 与 track ID 调用链已经接通。
- [`MapTRAssigner.assign()`](../projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py:90) 已先预留唯一 ID 且类别一致的 track/GT pair，再对剩余行列执行 Hungarian matching。
- [`OfflineSceneMapper`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py) 已具备 scene-local 前向/后向传播、global 坐标转换和确定性融合入口。
- [`DeterministicSceneFusion`](../projects/mmdet3d_plugin/maptr/offline/geometry.py:137) 已包含重复观测融合与保守端点拼接。
- [`offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py) 已固定输出 scene JSON，并可选输出 PNG。

以上内容只能视为“代码路径存在”，不能视为“功能已验收”。当前环境缺少 `mmdet`，现有 geometry 测试尚未在完整项目运行环境中通过。

### 2.2 部分完成

#### A. 时序训练默认配置

[`maptr_tiny_r50_24e.py`](../projects/configs/maptr/maptr_tiny_r50_24e.py) 当前 `queue_length` 为 1。该设置只运行逐帧 baseline，不会进入历史 query memory 路径。

范围调整：

- 保留 `queue_length=1` 作为实验 A 的逐帧 baseline。
- 新建或通过配置覆盖得到 `queue_length=2` 的时序 smoke 配置。
- 不再把同一份默认配置同时当作 baseline 和时序训练配置。

#### B. ID-aware assignment

当前固定匹配已满足：ID 唯一、类别一致、GT 不重复占用、剩余部分 Hungarian fallback。

仍缺少计划要求的几何门控。正式认定 ID matching 完成前，必须加入可配置的几何阈值；不通过门控的 pair 必须回到 Hungarian fallback，而不是强制匹配。

#### C. Track memory 选择与生命周期

当前 memory 已携带身份和上一帧几何，但尚未实现完整生命周期：

- 低分阈值过滤。
- reference points 出界过滤。
- track age。
- 漏检保活。
- 连续失败淘汰。
- scene 边界状态验证。

范围调整：第一轮训练只要求 queue-local memory，不要求跨 DataLoader iteration 持久化，也不要求完整 age/miss 生命周期。

#### D. 稳定 ID 的 MultiLineString 语义

[`VectorizedLocalMap._one_type_line_geom_to_instances()`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:676) 当前为同一父 record 的多个可见子段追加稳定的 part 序号。

范围调整：主计划接受“父 record ID + 稳定 part 序号”作为当前 ID 契约，不再要求所有子段共享完全相同 ID。验收重点改为：

- 同一裁剪拓扑在相邻帧中的 part 排序必须稳定。
- 单帧内不同子段 ID 必须唯一。
- 若裁剪拓扑变化导致 part 数量或顺序变化，不得依赖 ID 强制匹配，必须由几何门控拒绝并回退 Hungarian。

#### E. 离线输出

当前已完成 JSON，PNG 为显式开关，GeoJSON 未实现。

范围调整：

- 第一交付门禁：确定性 JSON。
- 第二交付门禁：可选 PNG 可视化。
- 第三交付门禁：GeoJSON FeatureCollection。
- 不把 GeoJSON 缺失视为阻塞时序训练 smoke，但它会阻塞“最终大地图交付完成”。

### 2.3 尚未实现

- ID 固定匹配的几何门控。
- temporal geometry loss。
- 完整 track 生命周期管理。
- 针对 queue、ID、assigner、memory shape、坐标补偿和 scene 隔离的完整测试。
- A/B/C/D 消融训练与指标比较。
- GeoJSON 输出。
- 正式 checkpoint 的 scene 级重复运行验收。

## 3. 当前非目标

以下内容不进入第一轮时序训练交付：

- batch size 大于 1 的独立 query memory。
- 跨 DataLoader iteration 的训练状态缓存。
- 跨 scene 的共享 memory。
- 在 ID assignment 未验证前加入 temporal geometry loss。
- 在 smoke test 未通过前执行完整 24 epoch 时序训练。
- 一次性实现复杂 track age、miss count 和重识别策略。

## 4. 后续执行顺序与验收标准

### 阶段 0：冻结实验配置和基线

任务：

- 保留实验 A：`queue_length=1`，不传播 track query。
- 建立实验 B/C 的时序配置：`samples_per_gpu=1`、`queue_length=2`、`max_track_vectors=10` 或 20。
- 明确 checkpoint、数据 split、随机种子和日志目录。
- 为 baseline 与 temporal smoke 使用不同工作目录，避免结果覆盖。

验收标准：

- 配置展开后，实验 A 的 `queue_length` 等于 1。
- 配置展开后，实验 B/C 的 `queue_length` 等于 2，且每 GPU batch size 等于 1。
- 两组配置除时序相关开关外保持训练超参数一致。

### 阶段 1：静态合同测试

任务：

- 为严格相邻 queue、scene 隔离、历史不足行为增加 dataset 测试。
- 验证每帧 GT vector、label、global ID 数量严格一致。
- 验证 SHA-1 ID 跨进程稳定。
- 验证 MultiLineString part ID 在相同输入下稳定且单帧唯一。
- 验证平移、旋转、LiDAR 外参和往返坐标补偿。
- 验证 `all_pts` 与 `instance_pts` 两种模式下 detect/track 拼接后的 query 数量和 shape。

验收标准：

- 所有新增单元测试通过。
- 修改文件通过 Python 语法编译。
- 修改范围通过 `git diff --check`。
- 空 GT、空 track、零个可保留 track 不抛出非预期异常。

### 阶段 2：Soft query propagation smoke

任务：

- 先运行实验 A 的短 smoke，记录基线 loss 和显存。
- 再运行实验 B：只启用 query propagation，不使用 ID 固定匹配。
- 运行 100～500 iterations，持续记录 query shape、device、显存峰值和各 loss。
- 确认 memory 仅存在于当前训练 queue，不跨 iteration 或 scene 泄漏。

验收标准：

- 每个 iteration 的分类、点回归和方向 loss 均为有限值。
- decoder query 总数始终等于配置的总 query 数。
- track vector 数不超过 `max_track_vectors`，detect vector 数始终大于 0。
- reference points 在传播前后均为有限值；进入 decoder 前按既定边界策略处理。
- 实验 B 能连续完成目标 iterations，无 shape、device、DataContainer 或 CUDA 错误。
- 与实验 A 相比，显存增长被记录且可接受后，才进入下一阶段。

### 阶段 3：完成并验证 ID-aware assignment

任务：

- 在 [`MapTRAssigner.assign()`](../projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py:90) 增加可配置几何门控。
- 固定匹配条件统一为：ID 唯一、类别一致、query/GT 唯一、几何距离通过阈值。
- 对不满足任一条件的 pair 执行 Hungarian fallback。
- 增加重复 ID、类别不一致、距离超阈值、空 GT 和部分匹配测试。
- 运行实验 C：query propagation + ID matching，不加入 temporal loss。

验收标准：

- 一个 query 最多固定匹配一个 GT，一个 GT 最多被一个 query 占用。
- 固定 pair 从 residual cost matrix 的行列中同时移除。
- 几何门控拒绝后，该 query 和 GT 仍可参与 residual Hungarian。
- 重复 ID 不进行强制匹配。
- 每层 decoder 使用相同的 ID 约束合同。
- 实验 C 能完成 smoke iterations，loss 有限，固定匹配率和 fallback 比例被记录。

### 阶段 4：Track memory 最小生命周期

任务：

- 增加 memory 最低分阈值。
- 过滤非有限和明确越界的 reference points。
- 确保首帧纯 detect query 冷启动。
- 确保每个 scene、每个前向/后向 pass 独立初始化 memory。
- 保持训练 memory 仅在单个 queue 内传播。

验收标准：

- 无有效 track 时自动回退纯 detect query。
- track 填满上限时仍保留至少一个 detect vector 槽位。
- scene 切换或反向 pass 开始时不存在旧 memory。
- 被过滤 track 不参与 ID 固定匹配。

完整 age、漏检保活和连续失败计数延后到阶段 6，除非实验结果证明它们是继续训练的必要条件。

### 阶段 5：离线场景重建基础验收

任务：

- 使用已有 checkpoint 对一个短 scene 运行 [`OfflineSceneMapper.reconstruct_scene()`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py:119)。
- 验证 forward 和 backward memory 独立。
- 验证局部 LiDAR 坐标经 `lidar2global` 转换到 global 坐标。
- 验证重复观测融合和端点拼接不会跨类别。
- 固定输出 JSON，并在需要时输出 PNG。

验收标准：

- 相同配置、checkpoint 和 scene 连续运行两次，JSON 的 feature 顺序和数值在规定精度内一致。
- JSON 中每个 feature 至少包含 label、coordinates、confidence、source frames 和 observation count。
- global 坐标不因忽略 LiDAR 外参产生固定偏移。
- forward/backward 观测融合后不存在明显的跨类别合并。
- 无预测或无可融合 feature 时输出合法空结果，而不是中途崩溃。

### 阶段 6：根据实验结果选择增强项

只有阶段 0～5 全部通过后，才按证据选择以下增强项：

1. Temporal geometry loss。
2. Track age、漏检保活和连续失败淘汰。
3. 更复杂的几何门控或类别专用阈值。
4. `queue_length=3` 或 4。
5. batch size 扩展。

Temporal loss 若启用，必须满足：

- 只对当前帧成功匹配同一 global ID 的 track query 计算。
- 上一帧预测已变换到当前 LiDAR 坐标系。
- 无有效 pair 时返回 device 一致且梯度安全的零损失。
- 支持启用开关、loss weight、warmup、score threshold 和 geometry gate。
- 先以独立实验 D 运行，不改变实验 A/B/C 的定义。

### 阶段 7：正式消融与最终大地图交付

实验矩阵：

| 实验 | Query propagation | ID matching | Temporal loss | 用途 |
|---|---:|---:|---:|---|
| A | 否 | 否 | 否 | 原始逐帧基线 |
| B | 是 | 否 | 否 | 验证 soft propagation |
| C | 是 | 是 | 否 | 验证身份约束收益 |
| D | 是 | 是 | 是 | 可选完整时序模型 |

统一记录：

- 常规 mAP 和各类别 AP。
- Chamfer 指标。
- 相邻帧同一 ID 的点位抖动。
- 固定 ID 匹配率、Hungarian fallback 比例和重复 ID 数量。
- ID switch 和 track 保持率。
- 重复预测比例。
- 融合后 feature 数量与平均 observation count。
- 吞吐、显存峰值和失败样本。

最终交付验收：

- 选定 checkpoint 的依据可由 A/B/C/D 指标复现。
- 对目标 scene 集合输出确定性 JSON。
- PNG 可视化能正确区分类别并保持 global 等比例坐标。
- 增加 GeoJSON FeatureCollection 导出，每个 feature 为带类别和置信度属性的 LineString。
- 相同输入重复执行的 JSON 与 GeoJSON 在规定精度内一致。
- 生成命令、配置覆盖、checkpoint 标识和输出目录写入交付说明。

## 5. 阶段门禁

严格遵守以下顺序：

```text
静态合同测试
    → A/B smoke
    → 几何门控与 C smoke
    → 最小生命周期
    → 单 scene 离线重建
    → 可选 temporal loss 与 D
    → 正式训练和全量大地图
```

任一阶段出现以下情况必须停止升级：

- loss 出现 NaN 或 Inf。
- query 数量或 vector/point 单位混用。
- DataContainer 或 device 不一致。
- memory 跨 scene 或 iteration 泄漏。
- ID 固定匹配重复占用 GT。
- 坐标转换忽略 LiDAR 外参。
- 重复运行输出不确定且原因不明。

## 6. 下一步执行清单

1. 建立独立的 baseline 与 temporal smoke 配置，使后者明确使用 `queue_length=2`。
2. 补齐阶段 1 的静态合同测试，并在完整依赖环境运行。
3. 分离运行实验 A 和实验 B 的短 smoke。
4. 在 [`MapTRAssigner.assign()`](../projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py:90) 增加几何门控及 residual Hungarian 测试。
5. 运行实验 C，记录固定匹配和 fallback 指标。
6. 完成最小 track 过滤和 scene 隔离验收。
7. 对单 scene 验证双向离线重建与确定性 JSON。
8. 根据 A/B/C 结果决定是否实施 temporal loss 和实验 D。
9. 最后补齐 GeoJSON 与全量场景交付。

## 7. 2026-07-21 当前工作记录

### 7.1 本轮目标与改动范围

本轮工作针对未提交的时序 MapTR 与离线场景重建改动执行代码审查，并修复审查中发现的兼容性回归。当前主要未提交代码改动集中于：

- [`maptr_tiny_r50_24e.py`](../projects/configs/maptr/maptr_tiny_r50_24e.py)：保留逐帧 `queue_length=1` 基线，设定 `samples_per_gpu=1`、`max_track_vectors=20`，并补充离线融合端点拼接阈值。
- [`maptr_tiny_r50_24e_temporal_smoke.py`](../projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py)：新增 `queue_length=2` 的独立时序 smoke 配置和独立 `work_dir`。
- [`nuscenes_map_dataset.py`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py)：构造严格相邻训练 queue、稳定 GT map ID、队列内历史 GT 合同，以及完整 `lidar2global` 场景帧合同。
- [`maptr.py`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py)、[`maptr_head.py`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py) 与 [`maptr_assigner.py`](../projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py)：实现 queue-local query memory、LiDAR 坐标补偿、detect/track query 拼接和 ID 优先的 residual Hungarian 分配。
- [`geometry.py`](../projects/mmdet3d_plugin/maptr/offline/geometry.py)、[`scene_mapper.py`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py) 与 [`offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py)：实现 `lidar2global` 离线双向场景重建、重复观测融合、保守端点拼接、JSON 输出和可选 PNG 输出。
- [`tools/test.py`](../tools/test.py)：恢复单卡测试路径并在 `--out` 时同时落盘 pickle 和按 sample token 索引的 JSON 预测结果。
- [`tools/dist_test.sh`](../tools/dist_test.sh) 与 [`tools/train.py`](../tools/train.py)：移除默认强制 `bbox` 评估，以及冗余的模块路径、完整配置和模型树日志。

工作区还包含实验输出、可视化资产、合并脚本和说明文档等未跟踪文件；这些文件并未纳入本轮核心代码审查结论，提交前应按交付目的单独筛选。

### 7.2 审查发现与已采取的修复

审查最初发现两项会破坏既有工作流的回归，均已修复为与 `HEAD` 保持兼容，因此当前不再显示为未提交差异：

1. **AV2 数据集注册回归（已修复）**
   - 风险：清空 [`av2_map_dataset.py`](../projects/mmdet3d_plugin/datasets/av2_map_dataset.py) 并删除 [`datasets/__init__.py`](../projects/mmdet3d_plugin/datasets/__init__.py) 中的导入，会使仍使用 `CustomAV2LocalMapDataset` 的 [`maptr_tiny_r50_av2_24e.py`](../projects/configs/maptr/maptr_tiny_r50_av2_24e.py) 无法通过数据集注册表构建。
   - 处理：已恢复 [`av2_map_dataset.py`](../projects/mmdet3d_plugin/datasets/av2_map_dataset.py) 的完整实现和 [`CustomAV2LocalMapDataset`](../projects/mmdet3d_plugin/datasets/av2_map_dataset.py) 的导入注册。
   - 限制：恢复的历史 AV2 实现编译时仍有 6 处 `is` 比较字符串字面量的 `SyntaxWarning`；这些属于既有实现，未在本轮扩大修复范围。

2. **完整 NuScenes 测试 info 生成回归（已修复）**
   - 风险：[`create_data.py`](../tools/create_data.py) 曾注释掉 `v1.0-test` 的 [`nuscenes_data_prep()`](../tools/create_data.py:52) 调用。对 `v1.0` 执行数据准备时将只得到 train/val temporal info，缺失测试/提交流程需要的 `*_infos_temporal_test.pkl`。
   - 处理：已恢复测试集准备调用。当前 `v1.0-mini` 仍遵循原有的单版本路径，完整版本则同时准备 `trainval` 和 `test`。

### 7.3 已执行验证

以下命令已在仓库根目录执行：

```bash
python projects/mmdet3d_plugin/maptr/offline/test_geometry.py
python -m py_compile \
  projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py \
  projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py \
  projects/mmdet3d_plugin/maptr/detectors/maptr.py \
  projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py \
  projects/mmdet3d_plugin/maptr/offline/geometry.py \
  projects/mmdet3d_plugin/maptr/offline/scene_mapper.py \
  tools/test.py tools/maptr/offline_scene_infer.py

git diff --check
python -m py_compile \
  tools/create_data.py \
  projects/mmdet3d_plugin/datasets/__init__.py \
  projects/mmdet3d_plugin/datasets/av2_map_dataset.py
```

结果：

- [`test_geometry.py`](../projects/mmdet3d_plugin/maptr/offline/test_geometry.py) 的 7 项 geometry 单元测试全部通过，包括 NumPy/Torch 坐标往返、归一化点反归一化、反向 polyline Chamfer、重复观测融合、端点拼接，以及 LiDAR 外参参与 global 转换。
- 上述当前修改和修复相关 Python 文件均通过语法编译。
- [`git diff --check`](../.gitignore) 未报告空白错误。
- 通过项目包路径运行单元测试曾因当前环境缺少 `mmdet` 失败；失败原因是依赖缺失而非测试断言：`ModuleNotFoundError: No module named 'mmdet'`。因此尚未在完整 MMCV/MMDetection/MMDetection3D 环境完成端到端训练、评测或真实 checkpoint 推理验证。

### 7.4 当前风险与未完成验收

1. [`MapTRAssigner.assign()`](../projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py:90) 已加入可配置几何门控，但尚未在完整依赖环境执行新增 assigner 测试和实验 C smoke；当前环境执行测试仍因缺少 `mmdet` 被阻断。
2. [`MapTRHead.build_track_memory()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py:420) 尚未按最低分和 reference points 出界规则淘汰 track；age/miss 生命周期仍按主计划延后。
3. 当前时序训练仅支持每 GPU 一个 sequence；[`MapTR.forward_train()`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py:258) 在 queue 长度大于 1且 batch size 不为 1 时会显式报错。这是已声明的第一轮范围限制。
4. 离线输出已提供 JSON 和可选 PNG，但尚未实现最终交付需要的 GeoJSON FeatureCollection。
5. 尚未进行实验 C 的固定匹配率/fallback 比例记录、正式 checkpoint 单 scene 双向推理和重复运行确定性验收。

### 7.5 审查反馈修复（2026-07-21）

针对最新审查反馈，已完成以下修复：

1. [`tools/dist_test.sh`](../tools/dist_test.sh) 在调用者未传操作参数时恢复默认 `--eval bbox`，满足 [`tools/test.py`](../tools/test.py:114) 的操作参数断言；若调用者显式传入 `--out`、`--format-only`、`--show-dir` 或其他 `--eval`，脚本会原样转发。
2. [`VectorizedLocalMap._one_type_line_geom_to_instances()`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:676) 不再使用帧局部 `part:<index>` 生成伪稳定 ID。一个源 record 裁剪出的多个子段现在保留相同源 token；由于 ID-aware assigner 会拒绝重复 ID，这类拓扑不确定场景将显式回退 Hungarian，而不会错误强制追踪。
3. [`.gitignore`](../.gitignore) 新增本地预测、可视化、嵌套依赖副本和大地图产物规则，包括 `my_results.*`、`vis_results/`、`MapTR/`、`global_map*`、视频和 `.dist_test/`。未删除本地文件，仅阻止它们进入后续源码提交。
4. 已执行 shell 语法检查、Python 语法编译、`git diff --check` 和未跟踪文件状态检查；三项核心修复均通过静态验证。

### 7.6 推荐的后续执行顺序

1. 在完整依赖环境运行 [`test_maptr_assigner.py`](../projects/mmdet3d_plugin/maptr/assigners/test_maptr_assigner.py)，随后使用 [`maptr_tiny_r50_24e_temporal_smoke.py`](../projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py) 开展实验 C。
2. 记录 query 总数、track/detect vector 数、loss、显存，以及固定匹配和 residual Hungarian 数量。
3. 完成最低分与出界 track 过滤、scene 隔离测试，随后用 [`offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py) 对固定 checkpoint 和单 scene 完成双向重建、重复 JSON 比对与 PNG 目视验收。
4. 最后实现 GeoJSON，筛选无关的大型实验产物，并按功能将代码、配置、文档和结果分批提交。

### 7.7 2026-07-21 几何门控与实验配置更新

本轮依据阶段 3 门禁完成以下工作：

1. [`MapTRAssigner`](../projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py:78) 新增 `enable_id_matching` 和 `id_geometry_threshold`。逐帧基线默认关闭 ID matching，避免改变实验 A 行为。
2. [`MapTRAssigner._id_geometry_distances()`](../projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py:94) 将预测和 GT 点恢复到物理米制坐标，并在 GT 等价排列中取最小平均点距离。
3. [`MapTRAssigner._select_forced_pairs()`](../projects/mmdet3d_plugin/maptr/assigners/maptr_assigner.py:109) 将固定匹配条件统一为：ID 双侧唯一、类别一致、query/GT 索引有效、几何距离有限且不超过阈值。
4. 几何门控拒绝的 query 与 GT 不会从 residual cost matrix 中移除，仍参与 Hungarian fallback；通过门控的 pair 则同时移除对应行列，避免重复占用。
5. [`maptr_tiny_r50_24e.py`](../projects/configs/maptr/maptr_tiny_r50_24e.py:198) 显式关闭 ID matching，保留实验 A 基线；[`maptr_tiny_r50_24e_temporal_smoke.py`](../projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py:7) 显式开启 ID matching 和 5 米几何阈值，定义实验 C。
6. 新增 [`test_maptr_assigner.py`](../projects/mmdet3d_plugin/maptr/assigners/test_maptr_assigner.py)，覆盖合法固定匹配、距离超阈值、重复 ID、类别不一致和关闭 ID matching 五项静态合同。
7. assigner 返回对象新增本次分配的 `forced_match_count`、`hungarian_match_count` 和 `id_candidate_count`，为实验 C 统计预留数据来源。

本轮验证结果：

- assigner、测试和两份配置均通过 Python 语法编译。
- 对应修改通过 `git diff --check`。
- 直接运行新增测试时仍被当前环境缺少 `mmdet` 阻断，错误为 `ModuleNotFoundError: No module named 'mmdet'`，尚不能将测试标记为通过。
- 下一门禁是完整依赖环境中的 assigner 测试与实验 C smoke；在此之前不实施 temporal geometry loss。

### 7.8 2026-07-23 阶段 4 最小 Track Memory 生命周期实施

已按 [`ongoing.md`](ongoing.md) 完成以下实现：

1. [`MapTRHead._track_memory_valid_mask()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py) 统一过滤低分、非有限 score/reference 和完全越出 normalized BEV patch 的 vector；至少一个点与 patch 相交的边界 vector 会保留。
2. [`MapTRHead.build_track_memory()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py) 在 GT assignment 候选之后、Top-K 之前应用该 mask；所有 memory 字段共用同一索引。无候选返回 `None`，并强制 `0 <= max_track_vectors <= num_vec - 1`。
3. [`MapTRHead._validate_track_memory()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py) 不再无条件 clamp reference；它保留有限性和 shape 校验、要求至少一个 patch 内点，并拒绝超出 vector 上限的直接注入 memory。
4. [`MapTR`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py) 新增 `track_score_threshold=0.05` 和 `track_reference_margin=0.0`，训练 queue memory 构建与位姿补偿后过滤均使用这些参数。
5. [`OfflineSceneMapper`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py) 接入相同过滤合同，并确保每个 scene 的 forward/backward direction 都从局部 `memory = None` 冷启动；[`offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py) 已从配置传递离线阈值。
6. 基线与 temporal smoke 配置同步声明过滤参数；[`offline_scene_mapping.md`](../docs/offline_scene_mapping.md) 记录 score 与最终输出阈值的差异、边界相交语义及本阶段非目标。
7. 新增 [`test_track_memory.py`](../projects/mmdet3d_plugin/maptr/dense_heads/test_track_memory.py)、[`test_training_memory_scope.py`](../projects/mmdet3d_plugin/maptr/detectors/test_training_memory_scope.py) 和 [`test_scene_mapper.py`](../projects/mmdet3d_plugin/maptr/offline/test_scene_mapper.py)，覆盖纯过滤、训练局部初始化、scene/direction 冷启动和混合 scene 拒绝。

静态验证结果：

- `python -m py_compile` 已覆盖实现、配置和三份新增测试并通过。
- [`test_training_memory_scope.py`](../projects/mmdet3d_plugin/maptr/detectors/test_training_memory_scope.py) 的 2 项 AST 合同测试通过。
- [`test_geometry.py`](../projects/mmdet3d_plugin/maptr/offline/test_geometry.py) 的 7 项测试通过。
- `git diff --check` 对本阶段修改未报告空白错误。
- [`test_track_memory.py`](../projects/mmdet3d_plugin/maptr/dense_heads/test_track_memory.py) 与 [`test_scene_mapper.py`](../projects/mmdet3d_plugin/maptr/offline/test_scene_mapper.py) 尚未运行断言：导入项目包时当前环境缺少 `mmdet`，错误为 `ModuleNotFoundError: No module named 'mmdet'`。该阻塞与既有完整依赖环境门禁一致，需在 MMCV/MMDetection/MMDetection3D 环境复验。

### 7.9 2026-07-23 阶段 4 审查结论

本轮对阶段 4 改动的审查结论为“可接受，附建议”。处理决议如下：

1. [`MapTR._compensate_track_memory()`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py) 与 [`OfflineSceneMapper._propagate_memory()`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py) 使用 `torch.linalg.inv()` 不是正常数据路径的功能缺陷：`lidar2global` 合同定义为可逆刚体齐次变换。后续应增加有限性、齐次矩阵格式和可逆性校验，并在失败时提供 source/target frame 上下文；该健壮性改进不阻塞当前阶段。
2. 离线传播后不再无条件 `clamp(0.0, 1.0)` 是有意且正确的阶段 4 行为。传播结果会立刻经过 [`OfflineSceneMapper._filter_memory()`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py)，完全越界 vector 被丢弃，边界相交 vector 被保留；不得恢复 clamp 将无效 track 伪装为边界 track。
3. [`MapTRHead.build_track_memory()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py) 的候选选择在训练和离线下不同是有意设计：训练使用 `assignment positives ∩ valid mask` 以保留可用 GT identity，离线没有 GT，使用 `valid mask`。不应将训练路径改为 score-only；后续仅需补充此语义的函数文档。
4. [`DeterministicSceneFusion._stitch_by_endpoints()`](../projects/mmdet3d_plugin/maptr/offline/geometry.py) 的 O(n²) 复杂度、离线 CLI 的非 CUDA device 支持、[`test_training_memory_scope.py`](../projects/mmdet3d_plugin/maptr/detectors/test_training_memory_scope.py) 的 AST 脆弱性以及 baseline `samples_per_gpu=1` 注释，均归类为非阻塞优化项。应在完整 scene profiling、CPU 运行需求或完整依赖运行时测试可用后，再按证据推进。

### 7.10 2026-07-23 NuScenes-only 测试导入修复与阶段 1 运行时结果

本轮完整依赖测试最初并未进入 MapTR 测试断言：项目顶层包导入 [`datasets/__init__.py`](../projects/mmdet3d_plugin/datasets/__init__.py) 时无条件注册 AV2 数据集，进而导入 AV2 的 `numpy.typing` 依赖。该项目当前只交付 NuScenes，AV2 不应成为 NuScenes MapTR 单元测试、训练或离线推理的隐式前置依赖。

1. [`datasets/__init__.py`](../projects/mmdet3d_plugin/datasets/__init__.py) 已移除 `CustomAV2LocalMapDataset` 的无条件导入，仅注册 NuScenes 相关数据集和 builder；AV2 如需使用，应在独立 AV2 环境中显式注册。
2. 完整依赖环境随后暴露并修复了一项真实兼容性问题：项目固定的旧版 PyTorch 不支持 [`MapTRHead._track_memory_valid_mask()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py) 中 `Tensor.all(dim=(-1, -2))` 的多维参数。现改为两个单维 `all` 归约，语义保持“reference vector 的全部坐标必须有限”。
3. 以下完整依赖测试现全部通过：[`test_maptr_assigner.py`](../projects/mmdet3d_plugin/maptr/assigners/test_maptr_assigner.py) 5 项、[`test_track_memory.py`](../projects/mmdet3d_plugin/maptr/dense_heads/test_track_memory.py) 5 项、[`test_scene_mapper.py`](../projects/mmdet3d_plugin/maptr/offline/test_scene_mapper.py) 3 项、[`test_geometry.py`](../projects/mmdet3d_plugin/maptr/offline/test_geometry.py) 7 项，以及 [`test_training_memory_scope.py`](../projects/mmdet3d_plugin/maptr/detectors/test_training_memory_scope.py) 2 项；相关文件的语法编译和 `git diff --check` 同时通过。

该结果解除阶段 1/4 已有合同测试的环境阻塞，但不替代 A/B/C 真实训练 smoke，也不代表阶段 5 的真实 checkpoint 单 scene 重建已验收。

### 7.11 2026-07-23 实验 C smoke 与单 scene 离线重建验收

1. 实验 C 使用 [`maptr_tiny_r50_24e_temporal_smoke.py`](../projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py)（`queue_length=2`、`samples_per_gpu=1`、ID matching 启用、5 米几何门控）完成超过 200 iterations 的真实训练 smoke。分类、点回归和方向 loss 始终有限，显存稳定，无 CUDA、DataContainer、device 或 shape 错误。
2. [`MapTR.forward_train()`](../projects/mmdet3d_plugin/maptr/detectors/maptr.py) 已增加无梯度 temporal 诊断标量；实验 C 日志确认 `num_decoder_queries=1000`（50 vectors × 20 points）、track/detect vector 平均数之和为 50、detect 槽位始终大于 1、reference 均有限，并且每次 iteration 的 queue-local memory 均从冷启动构建。
3. 同一日志窗口中 `memory_present` 非零、`id_candidate_count` 非零、`forced_match_count` 非零和 `hungarian_match_count` 非零，证明传播、ID 固定匹配和 residual Hungarian fallback 均在真实训练路径中被实际触发。日志值为窗口均值，故可为小数。
4. 使用固定 checkpoint 与 scene token `a178a1b5415f45c08d179bd2cacdf284` 完成两次 [`offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py) 单 scene 双向离线重建。两次各输出 132 个融合 feature、JSON 和 PNG。
5. 新增 [`compare_scene_json.py`](../tools/maptr/compare_scene_json.py)，以固定 `atol=1e-6` 比较 scene token、feature 顺序、标签、source frames、observation count、confidence 和所有 global XY coordinates。run1/run2 比对通过，确认该 scene 的 JSON 输出确定性。

该记录确认实验 C 的运行稳定性与单 scene 离线 JSON 确定性；实验 A/B 的严格对照 smoke、离线 PNG 的人工几何检查、GeoJSON 和正式消融仍按主计划后续门禁执行。
