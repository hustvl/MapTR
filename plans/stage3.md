# 阶段三：离线 Scene 建图端到端验收与参数标定

## 目标

在当前离线双向 query 传播、坐标反归一化和确定性融合基础上，先证明单 scene 重建链路可以正确运行、坐标尺度正确、结果可复现；再用小规模验证集标定 memory 和融合阈值。此阶段不引入 GT 强制匹配、时序损失或训练流程改动。

## 前置条件

- 使用包含 PyTorch、MMCV、MMDetection 与 MapTR 自定义算子的完整运行环境。
- 使用与配置一致的 MapTR checkpoint。由于传播位置编码已改为无参数的确定性 Fourier 编码，旧 checkpoint 可以加载，但 query 传播行为仍须通过本阶段验证其收益与稳定性。
- 保留 [`tools/maptr/offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py) 的单进程、单 GPU、按 scene 运行约束。

## 实施步骤

### 1. 增加模型级 smoke test

目标文件：[`projects/mmdet3d_plugin/maptr/offline/test_scene_mapper.py`](../projects/mmdet3d_plugin/maptr/offline/test_scene_mapper.py)

1. 用可控的 mock head 和固定输出构造两个连续帧。
2. 验证 [`OfflineSceneMapper._propagate_memory()`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py:60) 完成 `source ego → global → target ego` 后，静态全局点在目标帧得到正确的归一化参考点。
3. 验证 [`OfflineSceneMapper._vectors_from_outputs()`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py:86) 先反归一化、后转全局坐标，输出米制坐标而不是 `[0, 1]` 坐标。
4. 验证同一输入连续运行两次，`scene_features_to_json()` 输出的 feature 顺序、坐标、置信度和 source frame 完全相同。
5. 验证空预测、低于阈值预测、非连续排序的输入帧和跨 scene 输入分别有正确的空结果或明确异常。

### 2. 在真实环境做单 scene 冒烟推理

目标文件：[`tools/maptr/offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py)

1. 选取一条短 scene，用 `--scene-token` 和 `--max-scenes 1` 执行离线推理。
2. 检查输出 JSON：
   - 文件可解析，scene token 与输入一致。
   - `coordinates` 处于 NuScenes global 米制范围，而非靠近 `[0, 1]`。
   - 每条 feature 的 `source_frames` 来自该 scene。
   - `observation_count` 为正整数。
3. 使用相同 checkpoint、配置、scene 和设备重复执行两次，对 JSON 作结构化比较，确认无随机差异。
4. 若运行失败，记录完整堆栈并修复数据容器解包、device scatter、图像 shape 或插件加载问题，不改变常规训练与逐帧评估入口。

推荐命令：

```bash
python tools/maptr/offline_scene_infer.py \
  projects/configs/maptr/maptr_tiny_r50_24e.py \
  work_dirs/maptr/latest.pth \
  work_dirs/offline_scene_smoke \
  --scene-token SCENE_TOKEN --max-scenes 1
```

### 3. 建立场景级质量统计与对照产物

目标文件：[`tools/maptr/offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py)、[`docs/offline_scene_mapping.md`](../docs/offline_scene_mapping.md)

1. 为每个输出 JSON 增加或另存运行摘要：帧数、前向与后向 observation 数、融合前 observation 数、融合后 feature 数、每类 feature 数和每类平均 observation count。
2. 生成不带 query memory 的基线：设置 `offline_scene_mapping.max_track_vectors=0`，保持同一 scene、阈值和融合配置。
3. 对比基线和传播版的 feature 数、重复观测数、类别分布与人工可视化结果；不要仅以 feature 数增减判断效果。
4. 在文档中定义验收项：坐标尺度、结果确定性、无跨 scene memory 泄漏和与基线相比的几何一致性。

### 4. 小规模参数标定

目标文件：[`projects/configs/maptr/maptr_tiny_r50_24e.py`](../projects/configs/maptr/maptr_tiny_r50_24e.py)

在固定的小型 scene 集上，分别评估以下组合：

| 参数 | 初始值 | 候选值 | 关注点 |
|---|---:|---|---|
| `max_track_vectors` | 20 | 0、10、20、30、50 | 传播信息与新 detect query 容量的平衡 |
| `score_threshold` | 0.05 | 0.05、0.1、0.2 | 单帧噪声与召回 |
| `fusion.chamfer_threshold` | 1.0 m | 0.5、0.8、1.0、1.5 m | 重复线合并与相邻平行线误合并 |
| `fusion.bbox_margin` | 2.0 m | 1.0、2.0、3.0 m | 候选配对范围与计算量 |

每组参数需要记录：运行是否稳定、输出 feature 数、平均 observation count、人工检查的过合并/漏合并案例以及与逐帧基线的一致性。将最终默认值及选择依据写入 [`docs/offline_scene_mapping.md`](../docs/offline_scene_mapping.md)。

### 5. 通过标准与后续决策

本阶段完成需满足：

- 单 scene 真实推理成功，且重复运行得到完全一致的 JSON。
- 所有模型级与几何级测试通过。
- global 坐标、source frame 和 scene 边界均正确。
- query memory 相对于 `max_track_vectors=0` 基线，在选定 scene 集上没有明显增加跨线串扰或平行线误合并。

如果传播版没有稳定收益，保持离线融合能力并将 `max_track_vectors` 默认设为 `0`，后续再考虑训练期时序监督。若传播版表现稳定，再进入阶段四：为 MapTR GT 向量建立稳定跨帧 ID，并在 assigner 中实施受控的 track-to-GT 强制匹配。

## 执行顺序

```mermaid
flowchart TD
    UNIT[模型级确定性测试] --> SMOKE[单 scene 真实推理]
    SMOKE --> BASELINE[无 memory 基线]
    BASELINE --> SWEEP[小规模参数标定]
    SWEEP --> DECISION[决定进入 GT ID 与匹配阶段]
```
