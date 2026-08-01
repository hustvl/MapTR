# 未提交变更审查记录

## 审查范围

- 审查基线：`HEAD`（包含暂存区与工作区变更）。
- 已分别检查 `git diff --cached` 与 `git diff`，并阅读离线建图、查询传播及数据集集成实现。
- 已运行 [`test_geometry.py`](../projects/mmdet3d_plugin/maptr/offline/test_geometry.py)：4 项测试通过，其中 1 项因当前环境未安装 PyTorch 而跳过。完整离线推理未能在本环境执行，因为导入项目插件需要 PyTorch。

## 功能变更概览

1. [`maptr_tiny_r50_24e.py`](../projects/configs/maptr/maptr_tiny_r50_24e.py) 新增离线 scene 建图配置。
2. [`nuscenes_map_dataset.py`](../projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py) 导出 `ego2global` 并提供按场景时间排序的帧合同。
3. [`maptr_head.py`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py) 新增 scene-local query memory 的构建、验证和拼接逻辑。
4. [`transformer.py`](../projects/mmdet3d_plugin/maptr/modules/transformer.py) 将传播的参考点拼接进 decoder 初始参考点。
5. [`scene_mapper.py`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py)、[`geometry.py`](../projects/mmdet3d_plugin/maptr/offline/geometry.py) 与 [`offline_scene_infer.py`](../tools/maptr/offline_scene_infer.py) 新增双向离线推理、坐标变换和几何融合。

## 已修复的审查问题

### 预测点在转换 global 坐标前未反归一化

已新增 [`denormalize_ego_points()`](../projects/mmdet3d_plugin/maptr/offline/geometry.py)，并在 [`OfflineSceneMapper._vectors_from_outputs()`](../projects/mmdet3d_plugin/maptr/offline/scene_mapper.py) 中依据 head 的 `pc_range` 将 `[0, 1]` 预测点恢复为米制 ego XY，再进行 global 坐标转换。[`test_normalized_points_are_denormalized_before_global_conversion()`](../projects/mmdet3d_plugin/maptr/offline/test_geometry.py) 覆盖了边界点的尺度及旋转、平移结果。

### 传播位置编码模块既不由 checkpoint 提供，也不会在训练中学习

已移除可训练的随机 MLP，改为 [`MapTRHead._track_reference_positional_encoding()`](../projects/mmdet3d_plugin/maptr/dense_heads/maptr_head.py) 生成无参数、确定性的 XY Fourier 编码。该实现不添加 state-dict 参数，因而可兼容既有 checkpoint，且每次运行的传播位置 embedding 一致。

## 验证结论

[`test_geometry.py`](../projects/mmdet3d_plugin/maptr/offline/test_geometry.py) 当前包含 5 项测试，其中 4 项通过；tensor 往返测试因本环境未安装 PyTorch 跳过。另已通过修改文件的 Python 语法编译以及 `git diff --check`。完整模型推理仍需在安装 PyTorch、MMCV 与 MapTR 依赖的运行环境执行。
