严格门禁测试应设计成**分层、可阻断、可复现**的验收流水线，而不是只运行若干单测。每一道门禁有固定输入、必测项、通过条件和失败处置；未通过时不得进入下一层。

## 1. 门禁总结构

```text
G0 环境与配置冻结
  → G1 单元/合同测试
  → G2 单 iteration 冒烟
  → G3 短序列 A/B/C smoke
  → G4 单 scene 离线重建确定性
  → G5 正式消融/全量交付
```

这对应 [`plans/plan.md`](plans/plan.md:270) 的既定阶段顺序，但将每阶段具体化为可自动判定的测试门。

## 2. G0：环境与配置冻结

**目的**：避免把环境、数据版本或配置漂移误判为时序功能回归。

**固定并记录**

- Python、PyTorch、CUDA、MMCV、MMDetection、MMDetection3D 的版本。
- Git commit、未提交 diff 摘要、checkpoint 路径与 hash。
- NuScenes info 文件、split、随机种子、GPU 型号。
- 三份展开后的配置：实验 A、B、C。

**配置断言**

| 项目 | A | B | C |
|---|---:|---:|---:|
| `queue_length` | 1 | 2 | 2 |
| query propagation | 否 | 是 | 是 |
| ID matching | 否 | 否 | 是 |
| `samples_per_gpu` | 可独立设置 | 1 | 1 |
| `max_track_vectors` | 不生效 | 20 | 20 |

其中 A 使用 [`maptr_tiny_r50_24e.py`](projects/configs/maptr/maptr_tiny_r50_24e.py)，C 使用 [`maptr_tiny_r50_24e_temporal_smoke.py`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py)。B 应由 C 覆盖 `enable_id_matching=False` 得到，避免产生另一套超参数漂移的配置。

**阻断条件**：A 的 `queue_length` 不为 1，B/C 不为 2，B/C batch size 不为 1，或除时序开关外关键训练参数不同。




G0 的“冻结”不是冻结 Git 仓库或 Python 环境，而是在开始 G2 前创建一次**不可混淆的实验快照**：后续 A/B/C 训练只能使用该快照中记录的代码版本、完整展开配置、数据文件、初始 checkpoint、随机种子与运行命令。

##  建立本次 gate 的唯一目录

在仓库根目录执行：

```bash
export RUN_ID="20260723_temporal_gate_v1"
export GATE_DIR="work_dirs/temporal_gates/${RUN_ID}"
mkdir -p "${GATE_DIR}"/{A,B,C,G4}
```

`RUN_ID` 一旦开始 G2 不再修改。后续每个实验只允许写入各自的 [`A/`](work_dirs/temporal_gates)、[`B/`](work_dirs/temporal_gates)、[`C/`](work_dirs/temporal_gates) 子目录，不能复用历史 [`work_dirs/`](work_dirs) 中的日志或 checkpoint。

## 2. 保存代码与运行环境指纹

```bash
{
  echo "created_utc=$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
  echo "git_head=$(git rev-parse HEAD)"
  echo "git_status_begin"
  git status --short
  echo "git_status_end"
  echo "git_diff_stat_begin"
  git diff --stat
  echo "git_diff_stat_end"
  echo "python=$(command -v python)"
  python --version
  python - <<'PY'
import torch
import mmcv
import mmdet
import mmdet3d

print('torch={}'.format(torch.__version__))
print('torch_cuda={}'.format(torch.version.cuda))
print('cuda_available={}'.format(torch.cuda.is_available()))
print('gpu={}'.format(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'))
print('mmcv={}'.format(mmcv.__version__))
print('mmdet={}'.format(mmdet.__version__))
print('mmdet3d={}'.format(mmdet3d.__version__))
PY
  sha256sum data/nuscenes/nuscenes_infos_temporal_train.pkl
} | tee "${GATE_DIR}/manifest.txt"
```

若训练 info 文件不在 [`maptr_tiny_r50_24e.py`](projects/configs/maptr/maptr_tiny_r50_24e.py:215) 定义的 `data/nuscenes/` 下，应将最后一行替换为实际使用的 `ann_file`。如果有初始 checkpoint，还必须追加其绝对路径和 SHA-256：

```bash
readlink -f /path/to/initial_checkpoint.pth | tee "${GATE_DIR}/initial_checkpoint.txt"
sha256sum /path/to/initial_checkpoint.pth | tee -a "${GATE_DIR}/manifest.txt"
```

无初始 checkpoint 时，明确记录 `initial_checkpoint=none`；A/B/C 都必须保持相同的初始化方式。

##  生成 A/B/C 的完整展开配置

配置源码并不等于实际训练配置，因为 [`tools/train.py`](tools/train.py:105) 会读取配置后再合并 `--cfg-options`。因此 G0 必须保存**合并完成后的**三份完整配置。

创建并立即执行以下临时导出命令：

```bash
python - <<'PY'
from pathlib import Path
from mmcv import Config

root = Path('work_dirs/temporal_gates/20260723_temporal_gate_v1')
configs = {
    'A': (
        'projects/configs/maptr/maptr_tiny_r50_24e.py',
        {},
    ),
    'B': (
        'projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py',
        {'model.train_cfg.pts.assigner.enable_id_matching': False},
    ),
    'C': (
        'projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py',
        {},
    ),
}

for name, (path, overrides) in configs.items():
    cfg = Config.fromfile(path)
    cfg.merge_from_dict(overrides)
    cfg.work_dir = str(root / name)
    cfg.seed = 0
    cfg.dump(str(root / name / 'resolved_config.py'))
    print('{}: {}'.format(name, root / name / 'resolved_config.py'))
PY
```

这会固定：

- A 使用 [`maptr_tiny_r50_24e.py`](projects/configs/maptr/maptr_tiny_r50_24e.py)，`queue_length=1`。
- B/C 使用 [`maptr_tiny_r50_24e_temporal_smoke.py`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py)，`queue_length=2`、`samples_per_gpu=1`、`max_track_vectors=20`。
- B 通过唯一覆盖关闭 ID matching。
- C 保持 ID matching 开启与 5m 几何阈值。

后续 G2/G3 应直接使用冻结后的 [`resolved_config.py`](work_dirs/temporal_gates) 训练，而不是再使用原始配置加临时覆盖；这样命令、实际配置和归档配置完全一致。

##  对冻结配置执行机器断言

导出后执行：

```bash
python - <<'PY'
from pathlib import Path
from mmcv import Config

root = Path('work_dirs/temporal_gates/20260723_temporal_gate_v1')
expected = {
    'A': {'queue_length': 1, 'id_matching': False},
    'B': {'queue_length': 2, 'id_matching': False},
    'C': {'queue_length': 2, 'id_matching': True},
}

for name, target in expected.items():
    cfg = Config.fromfile(str(root / name / 'resolved_config.py'))
    queue_length = cfg.data.train.queue_length
    id_matching = cfg.model.train_cfg.pts.assigner.enable_id_matching
    batch_size = cfg.data.samples_per_gpu
    max_tracks = cfg.model.max_track_vectors
    assert queue_length == target['queue_length'], (name, queue_length)
    assert id_matching == target['id_matching'], (name, id_matching)
    assert max_tracks == 20, (name, max_tracks)
    if name in ('B', 'C'):
        assert batch_size == 1, (name, batch_size)
    print('{} PASS: queue_length={}, id_matching={}, samples_per_gpu={}, max_track_vectors={}'.format(
        name, queue_length, id_matching, batch_size, max_tracks))
PY
```

再比较 B/C 的关键非时序字段，确保没有意外漂移：

```bash
diff -u \
  "${GATE_DIR}/B/resolved_config.py" \
  "${GATE_DIR}/C/resolved_config.py" \
  | tee "${GATE_DIR}/B_vs_C.diff"
```

该 diff 中预期仅出现 `enable_id_matching` 的差异；如果还有 optimizer、loss、模型、数据路径、queue length 或 work_dir 以外的关键差异，G0 失败，先修正配置再继续。

## 记录最终执行命令

创建 [`commands.sh`](work_dirs/temporal_gates) 并让其成为后续唯一允许的运行入口：

```bash
cat > "${GATE_DIR}/commands.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
ROOT="work_dirs/temporal_gates/20260723_temporal_gate_v1"

python tools/train.py "${ROOT}/A/resolved_config.py" --work-dir "${ROOT}/A" --seed 0 --deterministic
python tools/train.py "${ROOT}/B/resolved_config.py" --work-dir "${ROOT}/B" --seed 0 --deterministic
python tools/train.py "${ROOT}/C/resolved_config.py" --work-dir "${ROOT}/C" --seed 0 --deterministic
SH
chmod 755 "${GATE_DIR}/commands.sh"
```

现在不要运行 [`commands.sh`](work_dirs/temporal_gates)，因为它还没有 G2 所需的明确 `max_iters=5` 限制；该限制应在下一段 G2 实施中加入冻结配置，而不是靠 Ctrl-C 中断。

## G0 通过定义

只有同时满足下列条件，G0 才算通过：

1. [`manifest.txt`](work_dirs/temporal_gates) 存在，包含 Git、环境、GPU、数据 hash 和 checkpoint 信息。
2. A/B/C 的 [`resolved_config.py`](work_dirs/temporal_gates) 均已生成。
3. 上述断言全部通过。
4. B/C 除 `enable_id_matching` 外没有关键训练超参数漂移。
5. 后续 G2/G3 命令只读取冻结配置，不再对模型、数据、时序开关追加临时 `--cfg-options`。

这就是“冻结”的边界：**可复现地记录并复制本次实验输入；任何需要变更配置、数据、checkpoint、seed 或代码的操作都必须新建一个 `RUN_ID`，不能污染当前 gate。**

## 3. G1：完整依赖环境的单元与合同测试

**目的**：先确认局部行为正确，再让 GPU 训练暴露问题。

### 3.1 必跑测试

```bash
python projects/mmdet3d_plugin/maptr/assigners/test_maptr_assigner.py
python projects/mmdet3d_plugin/maptr/dense_heads/test_track_memory.py
python projects/mmdet3d_plugin/maptr/offline/test_scene_mapper.py
python projects/mmdet3d_plugin/maptr/offline/test_geometry.py
python projects/mmdet3d_plugin/maptr/detectors/test_training_memory_scope.py
```

### 3.2 建议补齐的测试维度

- Dataset：严格相邻、同 scene、历史不足时左侧补齐或退化行为、每帧 `vectors/labels/global_ids` 长度一致。
- ID：SHA-1 跨进程稳定；重复 source token 不强制匹配；拓扑变化由几何门控回退 Hungarian。
- Assigner：唯一 ID/同类别/几何阈值通过时强制分配；重复 ID、类别不同、超阈值均保留在 residual Hungarian。
- Head：`all_pts` 与 `instance_pts` 的总 point query 数恒等于 `num_vec * num_pts_per_vec`；空 GT、空 memory、无有效 track 不报错。
- 坐标：平移、旋转、LiDAR 外参与 source→global→target 往返。
- 隔离：连续 `forward_train()` 不共享 memory；离线 forward/backward 与跨 scene 均冷启动。

**阻断条件**：任一断言失败、`NaN/Inf` 未被过滤、非法 memory 被静默 clamp 成合法 memory、GT 被重复固定占用。

G1 已通过。下一步不需要立刻跑 200 iteration；按 `G0 → G2 → G3 → G4` 顺序执行。

## G0：冻结一次可复现运行

目标是先固定 A/B/C 三个实验的**唯一输入**，后续所有比较都使用这些输入。

### 1. 固定运行目录

```bash
RUN_ID=20260723_temporal_gate_v1
ROOT=work_dirs/temporal_gates/${RUN_ID}
mkdir -p ${ROOT}/A ${ROOT}/B ${ROOT}/C ${ROOT}/G4
```

不要使用已有的训练目录，以避免覆盖 checkpoint、`log.json` 或 TensorBoard event。

### 2. 保存环境、代码和数据清单

```bash
{
  date -u +'%Y-%m-%dT%H:%M:%SZ'
  git rev-parse HEAD
  git status --short
  python --version
  python - <<'PY'
import torch, mmcv, mmdet, mmdet3d
print('torch=', torch.__version__)
print('cuda=', torch.version.cuda)
print('cuda_available=', torch.cuda.is_available())
print('gpu=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print('mmcv=', mmcv.__version__)
print('mmdet=', mmdet.__version__)
print('mmdet3d=', mmdet3d.__version__)
PY
  sha256sum data/nuscenes/nuscenes_infos_temporal_train.pkl
} | tee ${ROOT}/manifest.txt
```

若训练数据的实际路径不是 [`maptr_tiny_r50_24e.py`](projects/configs/maptr/maptr_tiny_r50_24e.py) 中的 `data_root`，应替换上述 pkl 路径。还应记录：NuScenes split、初始 checkpoint、GPU 编号和 seed。

### 3. 冻结 A/B/C 配置

| 实验 | 配置来源 | 必要覆盖 |
|---|---|---|
| A | [`maptr_tiny_r50_24e.py`](projects/configs/maptr/maptr_tiny_r50_24e.py) | `queue_length=1`，`enable_id_matching=False` |
| B | [`maptr_tiny_r50_24e_temporal_smoke.py`](projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py) | `queue_length=2`，`enable_id_matching=False` |
| C | 同 B | `queue_length=2`，`enable_id_matching=True`，`id_geometry_threshold=5.0` |

配置约束：B 和 C 的唯一差异只能是 `enable_id_matching`；A 与 B/C 的非时序优化器、学习率、模型结构、数据 split 和 seed 必须相同。B/C 强制 `samples_per_gpu=1` 与 `max_track_vectors=20`。

在真正训练前，用 [`mmcv.Config`](tools/train.py) 导出三个展开后的完整配置到 `${ROOT}/A/config.py`、`${ROOT}/B/config.py`、`${ROOT}/C/config.py`，并人工或脚本断言上表字段。若不满足，停止，不进入 G2。

---

## G2：单 iteration / 少量 iteration 冒烟

目标不是评估精度，而是确认完整真实数据链路：Dataset → DataContainer → model → loss → backward → optimizer 都能运行。

### 执行方式

对 A、B、C 各运行 **5 iterations**。建议通过 [`tools/train.py`](tools/train.py) 的 `--cfg-options` 临时覆盖：

```bash
# A：逐帧 baseline
python tools/train.py projects/configs/maptr/maptr_tiny_r50_24e.py \
  --work-dir ${ROOT}/A \
  --cfg-options total_epochs=1 runner.max_epochs=1 data.samples_per_gpu=1 \
  seed=0

# B：query propagation，关闭 ID fixed matching
python tools/train.py projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py \
  --work-dir ${ROOT}/B \
  --cfg-options total_epochs=1 runner.max_epochs=1 \
  model.train_cfg.pts.assigner.enable_id_matching=False \
  seed=0

# C：query propagation + ID matching
python tools/train.py projects/configs/maptr/maptr_tiny_r50_24e_temporal_smoke.py \
  --work-dir ${ROOT}/C \
  --cfg-options total_epochs=1 runner.max_epochs=1 seed=0
```

不过，当前配置的 epoch 仍会遍历完整训练集，**不能仅靠 `runner.max_epochs=1` 达成 5 iterations**。因此 G2 应先实现一个明确的 `max_iters=5` 训练 smoke 覆盖配置或 runner/Hook；不要手工 Ctrl-C，因为这不能构成可复现门禁。

实现后 G2 的正式命令必须显式以 `max_iters=5` 结束，并将 exit code、完整日志和最终 iteration 写入 `${ROOT}/<experiment>/g2.log`。

### 每个 iteration 必须记录

最少应写入 JSONL 或结构化日志：

```text
iteration, experiment,
loss_cls, loss_pts, loss_dir, total_loss,
num_decoder_queries, num_track_vectors, num_detect_vectors,
reference_finite, memory_present,
forced_match_count, hungarian_match_count, id_candidate_count,
cuda_max_memory_allocated
```

### G2 通过条件

- 5 个 iteration 均成功完成且正常退出。
- 所有 loss 有限；`total_loss` 不得为 NaN/Inf。
- A 不调用 track memory 路径。
- B/C：`num_decoder_queries == num_vec * num_pts_per_vec`；`0 <= track < num_vec`；`detect >= 1`。
- B/C 没有 `DataContainer`、CPU/CUDA device、dtype 或 query shape 错误。
- C 的 assignment 统计字段存在；固定匹配不能重复占用 GT。
- 显存不应在 5 iteration 中无界增长。

任何一项失败，保留日志并停止；不进入 G3。

---

## G3：A/B/C 200 iteration 对照 smoke

G2 通过后，使用**同一冻结输入**将每组执行 200 iterations；建议不要在 G2 的残余状态上继续，而是新建干净工作目录或显式重新启动进程。

### 配置

- A、B、C：相同 GPU、相同 seed、相同 sampler、相同初始权重、相同数据 split。
- 每个实验独占工作目录。
- 仅改变：`queue_length`、query propagation、ID matching。
- 每 10 iteration 输出诊断；每 50 iteration 输出聚合统计。
- 每次运行前 `torch.cuda.reset_peak_memory_stats()`，记录峰值显存。

### B/C 的特定要求

- B 仅验证 soft propagation：关闭 ID matching。
- C 开启 ID matching 与 5m 几何门控。
- C 必须记录每层或至少最终层的：`id_candidate_count`、`forced_match_count`、`hungarian_match_count`、几何拒绝数、重复 ID 数。
- 若 `forced_match_count=0`，不能只写“通过”；需检查 temporal GT 是否存在、stable ID 是否重叠、候选是否重复、类别是否一致及几何距离是否超过阈值。

### G3 通过条件

- A/B/C 分别完整完成 200 iterations。
- 所有记录的 loss 有限；无 CUDA OOM、device mismatch、shape mismatch。
- B/C 每条记录均满足总 query 数不变、track 不超过上限且 detect 至少为 1。
- B/C 的 memory 不跨 DataLoader iteration 存活：每个新 [`MapTR.forward_train()`](projects/mmdet3d_plugin/maptr/detectors/maptr.py) 都从局部 `prev_track_info=None` 开始。
- B/C 的峰值显存、吞吐与 A 的差异已记录。此阶段不要求 B/C mAP 优于 A。

建议输出：`${ROOT}/A/smoke.jsonl`、`${ROOT}/B/smoke.jsonl`、`${ROOT}/C/smoke.jsonl` 和 `${ROOT}/summary.json`。`summary.json` 应包含 pass/fail、实际 iterations、loss min/max、峰值显存、吞吐、C 的固定匹配率和 fallback 比率。

---

## G4：真实 checkpoint 的单 scene 离线确定性

只在 G3 通过后执行。G4 验证的是离线重建，不是训练 loss。

### 固定输入

- 选定 checkpoint：优先选 G3 使用的初始 checkpoint 或后续短 smoke 保存的 checkpoint；文件 hash 写进 manifest。
- 一个短 NuScenes `scene_token`。
- 固定 config、GPU、`--cfg-options`、输出 score threshold 和融合参数。
- 将 checkpoint、scene token、命令文本保存到 `${ROOT}/G4/manifest.txt`。

### 连续运行两次

```bash
python tools/maptr/offline_scene_infer.py \
  projects/configs/maptr/maptr_tiny_r50_24e.py \
  /home2/lie/xy/MapTR/ckpts/maptr_tiny_r50_24e.pth \
  ${ROOT}/G4/run1 \
  --scene-token a178a1b5415f45c08d179bd2cacdf284 --max-scenes 1 --visualize

python tools/maptr/offline_scene_infer.py \
  projects/configs/maptr/maptr_tiny_r50_24e.py \
  /home2/lie/xy/MapTR/ckpts/maptr_tiny_r50_24e.pth \
  ${ROOT}/G4/run2 \
  --scene-token a178a1b5415f45c08d179bd2cacdf284 --max-scenes 1 --visualize
```

然后比较两份 `<scene_token>.json`：

- `scene_token` 相同。
- `features` 数量与顺序相同。
- `label`、`source_frames`、`observation_count` 完全相同。
- `coordinates` 与 `confidence` 使用严格相等或预先确定的容差，例如 `atol=1e-6`；容差必须写入结果文件，不能运行后再调整。
- 空预测也必须产生合法的 `features: []` JSON。

### G4 通过条件

- 两次命令均退出成功。
- JSON 比对通过且输出可重复。
- forward 首帧、backward 首帧都从 `memory=None` 开始；该项应通过 mapper 结构化日志或临时诊断字段证明。
- PNG 人工验收：global XY 坐标等比例；类别没有跨类融合；不存在忽略 LiDAR 外参导致的系统性固定偏移。

G4 失败时不进入 GeoJSON、temporal loss、长队列或全量 scene。

## 7. 自动化形式

建议把 G0～G3 封装为一个严格脚本，例如 [`tools/maptr/run_temporal_gate.py`](tools/maptr/run_temporal_gate.py)，输出以下不可覆盖的目录结构：

```text
work_dirs/temporal_gates/<run_id>/
  manifest.json
  config_A.py
  config_B.py
  config_C.py
  unit_test.log
  smoke_A.jsonl
  smoke_B.jsonl
  smoke_C.jsonl
  summary.json
```

脚本应使用显式状态码：`0=通过`、`2=环境/依赖不满足`、`3=合同测试失败`、`4=训练 smoke 失败`。任何前序门失败时立即停止，后续门不执行。

## 8. 当前应设计的下一段工作

基于当前缺少 [`mmdet`](requirements.txt) 的事实，下一份 [`plans/ongoing.md`](plans/ongoing.md) 应聚焦 **G0～G3 的门禁运行器与观测规范设计**：

1. 固定 A/B/C 展开配置与工作目录。
2. 定义可机器判定的 iteration 诊断字段与 fail-fast 断言。
3. 设计单 iteration 与短 smoke 的执行命令、日志归档和汇总格式。
4. 设计完整依赖环境下的 unit test 顺序。
5. 将 G4 单 scene 重建明确列为 G0～G3 成功后的下一阶段，而非当前实施范围。