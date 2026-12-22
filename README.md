# Underwater Monocular Depth

FLSea 水下场景的单目**绝对深度**估计（米制）。输入左目水下 RGB 图像，输出与图像同分辨率的绝对深度图；监督信号来自 FLSea 提供的 `*_abs_depth.tif` 深度图。

仓库包含完整的训练 / 评估 / 可视化链路、GT 数据审计报告，以及把 `rock_garden1` 整场景留出的跨场景泛化实验。所有结果数字都附带口径说明和已知局限，没有测试集，因此结论只写到能被实测支持的边界。

![单目水下深度估计](docs/social_preview.png)

- 主模型：`resnet18`（timm）+ GroupNorm 深度头、多尺度监督、EMA/SWA、分层解冻，crop 320×640，d ∈ [0.3, 13.0] m
- 主结果（4 场景训练，中心 320×640，`val_mode=uniform`）：AbsRel **0.0484** / RMSE **0.3226 m** / δ1 **0.9790**
- 跨场景（`rock_garden1` 未参与训练，中值尺度对齐后）：AbsRel **0.165–0.172** / δ1 **0.756–0.773**，比训练场景差 4–5 倍

> 注意：0.0484 是"同场景、同序列近邻帧 + 中心裁剪"的插值精度，不能当泛化数字引用。详见「结果」与「口径与局限」。

## 效果示例

预测三联图：左目 RGB → GT 深度 → 预测深度，每行一帧、每行独立色标（单位 m），灰色表示该像素没有有效 GT 标签。权重为 P10_2 EMA，输入为中心 320×640 裁剪。

![canyon1 预测三联图](docs/images/pred_canyon1.png)

![rock_garden2 预测三联图](docs/images/pred_rock_garden2.png)

`docs/social_preview.png` 为仓库社交预览图（GitHub 仓库 Settings 中设置）。

## 仓库结构

| 路径 | 作用 |
|---|---|
| `train_depth.py` | 训练主脚本。SiLog + L1 组合损失，支持 EMA、SWA、多尺度监督、分层解冻、颜色归一化、近处加权。 |
| `dataset_depth.py` | `FLSeaDepthDataset`：按 `<root>/<scene>/imgs/LFT/*.tif` 与 `<root>/<scene>/depth/LFT/*_abs_depth.tif` 配对；支持 `tail` / `uniform` / `block` 三种验证集切分。 |
| `model_depth.py` | 网络定义：`ResNetDepth` / `ConvNeXtDepth` / `MambaOutDepth`（timm 编码器 + `DepthHead` 解码器，GroupNorm）。 |
| `eval_ckpt.py` | 在 FLSea 验证集上算 AbsRel / RMSE / RMSE-log / δ1–δ3，可切换 `model` / `ema` / `swa` 权重。 |
| `eval_multi_scene.py` | 同一 checkpoint 按场景分别评估。 |
| `eval_holdout.py` | 三口径评估（`center320` / `crop704` / `pad720`），逐帧算指标后再对帧平均，同时输出原始与中值尺度对齐两套数值。留出验证用此脚本。 |
| `viz_depth.py` | 生成预测可视化图，并按 GT 深度分桶统计 AbsRel。 |
| `finetune_tta.py` | 场景自适应微调：冻结高层，只微调解码器低层。 |
| `stat_rgb.py` | 统计各场景 RGB 均值 / 方差，供颜色归一化使用。 |
| `eval_depth.py`、`eval_depth_quality.py` | **历史自监督分支，已不维护**：依赖 `ckpt["depth"]/ckpt["pose"]` 与 UVMulti 目录结构，与本仓库 checkpoint 不兼容，也不产出 AbsRel / RMSE / δ1–δ3。 |
| `scripts/` | 各阶段实验的驱动脚本（`run_p*.sh` 训练、`eval_p*.sh` 评估、`summarize_*.sh` 汇总）。路径为训练机上的绝对路径，按需修改。 |
| `logs/` | 对应实验的训练 / 评估日志，README 中的历史数字均可在其中查到。 |
| `samples/` | 早期可视化输出示例。 |
| `gt_audit/` | **数据审计报告**：全帧统计、尺度比、SGBM/SIFT 几何核查，报告正文 `rock_garden1_gt_audit.md`，证据 JSON 与 `figs/` 插图。 |
| `holdout_rg1/` | **留出场景实验**：结果表 `results_table.md` / `.csv`，原始评估 JSON 与作业日志。 |
| `weights/` | 权重目录（`*.pt` 已被 `.gitignore` 排除，见「权重」）。 |
| `docs/` | 预测三联图（`docs/images/`）与仓库社交预览图 `docs/social_preview.png`。 |

## 环境要求

- Python ≥ 3.9
- PyTorch ≥ 2.0（训练建议 CUDA GPU；`--amp` 需要 GPU）
- 其余依赖见 `requirements.txt`

```bash
pip install -r requirements.txt
```

说明：

- `numpy>=1.24,<3` 搭配 `matplotlib>=3.9`：更旧的 matplotlib 在 numpy 2.x 下 import 会直接报 `ImportError`。
- `torchvision` / `scipy` 只被历史自监督脚本（`eval_depth.py`、`eval_depth_quality.py`）使用，主链路不依赖。
- 全仓库无 `import cv2`，因此不列 `opencv-python`。

## 数据获取

数据来自 **FLSea** 数据集官网：<https://flseadataset.github.io/>（按场景下载压缩包，本仓库用到 `rock_garden1`、`rock_garden2`、`canyon1`、`canyon2` 四个场景）。FLSea 为真实水下数据集，深度真值由激光 / 结构光采集，单位为米。

下载后解压到同一个根目录，保持如下拓扑（`--root` 要指向**直接包含 `<scene>/imgs/LFT`** 的那一层）：

```
<root>/
  calibration/calibration/imgs/{LFT,RGT}/*.tif
  rock_garden1/
    notes.txt
    imgs/LFT/LFT_13_011142.tif              # 左目 RGB，*.tif（不是 jpg）
    imgs/RGT/RGT_13_011142.tif
    depth/LFT/LFT_13_011142_abs_depth.tif   # 绝对深度（米），*.tif
    depth/RGT/RGT_13_011142_abs_depth.tif
  rock_garden2/...
  canyon1/...
  canyon2/...
```

加载规则（`dataset_depth.py`）：

- 图像：`<root>/<scene>/imgs/LFT/*.tif`；深度：`<root>/<scene>/depth/LFT/<图像 stem>_abs_depth.tif`
- 扩展名必须是 `*.tif`；按 `*.jpg` 组织会 0 样本并抛 `RuntimeError: No pairs in <scene>`
- 两个目录必须同时存在，按 `stem + "_abs_depth"` 配对
- FLSea 官方不提供 train/val 切分，本仓库用 `--val-mode tail|uniform|block` 从同一场景序列里切验证帧

常见坑：FLSea 压缩包解压后常多一层同名目录（`rock_garden1/rock_garden1/imgs`），此时单场景训练把 `--root` 指到该场景外层即可；多场景训练则需先把多个场景整理到同一层（例如新建目录并给各场景建软链接，保持原始数据不动），再传 `--scenes`。

深度范围默认 `[0.3, 13.0]` m（`--depth-min/--depth-max`），训练与评估必须保持一致。GT 中的 `0` 表示无标签，训练与评估都会 mask 掉；各场景 `==0` 占比很高（`rock_garden1` 17.6%、`canyon1` 22.4%、`canyon2` 15.7%、`rock_garden2` 6.1%）。

## 训练

```bash
python train_depth.py \
  --root /path/to/FLSea \
  --scenes rock_garden1 rock_garden2 canyon1 canyon2 \
  --output /path/to/ckpt_P10_2_ms_unfreeze \
  --crop-size 320 640 --batch-size 4 --workers 4 --amp \
  --norm gn --backbone resnet18 \
  --freeze-backbone --output-only-until 10 --unfreeze-last-stage \
  --depth-min 0.3 --depth-max 13.0 \
  --epochs 200 --lr 3e-4 --warmup-epochs 10 --grad-clip 1.0 \
  --near-weight 2.0 \
  --use-ema --ema-decay 0.9999 --use-swa --swa-start 100 --swa-every 2
```

`scripts/run_p10.sh` 即为上表的完整复现脚本（去掉 `--unfreeze-last-stage` 即 P10_1 单变量对照）。

## 评估与可视化

```bash
# FLSea 验证集（三种切分：tail / uniform / block），取 EMA 权重
python eval_ckpt.py --ckpt weights/ckpt_P10_2_ms_unfreeze_best.pt \
  --root /path/to/FLSea --scenes rock_garden1 rock_garden2 canyon1 canyon2 --use ema

# 分场景对比
python eval_multi_scene.py --ckpt weights/ckpt_P10_2_ms_unfreeze_best.pt \
  --scenes rock_garden1 rock_garden2 --use swa

# 三口径 + 原始/对齐双套指标的留出评估
python eval_holdout.py --ckpt /path/to/last.pt --use ema \
  --scenes rock_garden1 rock_garden2 canyon1 canyon2 \
  --subsets uniform5 all --protocols center320 crop704 pad720 \
  --out logs/eval_holdout_ema.json

# 可视化 + 分桶 AbsRel
python viz_depth.py --ckpt weights/ckpt_P10_2_ms_unfreeze_best.pt \
  --root /path/to/FLSea --scene rock_garden1
```

## 预测示例

下面两张图由 `weights/ckpt_P10_2_ms_unfreeze_best.pt`（`--use ema`）在 CPU 上对原始帧真实推理生成，未做修图。每行一次前向：RGB 输入 / GT 深度 / 预测深度；**每行独立色标**（标尺单位米，GT 与预测同行共用），灰色为无有效 GT 的像素；推理口径与主表一致（中心 320×640 裁剪）。

canyon1（峡谷壁，中值深度 1.3–6.0 m，覆盖近景岩石 → 中景 → 远景）：

![canyon1 预测对比](docs/images/pred_canyon1.png)

rock_garden2（浅水珊瑚礁，中值深度 1.7–3.0 m，该场景本身没有更深内容，所以"远景"只到约 3 m）：

![rock_garden2 预测对比](docs/images/pred_rock_garden2.png)

- 各行帧：canyon1 为 `LFT_01_021726` / `LFT_01_015996` / `LFT_01_018366` / `LFT_01_003576`，rock_garden2 为 `LFT_16_000666` / `LFT_16_001506` / `LFT_16_000060`；行内 AbsRel 是该帧有效像素上的逐像素均值，单帧数值围绕主表 0.0484 波动（近景帧普遍更差，与「已知问题」中近处不更准一条一致）。
- 每行色标不同是为了浅/深内容都看得清，**跨行不可比**。
- **rock_garden1 未用于任何配图**：其 GT 标签尺度系统性偏小约 2 倍（见「留出场景验证」），做 RGB | GT | Pred 对比会让人误判误差归属。

## 结果

统一口径：`val_mode=uniform`（每 5 帧取 1）、中心 320×640 裁剪、batch=4、d = 0.3–13.0 m、EMA 权重。

### 主结果（4 场景训练，可复现）

| 实验 | 场景集 / d_max | 权重 | AbsRel ↓ | RMSE ↓ | δ1 ↑ |
|---|---|---|---|---|---|
| P10_2_ms_unfreeze | 4 场景 / 13.0 | EMA | **0.0484** | **0.3226** | **0.9790** |
| P10_1_ms | 4 场景 / 13.0 | EMA | 0.0573 | 0.3679 | 0.9716 |
| P8_1_4scene_d13（历史，权重未收录） | 4 场景 / 13.0 | EMA | 0.0585 | 0.3722 | 0.9702 |
| P7_1_ms_colornorm（历史，权重未收录） | rg1+rg2 / 9.5 | EMA | 0.0591 | 0.2199 | 0.9693 |
| P9_1_bilinear（历史，权重未收录） | 4 场景 / 13.0 | EMA | 0.0660 | 0.4126 | 0.9620 |
| P9_2_edge01（历史，权重未收录） | 4 场景 / 13.0 | EMA | 0.0706 | 0.4809 | 0.9566 |
| P6_2_near2（历史，权重未收录） | rg1 / 9.5 | SWA | 0.0748 | 0.2493 | 0.9551 |

- 前两行可用 `weights/` + `eval_ckpt.py --use ema` 复跑，差值 ≤0.0002（本地 canyon1 3803 对 vs 训练机日志 3802 对，导致 uniform 抽帧错位 1 帧）。
- 其余行与当前网络结构不兼容、无法独立复跑，只与 checkpoint 内 `val_metrics` 对齐；**场景集、深度上限都不同，不能与 P10 行横向比较或排序**。P7_1 的 RMSE 0.2199 低于 P10_2，是因为它没跑 canyon 且 `d_max=9.5` 裁掉了远点。
- 每条实验只跑一次、没有重复种子：P10_1→P10_2 的 −0.0089（15%）相对可信，P8_1→P10_1 的 −0.0012（2%）不足以支撑"多尺度监督有效"。
- SWA 数字只有日志里的一行：两个收录权重都没有 `swa_model`，`eval_ckpt.py --use swa` 会**静默回退到 `model` 权重却仍打印 `use : swa`**，不能用它验证 SWA。

### 留出场景验证：`rock_garden1` 整场景留出

把 `rock_garden1` 整体留出（训练场景改为 `canyon1 canyon2 rock_garden2`，其余超参与 P10_2 逐项相同），再用 `eval_holdout.py` 在 4 个场景上做三口径评估。数据侧先按 GT 审计黑名单剔除 637 个不可用标签（1 个损坏 TIFF + 636 个 zero>40% 帧：canyon1 510、canyon2 123、rg1 3）。

**留出场景 `rock_garden1`（864 帧，从未参与训练，EMA 权重）**

| 集合 | 口径 | n | AbsRel ↓ | RMSE ↓ | δ1 ↑ | SiLog ↓ | 对齐 AbsRel ↓ | 对齐 RMSE ↓ | 对齐 δ1 ↑ |
|---|---|---|---|---|---|---|---|---|---|
| uniform5 | center320 | 173 | 1.2299 | 2.6281 | 0.0362 | 0.2409 | **0.1715** | **0.6352** | **0.7565** |
| uniform5 | crop704 | 173 | 1.3384 | 2.5136 | 0.0298 | 0.2352 | 0.1650 | 0.5817 | 0.7730 |
| uniform5 | pad720 | 173 | 1.3521 | 2.5279 | 0.0286 | 0.2350 | 0.1658 | 0.5775 | 0.7705 |
| all | center320 | 864 | 1.2335 | 2.6247 | 0.0359 | 0.2405 | 0.1709 | 0.6327 | 0.7578 |
| all | crop704 | 864 | 1.3372 | 2.5045 | 0.0296 | 0.2354 | 0.1651 | 0.5829 | 0.7725 |
| all | pad720 | 864 | 1.3518 | 2.5200 | 0.0288 | 0.2352 | 0.1660 | 0.5785 | 0.7698 |

SWA 权重与 EMA 差 ≤0.003，结论不依赖权重来源。

读法（重要）：

- **原始列不能引用**。AbsRel 1.23 等价于"预测 ≈ 2.23×GT"，原因是 `rock_garden1` 标签尺度偏小约 2 倍（GT 审计实测视差比 ≈0.51 ≈ 1/1.96，见 `gt_audit/rock_garden1_gt_audit.md`）。模型给出的米制深度反而是对的，错的是标签；RMSE 2.5 m、δ1 0.03 全部由这一个 2 倍因子造成。
- **只有对齐口径可与其他场景比较**：AbsRel 0.165–0.172、RMSE 0.58–0.64、δ1 0.756–0.773、SiLog 0.235。同口径同权重的训练场景为 AbsRel 0.032–0.042、δ1 0.987–0.990，即**跨场景泛化差距约 4–5 倍、δ1 掉约 0.21**。
- rg1 上三口径几乎无差别（对齐 AbsRel 0.1715 / 0.1650 / 0.1658），说明该场景误差由场景域与标签尺度主导，而不是视野大小。

**训练场景同口径（holdout 权重，uniform5，`center320`）**

| 场景 | n | AbsRel ↓ | RMSE ↓ | δ1 ↑ | SiLog ↓ |
|---|---|---|---|---|---|
| rock_garden2 | 61 | 0.0416 | 0.1943 | 0.9871 | 0.0622 |
| canyon1 | 659 | 0.0321 | 0.2672 | 0.9899 | 0.0536 |
| canyon2 | 448 | 0.0348 | 0.2491 | 0.9898 | 0.0555 |

三场景混池（1168 帧，帧加权）：`center320` 0.0336、`crop704` 0.0613、`pad720` 0.0631。

**与 P10_2 的对照（同口径，`center320` / `crop704` / `pad720`）**

| 场景 | center320 | crop704 | pad720 |
|---|---|---|---|
| rock_garden1（**训练过**） | 0.0465 | 0.1616 | 0.1697 |
| rock_garden2 | 0.0593 | 0.1252 | 0.1325 |
| canyon1 | 0.0457 | 0.1406 | 0.1495 |
| canyon2 | 0.0485 | 0.0990 | 0.1023 |

- P10_2 在 rg1 上的 0.0465 是同场景同序列近邻帧的插值成绩，且拟合的是已被证实偏小约 2 倍的标签，不能当泛化证据；把 rg1 留出后，同一配置在该场景的对齐 AbsRel 是 0.171（差 3.7 倍）。
- 去掉 rg1 让另外三个场景全部变好（同口径 `center320`）：canyon1 0.0457→0.0321、canyon2 0.0485→0.0348、rock_garden2 0.0593→0.0416。合理归因是 rg1 的尺度偏差污染了共享深度尺度映射（该场景占样本 12%），但这是单次运行，仅作旁证。

完整明细（3 组权重 × 4 场景 × {uniform5, all} × 3 口径 = 72 组，含原始与对齐两套指标）见 [`holdout_rg1/results_table.md`](holdout_rg1/results_table.md) 与 `holdout_rg1/results_table.csv`，原始 JSON 与作业日志同目录。

### 口径与局限

- **只测中心裁剪**：主表指标只覆盖 720×1280 画面的 22.2%。同一批帧换成四角 320×640，AbsRel 从 0.047 升到 0.071–0.079，δ1 从 0.978 降到 0.941–0.964；换成覆盖全部行的 `pad720` 口径，canyon1 上 AbsRel 0.0457→0.1495、δ1 0.9811→0.7551。
- **对输入尺寸敏感**：同一批帧输入 320×640→448×896→704×1280 时 AbsRel 为 0.049→0.073→0.132。解码器用 GroupNorm，统计量随视野变化，**0.0484 只对 320×640 裁剪成立**。网络也不接受非 32 整除的尺寸（720×1280 会报错，`pad720` 用 replicate 补到 736×1280 再裁回）。
- **验证集与训练帧交错、不独立**：`uniform` 从同一段连续序列每 5 帧取 1，验证帧的左右邻居都是训练帧。实测验证帧与相邻训练帧 RGB MAE 0.030–0.053，小于两个验证帧之间的 0.049–0.072；用训练帧评测 AbsRel=0.0468 vs uniform 验证帧 0.0473，canyon1 连续窗口内 0.0397±0.0055 vs 0.0410±0.0054，**统计上无差异**。所以 0.0484 是插值精度，P10_2 用了全部 4 个场景，数据集内没有独立场景可验。
- **切分选择影响很大（RMSE）**：同一模型 rg1+canyon1，AbsRel 在 tail/uniform/block 为 0.0430/0.0473/0.0476（±10%），RMSE 为 0.173/0.326/0.314（近 2 倍）。AbsRel 相对稳健，RMSE 必须注明切分。
- **近处并不更准**：按 GT 深度分箱（150 帧，像素加权）：0.3–0.75 m AbsRel 0.066 / δ1 0.961，0.75–1.5 m 0.067/0.955，1.5–3 m 0.053/0.978，3–6 m **0.042/0.985**，6–13 m 0.049/0.971。最近处反而最差，没有证据表明 `near_weight=2.0` 带来近处收益（旧权重不可加载，无法做 with/without 对照）。
- `val_metrics["n_frames"]` 实际是 **batch 数**（约 1469/4），不是帧数；指标是"先对 batch 内像素求均值、再对 batch 求平均"，等价于每图等权。
- 长训练下 EMA 与最终 `model` 权重已无差别，但 **EMA vs SWA 影响很大**；所有 SWA 数字都只有日志记录，权重未保存，不可复现。
- 每个实验都用同一 val 选 `best.pt` 并直接报告该 val 指标（无 test 集）。日志里 `[best] saved` 每个 epoch 都刷新，最优即最后一个 epoch，挑 epoch 的乐观偏差 ≈0。
- 数据侧：抽样未发现重复文件；`>13 m` 的像素 canyon1/canyon2 约 1%，无负值、无 NaN、无饱和于 13.0 的值；少数帧有效像素极少（canyon2 最小 4%），仍作为一帧/batch 参与平均，会轻微稀释指标。

## 权重

`weights/` 下的两个 checkpoint 是当前 `model_depth.py` 能严格加载的完整权重，**但不入库**：单个文件 132 MB / 196 MB，超过 GitHub 100 MB 单文件上限（`.gitignore` 已排除 `*.pt`）。checkpoint 内同时保存 `model` / `ema` / `optimizer`，评估时用 `--use ema`。

| 实验 | 文件名 | 大小 | SHA256 | AbsRel | RMSE | δ1 |
|---|---|---|---|---|---|---|
| P10_2_ms_unfreeze | `weights/ckpt_P10_2_ms_unfreeze_best.pt` | 205,417,241 B（195.9 MiB） | `02B6433BDB935619DFC3880AF0A637B912585EB81FA3EDBE5D6BD21C8CA00456` | 0.0484 | 0.3226 | 0.9790 |
| P10_1_ms | `weights/ckpt_P10_1_ms_best.pt` | 138,256,698 B（131.9 MiB） | `025C5D46927BDE2258FC3AE93F551EC59522378D4C1702113C69DB01C52455B5` | 0.0573 | 0.3679 | 0.9716 |

获取方式：通过 Release / 网盘等外部渠道分发同名 `.pt` 文件，放入 `weights/` 后按 SHA256 校验，再执行：

```bash
python eval_ckpt.py --ckpt weights/ckpt_P10_2_ms_unfreeze_best.pt \
  --root /path/to/FLSea --scenes rock_garden1 rock_garden2 canyon1 canyon2 --use ema
```

两个文件内 `epoch=200`，`val_metrics` 与「主结果」表及 `logs/` 日志逐项一致；两者都**没有** `swa_model`，也没有另存 `swa.pt`，因此日志里的 SWA 指标无法从这两个文件复现。

历史上其余 5 个权重（P8_1 / P7_1 / P6_2 / P9_1 / P9_2）同样不入库：它们缺 `head.out_d1–d3` 或用了 bilinear+GN 上采样，与当前结构不匹配，只能在旧版 `model_depth.py` 下使用，故不作为可复现结果提供。

## 已知问题

- `scripts/` 与 `logs/` 中保留的是训练机上的绝对路径（`/root/autodl-tmp/...`），迁移后需按本机路径修改。
- `eval_depth.py` / `eval_depth_quality.py` 为历史自监督代码，留在仓库仅供追溯，不要用于本仓库指标。
- `gt_audit/rock_garden1_gt_audit.md` 正文有一句写成"GT 深度偏大 2 倍"，方向与该报告自身的视差比数值（≈0.51 ≈ 1/1.96）及本仓库实测相反，**以数值与实测为准（GT 偏小约 2 倍）**。

## 致谢

数据来自 [FLSea: Underwater Visual-Inertial and Stereo-Vision Forward-Looking Dataset](https://flseadataset.github.io/)，感谢作者公开数据。
