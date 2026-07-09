# TrackRAD-ZeroTune 当前进度与方法思路

日期：2026-07-08

## 1. 项目定位

TrackRAD-ZeroTune 的核心目标不是用 TrackRAD 专用数据微调模型打榜，而是构建一条更有方法创新和泛化价值的实时追踪管线。

主原则：

- ZeroTune：不使用 TrackRAD-specific fine-tuned 权重。
- Causal Online：线上推理只使用当前帧和历史帧，不使用未来帧。
- Generalization-first：优先减少过拟合，强调可解释漂移检测和可控恢复。
- Offline Research Separate：bidirectional SAM2、CoTracker、DINOv3 等只作为离线研究线，不进入默认实时主链路。

## 2. 当前在线主链路

当前可提交方向的主链路是：

```text
通用 SAM2 causal propagation
-> cold-start / rolling adaptive drift gate
-> Red / Yellow / Green 质量判断
-> conservative SAM2 re-acquire
-> thorax target absence / re-entry handling
-> targeted raw relocation rescue
-> TV-L1 或 last-stable fallback
-> prediction.mha
```

这条链路的设计逻辑是：

1. SAM2 负责给出主分割结果。
2. Drift gate 判断当前 mask 是否可信，而不是盲目接受。
3. 如果 mask 可疑，优先用小代价的重捕获或恢复策略。
4. 如果仍不可信，回退到 TV-L1 局部运动或 last stable mask。
5. 胸部目标消失/重现单独处理，避免把空目标误判成漂移。

## 3. 已实现模块

### 3.1 SAM2 Causal Baseline

已实现通用 SAM2 的前向因果传播。

输入：

- first frame image
- first frame mask
- full cine-MRI frames
- metadata：frame rate、magnetic field strength、scanned region

输出：

- `prediction.mha`
- shape 为 `(H, W, T)`
- dtype 为 `uint8`

### 3.2 Adaptive Drift Gate

已实现冷启动和 rolling statistics 混合 gate。

主要统计量：

- area ratio
- previous IoU
- center jump
- largest component ratio
- rolling area median / MAD
- rolling center jump median / MAD

关键规则：

- 前几帧使用更严格的 cold-start gate。
- 后续进入 rolling adaptive gate。
- Red frame 不更新 stable history，避免污染统计量。
- Green 或可信结果才允许更新稳定历史。

### 3.3 Cascaded Fallback

当前不是平行投票，而是级联回退。

决策顺序：

1. SAM2 mask 通过 gate：直接接受。
2. Yellow：保守接受，但通常不更新 stable statistics。
3. Red：尝试 conservative SAM2 re-acquire。
4. thorax 目标疑似消失：输出 empty mask。
5. thorax 目标重新出现：触发 re-entry。
6. abdomen raw relocation：触发 targeted relocation rescue。
7. 仍失败：TV-L1 local warp 或 last stable fallback。

### 3.4 Thorax Absence / Re-entry

胸部 case 中目标可能短暂消失，这是普通 tracking 很难处理的情况。

已实现：

- `thorax_sam2_empty`
- `thorax_long_red_tiny`
- `thorax_reentry_sam2`

收益主要来自：

- `A_013`
- `A_018`
- `B_018`

### 3.5 Targeted Raw Relocation Rescue

这是最新合并进主线的恢复策略。

它解决的问题是：

```text
当前 accepted mask 已经变旧；
raw SAM2 在新位置有可用信号；
普通 gate 因为和旧 mask 差太多而拒绝它。
```

触发条件非常保守：

- raw mask 与 previous accepted mask 的 IoU 在 `[0.05, 0.20]`
- raw mask 与 previous raw SAM2 mask 的 IoU `>= 0.10`
- raw area / seed area 在 `[0.80, 2.00]`
- center jump from previous accepted mask `>= 18 px`
- largest component ratio `>= 0.95`
- 默认不用于 thorax

这个策略合并进主线，因为全 88 case cached re-gate 验证中没有负例。

### 3.6 SENTRY-like Stable Update Admission

最新加入的是 stable update admission，也就是把：

```text
当前帧是否可以输出
```

和：

```text
当前帧是否可以写入 stable history
```

拆开判断。

它主要处理 `sam2_red_reacquire`：

- mask 可以作为当前输出；
- 但只有通过 admission gate，才允许成为新的 stable anchor。

默认 admission 条件：

- 非 thorax；
- raw area / seed area 在 `[1.00, 1.50]`；
- raw temporal IoU `>= 0.65`；
- largest component ratio `>= 0.95`。

这个设计用于解决：

- `A_026` 需要更积极地更新 stable anchor；
- `C_022` 说明无条件更新 stable anchor 会产生回退。

## 4. 当前实验结果

### 4.1 原始 full CUDA baseline

输出目录：

- `outputs_labeled_eval_full_cuda`

结果：

| Metric | Value |
| --- | ---: |
| Cases | 88 |
| Mean Dice | 0.8785 |
| Mean Center Distance | 7.0167 px |
| Mean HD95 | 9.1525 px |
| Mean MASD | 6.6132 px |
| Runtime per frame | 0.1483 s |
| Dice < 0.80 cases | 10 |

### 4.2 Recovery hooks 后的 end-to-end 结果

输出目录：

- `outputs_labeled_eval_full_cuda_reentry`

结果：

| Metric | Value |
| --- | ---: |
| Cases | 88 |
| Mean Dice | 0.8836 |
| Mean Center Distance | 5.3868 px |
| Mean HD95 | 7.4714 px |
| Mean MASD | 4.9600 px |
| Runtime per frame | 0.1366 s |
| Dice < 0.80 cases | 8 |

### 4.3 Raw relocation rescue cached audit

输出目录：

- `outputs_regate_relocation_full_iou005_a200`

与 same-script control 对比：

| Metric | Control | Relocation Rescue | Delta |
| --- | ---: | ---: | ---: |
| Cases | 88 | 88 | - |
| Mean Dice | 0.882740 | 0.885101 | +0.002361 |
| Mean Center Distance | 5.3693 px | 5.3075 px | -0.0618 px |
| Improved / Worse / Same | - | `2 / 0 / 86` | - |

改善 case：

| Case | Region | Dice Delta | Center Distance Delta |
| --- | --- | ---: | ---: |
| `A_026` | abdomen | +0.1901 | -5.10 px |
| `C_002` | abdomen | +0.0177 | -0.34 px |

### 4.4 Raw relocation rescue 正式 end-to-end 复跑

输出目录：

- `outputs_labeled_eval_full_cuda_relocation`

这一次不是 cached re-gate，而是从当前 `zerotune/pipeline.py` 出发完整运行：

```text
SAM2 causal -> adaptive gate -> recovery hooks -> raw relocation rescue -> output
```

与上一版 re-entry mainline 对比：

| Metric | Re-entry Mainline | Relocation Mainline | Delta |
| --- | ---: | ---: | ---: |
| Cases | 88 | 88 | - |
| Mean Dice | 0.8836 | 0.8842 | +0.0006 |
| Mean Center Distance | 5.3868 px | 5.3733 px | -0.0135 px |
| Mean HD95 | 7.4714 px | 7.4613 px | -0.0102 px |
| Mean MASD | 4.9600 px | 4.9534 px | -0.0067 px |
| Runtime per frame | 0.1366 s | 0.1440 s | +0.0074 s |
| Improved / Worse / Same | - | `2 / 0 / 86` | - |
| Dice < 0.80 cases | 8 | 8 | 0 |

真实 end-to-end 改善 case：

| Case | Region | Dice Delta | Center Distance Delta |
| --- | --- | ---: | ---: |
| `A_026` | abdomen | +0.0139 | -0.19 px |
| `C_002` | abdomen | +0.0423 | -1.00 px |

解释：

- relocation rescue 在真实链路中是安全的，没有 case 回退。
- 真实 end-to-end 收益小于 cached audit，主要因为 `A_026` 的大幅改善依赖更激进的 stable-anchor 更新，而该策略曾导致 `C_022` 小幅回退，所以仍不合并。
- 当前主线可以视为更稳但仍保守的版本。

### 4.5 SENTRY-like admission cached audit

输出目录：

- `outputs_regate_sentry_admission_full`

与 same-script control 对比：

| Metric | Control | Stable Admission | Delta |
| --- | ---: | ---: | ---: |
| Mean Dice | 0.885101 | 0.885149 | +0.000048 |
| Mean Center Distance | 5.3075 px | 5.3060 px | -0.0015 px |
| Improved / Worse / Same | - | `1 / 0 / 87` | - |
| Dice < 0.80 cases | 10 | 10 | 0 |

改变 case：

| Case | Region | Dice Delta | Center Distance Delta |
| --- | --- | ---: | ---: |
| `A_026` | abdomen | +0.0042 | -0.13 px |

当前 pipeline smoke check：

| Case | Dice | Behavior |
| --- | ---: | --- |
| `A_026` | 0.6885 | frame 46 admitted as stable anchor |
| `C_002` | 0.7292 | safe, no regression |
| `C_022` | 0.8750 | no admission, avoids previous regression |
| `B_004` | 0.8229 | no admission |
| `B_018` | 0.4174 | no thorax admission |

注意：这一步已合并到主 pipeline，但还需要下一轮 true end-to-end CUDA 复跑来正式更新最终成绩。

## 5. 已拒绝或暂不合并的策略

### 5.1 Aggressive Empty Fallback

结论：拒绝。

原因：容易把真实目标误判为空，风险大于收益。

### 5.2 Consecutive Yellow Stable Update

结论：拒绝。

原因：会让不够可信的 Yellow 结果污染 stable history。

### 5.3 Raw Persistence Rescue

结论：暂不合并。

原因：只对 `A_026` 有很小提升，整体收益不足。

### 5.4 Force Red Re-acquire Stable Update

结论：拒绝进入默认主链路。

原因：能进一步改善 `A_026`，但会导致 `C_022` 小幅回退，说明安全 gate 还不够。

### 5.5 Backward SAM2 Online

结论：不能进入在线主链路。

原因：非因果，需要未来帧，不符合实时规则。

## 6. 离线研究线

已实现和运行：

- `offline_backward_sam2.py`
- `offline_agreement_analysis.py`
- pseudo-label agreement audit

离线线的作用：

1. 分析哪些 case 还有可恢复信号。
2. 比较 forward SAM2、backward SAM2、当前 ZeroTune 的逐帧表现。
3. 生成 high-confidence pseudo-label 候选。
4. 为未来 CoTracker / DINOv3 研究提供分析接口。

当前结论：

- backward SAM2 不是万能补丁。
- 它对 online 提交没有直接价值，但对 failure taxonomy 有价值。
- CoTracker 暂时仍应作为离线分析工具，而不是默认在线依赖。

## 7. 当前剩余问题分类

### 7.1 Absence / Re-entry Ambiguity

代表：

- `B_018`

特点：

- 目标频繁消失和重现。
- SAM2 会在 GT 为空时 hallucinate 非空 mask。
- 普通 recovery 很容易误救。

下一步方向：

- 需要更强的 target-presence 判断。
- 可以考虑 CoTracker 或 appearance scoring，但必须先离线验证。

### 7.2 Recoverable Raw-SAM2 Drift

代表：

- `A_026`
- `C_002`

特点：

- raw SAM2 经常比 gated output 好。
- 当前 relocation rescue 已明显改善，但还没完全解决。

下一步方向：

- 继续改进安全 re-acquire stable update。
- 但必须避免 `C_022` 这类小负例。

### 7.3 Boundary / Shape Precision Limit

代表：

- `X_001`
- 部分 `C_023`

特点：

- 没有明显 Red drift。
- 主要是边界质量、mask 形状精度问题。

下一步方向：

- 后处理或轻量边界 refinement。
- 不是继续调 drift gate 的优先对象。

### 7.4 Thorax Medium Residuals

代表：

- `C_016`
- `C_017`
- `A_021`
- `A_013`

特点：

- 已经被 absence/re-entry 改善一部分。
- 继续提升需要更谨慎，因为 thorax false positive 风险高。

## 8. 当前完成度估计

| 模块 | 完成度 | 说明 |
| --- | ---: | --- |
| Online causal pipeline | 90% | 主链路可运行、可评估，已加入 stable update admission |
| Adaptive gate / fallback | 80% | 已有 cold-start、rolling gate、lost mode |
| Recovery hooks | 80% | thorax absence、re-entry、abdomen relocation、stable admission 已合并 |
| 全量评估 | 85% | 88 case 已完成多轮评估，包括最新 relocation end-to-end |
| Failure analysis | 75% | 低分 case 已有明确分类 |
| Offline research line | 40% | backward/agreement 已做，CoTracker/DINOv3 未正式接入 |
| Grand Challenge wrapper | 60% | `model.py` 已有入口，还需最终提交格式清理 |
| 文档与汇报材料 | 70% | README 和报告已更新，后续可导出新版 Word |

## 9. 下一步计划

优先级从高到低：

1. 固化当前 main route，避免继续把有风险的实验策略混入默认 pipeline。
2. 用当前 stable admission 主线做一次 true end-to-end CUDA 复跑。
3. 针对 `B_018` 做 target-presence / absence 专项分析。
4. 针对 `X_001` 和 `C_023` 做边界 refinement 方向的小实验。
5. 若要研究 CoTracker，先只做 offline agreement，不直接进入 online 主链路。
6. 最后整理 Grand Challenge wrapper，确保不保存调试文件、不使用未来帧、显存可控。

## 10. 当前一句话总结

TrackRAD-ZeroTune 现在已经形成了一条稳定的实时因果主链路：用通用 SAM2 做前向追踪，用 adaptive gate 管住漂移，用胸部 absence/re-entry 和腹部 relocation rescue 做可解释恢复，并把 backward SAM2 / CoTracker / DINOv3 保持在离线研究线中，用于分析和伪标签，而不是污染在线提交路径。
