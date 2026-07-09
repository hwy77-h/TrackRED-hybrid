# TrackRAD-ZeroTune 与 TrackRAD1st 全量对比

日期：2026-07-09

对比对象：

- `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune`
- `F:\2026summer实习\TrackRAD\Reproduce\TrackRAD1st\TrackRAD25_submission-main`

## 1. 一句话结论

`TrackRAD1st` 是面向比赛成绩的 fine-tuned MedSAM2 submission：它使用 TrackRAD labeled data 微调 MedSAM2，并通过 model soup 得到最终权重。

`TrackRAD-ZeroTune` 是面向方法创新和泛化分析的 causal zero-tune tracking framework：它不依赖 TrackRAD 专用微调权重，而是在通用 SAM2/SAM2.1 前向传播上叠加 drift gate、recovery、absence/re-entry、stable update admission 和离线分析线。

88 个 labeled case 全量结果显示：TrackRAD1st 的 Dice 更高、速度更快；ZeroTune 的 Center Distance、HD95、MASD 更低，说明 ZeroTune 虽然平均 Dice 不占优，但对部分严重漂移更克制、更可解释。

## 2. 本地复现设置

数据：

- `G:\dataset`
- training: 50 cases
- pre-testing: 8 cases
- testing: 30 cases
- total: 88 cases

TrackRAD1st 权重：

- `F:\2026summer实习\TrackRAD\Reproduce\TrackRAD1st\TrackRAD25_submission-main\modelA\rank_weighted_average.pt`

本地 runner：

- `F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune\evaluate_trackrad1st_local.py`

输出：

- TrackRAD1st full output: `outputs_trackrad1st_full_cuda`
- ZeroTune reference output: `outputs_labeled_eval_full_cuda_relocation`
- aligned comparison CSV: `reports/trackrad1st_vs_zerotune_full_aligned.csv`

本地复现尽量对齐 TrackRAD1st：

- foreground 0.5-99.5 percentile clipping
- frame-wise min-max normalization
- first-frame mask prompt
- SAM2.1 Hiera tiny config with image size 512 override
- causal propagation
- empty prediction frame copied from first-frame mask

注意事项：

- 本地 runner 默认未启用 `vos_optimized`，以避免 Windows 本地编译路径引入额外不稳定性。
- 当前 SAM2 环境缺少 `_C` 扩展，运行时会提示跳过部分 hole-filling post-processing；这与现有 ZeroTune 本地 SAM2 环境一致。
- 为适配中文路径，`zerotune/io_utils.py` 增加了非 ASCII 输出路径下的 pure-Python MHA fallback。

## 3. 88 Case 总体结果

| 指标 | TrackRAD1st | TrackRAD-ZeroTune | 结论 |
| --- | ---: | ---: | --- |
| Cases | 88 | 88 | 已对齐 |
| Mean Dice | 0.8997 | 0.8842 | TrackRAD1st 更高 |
| Mean Center Distance | 6.5653 px | 5.3733 px | ZeroTune 更低 |
| Mean HD95 | 8.1407 px | 7.4613 px | ZeroTune 更低 |
| Mean MASD | 6.2123 px | 4.9534 px | ZeroTune 更低 |
| Runtime/frame | 0.0721 s | 0.1440 s | TrackRAD1st 更快 |
| Dice < 0.80 cases | 6 | 8 | TrackRAD1st 少 2 个 |
| Case-level Dice wins | 63 | 25 | TrackRAD1st 占优 |

TrackRAD1st 的平均 Dice 优势：

```text
0.8997 - 0.8842 = +0.0155
```

但 TrackRAD1st 的中心距离、HD95、MASD 都更差，主要来自少数严重漂移/目标缺失 case。

## 4. Split 分析

| Split | Cases | TrackRAD1st Dice | ZeroTune Dice | Delta | TrackRAD1st CD | ZeroTune CD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| training | 50 | 0.9077 | 0.8969 | +0.0108 | 2.8500 | 1.9352 |
| pre-testing | 8 | 0.9280 | 0.9120 | +0.0160 | 1.4135 | 1.6610 |
| testing | 30 | 0.8789 | 0.8557 | +0.0232 | 14.1311 | 12.0935 |

解释：

- TrackRAD1st 在三个 split 上 Dice 都更高。
- testing split 上双方都明显下降，TrackRAD1st 的中心距离也明显变差。
- ZeroTune 在 testing split 虽然 Dice 低，但 CD 更小，说明漂移时的保守 fallback 有实际作用。

## 5. 按部位分析

| Region | Cases | TrackRAD1st Dice | ZeroTune Dice | Delta | TrackRAD1st CD | ZeroTune CD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| abdomen | 47 | 0.9027 | 0.8939 | +0.0088 | 1.7628 | 2.0537 |
| pelvis | 14 | 0.9441 | 0.9130 | +0.0311 | 0.9910 | 1.6770 |
| thorax | 27 | 0.8715 | 0.8524 | +0.0191 | 17.8154 | 13.0686 |

解释：

- abdomen：TrackRAD1st 小幅领先，二者接近。
- pelvis：TrackRAD1st 明显更强，是它最稳定的区域。
- thorax：TrackRAD1st Dice 更高，但 CD 更差，说明 thorax 中存在严重位置漂移或 target absence 幻觉风险。

## 6. 低分 Case

TrackRAD1st Dice < 0.80：

| Split | Case | Region | TrackRAD1st Dice | ZeroTune Dice | 说明 |
| --- | --- | --- | ---: | ---: | --- |
| training | A_026 | abdomen | 0.3985 | 0.4797 | 双方共同难点，ZeroTune 略好 |
| testing | B_018 | thorax | 0.4008 | 0.4174 | 双方共同失败，疑似 target absence/极端漂移 |
| training | A_013 | thorax | 0.7167 | 0.7801 | TrackRAD1st 中心距离异常大 |
| testing | A_018 | thorax | 0.7337 | 0.8432 | ZeroTune 明显更好 |
| testing | C_002 | abdomen | 0.7610 | 0.7292 | TrackRAD1st 略好 |
| training | B_007 | abdomen | 0.7952 | 0.8381 | ZeroTune 更好 |

ZeroTune Dice < 0.80：

```text
testing/B_018
testing/C_002
testing/C_017
testing/X_001
training/A_013
training/A_021
training/A_026
training/C_016
```

TrackRAD1st 把其中 `C_016`, `C_017`, `X_001`, `A_021` 拉回到 0.80 以上，这说明 fine-tuned MedSAM2 对普通低分 case 的确有很强修复能力。

## 7. 最大差异 Case

TrackRAD1st 优势最大的 case：

| Split | Case | Region | TrackRAD1st Dice | ZeroTune Dice | Delta |
| --- | --- | --- | ---: | ---: | ---: |
| training | C_016 | thorax | 0.8833 | 0.7278 | +0.1554 |
| training | A_029 | pelvis | 0.9505 | 0.8356 | +0.1149 |
| training | C_009 | thorax | 0.9375 | 0.8466 | +0.0909 |
| testing | C_017 | thorax | 0.8501 | 0.7618 | +0.0883 |
| testing | X_005 | abdomen | 0.8858 | 0.8066 | +0.0791 |

ZeroTune 优势最大的 case：

| Split | Case | Region | TrackRAD1st Dice | ZeroTune Dice | Delta |
| --- | --- | --- | ---: | ---: | ---: |
| testing | A_018 | thorax | 0.7337 | 0.8432 | -0.1094 |
| training | A_026 | abdomen | 0.3985 | 0.4797 | -0.0812 |
| training | A_013 | thorax | 0.7167 | 0.7801 | -0.0634 |
| training | B_007 | abdomen | 0.7952 | 0.8381 | -0.0429 |
| training | B_010 | abdomen | 0.8837 | 0.9104 | -0.0267 |

这里 Delta 定义为：

```text
TrackRAD1st Dice - ZeroTune Dice
```

## 8. 方法路线对比

| 维度 | TrackRAD1st | TrackRAD-ZeroTune |
| --- | --- | --- |
| 核心目标 | 比赛提交、强 supervised baseline | training-free 泛化追踪框架 |
| 权重来源 | TrackRAD fine-tuned MedSAM2 + model soup | 通用 SAM2/SAM2.1 checkpoint |
| 是否依赖 TrackRAD 专用训练 | 是 | 否 |
| 主链路 | first mask -> MedSAM2 causal propagation | SAM2 causal -> drift gate -> cascaded fallback |
| 质量控制 | 主要依赖模型本身 | Green/Yellow/Red gate + debug CSV |
| 缺失目标处理 | 空预测复制首帧 mask | thorax absence / re-entry / last stable |
| 漂移恢复 | 无显式恢复层 | re-acquire / relocation / TV-L1 / stable admission |
| 可解释性 | 中等 | 强 |
| 工程复杂度 | 低 | 高 |
| 平均速度 | 快 | 较慢 |
| 论文故事 | label-efficient fine-tuned MedSAM2 | training-free causal recovery with adaptive memory admission |

## 9. 对 ZeroTune 的启发

值得借鉴：

- TrackRAD1st 的 0.5-99.5 foreground percentile normalization 应作为 ZeroTune 的预处理 ablation。
- tiny + 512 设置速度非常好，ZeroTune 可以评估 tiny/small 的速度-精度折中。
- TrackRAD1st 在 pelvis 和普通 thorax case 上明显强，说明 fine-tuned appearance prior 是有效的。
- model soup 和多指标 checkpoint ranking 对未来 pseudo-label 后的轻量模型训练有参考价值。
- TrackRAD1st 的 Grand Challenge Docker I/O 结构可以作为 ZeroTune wrapper 的模板。

不建议照搬：

- 不建议把 fine-tuned weight 直接变成 ZeroTune 主线，否则项目定位会从泛化方法变成 TrackRAD-specific solution。
- 不建议照搬“空预测复制首帧 mask”，因为 `B_018`, `A_018`, `A_013` 这类 case 中会放大 hallucination 或位置漂移。
- 不建议取消 drift gate。当前全量结果说明强 supervised baseline 也会失败，gate/recovery 仍有价值。

## 10. 当前判断

如果目标是短期比赛成绩：

- TrackRAD1st 是非常强的 supervised baseline。
- 它应作为强对照，甚至可以尝试作为主预测源。
- 下一步可测试 `TrackRAD1st raw output + ZeroTune gate/recovery` 的 hybrid safety layer。

如果目标是方法创新与泛化：

- ZeroTune 仍然应该保留为主线。
- TrackRAD1st 应作为 supervised upper baseline，而不是替代 ZeroTune。
- 论文/汇报中可以把问题定义为：

```text
Fine-tuned MedSAM2 baseline vs training-free causal SAM2 recovery framework
```

## 11. 推荐下一步

1. 可视化并帧级分析 `A_018`, `A_013`, `B_018`, `A_026`, `C_016`。
2. 做 preprocessing ablation：把 TrackRAD1st 的 percentile normalization 接入 ZeroTune SAM2 branch。
3. 做 hybrid safety layer：TrackRAD1st 作为 raw mask source，ZeroTune gate 只负责检测漂移和兜底。
4. 若目标偏比赛，优先围绕 TrackRAD1st + safety gate 优化。
5. 若目标偏论文，继续以 ZeroTune 为主线，把 TrackRAD1st 作为强监督上限对照。

