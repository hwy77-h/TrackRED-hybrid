# TrackRAD-ZeroTune 阶段性完整报告

## Executive Summary

- 在线主链路当前最佳版本为 Collapse Fallback，五例平均 Dice=0.9524，平均 Center Distance=1.5113 px。
- A_001 的 area-collapse fallback 带来可测提升：Dice 从 0.9041 提升到 0.9122。
- 离线 pseudo-label factory 共筛出 774 / 815 帧高置信伪标签。
- 高置信伪标签平均 Dice=0.9535，平均 forward/backward IoU=0.957。

## Online Causal Pipeline

| Method | Mean Dice | Center Dist | HD95 | MASD | Red Frames |
|---|---:|---:|---:|---:|---:|
| Raw SAM2 | 0.9507 | 1.5705 | 3.3344 | 1.2309 | - |
| Trusted Gate | 0.9507 | 1.5697 | 3.3352 | 1.2313 | 0 |
| Collapse Fallback | 0.9524 | 1.5113 | 3.2432 | 1.2033 | 5 |

推荐 gate 配置：`collapse_area_min=0.8`, `collapse_iou_max=0.9`。

## Offline Research Line

| Case | Backward Dice | Backward CD | Runtime/frame | Pseudo Hi Ratio | F/B IoU |
|---|---:|---:|---:|---:|---:|
| A_001 | 0.9250 | 1.7931 | 0.095 | 0.6100 | 0.9027 |
| A_003 | 0.9689 | 0.9604 | 0.061 | 1.0000 | 0.9817 |
| A_004 | 0.9379 | 1.1901 | 0.061 | 0.9800 | 0.9500 |
| A_005 | 0.9682 | 1.1188 | 0.062 | 1.0000 | 0.9712 |
| A_006 | 0.9689 | 2.1132 | 0.066 | 1.0000 | 0.9810 |

## Pseudo-Label Factory

| Case | High-Conf Frames | High-Conf Ratio | F/B IoU | High-Conf Dice |
|---|---:|---:|---:|---:|
| A_001 | 61 / 100 | 0.6100 | 0.9027 | 0.9222 |
| A_003 | 167 / 167 | 1.0000 | 0.9817 | 0.9702 |
| A_004 | 98 / 100 | 0.9800 | 0.9500 | 0.9336 |
| A_005 | 248 / 248 | 1.0000 | 0.9712 | 0.9721 |
| A_006 | 200 / 200 | 1.0000 | 0.9810 | 0.9693 |

## Interpretation

- Offline 不能进入实时提交主链路，但可以看完整序列，因此适合找上限、定位 failure case、筛伪标签。
- A_001 high-confidence ratio 只有 0.61，说明它确实是 forward/backward 不一致的难例。
- A_003/A_005/A_006 的 high-confidence ratio 为 1.0，说明在稳定 case 上 forward/backward agreement 可以直接生成大量高置信标签。

## Next Step

- 固定 online Collapse Fallback 作为默认 baseline。
- 准备 unlabeled cases 批处理：forward online -> backward offline -> agreement filtering -> pseudo-label summary。
- CoTracker 先用于 A_001 这类低一致 case 的离线仲裁，不进入 online 默认路径。