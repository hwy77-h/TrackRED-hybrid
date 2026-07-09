# TrackRAD-ZeroTune 方法对比结果

## Summary

本报告对比三版在线推理输出：Raw SAM2、Trusted Gate、Collapse Fallback。
所有结果均基于同一批 5 个 training cases：A_001, A_003, A_004, A_005, A_006。

## Best Gate Config

- collapse_area_min: `0.8`
- collapse_iou_max: `0.9`

## Method Summary

| Method | Mean Dice | Center Distance | HD95 | MASD | Red Frames | Stable Updates |
|---|---:|---:|---:|---:|---:|---:|
| Raw SAM2 | 0.9507 | 1.5705 | 3.3344 | 1.2309 | - | - |
| Trusted Gate | 0.9507 | 1.5697 | 3.3352 | 1.2313 | 0 | 800 |
| Collapse Fallback | 0.9524 | 1.5113 | 3.2432 | 1.2033 | 5 | 800 |

## Per-Case Dice

| Case | Raw SAM2 | Trusted Gate | Collapse Fallback |
|---|---:|---:|---:|
| A_001 | 0.9040 | 0.9041 | 0.9122 |
| A_003 | 0.9700 | 0.9700 | 0.9700 |
| A_004 | 0.9357 | 0.9357 | 0.9357 |
| A_005 | 0.9716 | 0.9716 | 0.9716 |
| A_006 | 0.9722 | 0.9722 | 0.9722 |

## Key Observations

- Trusted Gate 主要修正 gate 状态健康度：Yellow 大幅减少，stable history 得到持续更新；mask 数值本身与 Raw SAM2 基本一致。
- Collapse Fallback 在 A_001 尾帧触发 5 个 area-collapse Red，并将 A_001 Dice 从 0.9041 提升到 0.9122。
- 其它四个 cases 没有被误伤，说明当前 collapse gate 在这批数据上较保守。
