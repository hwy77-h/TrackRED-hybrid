# 项目阶段性初稿

项目名称：Reliability-Gated MedSAM2 / TrackRAD Hybrid

提交日期：2026-08-11

项目目录：F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune-hybrid

## 1. 项目背景

本项目面向 MRI-guided radiotherapy / MR-linac 中的在线目标追踪。已有 fine-tuned SAM2 / MedSAM2 tracker 在平均 Dice 上表现较强，但在长序列或困难病例中仍可能出现 mask drift、target hallucination、mask collapse 和 memory contamination。

项目目标是在不重新训练主干模型的情况下，加入一个因果、可解释、低侵入的 reliability / safety layer。

## 2. 方法主线

方法流程：Fine-tuned SAM2 / MedSAM2 tracker -> raw mask prediction -> causal reliability monitor -> memory admission / catastrophic-only correction -> final online mask。

该方法只使用当前帧和历史帧信息，不使用未来帧或测试集真值标签，保持 causal online 假设。

## 3. Reliability Gate 设计

每一帧根据当前 mask 与历史稳定状态的关系计算可靠性信号：面积变化、previous-frame IoU、中心点位移、最大连通域比例、seed-area ratio 和连续异常计数。

Green：预测稳定，输出 raw mask 并写入 stable history。

Yellow：轻度可疑，默认输出 raw mask，选择性写入或冻结 memory。

Red：高风险状态，默认仍输出 raw mask 并冻结 memory；只有 catastrophic failure 时才进行 correction / fallback / empty output。

关键点：Red is a warning state, not automatic fallback.

## 4. TrackRAD 主要结果

在 TrackRAD labeled 88-case 本地评测中，Reliability-gated hybrid 相比 raw fine-tuned tracker 和 ZeroTune baseline 改善了 Dice、CD、HD95、MASD 和低 Dice case 数量。

Raw fine-tuned tracker：Dice 0.8997, CD 6.5653 mm, HD95 8.1407 mm, MASD 6.2123 mm, Dice < 0.80 cases = 6。

ZeroTune current：Dice 0.8842, CD 5.3733 mm, HD95 7.4613 mm, MASD 4.9534 mm, Dice < 0.80 cases = 8。

Reliability-gated hybrid：Dice 0.9035, CD 5.1758 mm, HD95 6.7514 mm, MASD 4.8045 mm, Dice < 0.80 cases = 3。

## 5. CAMUS 支持性分析

CAMUS 部分用于支持性分析，不建议作为 TrackRAD / ISMRM 主 claim。实验发现：简单全局替换并不安全，必须由因果 gate 限制在特定失败模式上触发。

针对 myocardium drift，项目实现了 Gated LV-ring repair candidate，利用 LV 预测生成解剖约束环形区域，仅在 gate 条件满足时修复 myocardium mask。

CAMUS hard3：MedSAM2 mean Dice 0.9218 -> Gated LV-ring 0.9227，Dice < 0.8 从 3.98% 降到 2.99%。

CAMUS pilot10 LV+myocardium：MedSAM2 mean Dice 0.9251 -> Gated LV-ring 0.9259，Dice < 0.8 从 2.97% 降到 2.16%。

## 6. 已整理的材料

ISMRM 初稿：reports/ismrm_2027_reliability_gated_tracking/ismrm_2027_reliability_gated_tracking_review.pdf

代码交接说明：reports/mentor_code_handoff_2026-08-11.md

GitHub 分支：https://github.com/hwy77-h/TrackRED-hybrid/tree/codex/medsam2-hybrid-generalization

## 7. 当前不足和建议

Figure 1 还可以继续美化，正式投稿前建议去掉 PPT 拼写检查红波线。

Runtime 需要在统一硬件上重测。

CAMUS 目前建议作为 supporting analysis，不要夸大为全面泛化结论。

Gated LV-ring 当前主要是独立脚本形式，后续可整合进正式 online safety runner。
