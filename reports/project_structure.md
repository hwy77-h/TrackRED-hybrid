# TrackRAD-ZeroTune 项目结构说明

日期：2026-07-08

## 代码入口

| Path | Role |
| --- | --- |
| `model.py` | Grand Challenge 风格入口，暴露 `run_algorithm(...)` |
| `local_run.py` | 本地单 case / 多 case 运行入口 |
| `evaluate_labeled_dataset.py` | labeled dataset 全量评估入口 |
| `regate_recovery_experiment.py` | 使用缓存 SAM2 分支快速测试 gate / recovery 策略 |
| `run_experiments.py` | 小规模固定 case 实验入口 |

## 主链路模块

| Path | Role |
| --- | --- |
| `zerotune/pipeline.py` | 在线 causal 主链路：SAM2 后处理、gate、recovery、fallback |
| `zerotune/drift.py` | drift gate 和 tracking state |
| `zerotune/sam2_branch.py` | 通用 SAM2 causal 推理封装 |
| `zerotune/motion.py` | TV-L1 / motion fallback |
| `zerotune/mask_ops.py` | mask 清理、IoU、中心点、连通域比例等 |
| `zerotune/metrics.py` | Dice、Center Distance、HD95、MASD 等指标 |
| `zerotune/io_utils.py` | MHA 读写、case 解析、数据路径工具 |

## 离线研究线

| Path | Role |
| --- | --- |
| `offline_backward_sam2.py` | 离线 backward SAM2，上限分析和 pseudo-label 候选 |
| `offline_agreement_analysis.py` | forward / backward / ZeroTune agreement audit |
| `offline_pseudo_label.py` | 多分支一致性 pseudo-label 生成 |
| `summarize_pseudo.py` | pseudo-label 统计 |
| `offline_cotracker_branch.py` | CoTracker 边界点分支的离线 scaffold |

## 测试

| Path | Role |
| --- | --- |
| `tests/test_drift.py` | drift gate、fallback、absence、re-entry、raw relocation 单元测试 |

当前测试命令：

```powershell
D:\Anaconda3\envs\PMT\python.exe -m unittest discover -s tests
```

## 主要输出目录

| Path | Meaning |
| --- | --- |
| `outputs_labeled_eval_full_cuda` | 原始 full CUDA baseline |
| `outputs_labeled_eval_full_cuda_reentry` | recovery hooks 后的 full CUDA end-to-end 输出 |
| `outputs_regate_relocation_full_iou005_a200` | 已接受 raw relocation rescue 的 full cached re-gate 审计 |
| `outputs_regate_relocation_force_reacquire_nonthorax_full` | 被拒绝的更激进 re-acquire 实验 |
| `outputs_offline_backward_reentry` | 离线 backward SAM2 输出 |
| `outputs_offline_agreement_reentry` | forward/backward/ZeroTune agreement audit |
| `outputs_failure_analysis_reentry` | 低分 case failure analysis 可视化和逐帧表 |

## 报告与文档

| Path | Meaning |
| --- | --- |
| `README.md` | 项目入口说明、主链路、参数、当前快照 |
| `reports/current_project_status.md` | 当前进度、方法思路、完成度和后续计划 |
| `reports/project_structure.md` | 项目结构说明 |
| `reports/labeled_eval_full_cuda_summary.md` | full CUDA 评估总结 |
| `reports/failure_analysis_and_recovery_experiments.md` | failure analysis 和 recovery 实验记录 |
| `reports/TrackRAD-ZeroTune阶段性完整报告_含离线研究线.docx` | 早期阶段性 Word 报告 |

## 推荐工作流

1. 改主链路前，优先在 `regate_recovery_experiment.py` 上用缓存 SAM2 分支做 safety audit。
2. 至少比较 low-Dice cases 和 sentinel cases。
3. 如果 safety 通过，再跑 88-case cached re-gate。
4. cached re-gate 零负例后，才合并进 `zerotune/pipeline.py`。
5. 合并后跑单元测试。
6. 最后再跑真正 end-to-end CUDA 评估。

## 当前默认不要做的事

- 不把 backward SAM2 放进 online pipeline。
- 不把 full-sequence CoTracker 放进 online pipeline。
- 不把 DINOv3 放进 1 秒/帧实时主链路。
- 不合并会造成任何 full-set regression 的策略，即使它能救某个低分 case。
