# 代码交接说明（2026-08-11）

项目目录：F:\2026summer实习\TrackRAD\TrackRAD-ZeroTune-hybrid

GitHub 分支：https://github.com/hwy77-h/TrackRED-hybrid/tree/codex/medsam2-hybrid-generalization

## 1. 核心代码模块

zerotune/drift.py：Green / Yellow / Red reliability gate 判断逻辑。

zerotune/medsam2_safety.py：MedSAM2 hybrid safety layer / memory admission / correction policy。

zerotune/medsam2_runner.py：MedSAM2 / SAM2 推理运行和日志导出。

zerotune/external_datasets.py：CAMUS 等外部数据适配。

zerotune/candidate_quality.py：无监督候选 mask 质量评分。

zerotune/motion_relocation.py：motion relocation candidate。

## 2. 主要实验脚本

medsam2_external_eval.py：外部数据统一评估入口。

prepare_camus.py：CAMUS manifest 准备。

mine_external_hard_cases.py：挖掘 CAMUS 困难病例。

make_gated_lv_ring_repair.py：hard3 上生成 Gated LV-ring 修复结果。

make_pilot10_gated_lv_ring_repair.py：pilot10 上生成 Gated LV-ring 修复和消融结果。

make_camus_overlay_gifs_gated_lv_ring.py / make_pilot10_gated_lv_ring_overlay.py：生成可视化 GIF。

## 3. 测试文件

tests/test_medsam2_safety.py：safety layer 测试。

tests/test_candidate_quality.py：候选质量评分测试。

tests/test_motion_relocation.py：motion relocation 测试。

tests/test_external_datasets.py / tests/test_prepare_camus.py：外部数据和 CAMUS 准备测试。

## 4. 关键报告和材料

reports/mentor_submission_draft_2026-08-11.docx：导师阅读版初稿。

reports/ismrm_2027_reliability_gated_tracking/：ISMRM 初稿、图表、PDF / DOCX。

reports/camus_hard3_all_classes_results.md：CAMUS hard3 结果记录。

reports/camus_pilot10_results.md：CAMUS pilot10 结果记录。

## 5. 注意事项

不要把 outputs*/、MHA prediction、model weights 和大型 GIF 目录作为 GitHub 核心提交。

当前 Gated LV-ring 仍是独立脚本形式，后续可整合进 medsam2_safety.py 正式 pipeline。

正式论文表述需谨慎：不建议写成 Hybrid 全面超过 MedSAM2，而应写成对特定困难漂移帧有可解释的改善。
