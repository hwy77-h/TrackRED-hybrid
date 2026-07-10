from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
REPORT_DIR = PROJECT_ROOT / "reports"
ONLINE_JSON = REPORT_DIR / "method_comparison.json"
BACKWARD_JSON = PROJECT_ROOT / "outputs_offline_backward" / "backward_summary.json"
PSEUDO_JSON = REPORT_DIR / "pseudo_label_summary.json"
OUTPUT_MD = REPORT_DIR / "TrackRAD-ZeroTune阶段性完整报告_含离线研究线.md"


def fmt(value, digits=4):
    if value == "":
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    online = json.loads(ONLINE_JSON.read_text(encoding="utf-8"))
    backward = json.loads(BACKWARD_JSON.read_text(encoding="utf-8"))
    pseudo = json.loads(PSEUDO_JSON.read_text(encoding="utf-8"))
    agg = pseudo["aggregate"]
    lines = [
        "# TrackRAD-ZeroTune 阶段性完整报告",
        "",
        "## Executive Summary",
        "",
        "- 在线主链路当前最佳版本为 Collapse Fallback，五例平均 Dice=0.9524，平均 Center Distance=1.5113 px。",
        "- A_001 的 area-collapse fallback 带来可测提升：Dice 从 0.9041 提升到 0.9122。",
        f"- 离线 pseudo-label factory 共筛出 {agg['total_high_confidence_frames']} / {agg['total_frames']} 帧高置信伪标签。",
        f"- 高置信伪标签平均 Dice={agg['mean_high_confidence_dice']:.4f}，平均 forward/backward IoU={agg['mean_forward_backward_iou']:.3f}。",
        "",
        "## Online Causal Pipeline",
        "",
        "| Method | Mean Dice | Center Dist | HD95 | MASD | Red Frames |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in online["summary"]:
        lines.append(
            f"| {row['method']} | {fmt(row['mean_dice'])} | {fmt(row['mean_center_distance_px'])} | "
            f"{fmt(row['mean_hd95_px'])} | {fmt(row['mean_masd_px'])} | {fmt(row['total_red_frames'])} |"
        )
    best = online["best_config"]
    lines.extend(
        [
            "",
            f"推荐 gate 配置：`collapse_area_min={best['collapse_area_min']}`, `collapse_iou_max={best['collapse_iou_max']}`。",
            "",
            "## Offline Research Line",
            "",
            "| Case | Backward Dice | Backward CD | Runtime/frame | Pseudo Hi Ratio | F/B IoU |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in backward:
        lines.append(
            f"| {row['case']} | {fmt(row['mean_dice'])} | {fmt(row['mean_center_distance_px'])} | "
            f"{fmt(row['runtime_per_frame_seconds'], 3)} | {fmt(row.get('pseudo_high_confidence_ratio', ''))} | "
            f"{fmt(row.get('pseudo_mean_forward_backward_iou', ''))} |"
        )
    lines.extend(
        [
            "",
            "## Pseudo-Label Factory",
            "",
            "| Case | High-Conf Frames | High-Conf Ratio | F/B IoU | High-Conf Dice |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in pseudo["by_case"]:
        lines.append(
            f"| {row['case']} | {row['high_confidence_frames']} / {row['n_frames']} | "
            f"{fmt(row['high_confidence_ratio'])} | {fmt(row['mean_forward_backward_iou'])} | "
            f"{fmt(row['high_confidence_dice'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Offline 不能进入实时提交主链路，但可以看完整序列，因此适合找上限、定位 failure case、筛伪标签。",
            "- A_001 high-confidence ratio 只有 0.61，说明它确实是 forward/backward 不一致的难例。",
            "- A_003/A_005/A_006 的 high-confidence ratio 为 1.0，说明在稳定 case 上 forward/backward agreement 可以直接生成大量高置信标签。",
            "",
            "## Next Step",
            "",
            "- 固定 online Collapse Fallback 作为默认 baseline。",
            "- 准备 unlabeled cases 批处理：forward online -> backward offline -> agreement filtering -> pseudo-label summary。",
            "- CoTracker 先用于 A_001 这类低一致 case 的离线仲裁，不进入 online 默认路径。",
        ]
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved full Markdown report to: {OUTPUT_MD}")


if __name__ == "__main__":
    main()
