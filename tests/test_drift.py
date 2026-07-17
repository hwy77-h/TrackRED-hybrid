from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from zerotune.drift import GateConfig, TrackingState, classify_mask
from zerotune.pipeline import PipelineConfig, causal_quality_gate


def square(x0: int, y0: int, size: int = 10) -> np.ndarray:
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[y0 : y0 + size, x0 : x0 + size] = 1
    return mask


def rect(x0: int, y0: int, width: int, height: int) -> np.ndarray:
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[y0 : y0 + height, x0 : x0 + width] = 1
    return mask


class DriftGateTests(unittest.TestCase):
    def test_coldstart_gate_is_strict(self):
        state = TrackingState.from_first_mask(square(20, 20))
        shifted = square(38, 20)
        stats = classify_mask(shifted, state, GateConfig(), frame_idx=1)
        self.assertEqual(stats["gate_mode"], "coldstart")
        self.assertEqual(stats["decision"], "red")

    def test_red_failure_does_not_update_history(self):
        state = TrackingState.from_first_mask(square(20, 20))
        config = GateConfig()
        before = state.stable_history_size()
        state.update_failure(np.zeros((64, 64), dtype=np.uint8), config)
        self.assertEqual(state.stable_history_size(), before)
        self.assertEqual(state.continuous_red_count, 1)

    def test_continuous_red_enters_lost_mode(self):
        state = TrackingState.from_first_mask(square(20, 20))
        config = GateConfig(max_continuous_red=2)
        empty = np.zeros((64, 64), dtype=np.uint8)
        state.update_failure(empty, config)
        state.update_failure(empty, config)
        state.update_failure(empty, config)
        self.assertTrue(state.lost_mode)

    def test_high_iou_adaptive_mask_is_trusted_despite_stale_center(self):
        state = TrackingState.from_first_mask(square(20, 20, size=12))
        config = GateConfig()
        state.area_history = [144, 144, 144]
        state.center_jump_history = [0.2, 0.2, 0.2]
        state.previous_mask = square(40, 20, size=12)
        current = square(40, 20, size=12)
        stats = classify_mask(current, state, config, frame_idx=20)
        self.assertEqual(stats["gate_mode"], "adaptive")
        self.assertEqual(stats["decision"], "green")
        self.assertTrue(stats["trusted_stable_override"])

    def test_area_collapse_triggers_red(self):
        state = TrackingState.from_first_mask(square(20, 20, size=20))
        config = GateConfig()
        state.area_history = [400, 400, 400]
        state.center_jump_history = [0.2, 0.2, 0.2]
        state.previous_mask = square(20, 20, size=20)
        collapsed = square(20, 20, size=14)
        stats = classify_mask(collapsed, state, config, frame_idx=20)
        self.assertEqual(stats["decision"], "red")
        self.assertIn("area_collapse", stats["gate_reason"])

    def test_red_sam2_reacquire_accepts_continuous_raw_mask(self):
        first = square(20, 20, size=20)
        collapsed = rect(20, 23, width=20, height=13)
        frames = np.zeros((64, 64, 2), dtype=np.float32)
        sam2_masks = np.stack([first, collapsed], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=False,
            red_sam2_reacquire=True,
            red_reacquire_prev_iou_min=0.65,
        )

        pred, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg)

        self.assertEqual(rows[1]["decision"], "red")
        self.assertEqual(rows[1]["accepted_source"], "sam2_red_reacquire")
        self.assertEqual(int(pred[:, :, 1].sum()), int(collapsed.sum()))

    def test_red_sam2_reacquire_can_be_disabled(self):
        first = square(20, 20, size=20)
        collapsed = rect(20, 23, width=20, height=13)
        frames = np.zeros((64, 64, 2), dtype=np.float32)
        sam2_masks = np.stack([first, collapsed], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=False,
            red_sam2_reacquire=False,
        )

        pred, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg)

        self.assertEqual(rows[1]["decision"], "red")
        self.assertEqual(rows[1]["accepted_source"], "last_stable")
        self.assertEqual(int(pred[:, :, 1].sum()), int(first.sum()))

    def test_thorax_sam2_empty_outputs_empty_mask(self):
        first = square(20, 20, size=20)
        empty = np.zeros_like(first)
        frames = np.zeros((64, 64, 2), dtype=np.float32)
        sam2_masks = np.stack([first, empty], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=False,
            thorax_empty_on_sam2_empty=True,
        )

        pred, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg, scanned_region="thorax")

        self.assertEqual(rows[1]["decision"], "red")
        self.assertEqual(rows[1]["accepted_source"], "thorax_sam2_empty")
        self.assertEqual(int(pred[:, :, 1].sum()), 0)

    def test_abdomen_sam2_empty_keeps_last_stable(self):
        first = square(20, 20, size=20)
        empty = np.zeros_like(first)
        frames = np.zeros((64, 64, 2), dtype=np.float32)
        sam2_masks = np.stack([first, empty], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=False,
            thorax_empty_on_sam2_empty=True,
        )

        pred, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg, scanned_region="abdomen")

        self.assertEqual(rows[1]["decision"], "red")
        self.assertEqual(rows[1]["accepted_source"], "last_stable")
        self.assertEqual(int(pred[:, :, 1].sum()), int(first.sum()))

    def test_thorax_reentry_after_empty_absence(self):
        first = square(20, 20, size=20)
        empty = np.zeros_like(first)
        returned = rect(21, 21, width=18, height=18)
        frames = np.zeros((64, 64, 3), dtype=np.float32)
        sam2_masks = np.stack([first, empty, returned], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=False,
            thorax_empty_on_sam2_empty=True,
            thorax_reentry_after_absence=True,
            reentry_seed_area_min=0.80,
        )

        pred, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg, scanned_region="thorax")

        self.assertEqual(rows[1]["accepted_source"], "thorax_sam2_empty")
        self.assertEqual(rows[2]["decision"], "red")
        self.assertEqual(rows[2]["accepted_source"], "thorax_reentry_sam2")
        self.assertEqual(int(pred[:, :, 2].sum()), int(returned.sum()))

    def test_conservative_red_outputs_raw_without_history_update(self):
        first = square(20, 20, size=20)
        shifted = square(38, 20, size=20)
        frames = np.zeros((64, 64, 2), dtype=np.float32)
        sam2_masks = np.stack([first, shifted], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=True,
            red_sam2_reacquire=False,
            raw_relocation_rescue=False,
            lost_raw_reacquire=False,
        )

        pred, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg, scanned_region="abdomen")

        self.assertEqual(rows[1]["decision"], "red")
        self.assertEqual(rows[1]["accepted_source"], "conservative_red_raw")
        self.assertFalse(rows[1]["catastrophic_failure"])
        self.assertFalse(rows[1]["correction_applied"])
        self.assertFalse(rows[1]["update_stable_stats"])
        self.assertEqual(int(pred[:, :, 1].sum()), int(shifted.sum()))

    def test_conservative_catastrophic_area_drop_allows_fallback_after_two_frames(self):
        first = square(20, 20, size=20)
        tiny1 = square(22, 22, size=6)
        tiny2 = square(48, 48, size=6)
        frames = np.zeros((64, 64, 3), dtype=np.float32)
        sam2_masks = np.stack([first, tiny1, tiny2], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=True,
            red_sam2_reacquire=False,
            raw_relocation_rescue=False,
            lost_raw_reacquire=False,
            catastrophic_area_min=0.20,
            catastrophic_iou_max=0.20,
            catastrophic_consecutive_frames=2,
        )

        pred, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg, scanned_region="abdomen")

        self.assertEqual(rows[1]["accepted_source"], "conservative_red_raw")
        self.assertFalse(rows[1]["catastrophic_failure"])
        self.assertTrue(rows[2]["catastrophic_failure"])
        self.assertTrue(rows[2]["correction_applied"])
        self.assertIn(rows[2]["accepted_source"], {"last_stable", "motion_fallback"})
        self.assertEqual(int(pred[:, :, 2].sum()), int(first.sum()))

    def test_conservative_single_center_jump_does_not_fallback(self):
        first = square(4, 4, size=12)
        shifted = square(48, 48, size=12)
        frames = np.zeros((64, 64, 2), dtype=np.float32)
        sam2_masks = np.stack([first, shifted], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=True,
            red_sam2_reacquire=False,
            raw_relocation_rescue=False,
            lost_raw_reacquire=False,
            catastrophic_center_min=20.0,
            catastrophic_iou_max=0.05,
            catastrophic_consecutive_frames=2,
        )

        pred, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg, scanned_region="abdomen")

        self.assertEqual(rows[1]["decision"], "red")
        self.assertEqual(rows[1]["accepted_source"], "conservative_red_raw")
        self.assertFalse(rows[1]["catastrophic_failure"])
        self.assertFalse(rows[1]["correction_applied"])
        self.assertEqual(int(pred[:, :, 1].sum()), int(shifted.sum()))

    def test_conservative_thorax_empty_requires_three_frames(self):
        first = square(20, 20, size=20)
        empty = np.zeros_like(first)
        frames = np.zeros((64, 64, 4), dtype=np.float32)
        sam2_masks = np.stack([first, empty, empty, empty], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=True,
            thorax_empty_on_sam2_empty=True,
            empty_consecutive_frames=1,
            conservative_thorax_empty_frames=3,
        )

        pred, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg, scanned_region="thorax")

        self.assertEqual(rows[1]["accepted_source"], "last_stable")
        self.assertEqual(rows[2]["accepted_source"], "last_stable")
        self.assertTrue(rows[3]["catastrophic_failure"])
        self.assertEqual(rows[3]["accepted_source"], "thorax_sam2_empty")
        self.assertEqual(int(pred[:, :, 3].sum()), 0)
    def test_run_causal_zerotune_accepts_2d_target(self):
        import zerotune.pipeline as pipeline
        from zerotune.pipeline import PipelineConfig, run_causal_zerotune

        frames = np.zeros((64, 64, 3), dtype=np.float32)
        target = square(20, 20, size=10)
        sam2_masks = np.stack([target, square(21, 20, size=10), square(22, 20, size=10)], axis=2)
        original_run_sam2 = pipeline.run_sam2_causal
        try:
            pipeline.run_sam2_causal = lambda **kwargs: sam2_masks
            pred, info = run_causal_zerotune(
                frames=frames,
                target=target,
                frame_rate=8.0,
                magnetic_field_strength=0.35,
                scanned_region="abdomen",
                config=PipelineConfig(sam2_root=Path("."), checkpoint=Path("checkpoint.pt"), motion_method="none"),
            )
        finally:
            pipeline.run_sam2_causal = original_run_sam2

        self.assertEqual(pred.shape, frames.shape)
        self.assertEqual(info["prediction_shape"], [64, 64, 3])
        self.assertEqual(int(pred[:, :, 0].sum()), int(target.sum()))
    def test_first_mask_from_target_accepts_2d_gc_target(self):
        from zerotune.pipeline import _first_mask_from_target

        target = np.zeros((64, 64), dtype=np.uint8)
        target[20:30, 25:35] = 1

        first_mask = _first_mask_from_target(target, (64, 64))

        self.assertEqual(first_mask.shape, (64, 64))
        self.assertEqual(first_mask.dtype, np.uint8)
        self.assertEqual(int(first_mask.sum()), 100)

    def test_first_mask_from_target_accepts_singleton_stack(self):
        from zerotune.pipeline import _first_mask_from_target

        target = np.zeros((64, 64, 1), dtype=np.uint8)
        target[20:30, 25:35, 0] = 1

        first_mask = _first_mask_from_target(target, (64, 64))

        self.assertEqual(first_mask.shape, (64, 64))
        self.assertEqual(first_mask.dtype, np.uint8)
        self.assertEqual(int(first_mask.sum()), 100)
    def test_raw_relocation_rescue_accepts_abdomen_partial_overlap(self):
        first = square(20, 20, size=20)
        almost_new_anchor = square(37, 20, size=20)
        relocated = square(38, 20, size=20)
        frames = np.zeros((64, 64, 3), dtype=np.float32)
        sam2_masks = np.stack([first, almost_new_anchor, relocated], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=False,
            raw_relocation_rescue=True,
            raw_relocation_thorax_min_red=999,
            nonthorax_short_red_raw_override=False,
        )

        pred, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg, scanned_region="abdomen")

        self.assertEqual(rows[2]["decision"], "red")
        self.assertEqual(rows[2]["accepted_source"], "raw_relocation_rescue")
        self.assertTrue(rows[2]["raw_relocation_eligible"])
        self.assertEqual(int(pred[:, :, 2].sum()), int(relocated.sum()))

    def test_nonthorax_short_red_raw_override_rejects_disagreeing_fallback(self):
        first = square(20, 20, size=20)
        shifted = square(38, 20, size=20)
        frames = np.zeros((64, 64, 2), dtype=np.float32)
        sam2_masks = np.stack([first, shifted], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=False,
            red_sam2_reacquire=False,
            raw_relocation_rescue=False,
            lost_raw_reacquire=False,
            nonthorax_short_red_raw_override=True,
            nonthorax_raw_override_max_continuous_red=3,
            nonthorax_raw_override_agreement_iou_max=0.10,
            nonthorax_raw_override_center_gap_min=16.0,
        )

        pred, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg, scanned_region="abdomen")

        self.assertEqual(rows[1]["decision"], "red")
        self.assertEqual(rows[1]["accepted_source"], "nonthorax_short_red_raw_override")
        self.assertTrue(rows[1]["nonthorax_raw_override_eligible"])
        self.assertEqual(int(pred[:, :, 1].sum()), int(shifted.sum()))

    def test_raw_relocation_rescue_is_disabled_for_thorax_by_default(self):
        first = square(20, 20, size=20)
        almost_new_anchor = square(37, 20, size=20)
        relocated = square(38, 20, size=20)
        frames = np.zeros((64, 64, 3), dtype=np.float32)
        sam2_masks = np.stack([first, almost_new_anchor, relocated], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=False,
            raw_relocation_rescue=True,
            raw_relocation_thorax_min_red=999,
        )

        pred, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg, scanned_region="thorax")

        self.assertEqual(rows[2]["decision"], "red")
        self.assertNotEqual(rows[2]["accepted_source"], "raw_relocation_rescue")
        self.assertEqual(int(pred[:, :, 2].sum()), int(first.sum()))

    def test_stable_update_admission_accepts_abdomen_reacquire(self):
        first = square(10, 10, size=40)
        shifted = square(23, 10, size=40)
        frames = np.zeros((64, 64, 2), dtype=np.float32)
        sam2_masks = np.stack([first, shifted], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=False,
            red_sam2_reacquire=True,
            red_reacquire_prev_iou_min=0.50,
            red_reacquire_center_max=20.0,
            collapse_area_min=1.10,
            stable_update_admission=True,
            admission_reacquire_seed_area_min=1.0,
            admission_reacquire_temporal_iou_min=0.50,
        )

        _, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg, scanned_region="abdomen")

        self.assertEqual(rows[1]["decision"], "red")
        self.assertEqual(rows[1]["accepted_source"], "sam2_red_reacquire")
        self.assertTrue(rows[1]["stable_update_admitted"])
        self.assertEqual(rows[1]["stable_update_reason"], "admit_red_reacquire")
        self.assertTrue(rows[1]["update_stable_stats"])

    def test_stable_update_admission_rejects_thorax_reacquire_by_default(self):
        first = square(10, 10, size=40)
        shifted = square(23, 10, size=40)
        frames = np.zeros((64, 64, 2), dtype=np.float32)
        sam2_masks = np.stack([first, shifted], axis=2)
        cfg = PipelineConfig(
            sam2_root=Path("."),
            checkpoint=Path("checkpoint.pt"),
            motion_method="none",
            conservative_correction=False,
            red_sam2_reacquire=True,
            red_reacquire_prev_iou_min=0.50,
            red_reacquire_center_max=20.0,
            collapse_area_min=1.10,
            stable_update_admission=True,
            admission_reacquire_seed_area_min=1.0,
            admission_reacquire_temporal_iou_min=0.50,
        )

        _, _, rows = causal_quality_gate(frames, sam2_masks, first, cfg, scanned_region="thorax")

        self.assertEqual(rows[1]["decision"], "red")
        self.assertEqual(rows[1]["accepted_source"], "sam2_red_reacquire")
        self.assertFalse(rows[1]["stable_update_admitted"])
        self.assertIn("region", rows[1]["stable_update_reason"])
        self.assertFalse(rows[1]["update_stable_stats"])


if __name__ == "__main__":
    unittest.main()






