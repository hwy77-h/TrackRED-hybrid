from __future__ import annotations

import unittest

import numpy as np

from zerotune.drift import GenericGateConfig, classify_generic_mask, normalized_center_jump
from zerotune.medsam2_safety import HybridSafetyLayer, MedSAM2SafePredictorAdapter, SafetyConfig, _inference_context


def square(x: int, y: int, size: int = 12, shape: tuple[int, int] = (64, 64)) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    mask[y : y + size, x : x + size] = 1
    return mask


class GenericGateTests(unittest.TestCase):
    def test_normalized_motion_is_resolution_independent(self):
        small_a, small_b = square(10, 10), square(14, 10)
        large_a = np.repeat(np.repeat(small_a, 2, axis=0), 2, axis=1)
        large_b = np.repeat(np.repeat(small_b, 2, axis=0), 2, axis=1)
        self.assertAlmostEqual(
            normalized_center_jump(small_b, small_a),
            normalized_center_jump(large_b, large_a),
            places=6,
        )

    def test_empty_mask_is_red(self):
        seed = square(20, 20)
        stats = classify_generic_mask(np.zeros_like(seed), seed, seed, int(seed.sum()), GenericGateConfig())
        self.assertEqual(stats["decision"], "red")
        self.assertIn("empty_or_tiny_area", stats["reason_codes"])

    def test_stable_mask_is_green_and_written(self):
        seed = square(20, 20)
        layer = HybridSafetyLayer()
        layer.reset(seed)
        decision = layer.process(1, square(21, 20))
        self.assertEqual(decision.gate_state, "green")
        self.assertTrue(decision.memory_written)
        self.assertEqual(decision.selected_source, "medsam2")

    def test_yellow_is_not_written(self):
        seed = square(20, 20)
        config = GenericGateConfig(
            yellow_center_jump_max=0.01,
            red_center_jump_max=0.20,
            yellow_iou_min=0.20,
            red_iou_max=0.05,
        )
        layer = HybridSafetyLayer(SafetyConfig(gate=config))
        layer.reset(seed)
        decision = layer.process(1, square(23, 20))
        self.assertEqual(decision.gate_state, "yellow")
        self.assertFalse(decision.memory_written)

    def test_red_uses_assistant_without_admitting_memory(self):
        seed = square(20, 20)
        layer = HybridSafetyLayer()
        layer.reset(seed)
        decision = layer.process(1, square(48, 48, 6), assistant_mask=square(21, 20))
        self.assertEqual(decision.gate_state, "red")
        self.assertEqual(decision.selected_source, "sam2")
        self.assertTrue(decision.fallback_used)
        self.assertFalse(decision.memory_written)

    def test_slow_anchor_drift_is_yellow_even_when_adjacent_frame_is_stable(self):
        seed = square(8, 20)
        last_output = square(19, 20)
        current = square(20, 20)
        config = GenericGateConfig(
            yellow_iou_min=0.20,
            yellow_center_jump_max=0.20,
            yellow_anchor_iou_min=0.30,
            yellow_anchor_center_jump_max=0.10,
        )
        stats = classify_generic_mask(
            current,
            last_output,
            last_output,
            int(seed.sum()),
            config,
            anchor_mask=seed,
        )
        self.assertEqual(stats["decision"], "yellow")
        self.assertIn("anchor_drift", stats["reason_codes"])
        self.assertGreater(stats["prev_iou"], config.yellow_iou_min)

    def test_safety_layer_reports_seed_area_drift_features(self):
        seed = square(20, 20)
        layer = HybridSafetyLayer()
        layer.reset(seed)
        decision = layer.process(1, square(21, 20))
        self.assertIn("seed_area_ratio", decision.features)
        self.assertIn("anchor_iou", decision.features)
        self.assertIn("anchor_center_jump_normalized", decision.features)

    def test_safety_layer_reports_relocated_runtime_features(self):
        seed = square(20, 20)
        layer = HybridSafetyLayer()
        layer.reset(seed)
        decision = layer.process(1, square(21, 20), relocated_mask=square(20, 20))
        self.assertIn("relocated_vs_medsam2_iou", decision.features)
        self.assertIn("relocated_vs_last_admitted_iou", decision.features)
        self.assertIn("relocated_area_ratio", decision.features)
        self.assertGreater(decision.features["relocated_vs_last_admitted_iou"], 0.99)

    def test_assistant_disagreement_can_make_stable_motion_yellow(self):
        seed = square(20, 20)
        primary = square(21, 20)
        assistant = square(25, 20)
        config = GenericGateConfig(yellow_assistant_iou_min=0.75)
        stats = classify_generic_mask(
            primary,
            seed,
            seed,
            int(seed.sum()),
            config,
            assistant_mask=assistant,
            anchor_mask=seed,
        )
        self.assertEqual(stats["decision"], "yellow")
        self.assertIn("assistant_disagreement", stats["reason_codes"])

    def test_yellow_recovery_is_opt_in(self):
        seed = square(20, 20)
        primary = square(21, 20)
        assistant = square(20, 20)
        config = GenericGateConfig(yellow_assistant_iou_min=0.95)
        layer = HybridSafetyLayer(SafetyConfig(gate=config))
        layer.reset(seed)
        decision = layer.process(1, primary, assistant_mask=assistant)
        self.assertEqual(decision.gate_state, "yellow")
        self.assertEqual(decision.selected_source, "medsam2")
        self.assertFalse(decision.fallback_used)
        self.assertFalse(decision.memory_written)

    def test_yellow_recovery_can_select_assistant_candidate(self):
        seed = square(20, 20)
        primary = square(25, 20)
        assistant = square(20, 20)
        config = GenericGateConfig(yellow_assistant_iou_min=0.95)
        layer = HybridSafetyLayer(SafetyConfig(gate=config, recover_yellow=True))
        layer.reset(seed)
        decision = layer.process(1, primary, assistant_mask=assistant)
        self.assertEqual(decision.gate_state, "yellow")
        self.assertEqual(decision.selected_source, "sam2")
        self.assertTrue(decision.fallback_used)
        self.assertFalse(decision.memory_written)
        self.assertTrue(decision.features["yellow_recovery"])

    def test_recovery_is_deterministic(self):
        seed = square(20, 20)
        outputs = []
        for _ in range(2):
            layer = HybridSafetyLayer()
            layer.reset(seed)
            outputs.append(layer.process(1, square(48, 48, 6), square(21, 20)).selected_source)
        self.assertEqual(outputs, ["sam2", "sam2"])

    def test_incompatible_predictor_fails_loudly(self):
        with self.assertRaisesRegex(RuntimeError, "incompatible MedSAM2 predictor"):
            MedSAM2SafePredictorAdapter(object())


    def test_private_inference_uses_torch_inference_mode(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        with torch.enable_grad():
            with _inference_context():
                self.assertTrue(torch.is_inference_mode_enabled())

    def test_adapter_rejected_frame_is_not_added_to_memory(self):
        seed = square(20, 20)
        predictions = {1: np.zeros_like(seed), 2: square(21, 20)}

        class FakePredictor:
            def propagate_in_video_preflight(self, state):
                return None

            def _get_obj_num(self, state):
                return 1

            def _run_single_frame_inference(self, **kwargs):
                mask = predictions[kwargs["frame_idx"]][None, None].astype(np.float32)
                return {"pred_masks": mask}, mask

            def _add_output_per_object(self, state, frame_idx, output, key):
                state.setdefault("per_object_writes", []).append(frame_idx)

            def _get_orig_video_res_output(self, state, masks):
                return masks, masks

        state = {
            "num_frames": 3,
            "obj_ids": [1],
            "output_dict": {
                "cond_frame_outputs": {0: {"pred_masks": seed[None, None].astype(np.float32)}},
                "non_cond_frame_outputs": {},
            },
            "consolidated_frame_inds": {"cond_frame_outputs": {0}, "non_cond_frame_outputs": set()},
            "frames_already_tracked": {},
        }
        outputs = list(MedSAM2SafePredictorAdapter(FakePredictor()).propagate(state))
        self.assertEqual(outputs[1].decision.gate_state, "red")
        self.assertNotIn(1, state["output_dict"]["non_cond_frame_outputs"])
        self.assertIn(2, state["output_dict"]["non_cond_frame_outputs"])
        self.assertEqual(state["per_object_writes"], [2])

    def test_future_prediction_cannot_change_prior_decision(self):
        seed = square(20, 20)

        def first_decision(future_mask):
            layer = HybridSafetyLayer()
            layer.reset(seed)
            prior = layer.process(1, square(21, 20))
            layer.process(2, future_mask)
            return prior

        normal = first_decision(square(22, 20))
        corrupted = first_decision(np.zeros_like(seed))
        self.assertEqual(normal.gate_state, corrupted.gate_state)
        self.assertTrue(np.array_equal(normal.output_mask, corrupted.output_mask))


if __name__ == "__main__":
    unittest.main()


