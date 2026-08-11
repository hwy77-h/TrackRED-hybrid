from __future__ import annotations

import unittest

import numpy as np

from zerotune.candidate_quality import CandidateContext, score_candidate


def square(x: int, y: int, size: int = 12, shape: tuple[int, int] = (64, 64)) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    mask[y : y + size, x : x + size] = 1
    return mask


class CandidateQualityTests(unittest.TestCase):
    def test_stable_candidate_scores_above_shifted_fragmented_candidate(self):
        stable = square(20, 20)
        bad = square(38, 20)
        bad[22:26, 22:26] = 1
        context = CandidateContext(
            last_output_mask=stable,
            last_admitted_mask=stable,
            seed_area=int(stable.sum()),
        )

        stable_score = score_candidate(stable, "medsam2", context)
        bad_score = score_candidate(bad, "sam2", context)

        self.assertGreater(stable_score.score, bad_score.score)
        self.assertGreater(stable_score.continuity_score, bad_score.continuity_score)
        self.assertGreater(stable_score.motion_score, bad_score.motion_score)
        self.assertIn("candidate_score", stable_score.as_dict())

    def test_empty_candidate_scores_zero(self):
        seed = square(20, 20)
        context = CandidateContext(seed, seed, int(seed.sum()))
        score = score_candidate(np.zeros_like(seed), "sam2", context)
        self.assertEqual(score.score, 0.0)
        self.assertEqual(score.component_score, 0.0)


if __name__ == "__main__":
    unittest.main()
