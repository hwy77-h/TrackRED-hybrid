import unittest

import numpy as np

from zerotune.motion_relocation import estimate_translation_phase, relocate_mask_by_phase, shift_mask


class MotionRelocationTests(unittest.TestCase):
    def test_shift_mask_zero_fills_without_wraparound(self):
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1:3, 1:3] = 1

        shifted = shift_mask(mask, dy=1, dx=2)

        expected = np.zeros((5, 5), dtype=np.uint8)
        expected[2:4, 3:5] = 1
        np.testing.assert_array_equal(shifted, expected)

    def test_phase_relocation_recovers_simple_translation(self):
        previous = np.zeros((32, 32), dtype=np.float32)
        previous[10:16, 11:17] = 1.0
        current = np.zeros_like(previous)
        current[13:19, 9:15] = 1.0
        mask = np.zeros_like(previous, dtype=np.uint8)
        mask[10:16, 11:17] = 1

        estimate = estimate_translation_phase(previous, current)
        relocated, estimate2 = relocate_mask_by_phase(previous, current, mask)

        self.assertEqual((estimate.dy, estimate.dx), (3, -2))
        self.assertEqual((estimate2.dy, estimate2.dx), (3, -2))
        expected = np.zeros_like(mask)
        expected[13:19, 9:15] = 1
        np.testing.assert_array_equal(relocated, expected)


if __name__ == "__main__":
    unittest.main()
