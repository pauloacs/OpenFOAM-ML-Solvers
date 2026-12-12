import unittest

import numpy as np

from pressure_SM_pointwise_nn._3D.activity import velocity_activity_mask


class VelocityActivityTests(unittest.TestCase):
    def test_four_ring_buffer(self):
        raw = np.zeros((6, 3))
        raw[0, 0] = 1.
        owner = np.arange(5, dtype=np.int64)
        ratio, core, mask = velocity_activity_mask(raw, raw, np.ones(6), owner, owner + 1)
        np.testing.assert_allclose(ratio, [np.sqrt(6), 0, 0, 0, 0, 0])
        np.testing.assert_allclose(core, [1, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(mask, [1, .65, .65**2, .65**3, .65**4, 0])

    def test_zero_and_invalid_inputs(self):
        raw = np.zeros((2, 3))
        edges = (np.array([0]), np.array([1]))
        for values in velocity_activity_mask(raw, raw, np.ones(2), *edges):
            np.testing.assert_array_equal(values, [0, 0])
        with self.assertRaises(ValueError):
            velocity_activity_mask(raw, raw, np.ones(2), *edges, rings=-1)
        with self.assertRaises(ValueError):
            velocity_activity_mask(raw, raw, np.array([1., 0.]), *edges)


if __name__ == '__main__':
    unittest.main()
