"""Deterministic tests for signal generation, Doppler extraction and matching."""

import unittest
import numpy as np

from algorithm1 import extract_doppler
from algorithm2 import matching_loss, fuse_counts
from signal_model import zadoff_chu, pilot_signal, add_noise, theoretical_doppler


class AlgorithmTests(unittest.TestCase):
    def test_signal_and_extraction(self):
        pilot = zadoff_chu(2047)
        gains = np.array([1, np.exp(0.5j)])
        true_hz = np.array([-8000.0, 11000.0])
        clean = pilot_signal(true_hz, gains, pilot, 1e-5)
        received = add_noise(clean, gains, 30, np.random.default_rng(10))
        count, estimated = extract_doppler(received, pilot, 12, 0.005, sample_interval=1e-5)
        self.assertEqual(count, 2)
        np.testing.assert_allclose(estimated, true_hz, atol=2)

    def test_padding_missing_and_extra_measurements(self):
        predicted = np.array([[10., 20., 30.], [10., 20., 30.], [10., 20., 30.]])
        measured = [np.array([30., 10.]), np.array([99., 20., 30., 10.]), np.array([])]
        self.assertEqual(matching_loss(predicted, measured), 0)
        measured[0] = np.array([31., 10.])
        self.assertEqual(matching_loss(predicted, measured), 1)
        self.assertEqual(fuse_counts([2, 3, 2, 3]), 3)

    def test_per_user_noise_power(self):
        rng = np.random.default_rng(20)
        noise = add_noise(np.zeros(100000), np.array([1., 2.]), 10, rng)
        self.assertAlmostEqual(np.mean(np.abs(noise)**2), 0.25, delta=0.004)

    def test_doppler_sign_and_units(self):
        actual = theoretical_doppler(np.array([[10., 0., 0.]]),
                                     np.array([[3., 0., 0.]]),
                                     np.array([[0., 0., 0.]]), wavelength=0.5)
        np.testing.assert_allclose(actual, [[6.]])


if __name__ == '__main__':
    unittest.main()
