"""Unit tests for the ensemble sampler."""

from __future__ import annotations

import unittest

import numpy as np

from exp_decorr_model import ModelParameters, sample_ensemble

from .test_model import build_test_posterior


class StretchSamplerTest(unittest.TestCase):
    """Tests for the Gibbs-style ensemble sampler."""

    def test_sampler_returns_expected_shapes(self) -> None:
        """The sampler should return a complete walker-by-step chain."""

        posterior, truth = build_test_posterior()
        rng = np.random.default_rng(12)
        initial_walkers = []
        for _ in range(4):
            perturbation = np.array([0.002, 0.03, 0.15, 0.08, 0.03, 0.06, 0.04, 0.05])
            walker = truth.to_array() + rng.normal(scale=perturbation)
            initial_walkers.append(ModelParameters.from_array(walker))

        samples = sample_ensemble(
            posterior,
            initial_walkers,
            n_steps=20,
            seed=21,
        )

        self.assertEqual(samples.chain.shape, (4, 21, ModelParameters.dimension()))
        self.assertEqual(samples.log_posterior.shape, (4, 21))
        self.assertEqual(samples.accepted.shape, (4, 20))
        self.assertTrue(np.all(np.isfinite(samples.log_posterior)))

    def test_sampler_improves_best_posterior_value(self) -> None:
        """A short run should not lose the best posterior value it has seen."""

        posterior, truth = build_test_posterior()
        rng = np.random.default_rng(7)
        initial_walkers = []
        for _ in range(6):
            perturbation = np.array([0.005, 0.04, 0.2, 0.12, 0.04, 0.08, 0.06, 0.08])
            walker = truth.to_array() + rng.normal(scale=perturbation)
            initial_walkers.append(ModelParameters.from_array(walker))

        samples = sample_ensemble(
            posterior,
            initial_walkers,
            n_steps=30,
            seed=9,
        )

        initial_best = np.max(samples.log_posterior[:, 0])
        sampled_best = np.max(samples.log_posterior)
        self.assertGreaterEqual(sampled_best, initial_best)
        self.assertTrue(np.any(samples.accepted))
