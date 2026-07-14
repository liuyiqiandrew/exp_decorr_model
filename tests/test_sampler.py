"""Unit tests for the ensemble sampler."""

from __future__ import annotations

import unittest

import numpy as np

from exp_decorr_model import ModelParameters, sample_ensemble

from .test_model import build_test_posterior


def build_initial_walkers(
    truth: ModelParameters,
    *,
    n_walkers: int,
    seed: int,
    perturbation: np.ndarray,
) -> list[ModelParameters]:
    """Build walkers near a known posterior mode for sampler tests."""

    rng = np.random.default_rng(seed)
    return [
        ModelParameters.from_array(truth.to_array() + rng.normal(scale=perturbation))
        for _ in range(n_walkers)
    ]


class StretchSamplerTest(unittest.TestCase):
    """Tests for the Gibbs-style ensemble sampler."""

    def test_sampler_returns_expected_shapes(self) -> None:
        """The sampler should return a complete walker-by-step chain."""

        posterior, truth = build_test_posterior()
        n_walkers = 2 * ModelParameters.dimension()
        perturbation = np.array([0.002, 0.03, 0.15, 0.08, 0.03, 0.06, 0.04, 0.05])
        initial_walkers = build_initial_walkers(
            truth,
            n_walkers=n_walkers,
            seed=12,
            perturbation=perturbation,
        )

        samples = sample_ensemble(
            posterior,
            initial_walkers,
            n_steps=20,
            seed=21,
        )

        self.assertEqual(
            samples.chain.shape,
            (n_walkers, 21, ModelParameters.dimension()),
        )
        self.assertEqual(samples.log_posterior.shape, (n_walkers, 21))
        self.assertEqual(samples.accepted.shape, (n_walkers, 20))
        self.assertTrue(np.all(np.isfinite(samples.log_posterior)))

    def test_sampler_rejects_too_few_walkers(self) -> None:
        """The stretch sampler should enforce the emcee-style walker minimum."""

        posterior, truth = build_test_posterior()
        n_walkers = 2 * ModelParameters.dimension() - 1
        perturbation = np.array([0.002, 0.03, 0.15, 0.08, 0.03, 0.06, 0.04, 0.05])
        initial_walkers = build_initial_walkers(
            truth,
            n_walkers=n_walkers,
            seed=12,
            perturbation=perturbation,
        )

        with self.assertRaisesRegex(ValueError, "requires at least 16 walkers"):
            sample_ensemble(
                posterior,
                initial_walkers,
                n_steps=20,
                seed=21,
            )

    def test_sampler_improves_best_posterior_value(self) -> None:
        """A short run should not lose the best posterior value it has seen."""

        posterior, truth = build_test_posterior()
        perturbation = np.array([0.005, 0.04, 0.2, 0.12, 0.04, 0.08, 0.06, 0.08])
        initial_walkers = build_initial_walkers(
            truth,
            n_walkers=2 * ModelParameters.dimension(),
            seed=7,
            perturbation=perturbation,
        )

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
