"""Unit tests for the posterior model."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose

from exp_decorr_model import (
    CrossSpectrumPosterior,
    ModelParameters,
    ParameterPrior,
    PosteriorInputs,
    cl_to_dl_factor,
    dl_to_cl_factor,
)


def build_test_posterior() -> tuple[CrossSpectrumPosterior, ModelParameters]:
    """Create a small synthetic posterior for unit tests."""

    ell = np.array([30.0, 60.0, 90.0], dtype=np.float64)
    nu1 = np.array([27.0, 27.0, 93.0], dtype=np.float64)
    nu2 = np.array([27.0, 93.0, 93.0], dtype=np.float64)
    r_template = np.array([0.08, 0.05, 0.03], dtype=np.float64)
    lens_template = np.array([0.12, 0.09, 0.06], dtype=np.float64)
    truth = ModelParameters(
        r=0.01,
        A_lens=0.7,
        A_d=2.8,
        beta_d=1.55,
        alpha_d=-0.25,
        A_s=1.2,
        alpha_s=-1.15,
        beta_s=-3.1,
    )

    template_inputs = PosteriorInputs(
        ell=ell,
        nu1=nu1,
        nu2=nu2,
        r_template=r_template,
        lens_template=lens_template,
        data_vector=np.zeros(ell.size * nu1.size, dtype=np.float64),
        inv_cov=np.eye(ell.size * nu1.size, dtype=np.float64),
    )
    template_posterior = CrossSpectrumPosterior(template_inputs)
    data_vector = template_posterior.model_vector(truth)

    posterior_inputs = PosteriorInputs(
        ell=ell,
        nu1=nu1,
        nu2=nu2,
        r_template=r_template,
        lens_template=lens_template,
        data_vector=data_vector,
        inv_cov=5.0 * np.eye(data_vector.size, dtype=np.float64),
    )
    return CrossSpectrumPosterior(posterior_inputs), truth


class ModelParametersTest(unittest.TestCase):
    """Tests for parameter-vector conversions."""

    def test_to_array_round_trip(self) -> None:
        """Parameters should round-trip through the sampler vector format."""

        params = ModelParameters(
            r=0.02,
            A_lens=0.5,
            A_d=3.2,
            beta_d=1.6,
            alpha_d=-0.2,
            A_s=0.9,
            alpha_s=-1.4,
            beta_s=-3.2,
        )
        assert_allclose(ModelParameters.from_array(params.to_array()).to_array(), params.to_array())


class CrossSpectrumPosteriorTest(unittest.TestCase):
    """Tests for the Gaussian posterior evaluator."""

    def test_dl_cl_conversion_zeroes_monopole_and_dipole(self) -> None:
        """The D_ell <-> C_ell factors should vanish for ell=0 and ell=1."""

        ell = np.array([0.0, 1.0, 2.0, 30.0], dtype=np.float64)
        dl2cl = dl_to_cl_factor(ell)
        cl2dl = cl_to_dl_factor(ell)

        assert_allclose(dl2cl[:2], 0.0)
        assert_allclose(cl2dl[:2], 0.0)
        assert_allclose(dl2cl[2:] * cl2dl[2:], np.ones(2))

    def test_truth_has_zero_residual(self) -> None:
        """Synthetic truth should exactly reproduce the input data vector."""

        posterior, truth = build_test_posterior()
        assert_allclose(posterior.model_vector(truth), posterior.inputs.data_vector)
        self.assertAlmostEqual(posterior.log_likelihood(truth), 0.0)

    def test_wrong_parameters_have_lower_likelihood(self) -> None:
        """Perturbing the truth should reduce the likelihood on exact data."""

        posterior, truth = build_test_posterior()
        shifted = replace(truth, A_d=truth.A_d + 0.8, beta_s=truth.beta_s + 0.2)
        self.assertLess(posterior.log_likelihood(shifted), posterior.log_likelihood(truth))

    def test_prior_rejects_out_of_bounds_parameters(self) -> None:
        """Parameters outside the box prior should have zero support."""

        posterior, truth = build_test_posterior()
        prior = ParameterPrior()
        invalid = replace(truth, beta_d=3.5)
        self.assertEqual(prior.logpdf(invalid), float(-np.inf))
        self.assertEqual(posterior.log_posterior(invalid), float(-np.inf))
