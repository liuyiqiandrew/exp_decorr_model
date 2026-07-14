"""Ensemble sampler using the Gibbs-style stretch move from the reference script."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import numpy.typing as npt

from .model import CrossSpectrumPosterior, ModelParameters

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


def _coerce_walkers(
    initial_walkers: Sequence[ModelParameters] | npt.ArrayLike,
) -> list[ModelParameters]:
    """Normalize user-provided walkers.

    Parameters
    ----------
    initial_walkers : sequence of ModelParameters or array_like
        Initial ensemble state.

    Returns
    -------
    list of ModelParameters
        Parsed walker list.
    """

    if isinstance(initial_walkers, np.ndarray):
        walker_array = np.asarray(initial_walkers, dtype=np.float64)
        if walker_array.ndim != 2:
            raise ValueError("initial_walkers must be a 2D array.")
        return [ModelParameters.from_array(row) for row in walker_array]

    walker_list = list(initial_walkers)
    if not walker_list:
        raise ValueError("At least one walker is required.")
    if all(isinstance(walker, ModelParameters) for walker in walker_list):
        return walker_list

    walker_array = np.asarray(walker_list, dtype=np.float64)
    if walker_array.ndim != 2:
        raise ValueError("initial_walkers must describe a 2D walker array.")
    return [ModelParameters.from_array(row) for row in walker_array]


def _draw_stretch_factor(
    rng: np.random.Generator,
    move_scale: float,
) -> float:
    """Draw the stretch factor used by the ensemble proposal.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator.
    move_scale : float
        Stretch scale `a`, where the support is `[1 / a, a]`.

    Returns
    -------
    float
        Stretch factor `z`.
    """

    if move_scale <= 1.0:
        raise ValueError("move_scale must be larger than 1.")
    lower = 1.0 / np.sqrt(move_scale)
    upper = np.sqrt(move_scale)
    return float(rng.uniform(lower, upper) ** 2)


def propose_stretch_move(
    current: ModelParameters,
    helper: ModelParameters,
    rng: np.random.Generator,
    move_scale: float = 2.0,
) -> tuple[ModelParameters, float]:
    """Propose a new point with the Gibbs-style stretch move.

    Parameters
    ----------
    current : ModelParameters
        Current walker position.
    helper : ModelParameters
        Helper walker used to define the stretch direction.
    rng : numpy.random.Generator
        Random number generator.
    move_scale : float, default=2.0
        Stretch scale `a`.

    Returns
    -------
    tuple of ModelParameters and float
        Proposed parameters and the Metropolis-Hastings log proposal ratio.
    """

    z = _draw_stretch_factor(rng, move_scale)
    proposal = helper + z * (current - helper)
    log_qratio = (ModelParameters.dimension() - 1) * np.log(z)
    return proposal, float(log_qratio)


@dataclass(frozen=True)
class EnsembleSamples:
    """Samples produced by the ensemble stretch sampler.

    Parameters
    ----------
    chain : ndarray
        Sample chain with shape `(n_walkers, n_steps + 1, n_dim)`.
    log_posterior : ndarray
        Posterior values with shape `(n_walkers, n_steps + 1)`.
    accepted : ndarray
        Boolean acceptance flags with shape `(n_walkers, n_steps)`.
    """

    chain: FloatArray
    log_posterior: FloatArray
    accepted: BoolArray

    @property
    def acceptance_fraction(self) -> FloatArray:
        """Return the acceptance fraction for each walker.

        Returns
        -------
        ndarray
            Per-walker acceptance fractions.
        """

        if self.accepted.shape[1] == 0:
            return np.zeros(self.accepted.shape[0], dtype=np.float64)
        return self.accepted.mean(axis=1)


def sample_ensemble(
    posterior: CrossSpectrumPosterior,
    initial_walkers: Sequence[ModelParameters] | npt.ArrayLike,
    n_steps: int,
    *,
    seed: int | None = None,
    move_scale: float = 2.0,
) -> EnsembleSamples:
    """Sample the posterior with the reference stretch-move ensemble update.

    Parameters
    ----------
    posterior : CrossSpectrumPosterior
        Posterior evaluator.
    initial_walkers : sequence of ModelParameters or array_like
        Initial walker positions. The emcee-style stretch move requires at
        least `2 * ModelParameters.dimension()` walkers.
    n_steps : int
        Number of ensemble updates to perform.
    seed : int, optional
        Random seed for reproducibility.
    move_scale : float, default=2.0
        Stretch scale `a`.

    Returns
    -------
    EnsembleSamples
        Full chain, log posterior values, and acceptance flags.
    """

    if n_steps < 0:
        raise ValueError("n_steps must be non-negative.")

    walkers = _coerce_walkers(initial_walkers)
    n_dim = ModelParameters.dimension()
    min_walkers = 2 * n_dim
    n_walkers = len(walkers)
    if n_walkers < min_walkers:
        raise ValueError(
            "The emcee-style stretch sampler requires at least "
            f"{min_walkers} walkers (2 * n_dim for n_dim={n_dim}); "
            f"got {n_walkers}."
        )

    rng = np.random.default_rng(seed)

    chain = np.zeros((n_walkers, n_steps + 1, n_dim), dtype=np.float64)
    log_posterior = np.zeros((n_walkers, n_steps + 1), dtype=np.float64)
    accepted = np.zeros((n_walkers, n_steps), dtype=bool)

    current_log_posterior = np.array(
        [posterior.log_posterior(walker) for walker in walkers],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(current_log_posterior)):
        raise ValueError("All initial walkers must have finite posterior values.")

    for walker_id, walker in enumerate(walkers):
        chain[walker_id, 0, :] = walker.to_array()
        log_posterior[walker_id, 0] = current_log_posterior[walker_id]

    for step_id in range(n_steps):
        for walker_id in range(n_walkers):
            helper_offset = int(rng.integers(1, n_walkers))
            helper_id = (walker_id + helper_offset) % n_walkers

            proposal, log_qratio = propose_stretch_move(
                walkers[walker_id],
                walkers[helper_id],
                rng,
                move_scale=move_scale,
            )
            proposal_log_posterior = posterior.log_posterior(proposal)

            if np.isfinite(proposal_log_posterior):
                log_acceptance = (
                    proposal_log_posterior
                    - current_log_posterior[walker_id]
                    + log_qratio
                )
                if np.log(rng.uniform()) < log_acceptance:
                    walkers[walker_id] = proposal
                    current_log_posterior[walker_id] = proposal_log_posterior
                    accepted[walker_id, step_id] = True

            chain[walker_id, step_id + 1, :] = walkers[walker_id].to_array()
            log_posterior[walker_id, step_id + 1] = current_log_posterior[walker_id]

    return EnsembleSamples(
        chain=chain,
        log_posterior=log_posterior,
        accepted=accepted,
    )
