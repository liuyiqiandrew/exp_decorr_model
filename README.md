# exp_decorr_model

`exp_decorr_model` is a small NumPy-only package for evaluating and sampling a
Gaussian posterior for a simplified BB cross-spectrum model. The repository is
centered on two pieces:

- `exp_decorr_model.model.CrossSpectrumPosterior` builds dust, synchrotron, and
  CMB model predictions and evaluates log-likelihood / log-posterior values.
- `exp_decorr_model.sampler.sample_ensemble` runs a lightweight ensemble
  stretch sampler over the eight fitted parameters.

The package is intentionally compact. There is no file I/O layer, plotting
stack, or dependency on a larger cosmology framework. You provide arrays,
templates, and an inverse covariance matrix; the code returns model evaluations
and MCMC samples.

More detail is available in [docs/usage.md](docs/usage.md).

## Installation

From the repository root:

```bash
python -m pip install -e .
```

The only runtime dependency declared by the package is `numpy`.

For local testing with `pytest`:

```bash
python -m pip install -e ".[test]"
```

## Quick Start

The example below mirrors the synthetic setup used in the unit tests. It builds
a posterior, seeds an emcee-style walker ensemble near a known solution, and
runs a short sampler chain.

```python
import numpy as np

from exp_decorr_model import (
    CrossSpectrumPosterior,
    ModelParameters,
    PosteriorInputs,
    sample_ensemble,
)

ell = np.array([30.0, 60.0, 90.0])
nu1 = np.array([27.0, 27.0, 93.0])
nu2 = np.array([27.0, 93.0, 93.0])
r_template = np.array([0.08, 0.05, 0.03])
lens_template = np.array([0.12, 0.09, 0.06])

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
    data_vector=np.zeros(ell.size * nu1.size),
    inv_cov=np.eye(ell.size * nu1.size),
)
template_posterior = CrossSpectrumPosterior(template_inputs)
data_vector = template_posterior.model_vector(truth)

posterior = CrossSpectrumPosterior(
    PosteriorInputs(
        ell=ell,
        nu1=nu1,
        nu2=nu2,
        r_template=r_template,
        lens_template=lens_template,
        data_vector=data_vector,
        inv_cov=5.0 * np.eye(data_vector.size),
    )
)

rng = np.random.default_rng(12)
perturbation = np.array([0.002, 0.03, 0.15, 0.08, 0.03, 0.06, 0.04, 0.05])
n_walkers = 2 * ModelParameters.dimension()
initial_walkers = [
    ModelParameters.from_array(truth.to_array() + rng.normal(scale=perturbation))
    for _ in range(n_walkers)
]

samples = sample_ensemble(
    posterior,
    initial_walkers,
    n_steps=20,
    seed=21,
)

print(samples.chain.shape)           # (16, 21, 8)
print(samples.acceptance_fraction)   # acceptance fraction per walker
```

## Core Concepts

### Model parameters

The sampler evolves an eight-parameter vector in the order:

```python
("r", "A_lens", "A_d", "A_s", "alpha_d", "alpha_s", "beta_d", "beta_s")
```

Use `ModelParameters` for named construction and `to_array()` /
`from_array()` when you need sampler-order vectors.

### Data layout

- `ell`, `r_template`, and `lens_template` must all have shape `(n_ell,)`.
- `nu1` and `nu2` must both have shape `(n_cross,)`.
- `data_vector` must have shape `(n_cross * n_ell,)`.
- `inv_cov` must have shape `(n_cross * n_ell, n_cross * n_ell)`.

`CrossSpectrumPosterior.model_matrix(params)` returns an array with shape
`(n_ell, n_cross)`. The flattened representation used by the likelihood and the
tests is:

```python
posterior.model_matrix(params).T.reshape(-1)
```

That is, the model is transposed to `(cross, ell)` before flattening. For the
`D_ell <-> C_ell` conversion, the implementation sets the factor to zero for
`ell < 2`, so both the monopole and dipole are removed.

### Sampler outputs

`sample_ensemble(...)` returns an `EnsembleSamples` object with:

- `chain`: shape `(n_walkers, n_steps + 1, 8)`
- `log_posterior`: shape `(n_walkers, n_steps + 1)`
- `accepted`: shape `(n_walkers, n_steps)`
- `acceptance_fraction`: per-walker mean of `accepted`

Initial walker positions can be provided either as:

- a list of `ModelParameters`
- a 2D array with shape `(n_walkers, 8)`

The sampler enforces the emcee-style stretch-move minimum of `2 * n_dim`
walkers. For the current eight-parameter model, this means at least 16 walkers.
Every initial walker must have a finite posterior value.

## Running Tests

From the repository root:

```bash
pytest
```

## Repository Layout

```text
exp_decorr_model/
├── exp_decorr_model/
│   ├── __init__.py
│   ├── model.py
│   └── sampler.py
├── tests/
│   ├── test_model.py
│   └── test_sampler.py
├── docs/
│   └── usage.md
├── pyproject.toml
└── README.md
```
