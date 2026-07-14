# Usage Guide

This page expands on the quickstart in the repository
[README.md](../README.md). It focuses on the model parameterization, array
shapes, and the expected sampler workflow.

## Model Summary

`CrossSpectrumPosterior` evaluates a Gaussian posterior for a fixed set of BB
cross-spectra. For each multipole bin and frequency pair, the model combines:

- a dust component with amplitude `A_d`, multipole slope `alpha_d`, and
  modified-blackbody frequency scaling `beta_d`
- a synchrotron component with amplitude `A_s`, multipole slope `alpha_s`, and
  power-law frequency scaling `beta_s`
- a CMB component built from a primordial template scaled by `r` and a lensing
  template scaled by `A_lens`

Internally, the dust and synchrotron amplitudes are defined in `D_ell` at
`ell = 80` and converted to `C_ell` with `2 pi / (ell (ell + 1))` for
`ell >= 2`. The conversion is forced to zero for `ell = 0` and `ell = 1` so
the monopole and dipole do not contribute.

The current implementation is intentionally minimal: it exposes the eight
parameters listed below and leaves any additional physics or decorrelation
extensions to downstream development.

## Parameter Reference

The sampler vector order is:

```python
("r", "A_lens", "A_d", "A_s", "alpha_d", "alpha_s", "beta_d", "beta_s")
```

The default parameter values and box-prior bounds are:

| Parameter | Meaning | Default | Prior bounds |
| --- | --- | ---: | --- |
| `r` | Primordial BB template amplitude | `0.0` | `[-0.1, 0.1]` |
| `A_lens` | Lensing BB template amplitude | `0.1` | `[0.0, 2.0]` |
| `A_d` | Dust `D_ell` amplitude at `ell=80` | `3.0` | `[-5.0, 10.0]` |
| `A_s` | Synchrotron `D_ell` amplitude at `ell=80` | `1.5` | `[-5.0, 5.0]` |
| `alpha_d` | Dust multipole slope | `-0.15` | `[-2.0, 1.0]` |
| `alpha_s` | Synchrotron multipole slope | `-1.0` | `[-3.0, 0.0]` |
| `beta_d` | Dust frequency spectral index | `1.6` | `[0.5, 2.5]` |
| `beta_s` | Synchrotron frequency spectral index | `-3.0` | `[-4.0, -2.0]` |

`ModelParameters` is the main user-facing container. When working with sampler
state directly:

- `params.to_array()` returns a NumPy vector in the sampler order above
- `ModelParameters.from_array(values)` reconstructs the named parameter object

## Building `PosteriorInputs`

`PosteriorInputs` is a validated dataclass that packages the fixed inputs needed
for a posterior evaluation.

Expected shapes:

- `ell`: `(n_ell,)`
- `nu1`: `(n_cross,)`
- `nu2`: `(n_cross,)`
- `r_template`: `(n_ell,)`
- `lens_template`: `(n_ell,)`
- `data_vector`: `(n_cross * n_ell,)`
- `inv_cov`: `(n_cross * n_ell, n_cross * n_ell)`

Optional scalar settings:

- `nu0_d=280.0`: dust pivot frequency in GHz
- `nu0_s=27.0`: synchrotron pivot frequency in GHz
- `temp_d=19.6`: dust temperature in kelvin

Validation performed in `PosteriorInputs.__post_init__`:

- all array inputs are coerced to `float64`
- empty arrays are rejected
- `nu1` and `nu2` must match in shape
- `ell`, `r_template`, and `lens_template` must match in shape
- `data_vector` and `inv_cov` must be consistent with `n_cross * n_ell`

## Model Evaluation

`CrossSpectrumPosterior` provides a few helpful entry points:

- `model_matrix(params)`: returns the model on the `(ell, cross)` grid with
  shape `(n_ell, n_cross)`
- `model_vector(params)`: returns the flattened model used by the likelihood
- `log_likelihood(params)`: evaluates the Gaussian log likelihood
- `log_prior(params)`: evaluates the box prior
- `log_posterior(params)`: returns `log_prior + log_likelihood`

Flattening convention:

```python
model_vector = posterior.model_matrix(params).T.reshape(-1)
```

The transpose matters. The implementation flattens in cross-spectrum-major
order, not ell-major order.

## Sampling Workflow

The ensemble sampler lives in `exp_decorr_model.sampler` and uses a
Gibbs-style stretch proposal:

1. Build a `CrossSpectrumPosterior`.
2. Prepare at least `2 * ModelParameters.dimension()` initial walkers near the
   support of the posterior.
3. Call `sample_ensemble(posterior, initial_walkers, n_steps, seed=..., move_scale=...)`.
4. Inspect the returned `EnsembleSamples`.

Key behaviors:

- `initial_walkers` may be a `list[ModelParameters]` or a 2D array with shape
  `(n_walkers, 8)`
- `n_walkers` must be at least `2 * n_dim`; for the current eight-parameter
  model, the minimum is 16 walkers
- `n_steps` must be non-negative
- `move_scale` must be larger than `1.0`
- every initial walker must have finite posterior support

Returned arrays:

- `chain`: `(n_walkers, n_steps + 1, 8)`
- `log_posterior`: `(n_walkers, n_steps + 1)`
- `accepted`: `(n_walkers, n_steps)`

`EnsembleSamples.acceptance_fraction` is a convenience property that computes
the mean acceptance rate per walker.

## Testing

The repository includes unit tests for:

- parameter round-tripping and prior behavior in `tests/test_model.py`
- sampler output shapes and basic posterior improvement behavior in
  `tests/test_sampler.py`

Run them from the repository root with:

```bash
pytest
```

## Extension Notes

If you want to grow the model, the main places to touch are:

- `exp_decorr_model/model.py`: add parameters, priors, or new spectral terms
- `exp_decorr_model/sampler.py`: adjust proposal behavior or add diagnostics
- `tests/`: lock in new behavior with shape and regression coverage

If you later introduce an explicit decorrelation parameter or additional sky
components, start by updating `ModelParameters`, `DEFAULT_PARAMETER_BOUNDS`,
and `CrossSpectrumPosterior.model_matrix()` together so the parameter vector,
prior, and likelihood stay aligned.
