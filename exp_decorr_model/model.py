"""Posterior model for a simple dust, synchrotron, and CMB cross-spectrum fit."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import ClassVar, Mapping

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

MODEL_PARAMETER_ORDER = (
    "r",
    "A_lens",
    "A_d",
    "A_s",
    "alpha_d",
    "alpha_s",
    "beta_d",
    "beta_s",
)

DEFAULT_PARAMETER_BOUNDS = {
    "r": (-0.1, 0.1),
    "A_lens": (0.0, 2.0),
    "A_d": (-5.0, 10.0),
    "A_s": (-5.0, 5.0),
    "alpha_d": (-2.0, 1.0),
    "alpha_s": (-3.0, 0.0),
    "beta_d": (0.5, 2.5),
    "beta_s": (-4.0, -2.0),
}


def _to_float_array(values: npt.ArrayLike, *, name: str) -> FloatArray:
    """Convert an input array to `float64`.

    Parameters
    ----------
    values : array_like
        Input data to convert.
    name : str
        Name used in error messages.

    Returns
    -------
    ndarray
        `float64` NumPy array.
    """

    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return array


def planck_law(temperature: float, frequency_ghz: npt.ArrayLike) -> FloatArray:
    """Evaluate the Planck factor in Rayleigh-Jeans units.

    Parameters
    ----------
    temperature : float
        Dust temperature in kelvin.
    frequency_ghz : array_like
        Observing frequency in GHz.

    Returns
    -------
    ndarray
        Planck factor evaluated at each frequency.
    """

    frequency = np.asarray(frequency_ghz, dtype=np.float64)
    exponent = 6.62607015e-34 * frequency * 1e9 / 1.380649e-23 / temperature
    return frequency / (np.exp(exponent) - 1.0)


def trj_to_tcmb(frequency_ghz: npt.ArrayLike) -> FloatArray:
    """Convert thermodynamic Rayleigh-Jeans units to CMB temperature units.

    Parameters
    ----------
    frequency_ghz : array_like
        Observing frequency in GHz.

    Returns
    -------
    ndarray
        Multiplicative conversion factor.
    """

    frequency = np.asarray(frequency_ghz, dtype=np.float64)
    x = 6.62607015e-34 * frequency * 1e9 / 2.725 / 1.380649e-23
    return (np.exp(x) - 1.0) ** 2 / x**2 / np.exp(x)


def tcmb_to_trj(frequency_ghz: npt.ArrayLike) -> FloatArray:
    """Convert CMB temperature units to thermodynamic Rayleigh-Jeans units.

    Parameters
    ----------
    frequency_ghz : array_like
        Observing frequency in GHz.

    Returns
    -------
    ndarray
        Multiplicative conversion factor.
    """

    frequency = np.asarray(frequency_ghz, dtype=np.float64)
    x = 6.62607015e-34 * frequency * 1e9 / 2.725 / 1.380649e-23
    return x**2 * np.exp(x) / (np.exp(x) - 1.0) ** 2


def power_law(
    x: npt.ArrayLike,
    x0: float,
    amplitude: float,
    slope: float,
) -> FloatArray:
    """Evaluate a simple power law.

    Parameters
    ----------
    x : array_like
        Coordinates where the power law is evaluated.
    x0 : float
        Pivot scale.
    amplitude : float
        Amplitude at the pivot.
    slope : float
        Power-law slope.

    Returns
    -------
    ndarray
        Power-law values.
    """

    x_array = np.asarray(x, dtype=np.float64)
    return amplitude * (x_array / x0) ** slope


def dl_to_cl_factor(ell: npt.ArrayLike) -> FloatArray:
    """Return the factor converting ``D_ell`` to ``C_ell``.

    The factor is set to zero for ``ell < 2`` so that the monopole and dipole
    do not contribute.
    """

    ell_array = np.asarray(ell, dtype=np.float64)
    factor = np.zeros_like(ell_array, dtype=np.float64)
    valid = ell_array > 1.0
    factor[valid] = 2.0 * np.pi / ell_array[valid] / (ell_array[valid] + 1.0)
    return factor


def cl_to_dl_factor(ell: npt.ArrayLike) -> FloatArray:
    """Return the factor converting ``C_ell`` to ``D_ell``.

    The factor is set to zero for ``ell < 2`` so that the monopole and dipole
    do not contribute.
    """

    ell_array = np.asarray(ell, dtype=np.float64)
    factor = np.zeros_like(ell_array, dtype=np.float64)
    valid = ell_array > 1.0
    factor[valid] = ell_array[valid] * (ell_array[valid] + 1.0) / (2.0 * np.pi)
    return factor


def sed_power_law(
    frequency_ghz: npt.ArrayLike,
    pivot_frequency_ghz: float,
    beta: float,
) -> FloatArray:
    """Evaluate the synchrotron frequency scaling in CMB units.

    Parameters
    ----------
    frequency_ghz : array_like
        Observing frequency in GHz.
    pivot_frequency_ghz : float
        Reference frequency in GHz.
    beta : float
        Synchrotron spectral index.

    Returns
    -------
    ndarray
        Frequency scaling in thermodynamic CMB units.
    """

    unit_conversion = tcmb_to_trj(pivot_frequency_ghz) * trj_to_tcmb(frequency_ghz)
    return unit_conversion * power_law(frequency_ghz, pivot_frequency_ghz, 1.0, beta)


def sed_modified_blackbody(
    frequency_ghz: npt.ArrayLike,
    pivot_frequency_ghz: float,
    beta: float,
    temperature: float,
) -> FloatArray:
    """Evaluate the dust modified blackbody scaling in CMB units.

    Parameters
    ----------
    frequency_ghz : array_like
        Observing frequency in GHz.
    pivot_frequency_ghz : float
        Reference frequency in GHz.
    beta : float
        Dust spectral index.
    temperature : float
        Dust temperature in kelvin.

    Returns
    -------
    ndarray
        Frequency scaling in thermodynamic CMB units.
    """

    frequency = np.asarray(frequency_ghz, dtype=np.float64)
    unit_conversion = tcmb_to_trj(pivot_frequency_ghz) * trj_to_tcmb(frequency)
    mbb = power_law(frequency, pivot_frequency_ghz, 1.0, beta)
    mbb *= planck_law(temperature, frequency) / planck_law(
        temperature,
        pivot_frequency_ghz,
    )
    return unit_conversion * mbb


@dataclass(frozen=True)
class ModelParameters:
    """Model parameters for the simple eight-parameter posterior.

    Parameters
    ----------
    r : float, default=0.004
        Tensor-to-scalar ratio multiplying the primordial template.
    A_lens : float, default=0.1
        Lensing BB template amplitude.
    A_d : float, default=3.0
        Dust BB amplitude at `ell=80`.
    beta_d : float, default=1.6
        Dust frequency spectral index.
    alpha_d : float, default=-0.15
        Dust multipole spectral index.
    A_s : float, default=1.5
        Synchrotron BB amplitude at `ell=80`.
    alpha_s : float, default=-1.0
        Synchrotron multipole spectral index.
    beta_s : float, default=-3.0
        Synchrotron frequency spectral index.
    """

    r: float = 0.00
    A_lens: float = 0.1
    A_d: float = 3.0
    beta_d: float = 1.6
    alpha_d: float = -0.15
    A_s: float = 1.5
    alpha_s: float = -1.0
    beta_s: float = -3.0

    VECTOR_ORDER: ClassVar[tuple[str, ...]] = MODEL_PARAMETER_ORDER

    def __add__(self, other: "ModelParameters") -> "ModelParameters":
        """Add two parameter objects field-by-field."""

        if not isinstance(other, ModelParameters):
            raise TypeError(f"Cannot add {type(other)!r} to {type(self)!r}.")
        return type(self)(
            **{field_.name: getattr(self, field_.name) + getattr(other, field_.name) for field_ in fields(self)}
        )

    def __sub__(self, other: "ModelParameters") -> "ModelParameters":
        """Subtract two parameter objects field-by-field."""

        if not isinstance(other, ModelParameters):
            raise TypeError(f"Cannot subtract {type(other)!r} from {type(self)!r}.")
        return type(self)(
            **{field_.name: getattr(self, field_.name) - getattr(other, field_.name) for field_ in fields(self)}
        )

    def __mul__(self, scalar: float) -> "ModelParameters":
        """Scale every parameter by a scalar."""

        if not isinstance(scalar, (int, float)):
            raise TypeError("ModelParameters can only be multiplied by a scalar.")
        return type(self)(
            **{field_.name: getattr(self, field_.name) * float(scalar) for field_ in fields(self)}
        )

    def __rmul__(self, scalar: float) -> "ModelParameters":
        """Scale every parameter by a scalar."""

        return self.__mul__(scalar)

    def to_array(self) -> FloatArray:
        """Return parameters in the sampler vector order.

        Returns
        -------
        ndarray
            Parameter vector with shape `(8,)`.
        """

        return np.array([getattr(self, name) for name in self.VECTOR_ORDER], dtype=np.float64)

    @classmethod
    def from_array(cls, values: npt.ArrayLike) -> "ModelParameters":
        """Build parameters from a vector in the sampler order.

        Parameters
        ----------
        values : array_like
            Parameter vector with shape `(8,)`.

        Returns
        -------
        ModelParameters
            Parsed parameter object.
        """

        array = np.asarray(values, dtype=np.float64)
        if array.shape != (cls.dimension(),):
            raise ValueError(
                "Expected a parameter vector with shape "
                f"({cls.dimension()},), got {array.shape}."
            )
        return cls(
            r=float(array[0]),
            A_lens=float(array[1]),
            A_d=float(array[2]),
            A_s=float(array[3]),
            alpha_d=float(array[4]),
            alpha_s=float(array[5]),
            beta_d=float(array[6]),
            beta_s=float(array[7]),
        )

    @classmethod
    def dimension(cls) -> int:
        """Return the number of fitted parameters."""

        return len(cls.VECTOR_ORDER)


@dataclass(frozen=True)
class ParameterPrior:
    """Uniform box prior over the model parameters.

    Parameters
    ----------
    bounds : mapping of str to tuple of float, optional
        Lower and upper bounds for each fitted parameter.
    """

    bounds: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_PARAMETER_BOUNDS)
    )

    def __post_init__(self) -> None:
        """Validate that the prior defines every fitted parameter."""

        missing = [name for name in MODEL_PARAMETER_ORDER if name not in self.bounds]
        if missing:
            raise ValueError(f"Missing prior bounds for parameters: {missing}.")

    def logpdf(self, params: ModelParameters) -> float:
        """Evaluate the log prior.

        Parameters
        ----------
        params : ModelParameters
            Parameters to evaluate.

        Returns
        -------
        float
            `0.0` if all parameters are inside the box prior and `-inf`
            otherwise.
        """

        for name in MODEL_PARAMETER_ORDER:
            lower, upper = self.bounds[name]
            value = getattr(params, name)
            if value < lower or value > upper:
                return float(-np.inf)
        return 0.0


@dataclass(frozen=True)
class PosteriorInputs:
    """Inputs needed to evaluate the Gaussian posterior.

    Parameters
    ----------
    ell : array_like
        Multipole centers with shape `(n_ell,)`.
    nu1 : array_like
        First frequency for each cross-spectrum, shape `(n_cross,)`.
    nu2 : array_like
        Second frequency for each cross-spectrum, shape `(n_cross,)`.
    r_template : array_like
        Primordial CMB BB template in `C_ell`, shape `(n_ell,)`.
    lens_template : array_like
        Lensing CMB BB template in `C_ell`, shape `(n_ell,)`.
    data_vector : array_like
        Measured data flattened in cross-spectrum-major order, shape
        `(n_cross * n_ell,)`.
    inv_cov : array_like
        Inverse covariance matrix for `data_vector`, shape
        `(n_cross * n_ell, n_cross * n_ell)`.
    nu0_d : float, default=280.0
        Dust pivot frequency in GHz.
    nu0_s : float, default=27.0
        Synchrotron pivot frequency in GHz.
    temp_d : float, default=19.6
        Dust temperature in kelvin.
    """

    ell: FloatArray
    nu1: FloatArray
    nu2: FloatArray
    r_template: FloatArray
    lens_template: FloatArray
    data_vector: FloatArray
    inv_cov: FloatArray
    nu0_d: float = 280.0
    nu0_s: float = 27.0
    temp_d: float = 19.6

    def __post_init__(self) -> None:
        """Normalize array inputs and validate all shapes."""

        ell = np.ravel(_to_float_array(self.ell, name="ell"))
        nu1 = np.ravel(_to_float_array(self.nu1, name="nu1"))
        nu2 = np.ravel(_to_float_array(self.nu2, name="nu2"))
        r_template = np.ravel(_to_float_array(self.r_template, name="r_template"))
        lens_template = np.ravel(
            _to_float_array(self.lens_template, name="lens_template")
        )
        data_vector = np.ravel(_to_float_array(self.data_vector, name="data_vector"))
        inv_cov = np.asarray(self.inv_cov, dtype=np.float64)

        if nu1.shape != nu2.shape:
            raise ValueError("nu1 and nu2 must have the same shape.")
        if ell.shape != r_template.shape or ell.shape != lens_template.shape:
            raise ValueError("ell, r_template, and lens_template must match in shape.")

        n_data = ell.size * nu1.size
        if data_vector.shape != (n_data,):
            raise ValueError(
                "data_vector must have shape "
                f"({n_data},), got {data_vector.shape}."
            )
        if inv_cov.shape != (n_data, n_data):
            raise ValueError(
                "inv_cov must have shape "
                f"({n_data}, {n_data}), got {inv_cov.shape}."
            )

        object.__setattr__(self, "ell", ell)
        object.__setattr__(self, "nu1", nu1)
        object.__setattr__(self, "nu2", nu2)
        object.__setattr__(self, "r_template", r_template)
        object.__setattr__(self, "lens_template", lens_template)
        object.__setattr__(self, "data_vector", data_vector)
        object.__setattr__(self, "inv_cov", inv_cov)


class CrossSpectrumPosterior:
    """Gaussian posterior for the simple eight-parameter cross-spectrum model.

    Parameters
    ----------
    inputs : PosteriorInputs
        Observed data and fixed templates.
    prior : ParameterPrior, optional
        Prior used for posterior evaluation. A default box prior is used when
        omitted.
    """

    def __init__(
        self,
        inputs: PosteriorInputs,
        prior: ParameterPrior | None = None,
    ) -> None:
        self.inputs = inputs
        self.prior = prior or ParameterPrior()
        self._cl2dl = cl_to_dl_factor(self.inputs.ell)
        self._dl2cl = dl_to_cl_factor(self.inputs.ell)

    @property
    def n_dim(self) -> int:
        """Return the number of sampled parameters."""

        return ModelParameters.dimension()

    @property
    def n_cross(self) -> int:
        """Return the number of cross-spectra."""

        return self.inputs.nu1.size

    @property
    def n_ell(self) -> int:
        """Return the number of multipole bins."""

        return self.inputs.ell.size

    def model_matrix(self, params: ModelParameters) -> FloatArray:
        """Evaluate the cross-spectrum model on the `(ell, cross)` grid.

        Parameters
        ----------
        params : ModelParameters
            Parameters to evaluate.

        Returns
        -------
        ndarray
            Model with shape `(n_ell, n_cross)`.
        """

        dust_dell0 = power_law(self.inputs.ell, 80.0, params.A_d, params.alpha_d)
        sync_dell0 = power_law(self.inputs.ell, 80.0, params.A_s, params.alpha_s)

        dust_scaling = sed_modified_blackbody(
            self.inputs.nu1,
            self.inputs.nu0_d,
            params.beta_d,
            self.inputs.temp_d,
        ) * sed_modified_blackbody(
            self.inputs.nu2,
            self.inputs.nu0_d,
            params.beta_d,
            self.inputs.temp_d,
        )
        sync_scaling = sed_power_law(
            self.inputs.nu1,
            self.inputs.nu0_s,
            params.beta_s,
        ) * sed_power_law(
            self.inputs.nu2,
            self.inputs.nu0_s,
            params.beta_s,
        )

        dust_cell = dust_dell0[:, None] * dust_scaling[None, :] * self._dl2cl[:, None]
        sync_cell = sync_dell0[:, None] * sync_scaling[None, :] * self._dl2cl[:, None]
        cmb_cell = params.r * self.inputs.r_template + params.A_lens * self.inputs.lens_template
        return dust_cell + sync_cell + cmb_cell[:, None]

    def model_vector(self, params: ModelParameters) -> FloatArray:
        """Flatten the model in the same order used by the simulation script.

        Parameters
        ----------
        params : ModelParameters
            Parameters to evaluate.

        Returns
        -------
        ndarray
            Model vector with shape `(n_cross * n_ell,)`.
        """

        model = self.model_matrix(params)
        # The reference script flattens spectra after transposing to `(cross, ell)`.
        return model.T.reshape(-1)

    def log_likelihood(self, params: ModelParameters) -> float:
        """Evaluate the Gaussian log likelihood.

        Parameters
        ----------
        params : ModelParameters
            Parameters to evaluate.

        Returns
        -------
        float
            Gaussian log likelihood.
        """

        residual = self.inputs.data_vector - self.model_vector(params)
        return float(-0.5 * residual @ self.inputs.inv_cov @ residual)

    def log_prior(self, params: ModelParameters) -> float:
        """Evaluate the log prior.

        Parameters
        ----------
        params : ModelParameters
            Parameters to evaluate.

        Returns
        -------
        float
            Log prior value.
        """

        return self.prior.logpdf(params)

    def log_posterior(self, params: ModelParameters) -> float:
        """Evaluate the posterior up to a normalization constant.

        Parameters
        ----------
        params : ModelParameters
            Parameters to evaluate.

        Returns
        -------
        float
            Log posterior value.
        """

        log_prior = self.log_prior(params)
        if not np.isfinite(log_prior):
            return float(-np.inf)
        return log_prior + self.log_likelihood(params)
