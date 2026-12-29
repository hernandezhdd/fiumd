import torch
import torch.nn as nn
import fiumd

# Constants (AKMA units: kcal/mol, Å, u, fs, K)
TIMEFACTOR = 48.88821
BOLTZMAN = 0.001987191
PICOSEC2TIMEU = 1000.0 / TIMEFACTOR


def _as_system_parameter(value, name, nsystems, device, dtype):
    """Convert a scalar or ``(nsystems,)`` tensor to a detached per-system tensor."""
    if isinstance(value, bool):
        raise TypeError(
            f"{name} must be a float, int, or Tensor of shape ({nsystems},), got bool"
        )
    if isinstance(value, (float, int)):
        return torch.full(
            (nsystems,),
            float(value),
            device=device,
            dtype=dtype,
        )
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool:
            raise TypeError(f"{name} must be numeric, not bool.")
        if value.shape != (nsystems,):
            raise ValueError(
                f"{name} must be a scalar or have shape "
                f"({nsystems},), got {tuple(value.shape)}"
            )
        return value.detach().to(device=device, dtype=dtype)
    raise TypeError(
        f"{name} must be a float, int, or Tensor of shape ({nsystems},), "
        f"got {type(value).__name__}"
    )


def _validate_positive_finite(tensor, name):
    if not bool(torch.all(torch.isfinite(tensor) & (tensor > 0))):
        raise ValueError(f"{name} must be finite and positive.")


def _validate_nonnegative_finite(tensor, name):
    if not bool(torch.all(torch.isfinite(tensor) & (tensor >= 0))):
        raise ValueError(f"{name} must be finite and non-negative.")


def _validate_generator(generator):
    if generator is not None and not isinstance(generator, torch.Generator):
        raise TypeError(
            f"generator must be a torch.Generator or None, got {type(generator).__name__}"
        )


def _expand_to_atoms(values, natoms_per_system):
    """Expand a ``(nsystems,)`` per-system tensor to shape ``(total_atoms, 1)``."""
    return torch.repeat_interleave(values, natoms_per_system).unsqueeze(1)


def _compute_ou_coefficients(gamma_per_atom, dt_per_atom, temperature_per_atom, masses, kB):
    """Compute exact Ornstein-Uhlenbeck velocity decay and noise standard deviation.

    Uses ``-torch.expm1(-2 * gamma * dt)`` for ``1 - exp(-2 * gamma * dt)`` to
    avoid catastrophic cancellation and negative rounding at small ``gamma * dt``.
    """
    gamma_dt = gamma_per_atom * dt_per_atom
    exp_factor = torch.exp(-gamma_dt)
    var_factor = -torch.expm1(-2.0 * gamma_dt)
    noise_std = torch.sqrt(var_factor * kB * temperature_per_atom / masses)
    return exp_factor, noise_std


class Integrator(nn.Module):
    """
    Abstract base class for integrators.
    Subclasses should override the `forward` method.
    """
    def __init__(self):
        super().__init__()

    def forward(self):
        """
        Advance the ensemble state by one timestep of length dt.
        """
        raise NotImplementedError("Integrator subclasses must implement the forward method.")


class VelocityVerletIntegrator(Integrator):
    """
    Velocity Verlet integrator for deterministic time evolution.

    Parameters
    ----------
    dt : float or Tensor
        Integration timestep in fs. If a Tensor is provided, it must
        have shape (nsystems,), assigning one timestep to each system.
    ensemble : Ensemble
        The ensemble object to integrate.
    """

    def __init__(self, dt, ensemble: fiumd.ensembles.Ensemble):
        super().__init__()

        self.ensemble = ensemble
        self._device = ensemble.device
        self._dtype = ensemble.dtype

        self._dt = nn.parameter.Buffer(
            torch.empty((ensemble.nsystems,), device=self._device, dtype=self._dtype),
            persistent=True,
        )
        self._dt_per_atom = nn.parameter.Buffer(
            torch.empty((ensemble.total_atoms, 1), device=self._device, dtype=self._dtype),
            persistent=False,
        )
        self.dv = nn.parameter.Buffer(
            torch.empty_like(ensemble.velocities),
            persistent=False,
        )
        self.dx = nn.parameter.Buffer(
            torch.empty_like(ensemble.velocities),
            persistent=False,
        )

        self.set_dt(dt)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._device = self._dt.device
        self._dtype = self._dt.dtype
        return self

    def _system_parameter(self, value, name):
        return _as_system_parameter(
            value, name, self.ensemble.nsystems, self._device, self._dtype
        )

    def _expand_to_atoms(self, values):
        return _expand_to_atoms(values, self.ensemble.natoms_per_system)

    def set_dt(self, dt):
        dt = self._system_parameter(dt, "dt")
        _validate_positive_finite(dt, "dt")

        dt_int = dt / TIMEFACTOR
        self._dt.copy_(dt_int)
        self._dt_per_atom.copy_(self._expand_to_atoms(self._dt))

    def forward(self):
        """
        Advances the ensemble by one integration step using
        Velocity Verlet.
        """

        # v(t + dt/2) = v(t) + (F(t)/m) * dt/2
        self.dv.copy_(self.ensemble.forces)
        self.dv.mul_(0.5 * self._dt_per_atom)
        self.dv.mul_(self.ensemble.inv_masses)

        self.ensemble.velocities.add_(self.dv)

        # x(t + dt) = x(t) + v(t + dt/2) * dt
        self.dx.copy_(self.ensemble.velocities)
        self.dx.mul_(self._dt_per_atom)
        self.ensemble.positions.add_(self.dx)

        # Update geometry
        self.ensemble._update_pairs_geometry_()

        # F(t + dt)
        self.ensemble.compute_forces()

        # v(t + dt) = v(t + dt/2) + (F(t + dt)/m) * dt/2
        self.dv.copy_(self.ensemble.forces)
        self.dv.mul_(0.5 * self._dt_per_atom)
        self.dv.mul_(self.ensemble.inv_masses)
        self.ensemble.velocities.add_(self.dv)

    def attrs_info(self):
        fiumd.utils.attrs_info(self)

    def methods_info(self):
        fiumd.utils.methods_info(self)


class LangevinThermostat(nn.Module):
    def __init__(
        self,
        gamma,
        temperature,
        dt,
        ensemble: fiumd.ensembles.Ensemble,
        generator: torch.Generator | None = None,
    ):
        """
        Exact Ornstein-Uhlenbeck Langevin thermostat (``O`` step) for velocities.

        Parameters
        ----------
        gamma : float or Tensor
            Friction coefficient (1/ps). Scalar or (nsystems,) tensor, >= 0.
        temperature : float or Tensor
            Temperature(s) in Kelvin. Scalar or (nsystems,) tensor, >= 0.
        dt : float or Tensor
            Time step (fs). Scalar or (nsystems,) tensor, > 0.
        ensemble : Ensemble
            The ensemble object, needed for atom/system information.
        generator : torch.Generator or None, optional
            Optional random number generator (must be on the same device as
            ``ensemble``) for reproducible, isolated RNG streams.
        """
        super().__init__()
        _validate_generator(generator)

        self.kB = BOLTZMAN
        self.ensemble = ensemble
        self._device = ensemble.device
        self._dtype = ensemble.dtype
        self._generator = generator
        self._initialized = False

        # Persistent per-system parameter buffers
        self._gamma = nn.parameter.Buffer(
            torch.empty((ensemble.nsystems,), device=self._device, dtype=self._dtype),
            persistent=True,
        )
        self._temperature = nn.parameter.Buffer(
            torch.empty((ensemble.nsystems,), device=self._device, dtype=self._dtype),
            persistent=True,
        )
        self._dt = nn.parameter.Buffer(
            torch.empty((ensemble.nsystems,), device=self._device, dtype=self._dtype),
            persistent=True,
        )

        # Non-persistent derived and scratch buffers
        self._gamma_per_atom = nn.parameter.Buffer(
            torch.empty((ensemble.total_atoms, 1), device=self._device, dtype=self._dtype),
            persistent=False,
        )
        self._temperature_per_atom = nn.parameter.Buffer(
            torch.empty((ensemble.total_atoms, 1), device=self._device, dtype=self._dtype),
            persistent=False,
        )
        self._dt_per_atom = nn.parameter.Buffer(
            torch.empty((ensemble.total_atoms, 1), device=self._device, dtype=self._dtype),
            persistent=False,
        )
        self._exp_factor = nn.parameter.Buffer(
            torch.empty((ensemble.total_atoms, 1), device=self._device, dtype=self._dtype),
            persistent=False,
        )
        self._noise_std = nn.parameter.Buffer(
            torch.empty((ensemble.total_atoms, 1), device=self._device, dtype=self._dtype),
            persistent=False,
        )
        self._noise = nn.parameter.Buffer(
            torch.empty((ensemble.total_atoms, 3), device=self._device, dtype=self._dtype),
            persistent=False,
        )

        self.set_gamma(gamma)
        self.set_temperature(temperature)
        self.set_dt(dt)
        self._initialized = True
        self._update_coefficients()

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._device = self._dt.device
        self._dtype = self._dt.dtype
        if self._initialized:
            self._update_coefficients()
        return self

    def _system_parameter(self, value, name):
        """Convert a scalar or per-system tensor to a tensor of shape (nsystems,)."""
        return _as_system_parameter(
            value, name, self.ensemble.nsystems, self._device, self._dtype
        )

    def _expand_to_atoms(self, values):
        """Expand per-system values to per-atom values."""
        return _expand_to_atoms(values, self.ensemble.natoms_per_system)

    def set_gamma(self, gamma):
        """Set friction coefficient(s) in 1/ps, scalar or per-system."""
        gamma = self._system_parameter(gamma, "gamma")
        _validate_nonnegative_finite(gamma, "gamma")

        # Convert from 1/ps to internal time units.
        self._gamma.copy_(gamma / PICOSEC2TIMEU)
        self._gamma_per_atom.copy_(self._expand_to_atoms(self._gamma))

        if self._initialized:
            self._update_coefficients()

    def set_temperature(self, temperature):
        """Set temperature(s) in Kelvin, scalar or per-system."""
        temperature = self._system_parameter(temperature, "temperature")
        _validate_nonnegative_finite(temperature, "temperature")

        self._temperature.copy_(temperature)
        self._temperature_per_atom.copy_(self._expand_to_atoms(self._temperature))

        if self._initialized:
            self._update_coefficients()

    def set_dt(self, dt):
        """Set timestep(s) in fs, scalar or per-system."""
        dt = self._system_parameter(dt, "dt")
        _validate_positive_finite(dt, "dt")

        # Convert from fs to internal time units.
        self._dt.copy_(dt / TIMEFACTOR)
        self._dt_per_atom.copy_(self._expand_to_atoms(self._dt))

        if self._initialized:
            self._update_coefficients()

    def _update_coefficients(self):
        """Update cached Ornstein-Uhlenbeck decay and noise buffers in place."""
        # Exact Ornstein-Uhlenbeck propagation factor and noise std:
        #   v' = exp(-gamma * dt) * v + sqrt((1 - exp(-2 * gamma * dt)) * kB * T / m) * xi
        exp_factor, noise_std = _compute_ou_coefficients(
            self._gamma_per_atom,
            self._dt_per_atom,
            self._temperature_per_atom,
            self.ensemble.masses,
            self.kB,
        )
        self._exp_factor.copy_(exp_factor)
        self._noise_std.copy_(noise_std)

    def forward(self):
        """
        Apply the Langevin thermostat (OU step) to the velocities.
        """
        torch.randn(
            self._noise.size(),
            generator=self._generator,
            out=self._noise,
        )

        self._noise.mul_(self._noise_std)
        self.ensemble.velocities.mul_(self._exp_factor)
        self.ensemble.velocities.add_(self._noise)

    def attrs_info(self):
        fiumd.utils.attrs_info(self)

    def methods_info(self):
        fiumd.utils.methods_info(self)


class BAOABLangevinIntegrator(Integrator):
    """
    Symmetric BAOAB Langevin integrator for canonical (NVT) sampling.

    Advances each system in a heterogeneous batch with its own friction
    ``gamma``, target ``temperature``, and timestep ``dt`` using the
    symmetric splitting (Leimkuhler & Matthews, 2013):

    ``B(dt/2) -> A(dt/2) -> O(dt) -> A(dt/2) -> force(R) -> B(dt/2)``

    where ``B`` is a velocity kick, ``A`` is a position drift, and ``O`` is
    an exact Ornstein-Uhlenbeck velocity refresh. Unlike asymmetric ``BABO``
    (``VelocityVerletIntegrator`` + ``LangevinThermostat``), BAOAB preserves
    exact configurational sampling (``T_conf == T_target``) for harmonic modes
    for all ``omega * dt < 2`` and is the recommended canonical NVT integrator.
    When ``gamma == 0``, it reduces to deterministic Velocity Verlet.

    Assumes ``ensemble.forces`` is already initialized at the current positions
    (e.g., via ``ensemble.set_positions(...)``).

    Parameters
    ----------
    gamma : float or Tensor
        Friction coefficient (1/ps). Scalar or ``(nsystems,)`` tensor, ``>= 0``.
    temperature : float or Tensor
        Target temperature(s) in Kelvin. Scalar or ``(nsystems,)`` tensor, ``>= 0``.
    dt : float or Tensor
        Integration timestep(s) in fs. Scalar or ``(nsystems,)`` tensor, ``> 0``.
    ensemble : Ensemble
        The ensemble object to integrate.
    generator : torch.Generator or None, optional
        Optional random number generator (must be on the same device as
        ``ensemble``) for reproducible, isolated RNG streams.
    """

    def __init__(
        self,
        gamma,
        temperature,
        dt,
        ensemble: fiumd.ensembles.Ensemble,
        generator: torch.Generator | None = None,
    ):
        super().__init__()
        _validate_generator(generator)

        self.kB = BOLTZMAN
        self.ensemble = ensemble
        self._device = ensemble.device
        self._dtype = ensemble.dtype
        self._generator = generator
        self._initialized = False

        # Persistent per-system parameter buffers
        self._gamma = nn.parameter.Buffer(
            torch.empty((ensemble.nsystems,), device=self._device, dtype=self._dtype),
            persistent=True,
        )
        self._temperature = nn.parameter.Buffer(
            torch.empty((ensemble.nsystems,), device=self._device, dtype=self._dtype),
            persistent=True,
        )
        self._dt = nn.parameter.Buffer(
            torch.empty((ensemble.nsystems,), device=self._device, dtype=self._dtype),
            persistent=True,
        )

        # Non-persistent derived and scratch buffers
        self._gamma_per_atom = nn.parameter.Buffer(
            torch.empty((ensemble.total_atoms, 1), device=self._device, dtype=self._dtype),
            persistent=False,
        )
        self._temperature_per_atom = nn.parameter.Buffer(
            torch.empty((ensemble.total_atoms, 1), device=self._device, dtype=self._dtype),
            persistent=False,
        )
        self._dt_per_atom = nn.parameter.Buffer(
            torch.empty((ensemble.total_atoms, 1), device=self._device, dtype=self._dtype),
            persistent=False,
        )
        self._exp_factor = nn.parameter.Buffer(
            torch.empty((ensemble.total_atoms, 1), device=self._device, dtype=self._dtype),
            persistent=False,
        )
        self._noise_std = nn.parameter.Buffer(
            torch.empty((ensemble.total_atoms, 1), device=self._device, dtype=self._dtype),
            persistent=False,
        )
        self.dv = nn.parameter.Buffer(
            torch.empty_like(ensemble.velocities),
            persistent=False,
        )
        self.dx = nn.parameter.Buffer(
            torch.empty_like(ensemble.velocities),
            persistent=False,
        )
        self._noise = nn.parameter.Buffer(
            torch.empty_like(ensemble.velocities),
            persistent=False,
        )

        self.set_gamma(gamma)
        self.set_temperature(temperature)
        self.set_dt(dt)
        self._initialized = True
        self._update_coefficients()

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._device = self._dt.device
        self._dtype = self._dt.dtype
        if self._initialized:
            self._update_coefficients()
        return self

    def _system_parameter(self, value, name):
        return _as_system_parameter(
            value, name, self.ensemble.nsystems, self._device, self._dtype
        )

    def _expand_to_atoms(self, values):
        return _expand_to_atoms(values, self.ensemble.natoms_per_system)

    def set_gamma(self, gamma):
        """Set friction coefficient(s) in 1/ps, scalar or per-system."""
        gamma = self._system_parameter(gamma, "gamma")
        _validate_nonnegative_finite(gamma, "gamma")

        self._gamma.copy_(gamma / PICOSEC2TIMEU)
        self._gamma_per_atom.copy_(self._expand_to_atoms(self._gamma))
        if self._initialized:
            self._update_coefficients()

    def set_temperature(self, temperature):
        """Set target temperature(s) in Kelvin, scalar or per-system."""
        temperature = self._system_parameter(temperature, "temperature")
        _validate_nonnegative_finite(temperature, "temperature")

        self._temperature.copy_(temperature)
        self._temperature_per_atom.copy_(self._expand_to_atoms(self._temperature))
        if self._initialized:
            self._update_coefficients()

    def set_dt(self, dt):
        """Set timestep(s) in fs, scalar or per-system."""
        dt = self._system_parameter(dt, "dt")
        _validate_positive_finite(dt, "dt")

        self._dt.copy_(dt / TIMEFACTOR)
        self._dt_per_atom.copy_(self._expand_to_atoms(self._dt))
        if self._initialized:
            self._update_coefficients()

    def _update_coefficients(self):
        exp_factor, noise_std = _compute_ou_coefficients(
            self._gamma_per_atom,
            self._dt_per_atom,
            self._temperature_per_atom,
            self.ensemble.masses,
            self.kB,
        )
        self._exp_factor.copy_(exp_factor)
        self._noise_std.copy_(noise_std)

    def forward(self):
        """
        Advance the ensemble by one symmetric BAOAB Langevin step.
        """
        # B(dt/2): v <- v + (dt/2) * F(t) / m
        self.dv.copy_(self.ensemble.forces)
        self.dv.mul_(0.5 * self._dt_per_atom)
        self.dv.mul_(self.ensemble.inv_masses)
        self.ensemble.velocities.add_(self.dv)

        # A(dt/2): R <- R + (dt/2) * v
        self.dx.copy_(self.ensemble.velocities)
        self.dx.mul_(0.5 * self._dt_per_atom)
        self.ensemble.positions.add_(self.dx)

        # O(dt): exact Ornstein-Uhlenbeck velocity refresh
        torch.randn(
            self._noise.size(),
            generator=self._generator,
            out=self._noise,
        )
        self._noise.mul_(self._noise_std)
        self.ensemble.velocities.mul_(self._exp_factor)
        self.ensemble.velocities.add_(self._noise)

        # A(dt/2): R <- R + (dt/2) * v
        self.dx.copy_(self.ensemble.velocities)
        self.dx.mul_(0.5 * self._dt_per_atom)
        self.ensemble.positions.add_(self.dx)

        # Update geometry and evaluate F(R(t + dt))
        self.ensemble._update_pairs_geometry_()
        self.ensemble.compute_forces()

        # B(dt/2): v <- v + (dt/2) * F(t + dt) / m
        self.dv.copy_(self.ensemble.forces)
        self.dv.mul_(0.5 * self._dt_per_atom)
        self.dv.mul_(self.ensemble.inv_masses)
        self.ensemble.velocities.add_(self.dv)

    def attrs_info(self):
        fiumd.utils.attrs_info(self)

    def methods_info(self):
        fiumd.utils.methods_info(self)


def maxwell_boltzmann(masses, T, replicas=1, generator: torch.Generator | None = None):
    """Sample Maxwell-Boltzmann velocities in AKMA units (Å / AKMA time unit).

    Parameters
    ----------
    masses : torch.Tensor
        Atom masses (g/mol), shape ``(natoms,)`` or ``(natoms, 1)``, positive and finite.
    T : float or int
        Target temperature in Kelvin (finite, ``>= 0``).
    replicas : int, optional
        Number of independent velocity replicas to sample (``>= 1``, default: 1).
    generator : torch.Generator or None, optional
        Optional RNG (must be on the same device as ``masses``).

    Returns
    -------
    torch.Tensor
        Velocities of shape ``(replicas, natoms, 3)`` matching ``masses`` device/dtype.
    """
    _validate_generator(generator)
    if not isinstance(masses, torch.Tensor) or not masses.is_floating_point():
        raise TypeError("masses must be a floating-point Tensor.")
    if masses.ndim == 1:
        m = masses.unsqueeze(1)
    elif masses.ndim == 2 and masses.shape[1] == 1:
        m = masses
    else:
        raise ValueError(
            f"masses must have shape (natoms,) or (natoms, 1), got {tuple(masses.shape)}"
        )
    if not bool(torch.all(torch.isfinite(m) & (m > 0))):
        raise ValueError("masses must be finite and positive.")

    if isinstance(T, bool) or not isinstance(T, (float, int)):
        raise TypeError(f"T must be a float or int, got {type(T).__name__}")
    T_val = float(T)
    if not (T_val >= 0.0 and torch.isfinite(torch.tensor(T_val))):
        raise ValueError("T must be finite and non-negative.")

    if isinstance(replicas, bool) or not isinstance(replicas, int) or replicas < 1:
        raise ValueError(f"replicas must be an integer >= 1, got {replicas!r}")

    natoms = m.shape[0]
    std = torch.sqrt((T_val * BOLTZMAN) / m)  # (natoms, 1)
    noise = torch.randn(
        (replicas, natoms, 3),
        device=m.device,
        dtype=m.dtype,
        generator=generator,
    )
    return noise * std.unsqueeze(0)
