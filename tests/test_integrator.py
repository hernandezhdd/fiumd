"""Tests for BAOABLangevinIntegrator, VelocityVerletIntegrator, and LangevinThermostat."""
import math
import numpy as np
import torch
from moleculekit.molecule import Molecule

from _helpers import ALL_FORCES, DTYPE, build_ensemble, make_system, run_tests
from fiumd.ensembles import Ensemble
from fiumd.forces import ExternalNNPForce
from fiumd.integrator import (
    BAOABLangevinIntegrator,
    BOLTZMAN,
    LangevinThermostat,
    PICOSEC2TIMEU,
    TIMEFACTOR,
    VelocityVerletIntegrator,
)
from fiumd.parameters import Parameters
from fiumd.systems import System


def _expect_error(fn, exc_type, *fragments):
    try:
        fn()
    except exc_type as e:
        msg = str(e)
        for frag in fragments:
            assert frag in msg, f"{frag!r} not in error message: {msg}"
        return
    raise AssertionError(f"expected {exc_type.__name__}")


def _harmonic_ensemble(n_replicas, k_per_sys, masses_per_sys, dtype=torch.float64):
    """Batch of 1-bead 3-D harmonic oscillators U_s(R) = 0.5 * K_s * ||R||^2."""
    systems = []
    for m in masses_per_sys:
        mol = Molecule().empty(1)
        mol.atomtype[:] = ["CAA"]
        mol.masses = np.array([m], dtype=np.float64)
        mol.charge[:] = 0.0
        params = Parameters(None, mol, terms=[], precision=dtype)
        systems.append(System(molecule=mol, force_terms=[], params=params, box=None))

    k_tensor = torch.as_tensor(k_per_sys, dtype=dtype)

    def harmonic_potential(pos, batch, box):
        # pos: (n_replicas, 3), 1 atom per system
        energy = 0.5 * k_tensor * (pos ** 2).sum(dim=-1)
        forces = -k_tensor.unsqueeze(-1) * pos
        return energy, forces

    nnp = ExternalNNPForce(harmonic_potential, dtype=dtype, returns_forces=True)
    ens = Ensemble(systems, device="cpu", dtype=dtype, nnp_model=nnp)
    ens.set_positions(torch.zeros((n_replicas, 3), dtype=dtype))
    ens.set_velocities(torch.zeros((n_replicas, 3), dtype=dtype))
    return ens


def test_baoab_harmonic_oscillator_exact_configurational_temperature():
    """BAOAB yields exact T_conf / T_target == 1 for harmonic modes, contrasting with BABO inflation."""
    n_rep = 64
    mass = 12.0
    dt_fs = 1.0
    dt_int = dt_fs / TIMEFACTOR
    omega_dt = 1.0  # large dimensionless step where BABO inflates T_conf by 1/(1 - 1/4) = 4/3
    omega = omega_dt / dt_int
    k_spring = mass * (omega ** 2)
    target_t = 300.0
    gamma_ps = 200.0  # gamma * dt = 0.2 -> fast relaxation (~5 steps)

    # --- BAOAB ---
    ens_baoab = _harmonic_ensemble(n_rep, [k_spring] * n_rep, [mass] * n_rep)
    gen_baoab = torch.Generator().manual_seed(12345)
    baoab = BAOABLangevinIntegrator(
        gamma=gamma_ps, temperature=target_t, dt=dt_fs, ensemble=ens_baoab, generator=gen_baoab
    )

    for _ in range(150):
        baoab()

    sum_r2 = 0.0
    sum_v2 = 0.0
    n_sample = 600
    for _ in range(n_sample):
        baoab()
        sum_r2 += float((ens_baoab.positions ** 2).sum())
        sum_v2 += float((ens_baoab.velocities ** 2).sum())

    denom = n_sample * n_rep * 3 * BOLTZMAN
    t_conf_baoab = k_spring * sum_r2 / denom
    t_kin_baoab = mass * sum_v2 / denom

    # Exact stationary values for BAOAB: T_conf / T = 1.0, T_kin / T = 1 - (omega*dt)^2 / 4 = 0.75
    assert abs(t_conf_baoab / target_t - 1.0) < 0.025, f"BAOAB T_conf/T = {t_conf_baoab / target_t:.4f}"
    expected_baoab_kin = 1.0 - 0.25 * (omega_dt ** 2)
    assert abs(t_kin_baoab / target_t - expected_baoab_kin) < 0.025, (
        f"BAOAB T_kin/T = {t_kin_baoab / target_t:.4f} vs {expected_baoab_kin:.4f}"
    )

    # --- Contrast with BABO (VelocityVerlet + LangevinThermostat): T_conf inflated by 4/3 ---
    ens_babo = _harmonic_ensemble(n_rep, [k_spring] * n_rep, [mass] * n_rep)
    gen_babo = torch.Generator().manual_seed(12345)
    vv = VelocityVerletIntegrator(dt=dt_fs, ensemble=ens_babo)
    lang = LangevinThermostat(
        gamma=gamma_ps, temperature=target_t, dt=dt_fs, ensemble=ens_babo, generator=gen_babo
    )

    for _ in range(150):
        vv()
        lang()

    sum_r2_babo = 0.0
    sum_v2_babo = 0.0
    for _ in range(n_sample):
        vv()
        lang()
        sum_r2_babo += float((ens_babo.positions ** 2).sum())
        sum_v2_babo += float((ens_babo.velocities ** 2).sum())

    t_conf_babo = k_spring * sum_r2_babo / denom
    t_kin_babo = mass * sum_v2_babo / denom
    expected_babo_conf = 1.0 / (1.0 - 0.25 * (omega_dt ** 2))
    assert abs(t_conf_babo / target_t - expected_babo_conf) < 0.035, (
        f"BABO T_conf/T = {t_conf_babo / target_t:.4f} vs {expected_babo_conf:.4f}"
    )
    assert abs(t_kin_babo / target_t - 1.0) < 0.025, f"BABO T_kin/T = {t_kin_babo / target_t:.4f}"


def test_baoab_heterogeneous_dt_gamma_temperature_and_independence():
    """Heterogeneous (dt, gamma, T) systems equilibrate independently with zero cross-system leakage."""
    # Part 1: 3 groups of 48 replicas with distinct (dt, gamma, T, mass, k) in a single batch
    n_per_group = 48
    groups = [
        {"dt": 0.5, "gamma": 300.0, "T": 200.0, "mass": 10.0, "omega_dt": 0.4},
        {"dt": 1.0, "gamma": 200.0, "T": 350.0, "mass": 14.0, "omega_dt": 0.8},
        {"dt": 1.5, "gamma": 150.0, "T": 500.0, "mass": 18.0, "omega_dt": 1.0},
    ]
    dts, gammas, temps, masses, ks = [], [], [], [], []
    for g in groups:
        dt_int = g["dt"] / TIMEFACTOR
        k_val = g["mass"] * (g["omega_dt"] / dt_int) ** 2
        dts.extend([g["dt"]] * n_per_group)
        gammas.extend([g["gamma"]] * n_per_group)
        temps.extend([g["T"]] * n_per_group)
        masses.extend([g["mass"]] * n_per_group)
        ks.extend([k_val] * n_per_group)

    ens = _harmonic_ensemble(len(dts), ks, masses)
    baoab = BAOABLangevinIntegrator(
        gamma=torch.tensor(gammas, dtype=DTYPE),
        temperature=torch.tensor(temps, dtype=DTYPE),
        dt=torch.tensor(dts, dtype=DTYPE),
        ensemble=ens,
        generator=torch.Generator().manual_seed(99),
    )

    for _ in range(150):
        baoab()

    sum_r2 = torch.zeros(len(dts), dtype=DTYPE)
    n_sample = 800
    for _ in range(n_sample):
        baoab()
        sum_r2 += (ens.positions ** 2).sum(dim=-1)

    for g_idx, g in enumerate(groups):
        sl = slice(g_idx * n_per_group, (g_idx + 1) * n_per_group)
        dt_int = g["dt"] / TIMEFACTOR
        k_val = g["mass"] * (g["omega_dt"] / dt_int) ** 2
        t_conf = float(k_val * sum_r2[sl].sum() / (n_sample * n_per_group * 3 * BOLTZMAN))
        assert abs(t_conf / g["T"] - 1.0) < 0.035, (g_idx, t_conf, g["T"])

    # Part 2: Strict cross-system independence on bonded heterogeneous systems
    # Changing system 0's (dt, gamma, T, positions) must leave systems 1 & 2 bit-for-bit identical
    items_a = [
        make_system(6, 1, ALL_FORCES, side=None),
        make_system(8, 2, ALL_FORCES, side=40.0, cutoff=12.0),
        make_system(5, 3, ["BondForce", "RepulsionCGForce"], side=None),
    ]
    items_b = [
        (items_a[0][0], items_a[0][1] + 2.5),  # shifted system 0 only
        items_a[1],
        items_a[2],
    ]
    ens_a = build_ensemble(items_a)
    ens_b = build_ensemble(items_b)
    vel0 = torch.randn(
        ens_a.velocities.shape, dtype=DTYPE, generator=torch.Generator().manual_seed(7)
    ) * 0.02
    ens_a.set_velocities(vel0.clone())
    ens_b.set_velocities(vel0.clone())

    int_a = BAOABLangevinIntegrator(
        gamma=torch.tensor([1.0, 2.0, 0.5], dtype=DTYPE),
        temperature=torch.tensor([300.0, 350.0, 400.0], dtype=DTYPE),
        dt=torch.tensor([0.5, 1.0, 0.75], dtype=DTYPE),
        ensemble=ens_a,
        generator=torch.Generator().manual_seed(42),
    )
    int_b = BAOABLangevinIntegrator(
        gamma=torch.tensor([10.0, 2.0, 0.5], dtype=DTYPE),
        temperature=torch.tensor([600.0, 350.0, 400.0], dtype=DTYPE),
        dt=torch.tensor([0.2, 1.0, 0.75], dtype=DTYPE),
        ensemble=ens_b,
        generator=torch.Generator().manual_seed(42),
    )
    for _ in range(25):
        int_a()
        int_b()

    pos_a, pos_b = ens_a.split_by_system(ens_a.positions), ens_b.split_by_system(ens_b.positions)
    vel_a, vel_b = ens_a.split_by_system(ens_a.velocities), ens_b.split_by_system(ens_b.velocities)
    assert not torch.equal(pos_a[0], pos_b[0])
    for idx in (1, 2):
        assert torch.equal(pos_a[idx], pos_b[idx]), f"position drift in system {idx}"
        assert torch.equal(vel_a[idx], vel_b[idx]), f"velocity drift in system {idx}"
        assert float(ens_a.energy[idx]) == float(ens_b.energy[idx])


def test_baoab_gamma_zero_matches_velocity_verlet_and_zero_temp_dissipates():
    """gamma == 0 reduces BAOAB to VelocityVerletIntegrator; T == 0 dissipates KE monotonically."""
    items = [
        make_system(7, 10, ALL_FORCES, side=None),
        make_system(6, 11, ALL_FORCES, side=30.0, cutoff=10.0),
    ]
    ens_vv = build_ensemble(items)
    ens_baoab = build_ensemble(items)
    vel0 = torch.randn(
        ens_vv.velocities.shape, dtype=DTYPE, generator=torch.Generator().manual_seed(55)
    ) * 0.02
    ens_vv.set_velocities(vel0.clone())
    ens_baoab.set_velocities(vel0.clone())

    dts = torch.tensor([0.5, 0.75], dtype=DTYPE)
    vv = VelocityVerletIntegrator(dt=dts, ensemble=ens_vv)
    baoab = BAOABLangevinIntegrator(
        gamma=0.0, temperature=300.0, dt=dts, ensemble=ens_baoab,
        generator=torch.Generator().manual_seed(1),
    )

    for _ in range(100):
        vv()
        baoab()

    assert float((ens_vv.positions - ens_baoab.positions).abs().max()) < 1e-12
    assert float((ens_vv.velocities - ens_baoab.velocities).abs().max()) < 1e-12
    assert float((ens_vv.energy - ens_baoab.energy).abs().max()) < 1e-11

    # T == 0, gamma > 0 on free particles: velocities decay strictly as exp(-gamma * dt) per step
    ens_free = _harmonic_ensemble(2, [0.0, 0.0], [12.0, 12.0])
    v_init = torch.tensor([[0.1, -0.2, 0.3], [-0.15, 0.05, 0.25]], dtype=DTYPE)
    ens_free.set_velocities(v_init.clone())
    gamma_t = torch.tensor([2.0, 5.0], dtype=DTYPE)
    dt_t = torch.tensor([1.0, 0.5], dtype=DTYPE)
    damp = BAOABLangevinIntegrator(gamma=gamma_t, temperature=0.0, dt=dt_t, ensemble=ens_free)
    for _ in range(10):
        damp()
    assert torch.isfinite(ens_free.velocities).all()
    expected_decay = torch.exp(-10.0 * (gamma_t / PICOSEC2TIMEU) * (dt_t / TIMEFACTOR)).unsqueeze(-1)
    assert torch.allclose(ens_free.velocities, v_init * expected_decay, atol=1e-14, rtol=1e-14)


def test_ou_expm1_accuracy_at_tiny_gamma_dt_float32():
    """-expm1(-2*gamma*dt) preserves accuracy in float32 where 1 - exp(-gamma*dt)^2 cancels."""
    ens = _harmonic_ensemble(1, [1.0], [12.0], dtype=torch.float32)
    gamma = 1e-5  # 1/ps
    dt = 0.1      # fs -> gamma*dt_int = 1e-9; 1 - exp(-gamma*dt)^2 == 0.0 in float32!
    lang = LangevinThermostat(gamma=gamma, temperature=300.0, dt=dt, ensemble=ens)
    baoab = BAOABLangevinIntegrator(gamma=gamma, temperature=300.0, dt=dt, ensemble=ens)

    gamma_dt_f64 = (gamma / PICOSEC2TIMEU) * (dt / TIMEFACTOR)
    expected_std = math.sqrt(-math.expm1(-2.0 * gamma_dt_f64) * BOLTZMAN * 300.0 / 12.0)

    for obj in (lang, baoab):
        val = float(obj._noise_std[0, 0])
        assert math.isfinite(val) and val > 0.0
        assert abs(val - expected_std) / expected_std < 1e-5


def test_generator_reproducibility_and_global_rng_isolation():
    """Passing a torch.Generator reproduces trajectories regardless of global RNG mutations."""
    items = [make_system(6, 20, ALL_FORCES, side=None)]
    for mode in ("baoab", "babo"):
        results = []
        for global_seed in (1, 99999):
            torch.manual_seed(global_seed)
            ens = build_ensemble(items)
            gen = torch.Generator().manual_seed(777)
            if mode == "baoab":
                step_fn = BAOABLangevinIntegrator(gamma=2.0, temperature=300.0, dt=0.5, ensemble=ens, generator=gen)
            else:
                vv = VelocityVerletIntegrator(dt=0.5, ensemble=ens)
                lang = LangevinThermostat(gamma=2.0, temperature=300.0, dt=0.5, ensemble=ens, generator=gen)

                def step_fn(v=vv, t=lang):
                    v()
                    t()

            for _ in range(15):
                _ = torch.randn(10)  # perturb global RNG every step
                step_fn()
            results.append((ens.positions.clone(), ens.velocities.clone()))
        assert torch.equal(results[0][0], results[1][0]), mode
        assert torch.equal(results[0][1], results[1][1]), mode


def test_integrator_and_thermostat_input_validation_and_atomic_setters():
    """Invalid dt/gamma/temperature/generator raise cleanly without mutating valid state."""
    items = [make_system(5, 30, ALL_FORCES, side=None), make_system(4, 31, ALL_FORCES, side=None)]
    ens = build_ensemble(items)

    # Invalid dt
    for bad_dt in (0.0, -1.0, float("nan"), float("inf"), float("-inf"),
                   torch.tensor([1.0, 0.0]), torch.tensor([1.0, float("nan")])):
        _expect_error(lambda d=bad_dt: VelocityVerletIntegrator(dt=d, ensemble=ens), ValueError, "dt")
        _expect_error(lambda d=bad_dt: LangevinThermostat(1.0, 300.0, d, ens), ValueError, "dt")
        _expect_error(lambda d=bad_dt: BAOABLangevinIntegrator(1.0, 300.0, d, ens), ValueError, "dt")

    # Wrong shape or wrong type (including bool)
    for bad_shape in (torch.tensor([1.0]), torch.tensor([[1.0, 1.0]])):
        _expect_error(lambda x=bad_shape: VelocityVerletIntegrator(dt=x, ensemble=ens), ValueError, "shape")
        _expect_error(lambda x=bad_shape: BAOABLangevinIntegrator(x, 300.0, 1.0, ens), ValueError, "shape")
    for bad_type in (True, False, "1.0", torch.tensor([True, False])):
        _expect_error(lambda x=bad_type: VelocityVerletIntegrator(dt=x, ensemble=ens), TypeError)
        _expect_error(lambda x=bad_type: LangevinThermostat(x, 300.0, 1.0, ens), TypeError)
        _expect_error(lambda x=bad_type: BAOABLangevinIntegrator(1.0, x, 1.0, ens), TypeError)

    # Invalid gamma and temperature (negative, nan, inf)
    for bad_val in (-0.1, float("nan"), float("inf"), float("-inf"),
                    torch.tensor([1.0, -0.5]), torch.tensor([1.0, float("nan")])):
        _expect_error(lambda g=bad_val: LangevinThermostat(g, 300.0, 1.0, ens), ValueError, "gamma")
        _expect_error(lambda g=bad_val: BAOABLangevinIntegrator(g, 300.0, 1.0, ens), ValueError, "gamma")
        _expect_error(lambda t=bad_val: LangevinThermostat(1.0, t, 1.0, ens), ValueError, "temperature")
        _expect_error(lambda t=bad_val: BAOABLangevinIntegrator(1.0, t, 1.0, ens), ValueError, "temperature")

    # Invalid generator type
    _expect_error(lambda: LangevinThermostat(1.0, 300.0, 1.0, ens, generator=123), TypeError, "generator")
    _expect_error(lambda: BAOABLangevinIntegrator(1.0, 300.0, 1.0, ens, generator="bad"), TypeError, "generator")

    # Atomic setters: failed update leaves previous coefficients intact
    baoab = BAOABLangevinIntegrator(gamma=1.5, temperature=300.0, dt=1.0, ensemble=ens)
    old_exp = baoab._exp_factor.clone()
    old_std = baoab._noise_std.clone()
    _expect_error(lambda: baoab.set_gamma(-1.0), ValueError, "gamma")
    _expect_error(lambda: baoab.set_temperature(-5.0), ValueError, "temperature")
    _expect_error(lambda: baoab.set_dt(0.0), ValueError, "dt")
    assert torch.equal(baoab._exp_factor, old_exp)
    assert torch.equal(baoab._noise_std, old_std)

    # Valid setter update immediately refreshes coefficients
    baoab.set_gamma(0.0)
    assert torch.all(baoab._exp_factor == 1.0)
    assert torch.all(baoab._noise_std == 0.0)


def test_nve_second_order_energy_conservation_and_maxwell_boltzmann():
    """VelocityVerlet and BAOAB(gamma=0) show O(dt^2) NVE energy scaling; maxwell_boltzmann handles 1-D/2-D masses."""
    from fiumd.integrator import maxwell_boltzmann

    s, xyz = make_system(8, 42, ALL_FORCES, side=None)
    vel0 = torch.randn(xyz.shape, dtype=DTYPE, generator=torch.Generator().manual_seed(7)) * 0.015

    for make_int in (
        lambda dt, e: VelocityVerletIntegrator(dt=dt, ensemble=e),
        lambda dt, e: BAOABLangevinIntegrator(0.0, 300.0, dt, e),
    ):
        stds = []
        for dt in (0.5, 0.25, 0.125):
            ens = build_ensemble([(s, xyz.clone())])
            ens.set_velocities(vel0.clone())
            integ = make_int(dt, ens)
            etots = []
            for _ in range(int(round(100.0 / dt))):
                integ()
                ekin = float(0.5 * (ens.masses * ens.velocities ** 2).sum())
                etots.append(float(ens.energy[0]) + ekin)
            stds.append(float(torch.tensor(etots, dtype=DTYPE).std()))
        # Halving dt should reduce std(E_tot) by ~4x (O(dt^2))
        assert 3.8 < stds[0] / stds[1] < 4.2, stds
        assert 3.8 < stds[1] / stds[2] < 4.2, stds

    # Regression test: 1-D masses of length 3 must broadcast along atom axis, not Cartesian axis!
    m1d = torch.tensor([1.0, 100.0, 10000.0], dtype=DTYPE)
    m2d = m1d.unsqueeze(1)
    v1 = maxwell_boltzmann(m1d, T=300.0, replicas=2000, generator=torch.Generator().manual_seed(0))
    v2 = maxwell_boltzmann(m2d, T=300.0, replicas=2000, generator=torch.Generator().manual_seed(0))
    assert v1.shape == (2000, 3, 3) and torch.equal(v1, v2)
    # Per-atom variance should scale as kB * T / m_i identically across x, y, z
    for atom_idx, mass in enumerate(m1d.tolist()):
        emp_var = float((v1[:, atom_idx, :] ** 2).mean())
        expected_var = BOLTZMAN * 300.0 / mass
        assert abs(emp_var / expected_var - 1.0) < 0.06, (atom_idx, emp_var, expected_var)

    # Validation checks on maxwell_boltzmann
    _expect_error(lambda: maxwell_boltzmann(m1d, T=-1.0), ValueError, "T")
    _expect_error(lambda: maxwell_boltzmann(m1d, T=float("nan")), ValueError, "T")
    _expect_error(lambda: maxwell_boltzmann(torch.tensor([1.0, 0.0]), T=300.0), ValueError, "masses")
    _expect_error(lambda: maxwell_boltzmann(m1d, T=300.0, replicas=0), ValueError, "replicas")
    _expect_error(lambda: maxwell_boltzmann(m1d, T=True), TypeError, "T")


if __name__ == "__main__":
    run_tests(globals())
