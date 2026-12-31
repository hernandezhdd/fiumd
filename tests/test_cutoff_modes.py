"""Tests for RepulsionCGForce cutoff_mode ('hard', 'shift', 'force_shift')."""
import numpy as np
import torch
from moleculekit.molecule import Molecule

from _helpers import DTYPE, FakeFF, build_ensemble, make_system, run_tests
from fiumd.ensembles import Ensemble
from fiumd.forces import RepulsionCGForce
from fiumd.integrator import VelocityVerletIntegrator
from fiumd.parameters import Parameters
from fiumd.systems import System


def _two_bead_system(cutoff=6.0, cutoff_mode="hard", side=20.0):
    """Two unbonded CA beads (exclusions=0) for exact analytical/NVE cutoff checks."""
    mol = Molecule().empty(2)
    mol.atomtype[:] = ["CAW", "CAW"]
    mol.masses = np.full(2, 12.0, dtype=np.float64)
    mol.charge[:] = 0.0
    mol.bonds = np.empty((0, 2), dtype=np.uint32)
    params = Parameters(FakeFF(), mol, ["RepulsionCG"], precision=DTYPE)
    box = None if side is None else torch.full((3,), side, dtype=DTYPE)
    return System(
        molecule=mol,
        force_terms=["RepulsionCGForce"],
        params=params,
        box=box,
        cutoff=cutoff,
        exclusions=0,
        cutoff_mode=cutoff_mode,
    )


def _finite_diff_forces(ens, pos, h=1e-6):
    fd = torch.zeros_like(pos)
    for i in range(pos.shape[0]):
        for d in range(3):
            xp = pos.clone()
            xm = pos.clone()
            xp[i, d] += h
            xm[i, d] -= h
            ens.set_positions(xp)
            ep = float(ens.energy.sum())
            ens.set_positions(xm)
            em = float(ens.energy.sum())
            fd[i, d] = -(ep - em) / (2.0 * h)
    ens.set_positions(pos)
    return fd


def test_cutoff_modes_finite_differences_periodic_vacuum_and_mixed():
    """F == -grad(E) to < 1e-9 for 'shift' and 'force_shift' (periodic, vacuum, mixed cutoff=None)."""
    for mode in ("shift", "force_shift"):
        # 1. Single periodic system with cutoff
        s_per, x_per = make_system(
            10, 11, ["RepulsionCGForce"], cutoff=8.5, side=22.0, cutoff_mode=mode
        )
        ens_per = build_ensemble([(s_per, x_per)])
        fd_per = _finite_diff_forces(ens_per, x_per)
        assert torch.allclose(ens_per.forces, fd_per, atol=1e-9, rtol=1e-9), mode

        # 2. Single vacuum system with cutoff
        s_vac_cut, x_vac_cut = make_system(
            9, 12, ["RepulsionCGForce"], cutoff=7.5, side=None, cutoff_mode=mode
        )
        ens_vac_cut = build_ensemble([(s_vac_cut, x_vac_cut)])
        fd_vac_cut = _finite_diff_forces(ens_vac_cut, x_vac_cut)
        assert torch.allclose(ens_vac_cut.forces, fd_vac_cut, atol=1e-9, rtol=1e-9), mode

        # 3. Mixed-cutoff batch: periodic with cutoff + vacuum with cutoff=None (inf in cutoff tensor)
        s_vac_inf, x_vac_inf = make_system(
            8, 13, ["RepulsionCGForce"], cutoff=None, side=None, cutoff_mode="hard"
        )
        ens_mixed = build_ensemble([(s_per, x_per), (s_vac_inf, x_vac_inf)])
        assert torch.isfinite(ens_mixed.energy).all() and torch.isfinite(ens_mixed.forces).all()
        fd_mixed = _finite_diff_forces(ens_mixed, torch.cat([x_per, x_vac_inf], dim=0))
        assert torch.allclose(ens_mixed.forces, fd_mixed, atol=1e-9, rtol=1e-9), mode

        # Vacuum system (cutoff=None) inside the mixed batch must match isolated unshifted vacuum
        ens_vac_alone = build_ensemble([(s_vac_inf, x_vac_inf)])
        assert abs(float(ens_mixed.energy[1] - ens_vac_alone.energy[0])) < 1e-12, mode
        f_mixed_1 = ens_mixed.split_by_system(ens_mixed.forces)[1]
        assert torch.allclose(f_mixed_1, ens_vac_alone.forces, atol=1e-12, rtol=1e-12), mode

        # Periodic system inside mixed batch must match isolated periodic system
        assert abs(float(ens_mixed.energy[0] - ens_per.energy[0])) < 1e-12, mode
        f_mixed_0 = ens_mixed.split_by_system(ens_mixed.forces)[0]
        assert torch.allclose(f_mixed_0, ens_per.forces, atol=1e-12, rtol=1e-12), mode

        # 4. Direct scalar cutoff on RepulsionCGForce
        force = ens_per.force_modules[0]
        scalar_force = RepulsionCGForce(
            term_to_pair=force.term_to_pair.clone(),
            global_atom_idx=force.global_atom_idx.clone(),
            term_to_system=force.term_to_system.clone(),
            term_to_param_idx=None,
            atom_types=force.atom_types.clone(),
            kwarg_params={"coef": force.coef.clone(), "cutoff": 8.5, "cutoff_mode": mode},
        )
        e_sc, f_sc = scalar_force(ens_per, inplace=False)
        assert torch.allclose(e_sc, ens_per.energy, atol=1e-12, rtol=1e-12), mode
        assert torch.allclose(f_sc, ens_per.forces, atol=1e-12, rtol=1e-12), mode


def test_cutoff_modes_continuity_at_cutoff():
    """Verify exact C^0 ('shift') and C^1 ('force_shift') continuity at r = rc +/- eps."""
    rc = 5.0
    eps = 1e-6

    def eval_at(mode, r):
        s = _two_bead_system(cutoff=rc, cutoff_mode=mode, side=20.0)
        pos = torch.tensor([[0.0, 0.0, 0.0], [r, 0.0, 0.0]], dtype=DTYPE)
        ens = build_ensemble([(s, pos)])
        # Atom 0 is at x=0, atom 1 is at x=r -> repulsive force on atom 1 is along +x
        return float(ens.energy[0]), float(ens.forces[1, 0])

    # Analytical B = 4 * eps * sigma^6 for CAW (sigma=4.4, eps=0.5)
    b_val = 4.0 * 0.5 * (4.4 ** 6)
    e_hard_in, f_hard_in = eval_at("hard", rc - eps)
    e_hard_out, f_hard_out = eval_at("hard", rc + eps)
    assert abs(e_hard_in - b_val * (rc - eps) ** -6) < 1e-12
    assert abs(f_hard_in - 6.0 * b_val * (rc - eps) ** -7) < 1e-12
    assert e_hard_in > 0.5 and f_hard_in > 0.5
    assert e_hard_out == 0.0 and f_hard_out == 0.0

    # 'shift': energy -> 0 continuously, force unchanged from 'hard'
    e_sh_in, f_sh_in = eval_at("shift", rc - eps)
    e_sh_out, f_sh_out = eval_at("shift", rc + eps)
    assert 0.0 < e_sh_in < 1e-4, e_sh_in
    assert abs(f_sh_in - f_hard_in) < 1e-12
    assert e_sh_out == 0.0 and f_sh_out == 0.0

    # 'force_shift': BOTH energy and force -> 0 continuously, repulsive for r < rc
    e_fs_mid, f_fs_mid = eval_at("force_shift", 4.0)
    assert e_fs_mid > 0.0 and f_fs_mid > 0.0
    e_fs_in, f_fs_in = eval_at("force_shift", rc - eps)
    e_fs_out, f_fs_out = eval_at("force_shift", rc + eps)
    assert 0.0 <= e_fs_in < 1e-9, e_fs_in
    assert 0.0 < f_fs_in < 1e-4, f_fs_in
    assert e_fs_out == 0.0 and f_fs_out == 0.0


def test_force_shift_nve_energy_conservation_across_cutoff():
    """Two beads crossing r = rc under NVE conserve total energy under 'force_shift' vs jump under 'hard'."""
    rc = 5.0
    pos0 = torch.tensor([[0.0, 0.0, 0.0], [4.4, 0.0, 0.0]], dtype=DTYPE)
    # Initial outward velocity so the pair cleanly crosses r = 5.0 Å
    vel0 = torch.tensor([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]], dtype=DTYPE)

    def run_nve(mode):
        s = _two_bead_system(cutoff=rc, cutoff_mode=mode, side=30.0)
        ens = Ensemble([s], dtype=DTYPE)
        ens.set_positions(pos0)
        ens.set_velocities(vel0)
        vv = VelocityVerletIntegrator(dt=0.5, ensemble=ens)

        def total_e():
            ke = 0.5 * float((ens.masses * (ens.velocities ** 2).sum(dim=-1, keepdim=True)).sum())
            return float(ens.energy[0]) + ke

        e0 = total_e()
        e_min, e_max = e0, e0
        for _ in range(500):
            vv()
            et = total_e()
            e_min = min(e_min, et)
            e_max = max(e_max, et)
        final_r = float(ens.pairs_distances[0])
        assert final_r > rc + 0.5, f"{mode}: pair did not cross cutoff (r={final_r})"
        return e_max - e_min

    drift_hard = run_nve("hard")
    drift_fs = run_nve("force_shift")
    assert drift_hard > 0.5, f"expected large hard-cutoff energy jump, got {drift_hard}"
    assert drift_fs < 1e-5, f"expected tight force_shift NVE conservation, got {drift_fs}"


def test_cutoff_modes_dtype_and_device_migration():
    """Shifted cutoff buffers stay non-persistent and preserve full float64 precision after .double()/.to()."""
    for mode in ("shift", "force_shift"):
        s_per, x_per = make_system(
            8, 21, ["RepulsionCGForce"], cutoff=8.5, side=22.0, cutoff_mode=mode
        )
        s_vac, x_vac = make_system(
            6, 22, ["RepulsionCGForce"], cutoff=None, side=None
        )
        pos64 = torch.cat([x_per, x_vac], dim=0)

        # Fresh float64 reference
        ref = Ensemble([s_per, s_vac], dtype=torch.float64)
        ref.set_positions(pos64)

        # Start in float32, cast to float64 via .double(), set float64 positions
        ens = Ensemble([s_per, s_vac], dtype=torch.float32)
        force = ens.force_modules[0]
        sd = force.state_dict()
        assert "cutoff" in sd
        for scratch in ("_rc_inv6", "_rc_inv7", "_rc_finite_cutoff", "cutoff_mask"):
            assert scratch not in sd, f"{scratch} leaked into state_dict"

        ens.double()
        ens.set_positions(pos64)
        assert force._rc_inv6.dtype == torch.float64
        # _rc_inv6 / _rc_inv7 must be recomputed in full float64 (rel err < 1e-14, not float32 ~1e-7)
        expected_inv6 = 8.5 ** -6
        assert abs(float(force._rc_inv6[0]) - expected_inv6) / expected_inv6 < 1e-14, mode
        if mode == "force_shift":
            assert force._rc_inv7.dtype == torch.float64
            assert force._rc_finite_cutoff.dtype == torch.float64
            expected_inv7 = 8.5 ** -7
            assert abs(float(force._rc_inv7[0]) - expected_inv7) / expected_inv7 < 1e-14, mode
        # Matches fresh float64 reference to float32-coef tolerance (coef started in float32)
        assert torch.allclose(ens.energy, ref.energy, atol=1e-5, rtol=1e-6), mode
        assert torch.allclose(ens.forces, ref.forces, atol=1e-5, rtol=1e-6), mode

        # Round-trip back to float32
        ens.float()
        ens.compute_forces()
        assert ens.energy.dtype == torch.float32 and torch.isfinite(ens.energy).all()

        # CUDA migration if available (exact float64 parity against CPU ref)
        if torch.cuda.is_available():
            ref_cuda = Ensemble([s_per, s_vac], dtype=torch.float64)
            ref_cuda.to(device="cuda")
            ref_cuda.set_positions(pos64)
            assert ref_cuda.energy.device.type == "cuda"
            assert torch.allclose(ref_cuda.energy.cpu(), ref.energy, atol=1e-12, rtol=1e-12), mode
            assert torch.allclose(ref_cuda.forces.cpu(), ref.forces, atol=1e-12, rtol=1e-12), mode
            ref_cuda.to(device="cpu")


def test_cutoff_modes_validation_and_mixed_error():
    """Invalid cutoff_mode and conflicting finite-cutoff modes across systems raise ValueError."""
    s_default = _two_bead_system(cutoff=5.0)
    assert s_default.cutoff_mode == "hard"

    # Invalid cutoff_mode on System
    for bad in ("smooth", "SHIFT", 123, None):
        try:
            _two_bead_system(cutoff=5.0, cutoff_mode=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for System cutoff_mode={bad!r}")

    # Invalid cutoff_mode directly on RepulsionCGForce
    try:
        RepulsionCGForce(
            term_to_pair=torch.tensor([0]),
            global_atom_idx=torch.tensor([[0, 1]]),
            term_to_system=torch.tensor([0]),
            term_to_param_idx=None,
            atom_types=torch.tensor([0, 0]),
            kwarg_params={"coef": torch.tensor([1.0]), "cutoff": 5.0},
            cutoff_mode="invalid",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for invalid RepulsionCGForce cutoff_mode")

    # Conflicting cutoff_modes on two finite-cutoff systems in one Ensemble
    s_sh = _two_bead_system(cutoff=5.0, cutoff_mode="shift")
    s_fs = _two_bead_system(cutoff=5.0, cutoff_mode="force_shift")
    try:
        Ensemble([s_sh, s_fs], dtype=DTYPE)
    except ValueError as e:
        assert "cutoff_mode" in str(e), str(e)
    else:
        raise AssertionError("expected ValueError for mixed cutoff_modes in one Ensemble")


if __name__ == "__main__":
    run_tests(globals())
