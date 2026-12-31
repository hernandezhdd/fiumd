"""Tests for PyTorch nn.Module buffer registration and .to(device, dtype) safety."""
import pytest
import torch
import torch.nn as nn

from _helpers import ALL_FORCES, make_system, run_tests
from fiumd.ensembles import Ensemble
from fiumd.forces import ExternalNNPForce
from fiumd.integrator import (
    BAOABLangevinIntegrator,
    LangevinThermostat,
    VelocityVerletIntegrator,
)
from fiumd.wrapper import WrapperEnsemble


class _MockTorchMDNet(nn.Module):
    """Minimal TorchMD-Net-compatible module sensitive to parameter/input dtype and q/s."""

    def __init__(self, cutoff_upper=12.0):
        super().__init__()
        self.cutoff_upper = cutoff_upper
        self.weight = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def forward(self, z, pos, batch, box=None, q=None, s=None):
        nsys = int(batch.max().item()) + 1
        # Matrix/scalar op using self.weight will fail if pos.dtype != self.weight.dtype
        per_atom = self.weight * (pos ** 2).sum(dim=-1)
        energy = torch.zeros(nsys, device=pos.device, dtype=pos.dtype)
        energy.index_add_(0, batch, per_atom)
        if box is not None:
            energy = energy + 1e-4 * box.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        if q is not None:
            energy = energy + 0.01 * q
        if s is not None:
            energy = energy + 0.02 * s
        return energy.unsqueeze(-1), None


class _MockExternalModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def forward(self, pos, batch, box):
        nsys = int(batch.max().item()) + 1
        per_atom = self.scale * (pos ** 2).sum(dim=-1)
        energy = torch.zeros(nsys, device=pos.device, dtype=pos.dtype)
        energy.index_add_(0, batch, per_atom)
        return energy


def _make_mixed_ensemble(dtype=torch.float32, nnp_kind="torchmdnet"):
    s0, x0 = make_system(6, 1, ALL_FORCES, side=30.0, cutoff=10.0)
    s1, x1 = make_system(5, 2, ["BondForce", "RepulsionCGForce"], side=None)
    s2, x2 = make_system(4, 3, ["BondForce"], side=None)  # no pair list for s2
    systems = [s0, s1, s2]
    pos = torch.cat([x0, x1, x2], dim=0).to(dtype=dtype)

    if nnp_kind == "torchmdnet":
        nnp = _MockTorchMDNet(cutoff_upper=12.0)
        emb = torch.ones(sum(s.natoms for s in systems), dtype=torch.long)
        ens = Ensemble(
            systems,
            device="cpu",
            dtype=dtype,
            nnp_model=nnp,
            nnp_embeddings=emb,
            nnp_charges=[1.0, 0.0, -1.0],
            nnp_spins=[0.0, 1.0, 0.0],
        )
    elif nnp_kind == "external_module":
        nnp = ExternalNNPForce(_MockExternalModule())
        ens = Ensemble(systems, device="cpu", dtype=dtype, nnp_model=nnp)
    elif nnp_kind == "external_callable":
        def fn(p, batch, box):
            nsys = int(batch.max().item()) + 1
            e = torch.zeros(nsys, device=p.device, dtype=p.dtype)
            e.index_add_(0, batch, 0.05 * (p ** 2).sum(dim=-1))
            return e

        nnp = ExternalNNPForce(fn)
        ens = Ensemble(systems, device="cpu", dtype=dtype, nnp_model=nnp)
    else:
        ens = Ensemble(systems, device="cpu", dtype=dtype)

    ens.set_positions(pos)
    ens.set_velocities(torch.full_like(pos, 0.01))
    return ens


def test_ensemble_buffers_and_dtype_roundtrip_with_torchmdnet():
    """Ensemble + classical forces + TorchMDNetForce round-trip float32 -> float64 -> float32 cleanly."""
    ens = _make_mixed_ensemble(dtype=torch.float32, nnp_kind="torchmdnet")
    assert isinstance(ens.total_atoms, int) and ens.total_atoms == 15

    # Check persistent vs non-persistent buffer separation in state_dict
    sd = ens.state_dict()
    for persistent_name in (
        "natoms_per_system",
        "atom_offsets",
        "atom_to_system",
        "atom_type_indices",
        "masses",
        "inv_masses",
        "positions",
        "velocities",
        "forces",
        "energy",
        "box",
        "periodic",
        "global_pair_idx",
        "pair_to_system",
    ):
        assert persistent_name in sd, f"{persistent_name} missing from state_dict"
    for scratch_name in (
        "_box_expanded",
        "_pair_nonperiodic",
        "_box_vectors",
        "pairs_distances",
        "pairs_unitvec",
        "pairs_relative_positions",
        "_pbc_offset",
    ):
        assert scratch_name not in sd, f"scratch buffer {scratch_name} leaked into state_dict"

    # Cast to float64 via .to(torch.float64)
    ens.to(dtype=torch.float64)
    assert ens.dtype == torch.float64
    assert ens.positions.dtype == torch.float64
    assert ens.velocities.dtype == torch.float64
    assert ens.forces.dtype == torch.float64
    assert ens.energy.dtype == torch.float64
    assert ens.masses.dtype == torch.float64
    assert ens.inv_masses.dtype == torch.float64
    assert ens.box.dtype == torch.float64
    assert ens._box_expanded.dtype == torch.float64
    assert ens._box_vectors.dtype == torch.float64
    assert ens.pairs_distances.dtype == torch.float64
    assert ens.periodic.dtype == torch.bool
    assert ens._pair_nonperiodic.dtype == torch.bool
    assert ens.global_pair_idx.dtype == torch.long

    # TorchMDNetForce synced its .dtype and buffers
    nnp_force = ens.force_modules[-1]
    assert nnp_force.dtype == torch.float64
    assert nnp_force.box.dtype == torch.float64
    assert nnp_force.charges.dtype == torch.float64
    assert nnp_force.spins.dtype == torch.float64
    assert nnp_force.embeddings.dtype == torch.long

    # Geometry, compute_forces (inplace=True/False), set_positions, set_box all work in float64
    ens._update_pairs_geometry_()
    ens.compute_forces(inplace=True)
    assert ens.energy.dtype == torch.float64 and torch.isfinite(ens.energy).all()
    assert ens.forces.dtype == torch.float64 and torch.isfinite(ens.forces).all()

    out = ens.compute_forces(inplace=False)
    for name, (e, f) in out.items():
        assert e.dtype == torch.float64 and f.dtype == torch.float64, name

    # set_box updates classical box and NNP box in float64 without breaking buffer registration
    new_box = torch.tensor([[35.0, 35.0, 35.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    ens.set_box(new_box)
    assert ens.box.dtype == torch.float64
    assert float(nnp_force.box[0, 0, 0]) == 35.0
    assert nnp_force.box.dtype == torch.float64

    # set_positions / set_velocities keep buffers registered (same tensor identity)
    pos_buf = ens.positions
    vel_buf = ens.velocities
    ens.set_positions(ens.positions + 0.01)
    ens.set_velocities(ens.velocities * 0.5)
    assert ens.positions is pos_buf
    assert ens.velocities is vel_buf

    # Cast back to float32 via .float()
    ens.float()
    assert ens.dtype == torch.float32
    assert nnp_force.dtype == torch.float32
    ens._update_pairs_geometry_()
    ens.compute_forces()
    assert ens.energy.dtype == torch.float32 and ens.forces.dtype == torch.float32


def test_external_nnp_dtype_sync_module_and_callable():
    """ExternalNNPForce syncs dtype for both nn.Module and plain callable models."""
    for kind in ("external_module", "external_callable"):
        ens = _make_mixed_ensemble(dtype=torch.float32, nnp_kind=kind)
        nnp_force = ens.force_modules[-1]
        assert nnp_force.dtype == torch.float32

        ens.double()
        assert ens.dtype == torch.float64
        assert nnp_force.dtype == torch.float64
        ens._update_pairs_geometry_()
        ens.compute_forces()
        assert ens.energy.dtype == torch.float64 and torch.isfinite(ens.energy).all()
        assert ens.forces.dtype == torch.float64 and torch.isfinite(ens.forces).all()

        ens.float()
        assert nnp_force.dtype == torch.float32
        ens.compute_forces()
        assert ens.energy.dtype == torch.float32

    # Unbound ExternalNNPForce(dtype=None) keeps dtype=None on .to(device)
    unbound = ExternalNNPForce(lambda p, b, box: (p ** 2).sum(dim=-1))
    assert unbound.dtype is None
    unbound.to("cpu")
    assert unbound.dtype is None


def test_integrators_and_thermostat_buffers_and_to_dtype():
    """VelocityVerletIntegrator, LangevinThermostat, and BAOABLangevinIntegrator support .to(dtype)."""
    # 1. VelocityVerletIntegrator + LangevinThermostat
    ens1 = _make_mixed_ensemble(dtype=torch.float32, nnp_kind="torchmdnet")
    vv = VelocityVerletIntegrator(dt=0.5, ensemble=ens1)
    lang = LangevinThermostat(gamma=1.0, temperature=300.0, dt=0.5, ensemble=ens1)

    vv_sd = vv.state_dict()
    assert "_dt" in vv_sd
    for scratch in ("_dt_per_atom", "dv", "dx"):
        assert scratch not in vv_sd

    lang_sd = lang.state_dict()
    for p in ("_gamma", "_temperature", "_dt"):
        assert p in lang_sd
    for scratch in ("_gamma_per_atom", "_temperature_per_atom", "_dt_per_atom",
                    "_exp_factor", "_noise_std", "_noise"):
        assert scratch not in lang_sd

    # Cast to float64 and step; setters must work in the new dtype
    vv.to(dtype=torch.float64)
    lang.to(dtype=torch.float64)
    assert vv._dtype == torch.float64 and vv._dt.dtype == torch.float64 and vv.dv.dtype == torch.float64
    assert lang._dtype == torch.float64 and lang._noise.dtype == torch.float64
    assert lang._exp_factor.dtype == torch.float64 and lang._noise_std.dtype == torch.float64
    assert ens1.dtype == torch.float64

    vv.set_dt(0.75)
    lang.set_dt(0.75)
    lang.set_gamma(2.0)
    lang.set_temperature(320.0)
    for _ in range(3):
        vv()
        lang()
    assert ens1.positions.dtype == torch.float64 and torch.isfinite(ens1.positions).all()
    assert ens1.velocities.dtype == torch.float64 and torch.isfinite(ens1.velocities).all()

    # 2. BAOABLangevinIntegrator
    ens2 = _make_mixed_ensemble(dtype=torch.float32, nnp_kind="torchmdnet")
    baoab = BAOABLangevinIntegrator(gamma=1.5, temperature=300.0, dt=0.5, ensemble=ens2)
    baoab_sd = baoab.state_dict()
    for p in ("_gamma", "_temperature", "_dt"):
        assert p in baoab_sd
    for scratch in ("_gamma_per_atom", "_temperature_per_atom", "_dt_per_atom",
                    "_exp_factor", "_noise_std", "_noise", "dv", "dx"):
        assert scratch not in baoab_sd

    baoab.double()
    assert baoab._dtype == torch.float64 and ens2.dtype == torch.float64
    assert baoab._noise_std.dtype == torch.float64 and baoab.dv.dtype == torch.float64
    baoab.set_gamma(torch.tensor([1.0, 2.0, 0.5]))
    baoab.set_temperature(torch.tensor([250.0, 300.0, 350.0]))
    baoab.set_dt(torch.tensor([0.5, 0.75, 1.0]))
    for _ in range(3):
        baoab()
    assert ens2.positions.dtype == torch.float64 and torch.isfinite(ens2.positions).all()

    # Cast back to float32 and step again
    baoab.float()
    assert baoab._dtype == torch.float32 and ens2.dtype == torch.float32
    baoab()
    assert ens2.positions.dtype == torch.float32 and torch.isfinite(ens2.positions).all()


def test_wrapper_ensemble_dtypes_and_to():
    """WrapperEnsemble keeps long index tensors (even when empty) and handles .to(dtype)."""
    ens = _make_mixed_ensemble(dtype=torch.float32, nnp_kind=None)
    wrapper = WrapperEnsemble(ens)
    for groups, ng in zip(wrapper.groups_per_system, wrapper.nongrouped_per_system):
        assert ng.dtype == torch.long
        for g in groups:
            assert g.dtype == torch.long

    wrapper.to(dtype=torch.float64)
    assert ens.dtype == torch.float64
    for groups, ng in zip(wrapper.groups_per_system, wrapper.nongrouped_per_system):
        assert ng.dtype == torch.long
        for g in groups:
            assert g.dtype == torch.long
    wrapper()
    assert torch.isfinite(ens.positions).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_device_migration_end_to_end():
    """Moving Ensemble + BAOABLangevinIntegrator + WrapperEnsemble CPU -> CUDA -> CPU works."""
    ens = _make_mixed_ensemble(dtype=torch.float32, nnp_kind="torchmdnet")
    baoab = BAOABLangevinIntegrator(gamma=1.0, temperature=300.0, dt=0.5, ensemble=ens)
    wrapper = WrapperEnsemble(ens)

    baoab.to(device="cuda", dtype=torch.float64)
    wrapper.to(device="cuda")
    assert ens.device.type == "cuda" and ens.dtype == torch.float64
    assert baoab._device.type == "cuda" and baoab._dtype == torch.float64
    assert ens.force_modules[-1].dtype == torch.float64
    assert ens.force_modules[-1].embeddings.device.type == "cuda"
    assert wrapper.nongrouped_per_system[0].device.type == "cuda"

    baoab()
    wrapper()
    assert ens.positions.device.type == "cuda" and torch.isfinite(ens.positions).all()

    baoab.to(device="cpu", dtype=torch.float32)
    wrapper.to(device="cpu")
    assert ens.device.type == "cpu" and ens.dtype == torch.float32
    baoab()
    assert ens.positions.device.type == "cpu" and torch.isfinite(ens.positions).all()


def test_nnp_autograd_works_inside_torch_no_grad_and_inplace_false_isolation():
    """TorchMDNetForce and ExternalNNPForce compute non-zero forces even inside torch.no_grad()."""
    for kind in ("torchmdnet", "external_module", "external_callable"):
        ens = _make_mixed_ensemble(dtype=torch.float64, nnp_kind=kind)
        ens.compute_forces(inplace=True)
        ref_e = ens.energy.clone()
        ref_f = ens.forces.clone()

        # Calling inside torch.no_grad() must reproduce exact energy and forces
        with torch.no_grad():
            ens.compute_forces(inplace=True)
            assert torch.allclose(ens.energy, ref_e, atol=1e-13, rtol=1e-13), kind
            assert torch.allclose(ens.forces, ref_f, atol=1e-13, rtol=1e-13), kind

            # inplace=False must not mutate ensemble.energy / ensemble.forces and must sum to total
            sentinel_e = ens.energy.clone()
            sentinel_f = ens.forces.clone()
            ens.energy.fill_(999.0)
            ens.forces.fill_(999.0)
            out = ens.compute_forces(inplace=False)
            assert torch.all(ens.energy == 999.0) and torch.all(ens.forces == 999.0)
            sum_e = sum(e for e, _ in out.values())
            sum_f = sum(f for _, f in out.values())
            assert torch.allclose(sum_e, sentinel_e, atol=1e-13, rtol=1e-13), kind
            assert torch.allclose(sum_f, sentinel_f, atol=1e-13, rtol=1e-13), kind


def test_python_list_inputs_preserve_float64_and_apply_refreshes_pair_geometry():
    """Python list box/set_box/nnp_charges preserve float64 precision; .double() refreshes pair geometry."""
    from _helpers import FakeFF, chain
    from fiumd.parameters import Parameters
    from fiumd.systems import System

    side_val = 35.12345678901234
    q_val = 1.123456789012345
    mol, _ = chain(6, 9)
    params = Parameters(FakeFF(), mol, ["Bonds", "RepulsionCG"], precision=torch.float64)
    sys_obj = System(molecule=mol, force_terms=["BondForce", "RepulsionCGForce"],
                     params=params, box=[side_val, side_val, side_val], cutoff=10.0)
    nnp = _MockTorchMDNet(cutoff_upper=12.0)
    ens = Ensemble(
        [sys_obj],
        device="cpu",
        dtype=torch.float64,
        nnp_model=nnp,
        nnp_embeddings=torch.ones(6, dtype=torch.long),
        nnp_charges=[q_val],
    )
    assert abs(float(ens.box[0, 0]) - side_val) < 1e-14
    assert abs(float(ens.force_modules[-1].charges[0]) - q_val) < 1e-14

    new_side = 42.98765432109876
    ens.set_box([[new_side, new_side, new_side]])
    assert abs(float(ens.box[0, 0]) - new_side) < 1e-14

    # .double() refreshes pair geometry automatically so compute_forces() works directly
    ens32 = _make_mixed_ensemble(dtype=torch.float32, nnp_kind=None)
    ens32.double()
    ens32.compute_forces()
    assert ens32.pairs_distances.dtype == torch.float64
    assert torch.isfinite(ens32.energy).all() and torch.isfinite(ens32.forces).all()

    # Parameters.to_() also moves nonbonded_params["idx"]
    if torch.cuda.is_available():
        params.to_("cuda")
        assert params.nonbonded_params["idx"].device.type == "cuda"
        params.to_("cpu")
        assert params.nonbonded_params["idx"].device.type == "cpu"


def test_ensemble_nnp_model_registered_once_without_state_dict_duplication():
    """Ensemble.nnp_model returns the original object while registering NNP weights only once."""
    # 1. No NNP
    ens_none = _make_mixed_ensemble(dtype=torch.float32, nnp_kind=None)
    assert ens_none.nnp_model is None
    assert not any(k.startswith("nnp_model") for k in ens_none.state_dict())

    # 2. Raw TorchMD-Net model wrapped in TorchMDNetForce
    ens_tmd = _make_mixed_ensemble(dtype=torch.float32, nnp_kind="torchmdnet")
    assert isinstance(ens_tmd.nnp_model, _MockTorchMDNet)
    assert ens_tmd.nnp_model is ens_tmd.force_modules[-1].model
    sd_tmd = ens_tmd.state_dict()
    assert not any(k.startswith("nnp_model") for k in sd_tmd), list(sd_tmd.keys())
    weight_keys = [k for k in sd_tmd if k.endswith(".weight")]
    assert len(weight_keys) == 1 and weight_keys[0].startswith("force_modules."), weight_keys
    assert "nnp_model" not in dict(ens_tmd.named_children())

    # Verify _apply() traverses the NNP model exactly once on .double()
    apply_calls = []
    orig_apply = ens_tmd.nnp_model._apply

    def counted_apply(fn, recurse=True):
        apply_calls.append(1)
        return orig_apply(fn, recurse=recurse)

    ens_tmd.nnp_model._apply = counted_apply
    ens_tmd.double()
    assert len(apply_calls) == 1, f"expected 1 _apply call, got {len(apply_calls)}"

    # 3. Prebuilt ExternalNNPForce(nn.Module)
    ens_ext = _make_mixed_ensemble(dtype=torch.float32, nnp_kind="external_module")
    assert isinstance(ens_ext.nnp_model, ExternalNNPForce)
    assert ens_ext.nnp_model is ens_ext.force_modules[-1]
    sd_ext = ens_ext.state_dict()
    assert not any(k.startswith("nnp_model") for k in sd_ext), list(sd_ext.keys())
    scale_keys = [k for k in sd_ext if k.endswith(".scale")]
    assert len(scale_keys) == 1 and scale_keys[0].startswith("force_modules."), scale_keys
    assert "nnp_model" not in dict(ens_ext.named_children())


if __name__ == "__main__":
    run_tests(globals())
