"""Generic ExternalNNPForce wrapper and TorchMDNetForce(inplace=False) contract."""
import torch
import torch.nn as nn

from _helpers import DTYPE, chain, make_system, run_tests, system_from_molecule
from fiumd.ensembles import Ensemble
from fiumd.forces import ExternalNNPForce


def _harmonic_well_energy(pos, batch, box):
    """Per-system E_s = 0.5 * sum_{i in s} |r_i|^2 (autograd force F_i = -r_i)."""
    nsys = int(batch.max().item()) + 1
    e_atom = 0.5 * (pos ** 2).sum(dim=-1)
    energy = torch.zeros(nsys, dtype=pos.dtype, device=pos.device)
    energy.index_add_(0, batch, e_atom)
    return energy


def test_external_nnp_callable_autograd_and_no_pairs():
    mol1, xyz1 = chain(8, 1)
    mol2, xyz2 = chain(12, 2)
    s1 = system_from_molecule(mol1, [], ["Bonds"], side=None)
    s2 = system_from_molecule(mol2, [], ["Bonds"], side=None)
    pos = torch.cat([xyz1, xyz2])

    nnp = ExternalNNPForce(_harmonic_well_energy, name="HarmonicWell")
    ens = Ensemble([s1, s2], dtype=DTYPE, nnp_model=nnp)
    assert ens.n_pairs == 0
    ens.set_positions(pos)

    expected_e = torch.tensor([0.5 * float((xyz1 ** 2).sum()), 0.5 * float((xyz2 ** 2).sum())], dtype=DTYPE)
    assert torch.allclose(ens.energy, expected_e, atol=1e-12)
    assert torch.allclose(ens.forces, -pos, atol=1e-12)

    out = ens.compute_forces(inplace=False)
    e_out, f_out = out["HarmonicWell"]
    assert e_out.shape == (2,) and not e_out.requires_grad
    assert f_out.shape == pos.shape and not f_out.requires_grad
    assert torch.allclose(e_out, expected_e, atol=1e-12)
    assert torch.allclose(f_out, -pos, atol=1e-12)


class _ScalePotential(nn.Module):
    def __init__(self, k=2.0, returns_forces=False):
        super().__init__()
        self.k = nn.Parameter(torch.tensor(float(k)))
        self.returns_forces = returns_forces

    def forward(self, pos, batch, box):
        nsys = int(batch.max().item()) + 1
        energy = torch.zeros(nsys, 1, dtype=pos.dtype, device=pos.device)
        energy.index_add_(0, batch, (0.5 * self.k * (pos ** 2).sum(dim=-1)).unsqueeze(-1))
        if self.returns_forces:
            return energy, -self.k * pos
        return energy


def test_external_nnp_module_and_returns_forces():
    s, xyz = make_system(9, 3, ["BondForce"], side=None)

    ens_bond = Ensemble([s], dtype=DTYPE)
    ens_bond.set_positions(xyz)

    for returns_forces in (False, True):
        mod = _ScalePotential(k=3.0, returns_forces=returns_forces)
        nnp = ExternalNNPForce(mod, returns_forces=returns_forces)
        ens = Ensemble([s], dtype=DTYPE, nnp_model=nnp)
        assert not mod.training
        assert all(not p.requires_grad for p in mod.parameters())
        assert mod.k.dtype == DTYPE

        ens.set_positions(xyz)
        expected_e = ens_bond.energy + 1.5 * (xyz ** 2).sum()
        expected_f = ens_bond.forces - 3.0 * xyz
        assert torch.allclose(ens.energy, expected_e, atol=1e-12)
        assert torch.allclose(ens.forces, expected_f, atol=1e-12)


def test_external_nnp_cutoff_and_set_box():
    seen_boxes = []

    def box_aware_pot(pos, batch, box):
        seen_boxes.append(None if box is None else box.detach().clone())
        # Energy depends on both pos and box diagonal so set_box changes it visibly
        scale = 1.0 if box is None else box[batch, 0, 0]
        nsys = int(batch.max().item()) + 1
        energy = torch.zeros(nsys, dtype=pos.dtype, device=pos.device)
        energy.index_add_(0, batch, 0.5 * scale * (pos ** 2).sum(dim=-1))
        return energy

    # Vacuum: box passed to external NNP must be None
    s_vac, xyz_vac = make_system(6, 4, [], side=None)
    ens_vac = Ensemble([s_vac], dtype=DTYPE, nnp_model=ExternalNNPForce(box_aware_pot, cutoff=6.0))
    ens_vac.set_positions(xyz_vac)
    assert seen_boxes[-1] is None

    # Periodic: cutoff > min(box)/2 raises in __init__ and in set_box
    s_small, _ = make_system(6, 5, [], side=10.0)
    try:
        Ensemble([s_small], dtype=DTYPE, nnp_model=ExternalNNPForce(box_aware_pot, cutoff=6.0))
    except ValueError as e:
        assert "NNP cutoff 6" in str(e)
    else:
        raise AssertionError("expected ValueError for ExternalNNPForce cutoff > half box")

    s_ok, xyz_ok = make_system(6, 6, [], side=14.0)
    ens = Ensemble([s_ok], dtype=DTYPE, nnp_model=ExternalNNPForce(box_aware_pot, cutoff=6.0))
    ens.set_positions(xyz_ok)
    e_14 = float(ens.energy[0])

    try:
        ens.set_box(torch.tensor([[10.0] * 3], dtype=DTYPE))
    except ValueError as e:
        assert "NNP cutoff 6" in str(e)
    else:
        raise AssertionError("expected ValueError on set_box")

    ens.set_box(torch.tensor([[28.0] * 3], dtype=DTYPE))
    assert abs(float(ens.energy[0]) - 2.0 * e_14) < 1e-11
    assert torch.allclose(seen_boxes[-1][0], torch.eye(3, dtype=DTYPE) * 28.0)


def test_torchmdnet_inplace_false_shape_and_detached():
    from test_boundaries import _tiny_tensornet

    model = _tiny_tensornet(cutoff=5.0)
    for n_sys in (1, 2):
        items = [make_system(8 + k, k + 1, ["BondForce"], side=None) for k in range(n_sys)]
        systems = [s for s, _ in items]
        z = torch.cat([torch.arange(s.natoms) % 5 + 1 for s in systems])
        ens = Ensemble(systems, dtype=DTYPE, nnp_model=model, nnp_embeddings=z)
        ens.set_positions(torch.cat([x for _, x in items]))

        res = ens.compute_forces(inplace=False)
        e_nnp, f_nnp = res["TorchMDNet"]
        assert e_nnp.shape == (n_sys,)
        assert not e_nnp.requires_grad and not f_nnp.requires_grad
        e_tot = res["Bond"][0] + e_nnp
        f_tot = res["Bond"][1] + f_nnp
        assert torch.allclose(e_tot, ens.energy, atol=1e-12)
        assert torch.allclose(f_tot, ens.forces, atol=1e-12)


def test_missing_nnp_embeddings_raises_clear_error():
    s, _ = make_system(6, 7, [], side=None)
    try:
        Ensemble([s], dtype=DTYPE, nnp_model=nn.Linear(3, 1))
    except ValueError as e:
        assert "nnp_embeddings" in str(e) and "ExternalNNPForce" in str(e)
    else:
        raise AssertionError("expected ValueError when nnp_embeddings is None")


def test_torchmdnet_embeddings_cast_and_validation():
    import numpy as np
    from test_boundaries import _tiny_tensornet

    model = _tiny_tensornet(cutoff=5.0)
    s, xyz = make_system(8, 8, [], side=None)
    z_long = torch.arange(s.natoms, dtype=torch.long) % 5 + 1
    ref = Ensemble([s], dtype=DTYPE, nnp_model=model, nnp_embeddings=z_long)
    ref.set_positions(xyz)

    for z_in in (z_long.to(torch.int32), z_long.numpy().astype(np.int32)):
        ens = Ensemble([s], dtype=DTYPE, nnp_model=model, nnp_embeddings=z_in)
        assert ens.force_modules[0].embeddings.dtype == torch.long
        ens.set_positions(xyz)
        assert torch.equal(ens.energy, ref.energy)
        assert torch.equal(ens.forces, ref.forces)

    for bad_dtype in (z_long.to(torch.float32), torch.ones(s.natoms, dtype=torch.bool)):
        try:
            Ensemble([s], dtype=DTYPE, nnp_model=model, nnp_embeddings=bad_dtype)
        except TypeError as e:
            assert "integer dtype" in str(e)
        else:
            raise AssertionError(f"expected TypeError for dtype {bad_dtype.dtype}")

    for bad_shape in (z_long[:-1], z_long.unsqueeze(-1)):
        try:
            Ensemble([s], dtype=DTYPE, nnp_model=model, nnp_embeddings=bad_shape)
        except ValueError as e:
            assert "1-D with length" in str(e)
        else:
            raise AssertionError(f"expected ValueError for shape {tuple(bad_shape.shape)}")


if __name__ == "__main__":
    run_tests(globals())
