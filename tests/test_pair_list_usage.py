"""The O(N^2) all-pairs list is only built for systems with a force that uses it
(RepulsionCGForce); bonded-only and NNP-only systems get no pairs."""
import torch

from _helpers import ALL_FORCES, DTYPE, build_ensemble, chain, make_system, run_tests, system_from_molecule
from fiumd.ensembles import Ensemble

BONDED = ["BondForce", "DihedralForce"]


def test_bonded_only_ensemble_has_no_pairs():
    ens = build_ensemble([make_system(30, 1, BONDED), make_system(20, 2, ["BondForce"])])
    assert ens.n_pairs == 0 and ens.pairs_distances.numel() == 0
    assert torch.isfinite(ens.energy).all()


def test_pairs_only_for_systems_that_need_them():
    items = [make_system(30, 1, BONDED), make_system(12, 2, ALL_FORCES), make_system(9, 3, BONDED)]
    ens = build_ensemble(items)
    assert ens.n_pairs == 12 * 11 // 2
    assert torch.equal(ens.pair_to_system.unique(), torch.tensor([1]))
    forces = ens.split_by_system(ens.forces)
    for k, item in enumerate(items):          # unchanged results per system
        alone = build_ensemble([item])
        assert abs(float(ens.energy[k] - alone.energy[0])) < 1e-9, k
        assert float((forces[k] - alone.forces).abs().max()) < 1e-9, k


def test_bonded_energy_same_with_or_without_pair_list():
    s_bonded, xyz = make_system(15, 4, BONDED)
    s_other, xyz_other = make_system(10, 5, ALL_FORCES)
    without = build_ensemble([(s_bonded, xyz)])
    with_pairs = build_ensemble([(s_bonded, xyz), (s_other, xyz_other)])
    assert without.n_pairs == 0 and with_pairs.n_pairs > 0
    assert float(without.energy[0]) == float(with_pairs.energy[0])


def test_nnp_only_large_system_has_no_pairs():
    """E.g. AMARO-like: no classical forces, only the NNP. 5000 beads would need
    ~12.5 M pairs (~1.8 GB in fp32) if the pair list were built."""
    from test_boundaries import _tiny_tensornet
    mol, _ = chain(5000, 0)
    s = system_from_molecule(mol, [], ["Bonds"], side=None)
    z = torch.arange(5000) % 5 + 1
    ens = Ensemble([s], dtype=DTYPE, nnp_model=_tiny_tensornet(), nnp_embeddings=z)
    assert ens.n_pairs == 0 and len(ens.force_modules) == 1
    xyz = torch.randn(5000, 3, dtype=DTYPE) * 40.0
    ens.set_positions(xyz)
    assert torch.isfinite(ens.energy).all() and torch.isfinite(ens.forces).all()


if __name__ == "__main__":
    run_tests(globals())
