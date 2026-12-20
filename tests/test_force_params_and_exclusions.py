"""Clear errors for forces with nothing to compute, and topology-based exclusions."""
import torch

from _helpers import (ALL_FORCES, ALL_PARAM_TERMS, build_ensemble, chain, make_system,
                      molecule_from_bonds, run_tests, system_from_molecule)


def _expect_value_error(fn, *fragments):
    try:
        fn()
    except ValueError as e:
        msg = str(e)
        for f in fragments:
            assert f in msg, f"{f!r} not in error message: {msg}"
        return
    raise AssertionError("expected ValueError")


def test_bondforce_molecule_without_bonds():
    mol, _ = chain(6, 1)
    mol.bonds = mol.bonds[:0]
    mol.dihedrals = mol.dihedrals[:0]
    _expect_value_error(lambda: system_from_molecule(mol, ["BondForce", "RepulsionCGForce"]),
                        "'BondForce'", "molecule has no bonds")


def test_dihedralforce_three_bead_chain():
    mol, _ = chain(3, 2)
    _expect_value_error(lambda: system_from_molecule(mol, ["BondForce", "DihedralForce"]),
                        "'DihedralForce'", "molecule has no dihedrals")


def test_bondforce_parameters_without_bonds_term():
    mol, _ = chain(6, 3)
    _expect_value_error(lambda: system_from_molecule(mol, ["BondForce"], ["RepulsionCG"]),
                        "'BondForce'", "'Bonds'")


def test_repulsion_parameters_without_repulsion_term():
    mol, _ = chain(6, 3)
    _expect_value_error(lambda: system_from_molecule(mol, ["RepulsionCGForce"], ["Bonds"]),
                        "'RepulsionCGForce'", "'RepulsionCG'")


def test_exclusions_do_not_depend_on_bond_params():
    """Repulsion excludes bonded pairs from the topology even without bond parameters."""
    mol, xyz = chain(10, 4)
    energies = []
    for param_terms in (ALL_PARAM_TERMS, ["RepulsionCG"]):
        s = system_from_molecule(mol, ["RepulsionCGForce"], param_terms)
        assert s.exclusion_pairs().shape == (len(mol.bonds), 2)
        energies.append(float(build_ensemble([(s, xyz)]).energy[0]))
    assert energies[0] == energies[1]


def test_single_bead_repulsion_only_with_full_system():
    mol1, xyz1 = chain(1, 5)
    s1 = system_from_molecule(mol1, ["RepulsionCGForce"], ["RepulsionCG"])
    s2, xyz2 = make_system(8, 6, ALL_FORCES)
    ens = build_ensemble([(s1, xyz1), (s2, xyz2)])
    assert float(ens.energy[0]) == 0.0
    assert torch.isfinite(ens.energy).all()


def test_parameters_info_methods():
    import io
    from contextlib import redirect_stdout

    s, _ = make_system(5, 7, ALL_FORCES)
    buf = io.StringIO()
    with redirect_stdout(buf):
        s.params.attrs_info()
        s.params.methods_info()
    out = buf.getvalue()
    assert "Attributes" in out and "Public Methods" in out


def test_exclusions_linear_chain_0_1_2_3():
    mol, xyz = chain(8, 10)
    n = mol.numAtoms
    expected_counts = {0: 0, 1: n - 1, 2: (n - 1) + (n - 2), 3: (n - 1) + (n - 2) + (n - 3)}
    energies = {}
    for k, count in expected_counts.items():
        s = system_from_molecule(mol, ["RepulsionCGForce"], ["RepulsionCG"], side=None, exclusions=k)
        excl = s.exclusion_pairs()
        assert excl.shape == (count, 2), (k, excl.shape)
        if count > 0:
            assert (excl[:, 0] < excl[:, 1]).all()
        ens = build_ensemble([(s, xyz)])
        assert ens.global_atom_idx_by_force["RepulsionCGForce"].shape[0] == n * (n - 1) // 2 - count
        energies[k] = float(ens.energy[0])
    assert energies[0] > energies[1] > energies[2] > energies[3] > 0.0


def test_exclusions_branched_ring_and_two_molecules():
    # 6-membered ring: total 15 pairs; 1-2 -> 6, up to 1-3 -> 12 (3 para left), up to 1-4 -> all 15
    ring_bonds = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0]]
    mol_ring = molecule_from_bonds(ring_bonds, ["CAA"] * 6)
    xyz_ring = torch.tensor([[2.0 * i, (i % 2) * 1.5, 0.5 * i] for i in range(6)], dtype=torch.float64)

    s1 = system_from_molecule(mol_ring, ["RepulsionCGForce"], ["RepulsionCG"], side=None, exclusions=1)
    s2 = system_from_molecule(mol_ring, ["RepulsionCGForce"], ["RepulsionCG"], side=None, exclusions=2)
    s3 = system_from_molecule(mol_ring, ["RepulsionCGForce"], ["RepulsionCG"], side=None, exclusions=3)
    assert s1.exclusion_pairs().shape == (6, 2)
    assert s2.exclusion_pairs().shape == (12, 2)
    assert s3.exclusion_pairs().shape == (15, 2)

    ens2 = build_ensemble([(s2, xyz_ring)])
    assert ens2.global_atom_idx_by_force["RepulsionCGForce"].tolist() == [[0, 3], [1, 4], [2, 5]]
    ens3 = build_ensemble([(s3, xyz_ring)])
    assert ens3.global_atom_idx_by_force["RepulsionCGForce"].shape == (0, 2)
    assert float(ens3.energy[0]) == 0.0 and torch.isfinite(ens3.forces).all()

    # Branched star 0-1-2, 1-3: exclusions=2 excludes all 6 pairs
    star = molecule_from_bonds([[0, 1], [1, 2], [1, 3]], ["CAA"] * 4)
    assert system_from_molecule(star, ["RepulsionCGForce"], ["RepulsionCG"], side=None,
                                exclusions=2).exclusion_pairs().shape == (6, 2)

    # Two disconnected molecules 0-1-2 and 3-4-5: exclusions=2 only excludes intra-molecule pairs
    two = molecule_from_bonds([[0, 1], [1, 2], [3, 4], [4, 5]], ["CAA"] * 6)
    excl_two = system_from_molecule(two, ["RepulsionCGForce"], ["RepulsionCG"], side=None,
                                    exclusions=2).exclusion_pairs()
    assert excl_two.tolist() == [[0, 1], [0, 2], [1, 2], [3, 4], [3, 5], [4, 5]]


def test_explicit_exclusions_and_mixed_ensemble():
    items = [
        make_system(8, 1, ["RepulsionCGForce"], side=None, exclusions=0),
        make_system(8, 2, ["RepulsionCGForce"], side=None, exclusions=1),
        make_system(8, 3, ["RepulsionCGForce"], side=None, exclusions=2),
        make_system(8, 4, ["RepulsionCGForce"], side=None, exclusions=3),
        make_system(8, 5, ["RepulsionCGForce"], side=None, exclusions=[(3, 0), (0, 3), (1, 4)]),
        make_system(8, 6, ["RepulsionCGForce"], side=None, exclusions=[]),
    ]
    assert items[4][0].exclusion_pairs().tolist() == [[0, 3], [1, 4]]
    assert items[5][0].exclusion_pairs().shape == (0, 2)

    ens = build_ensemble(items)
    forces = ens.split_by_system(ens.forces)
    for k, item in enumerate(items):
        alone = build_ensemble([item])
        assert abs(float(ens.energy[k] - alone.energy[0])) < 1e-12, k
        assert float((forces[k] - alone.forces).abs().max()) < 1e-12, k


def test_exclusions_validation_errors():
    mol, _ = chain(6, 11)
    _expect_value_error(
        lambda: system_from_molecule(mol, ["RepulsionCGForce"], ["RepulsionCG"], side=None, exclusions=-1),
        ">= 0",
    )
    _expect_value_error(
        lambda: system_from_molecule(mol, ["RepulsionCGForce"], ["RepulsionCG"], side=None, exclusions=[[0, 6]]),
        "invalid pairs", "(0, 6)",
    )
    _expect_value_error(
        lambda: system_from_molecule(mol, ["RepulsionCGForce"], ["RepulsionCG"], side=None, exclusions=[[2, 2]]),
        "invalid pairs", "(2, 2)",
    )
    _expect_value_error(
        lambda: system_from_molecule(mol, ["RepulsionCGForce"], ["RepulsionCG"], side=None, exclusions=[[0, 1, 2]]),
        "shape (n_excl, 2)",
    )
    for bad in (True, False, 1.5, "1-2", None, [[0.0, 1.0]]):
        try:
            system_from_molecule(mol, ["RepulsionCGForce"], ["RepulsionCG"], side=None, exclusions=bad)
        except TypeError:
            pass
        else:
            raise AssertionError(f"expected TypeError for exclusions={bad!r}")


def test_parameters_nnp_only_and_mass_validation():
    import numpy as np
    from fiumd.parameters import Parameters

    mol, _ = chain(6, 12)
    params = Parameters(None, mol, terms=[], precision=torch.float64)
    assert params.masses.shape == (6, 1) and torch.all(params.masses == 12.0)

    for bad_masses in (
        np.zeros(6, dtype=np.float32),
        np.array([12.0, 0.0, 12.0, 12.0, 12.0, 12.0], dtype=np.float32),
        np.array([12.0, -1.0, 12.0, 12.0, 12.0, 12.0], dtype=np.float32),
        np.array([12.0, np.nan, 12.0, 12.0, 12.0, 12.0], dtype=np.float32),
        np.array([12.0, np.inf, 12.0, 12.0, 12.0, 12.0], dtype=np.float32),
    ):
        mol_bad, _ = chain(6, 12)
        mol_bad.masses = bad_masses
        _expect_value_error(lambda: Parameters(None, mol_bad, terms=[]), "positive, finite atom masses")

    mol_none, _ = chain(6, 12)
    mol_none.masses = None
    try:
        Parameters(None, mol_none, terms=[])
    except RuntimeError as e:
        assert "No masses" in str(e)
    else:
        raise AssertionError("expected RuntimeError when masses is None and ff is None")


if __name__ == "__main__":
    run_tests(globals())
