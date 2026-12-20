"""Clear errors for forces with nothing to compute, and topology-based exclusions."""
import torch

from _helpers import (ALL_FORCES, ALL_PARAM_TERMS, build_ensemble, chain, make_system,
                      run_tests, system_from_molecule)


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


if __name__ == "__main__":
    run_tests(globals())
