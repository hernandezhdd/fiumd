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


def test_parameters_preserves_float64_precision():
    """Parameters builds tensors in float64 before precision_(), avoiding silent float32 truncation (D4)."""
    import math
    import numpy as np
    from fiumd.ensembles import Ensemble
    from fiumd.parameters import Parameters
    from fiumd.systems import System

    # High-precision values whose float32 truncation error is > 1e-8
    mass_val = 12.011234567890123
    charge_val = -0.3141592653589793
    bond_k = 123.45678901234567
    bond_r0 = 3.812345678901234
    lj_sigma = 4.123456789012345
    lj_eps = 0.2718281828459045
    ang_k = 55.12345678901234
    ang_theta = math.radians(109.47122063449069)
    dih_k = 0.6180339887498949
    dih_phase = math.radians(123.456789012345)
    impr_k = 7.654321098765432
    impr_phase = math.radians(17.123456789012)
    s14_a, e14_a = 3.912345678901234, 0.141592653589793
    s14_b, e14_b = 3.712345678901234, 0.223606797749979

    class HighPrecFF:
        prm = object()  # enables ff-mass lookup when mol.masses is zeros/None

        def get_mass(self, at):
            return mass_val

        def get_LJ(self, at):
            return (lj_sigma, lj_eps)

        def get_bond(self, a, b):
            return (bond_k, bond_r0)

        def get_angle(self, a, b, c):
            return (ang_k, ang_theta)

        def get_dihedral(self, a, b, c, d):
            return [(dih_k, dih_phase, 2.0)]

        def get_improper(self, a, b, c, d):
            return (impr_k, impr_phase, 0.0)

        def get_14(self, a, b, c, d):
            return (2.0, 1.2, s14_a, e14_a, s14_b, e14_b)

    # 4-atom linear chain with bonds, angles, dihedral, and improper
    mol = molecule_from_bonds([[0, 1], [1, 2], [2, 3]], ["CAA", "CAA", "CAA", "CAA"])
    mol.masses = np.full(4, mass_val, dtype=np.float64)
    mol.charge = np.full(4, charge_val, dtype=np.float64)
    mol.impropers = np.array([[0, 1, 2, 3]], dtype=np.uint32)

    all_terms = ("bonds", "angles", "dihedrals", "impropers", "1-4", "lj")
    p64 = Parameters(HighPrecFF(), mol, terms=all_terms, precision=torch.float64)

    assert p64.masses.dtype == torch.float64
    assert p64.charges.dtype == torch.float64
    assert p64.nonbonded_params["idx"].dtype == torch.long
    assert p64.nonbonded_params["params"].dtype == torch.float64
    assert p64.bond_params["params"].dtype == torch.float64
    assert p64.angle_params["params"].dtype == torch.float64
    assert p64.dihedral_params["params"].dtype == torch.float64
    assert p64.improper_params["params"].dtype == torch.float64
    assert p64.nonbonded_14_params["params"].dtype == torch.float64

    def _assert_exact_f64(actual, expected, name):
        # Must agree to float64 precision AND differ from float32-truncated value
        scale = abs(expected)
        assert abs(float(actual) - expected) < 1e-15 * scale, name
        f32_err = abs(float(np.float32(expected)) - expected)
        assert f32_err > 1e-9 * scale, f"test constant {name} not sensitive to float32"

    _assert_exact_f64(p64.masses[0, 0], mass_val, "mol.masses")
    _assert_exact_f64(p64.charges[0], charge_val, "charges")
    _assert_exact_f64(p64.bond_params["params"][0, 0], bond_k, "bond_k")
    _assert_exact_f64(p64.bond_params["params"][0, 1], bond_r0, "bond_r0")
    _assert_exact_f64(p64.nonbonded_params["params"][0, 0], lj_sigma, "lj_sigma")
    _assert_exact_f64(p64.nonbonded_params["params"][0, 1], lj_eps, "lj_eps")
    _assert_exact_f64(p64.angle_params["params"][0, 0], ang_k, "ang_k")
    _assert_exact_f64(p64.angle_params["params"][0, 1], ang_theta, "ang_theta")
    _assert_exact_f64(p64.dihedral_params["params"][0, 0], dih_k, "dih_k")
    _assert_exact_f64(p64.dihedral_params["params"][0, 1], dih_phase, "dih_phase")
    _assert_exact_f64(p64.improper_params["params"][0, 0], impr_k, "impr_k")
    _assert_exact_f64(p64.improper_params["params"][0, 1], impr_phase, "impr_phase")

    # 1-4 A and B computed in Python float64
    sig14 = 0.5 * (s14_a + s14_b)
    eps14 = math.sqrt(e14_a * e14_b)
    b14_expected = 4.0 * eps14 * (sig14 ** 6)
    a14_expected = b14_expected * (sig14 ** 6)
    _assert_exact_f64(p64.nonbonded_14_params["params"][0, 0], a14_expected, "14_A")
    _assert_exact_f64(p64.nonbonded_14_params["params"][0, 1], b14_expected, "14_B")

    # _make_masses path (when mol.masses is all zeros and ff.prm is present)
    mol_zero_m = molecule_from_bonds([[0, 1]], ["CAA", "CAA"])
    mol_zero_m.masses = np.zeros(2, dtype=np.float64)
    p64_ff_mass = Parameters(HighPrecFF(), mol_zero_m, terms=["bonds"], precision=torch.float64)
    _assert_exact_f64(p64_ff_mass.masses[0, 0], mass_val, "ff.get_mass")

    # float32 mode casts cleanly to float32
    p32 = Parameters(HighPrecFF(), mol, terms=all_terms, precision=torch.float32)
    assert p32.masses.dtype == torch.float32
    assert p32.bond_params["params"].dtype == torch.float32
    assert p32.nonbonded_params["params"].dtype == torch.float32
    assert p32.dihedral_params["params"].dtype == torch.float32

    # End-to-end Ensemble energy in float64 matches exact analytical float64 bond & repulsion values
    p_ens = Parameters(HighPrecFF(), mol, terms=["bonds", "repulsioncg", "dihedrals"], precision=torch.float64)
    sys_obj = System(molecule=mol, force_terms=["BondForce", "RepulsionCGForce"], params=p_ens, box=None)
    ens = Ensemble([sys_obj], dtype=torch.float64)
    pos = torch.tensor(
        [[0.0, 0.0, 0.0],
         [4.0, 0.0, 0.0],
         [4.0, 4.0, 0.0],
         [4.0, 4.0, 4.0]],
        dtype=torch.float64,
    )
    ens.set_positions(pos)
    expected_bond_e = 3.0 * bond_k * (4.0 - bond_r0) ** 2
    b_coef = 4.0 * lj_eps * (lj_sigma ** 6)
    # Non-bonded pairs for 0-1-2-3 with exclusions=1: (0,2) dist=sqrt(32), (1,3) dist=sqrt(32), (0,3) dist=sqrt(48)
    expected_rep_e = b_coef * (2.0 / (32.0 ** 3) + 1.0 / (48.0 ** 3))
    expected_total_e = expected_bond_e + expected_rep_e
    assert abs(float(ens.energy[0]) - expected_total_e) < 1e-12 * abs(expected_total_e)

    # Empty 1-4 (triangle ring where 1-4 pair is already excluded by bonds/angles) produces tensors, not lists
    mol_ring4 = molecule_from_bonds([[0, 1], [1, 2], [2, 3], [3, 0]], ["CAA"] * 4)
    mol_ring4.masses = np.full(4, mass_val, dtype=np.float64)
    p_empty14 = Parameters(HighPrecFF(), mol_ring4, terms=("bonds", "angles", "dihedrals", "1-4"), precision=torch.float64)
    assert isinstance(p_empty14.nonbonded_14_params["params"], torch.Tensor)
    assert p_empty14.nonbonded_14_params["params"].shape == (0, 4)
    assert p_empty14.nonbonded_14_params["params"].dtype == torch.float64


def test_yaml_forcefield_uses_safe_load_and_get_14():
    """YamlForcefield loads valid YAML safely via yaml.safe_load and rejects Python object tags."""
    from pathlib import Path
    import tempfile
    import yaml
    from fiumd.forcefields.ff_yaml import YamlForcefield

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        valid_yaml = tmp_path / "ff.yaml"
        valid_yaml.write_text(
            "atomtypes: [CAA]\n"
            "masses:\n"
            "  CAA: 12.0\n"
            "lj:\n"
            "  CAA:\n"
            "    sigma: 4.0\n"
            "    epsilon: 0.3\n"
            "    sigma14: 3.8\n"
            "    epsilon14: 0.2\n"
            "dihedrals:\n"
            "  (CAA, CAA, CAA, CAA):\n"
            "    scnb: 2.0\n"
            "    scee: 1.2\n"
            "    terms:\n"
            "      - {phi_k: 0.5, phase: 0.0, per: 1}\n",
            encoding="utf-8",
        )
        ff = YamlForcefield(None, str(valid_yaml))
        assert ff.get_LJ("CAA") == (4.0, 0.3)
        assert ff.get_14("CAA", "CAA", "CAA", "CAA") == (2.0, 1.2, 3.8, 0.2, 3.8, 0.2)

        unsafe_yaml = tmp_path / "unsafe.yaml"
        unsafe_yaml.write_text(
            "exploit: !!python/object/apply:os.system ['echo should-not-run']\n",
            encoding="utf-8",
        )
        try:
            YamlForcefield(None, str(unsafe_yaml))
        except yaml.YAMLError:
            pass
        else:
            raise AssertionError("expected yaml.YAMLError on unsafe YAML tag")


def test_validation_and_edge_cases_across_api():
    """Error handling for empty Ensemble, invalid cutoffs/shapes, unknown forces, Parameters/Parmed edge cases."""
    from types import SimpleNamespace
    from fiumd.ensembles import Ensemble
    from fiumd.forcefields.ff_parmed import ParmedForcefield
    from fiumd.forcefields.forcefield import ForceField
    from fiumd.forces import ExternalNNPForce
    from fiumd.parameters import Parameters
    from fiumd.systems import System
    from fiumd.wrapper import WrapperEnsemble

    # 1. Empty Ensemble raises clear ValueError
    _expect_value_error(lambda: Ensemble([]), "at least one System")

    # 2. System.cutoff and ExternalNNPForce.cutoff reject NaN, inf, and bool
    mol, xyz = chain(5, 20)
    params = Parameters(None, mol, terms=[], precision=torch.float64)
    for bad_cut in (float("nan"), float("inf"), float("-inf"), 0.0, -2.0):
        _expect_value_error(
            lambda c=bad_cut: System(mol, [], params, box=None, cutoff=c),
            "finite and positive",
        )
        _expect_value_error(
            lambda c=bad_cut: ExternalNNPForce(lambda p, b, box: p.sum(), cutoff=c),
            "finite and positive",
        )
    for bad_bool in (True, False, torch.tensor(True)):
        try:
            System(mol, [], params, box=None, cutoff=bad_bool)
        except TypeError:
            pass
        else:
            raise AssertionError(f"expected TypeError for System cutoff={bad_bool!r}")
    try:
        ExternalNNPForce(lambda p, b, box: p.sum(), cutoff=True)
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for ExternalNNPForce cutoff=True")

    # 3. Unknown force term raises informative KeyError
    try:
        System(mol, ["NonExistentForce"], params, box=None)
    except KeyError as e:
        assert "Registered forces" in str(e)
    else:
        raise AssertionError("expected KeyError for unknown force term")

    # 4. set_positions / set_velocities raise ValueError on shape mismatch; WrapperEnsemble checks length
    s_ok, xyz_ok = make_system(5, 21, ["BondForce"], side=None)
    ens = build_ensemble([(s_ok, xyz_ok)])
    _expect_value_error(lambda: ens.set_positions(torch.zeros((3, 3), dtype=torch.float64)), "Expected shape")
    _expect_value_error(lambda: ens.set_velocities(torch.zeros((3, 3), dtype=torch.float64)), "Expected shape")
    _expect_value_error(lambda: WrapperEnsemble(ens)(wrapidx_per_system=[[0], [0]]), "wrapidx_per_system")

    # 5. Parameters.get_parameters() skips absent terms by default and raises when explicitly missing
    p_sub = s_ok.params  # built with Bonds, RepulsionCG, Dihedrals (no angles/impropers/1-4)
    got = p_sub.get_parameters()
    assert set(got.keys()) == {"charges", "lj", "bonds", "dihedrals"}
    _expect_value_error(lambda: p_sub.get_parameters(include=["angles"]), "no 'angles'")
    _expect_value_error(lambda: p_sub.get_parameters(include=["bogus"]), "Unknown parameter term")

    # Parameters with mol.charge=None defaults cleanly to zeros; to_parmed works without 1-4 params
    mol_no_q, _ = chain(5, 22)
    mol_no_q.charge = None
    mol_no_q.element[:] = "C"
    p_no_q = Parameters(None, mol_no_q, terms=[], precision=torch.float64)
    assert p_no_q.charges.shape == (5,) and torch.all(p_no_q.charges == 0.0)
    _expect_value_error(lambda: p_no_q.to_parmed(mol_no_q), "nonbonded_params")
    s_ok.molecule.element[:] = "C"
    prm_out = p_sub.to_parmed(s_ok.molecule)
    assert len(prm_out.dihedral_types) > 0

    # 6. ForceField.create works as a staticmethod on an instance too; ParmedForcefield.get_14 raises RuntimeError
    assert callable(ForceField().create)
    fake_prm = SimpleNamespace(dihedral_types={}, atom_types={})
    pf = ParmedForcefield(mol, fake_prm)
    try:
        pf.get_14("CAA", "CAA", "CAA", "CAA")
    except RuntimeError as e:
        assert "1-4 dihedral" in str(e)
    else:
        raise AssertionError("expected RuntimeError from ParmedForcefield.get_14")


if __name__ == "__main__":
    run_tests(globals())
