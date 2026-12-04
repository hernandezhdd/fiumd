"""Systems in one ensemble may have different classical force terms.

Each system must give the same energy and forces inside a mixed ensemble as
alone, and exactly the sum of its own force terms.
"""
import torch

from _helpers import ALL_FORCES, FORCE_LABEL, build_ensemble, make_system, run_tests

# (natoms, seed, force_terms, cutoff)
MIXED_SPECS = [
    (12, 1, ALL_FORCES, None),
    (9, 2, ["BondForce"], None),
    (15, 3, ["BondForce", "RepulsionCGForce"], 8.0),
    (10, 4, ["RepulsionCGForce", "DihedralForce"], None),  # no BondForce
    (8, 5, ["DihedralForce", "BondForce"], None),
]
TOL = 1e-9


def _systems(specs, same_forces=False):
    return [make_system(n, seed, ALL_FORCES if same_forces else terms, cutoff=c)
            for n, seed, terms, c in specs]


def _check_mixed_matches_alone(items):
    ens = build_ensemble(items)
    forces = ens.split_by_system(ens.forces)
    for k, item in enumerate(items):
        alone = build_ensemble([item])
        assert abs(float(ens.energy[k] - alone.energy[0])) < TOL, f"system {k}: energy differs"
        assert float((forces[k] - alone.forces).abs().max()) < TOL, f"system {k}: forces differ"


def test_same_forces_mixed_matches_alone():
    _check_mixed_matches_alone(_systems(MIXED_SPECS, same_forces=True))


def test_different_forces_mixed_matches_alone():
    _check_mixed_matches_alone(_systems(MIXED_SPECS))


def test_energy_is_sum_of_own_terms():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    full = build_ensemble(_systems(MIXED_SPECS, same_forces=True), device=device)
    mixed = build_ensemble(_systems(MIXED_SPECS), device=device)
    terms = full.compute_forces(inplace=False)
    for k, (_, _, force_terms, _) in enumerate(MIXED_SPECS):
        expected = sum(terms[FORCE_LABEL[f]][0][k] for f in force_terms)
        assert abs(float(expected - mixed.energy[k])) < TOL, f"system {k} ({force_terms})"


def test_force_module_order_is_deterministic():
    ens = build_ensemble(_systems(MIXED_SPECS))
    assert [m.name for m in ens.force_modules] == ["Bond", "RepulsionCG", "Dihedral"]


if __name__ == "__main__":
    run_tests(globals())
