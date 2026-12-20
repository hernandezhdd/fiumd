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

    # Passing a set still produces a deterministic (sorted) order rather than hash order
    s_set, xyz = make_system(8, 1, {"RepulsionCGForce", "BondForce", "DihedralForce"})
    assert s_set.force_terms == ["BondForce", "DihedralForce", "RepulsionCGForce"]
    ens_set = build_ensemble([(s_set, xyz)])
    assert [m.name for m in ens_set.force_modules] == ["Bond", "Dihedral", "RepulsionCG"]

    # Passing a bare string raises TypeError instead of iterating its characters
    try:
        make_system(8, 1, "BondForce")
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for str force_terms")


def test_centers_of_mass_and_geom():
    items = _systems(MIXED_SPECS[:3])
    # Give non-uniform masses so center of mass differs from center of geometry
    for k, (s, _) in enumerate(items):
        s.params.masses = torch.arange(1, s.natoms + 1, dtype=s.params.masses.dtype).unsqueeze(-1) * (k + 1)
    ens = build_ensemble(items)

    com = ens.centers_of_mass
    cog = ens.centers_of_geom
    assert com.shape == (len(items), 3)
    assert cog.shape == (len(items), 3)
    for k, (s, xyz) in enumerate(items):
        m = s.params.masses.to(xyz.dtype)
        expected_com = (xyz * m).sum(dim=0) / m.sum()
        expected_cog = xyz.mean(dim=0)
        assert torch.allclose(com[k], expected_com, atol=1e-12)
        assert torch.allclose(cog[k], expected_cog, atol=1e-12)


if __name__ == "__main__":
    run_tests(globals())
