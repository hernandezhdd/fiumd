"""Bonded forces must work for any topology, not only linear chains numbered in order.

- Energies do not depend on how atoms are numbered.
- Forces are -dE/dx (central finite differences).
- Moving an atom by a box vector changes nothing (minimum image).
- BondForce does not depend on the order of the two atoms in a bond.
"""
import numpy as np
import torch

from _helpers import ALL_FORCES, build_ensemble, molecule_from_bonds, run_tests, system_from_molecule

# Bond graphs: linear chain, branched (side chains on beads 1 and 3), 6-ring with a tail,
# and two separate molecules in one system.
TOPOLOGIES = {
    "chain": [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]],
    "branched": [[0, 1], [1, 2], [2, 3], [3, 4], [1, 5], [5, 6], [3, 7], [7, 8]],
    "ring": [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0], [2, 6], [6, 7]],
    "two_molecules": [[0, 1], [1, 2], [2, 3], [4, 5], [5, 6], [4, 7], [7, 8]],
}
FORCE_SETS = [["BondForce"], ["RepulsionCGForce"], ["DihedralForce"], ALL_FORCES]
SIDE = 40.0


def _coordinates(n, rng, min_dist=2.5):
    """Random coordinates with no overlapping beads."""
    while True:
        xyz = rng.uniform(-4.0, 4.0, size=(n, 3))
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1) + np.eye(n) * 1e3
        if d.min() > min_dist:
            return torch.tensor(xyz, dtype=torch.float64)


def _case(name, seed=0):
    rng = np.random.default_rng(seed)
    bonds = TOPOLOGIES[name]
    n = max(max(b) for b in bonds) + 1
    types = rng.choice(["CAA", "CAG", "CAW"], n)
    return bonds, types, _coordinates(n, rng), rng


def _ensemble(bonds, types, xyz, force_terms):
    s = system_from_molecule(molecule_from_bonds(bonds, types), force_terms, side=SIDE)
    return build_ensemble([(s, xyz)])


def _energy(ens, xyz):
    ens.set_positions(xyz)
    return float(ens.energy[0])


def test_energy_independent_of_atom_numbering():
    for name in TOPOLOGIES:
        bonds, types, xyz, rng = _case(name)
        n = len(types)
        perm = rng.permutation(n)          # new atom j is old atom perm[j]
        new_index = np.argsort(perm)        # old atom k becomes new atom new_index[k]
        bonds_new = [[int(new_index[a]), int(new_index[b])] for a, b in bonds]
        for terms in FORCE_SETS:
            e_old = _ensemble(bonds, types, xyz, terms)
            e_new = _ensemble(bonds_new, types[perm], xyz[perm], terms)
            assert abs(float(e_old.energy[0] - e_new.energy[0])) < 1e-9, (name, terms)
            # same force on the same physical atom
            assert torch.allclose(e_old.forces[perm], e_new.forces, atol=1e-9), (name, terms)


def test_forces_match_finite_differences():
    h = 1e-6
    for name in TOPOLOGIES:
        bonds, types, xyz, _ = _case(name, seed=1)
        for terms in FORCE_SETS:
            ens = _ensemble(bonds, types, xyz, terms)
            forces = ens.forces.clone()
            fd = torch.zeros_like(forces)
            for i in range(xyz.shape[0]):
                for d in range(3):
                    xp, xm = xyz.clone(), xyz.clone()
                    xp[i, d] += h
                    xm[i, d] -= h
                    fd[i, d] = -(_energy(ens, xp) - _energy(ens, xm)) / (2 * h)
            scale = max(1.0, float(forces.abs().max()))
            err = float((forces - fd).abs().max())
            assert err < 1e-5 * scale, f"{name} {terms}: max|F - F_fd| = {err:.2e}"


def test_periodic_images_do_not_change_results():
    for name in TOPOLOGIES:
        bonds, types, xyz, rng = _case(name, seed=2)
        shift = torch.tensor(rng.integers(-2, 3, size=xyz.shape), dtype=torch.float64) * SIDE
        for terms in FORCE_SETS:
            e_ref = _ensemble(bonds, types, xyz, terms)
            e_img = _ensemble(bonds, types, xyz + shift, terms)
            assert abs(float(e_ref.energy[0] - e_img.energy[0])) < 1e-9, (name, terms)
            assert torch.allclose(e_ref.forces, e_img.forces, atol=1e-9), (name, terms)


def test_bond_atom_order_does_not_matter():
    bonds, types, xyz, _ = _case("branched", seed=3)
    s_ref = system_from_molecule(molecule_from_bonds(bonds, types), ["BondForce"], side=SIDE)
    s_rev = system_from_molecule(molecule_from_bonds(bonds, types), ["BondForce"], side=SIDE)
    idx = s_rev.params_by_force["BondForce"]["idx"]
    s_rev.params_by_force["BondForce"]["idx"] = idx.flip(1)   # [b, a] instead of [a, b]
    e_ref = build_ensemble([(s_ref, xyz)])
    e_rev = build_ensemble([(s_rev, xyz)])
    assert abs(float(e_ref.energy[0] - e_rev.energy[0])) < 1e-12
    assert torch.allclose(e_ref.forces, e_rev.forces, atol=1e-12)


def test_harmonic_dihedral_branch_and_momentum_torque_conservation():
    """Harmonic torsion branch (periodicity == 0) matches FD, and all classical terms conserve F and torque."""
    from fiumd.forces import evaluate_torsion_into

    # 1. Harmonic torsion branch (periodicity == 0) on non-monotonic positions
    pos = torch.tensor(
        [[0.1, -0.3, 0.2], [1.6, 0.4, -0.5], [2.8, -0.9, 0.8], [4.1, 0.7, 1.3]],
        dtype=torch.float64,
    )
    k = torch.tensor([3.2], dtype=torch.float64)
    phi0 = torch.tensor([0.75], dtype=torch.float64)
    per = torch.tensor([0.0], dtype=torch.float64)
    pot = torch.empty(1, dtype=torch.float64)
    forces = torch.empty(1, 4, 3, dtype=torch.float64)
    evaluate_torsion_into(
        pot, forces,
        r12=(pos[0] - pos[1])[None],
        r23=(pos[1] - pos[2])[None],
        r34=(pos[2] - pos[3])[None],
        k=k, phi0=phi0, periodicity=per,
    )
    h = 1e-6
    fd = torch.zeros(4, 3, dtype=torch.float64)
    for i in range(4):
        for d in range(3):
            pp, pm = pos.clone(), pos.clone()
            pp[i, d] += h
            pm[i, d] -= h
            ep, em = torch.empty(1, dtype=torch.float64), torch.empty(1, dtype=torch.float64)
            fp, fm = torch.empty(1, 4, 3, dtype=torch.float64), torch.empty(1, 4, 3, dtype=torch.float64)
            evaluate_torsion_into(ep, fp, r12=(pp[0] - pp[1])[None], r23=(pp[1] - pp[2])[None],
                                  r34=(pp[2] - pp[3])[None], k=k, phi0=phi0, periodicity=per)
            evaluate_torsion_into(em, fm, r12=(pm[0] - pm[1])[None], r23=(pm[1] - pm[2])[None],
                                  r34=(pm[2] - pm[3])[None], k=k, phi0=phi0, periodicity=per)
            fd[i, d] = -(ep[0] - em[0]) / (2 * h)
    assert float((forces[0] - fd).abs().max()) < 1e-8
    assert float(forces[0].sum(dim=0).norm()) < 1e-13
    assert float(torch.cross(pos, forces[0], dim=-1).sum(dim=0).norm()) < 1e-13

    # 2. Net force and net torque vanish for every classical force in vacuum
    bonds, types, xyz, _ = _case("branched", seed=4)
    s_vac = system_from_molecule(molecule_from_bonds(bonds, types), ALL_FORCES, side=None)
    ens = build_ensemble([(s_vac, xyz)])
    for fname, (_, f) in ens.compute_forces(inplace=False).items():
        assert float(f.sum(dim=0).norm()) < 1e-12, fname
        assert float(torch.cross(ens.positions, f, dim=-1).sum(dim=0).norm()) < 1e-12, fname

    # 3. RepulsionCGForce scale and cutoff NaN/invalid guards
    from fiumd.forces import RepulsionCGForce

    pair_idx = torch.tensor([0], dtype=torch.long)
    atom_idx = torch.tensor([[0, 1]], dtype=torch.long)
    sys_idx = torch.tensor([0], dtype=torch.long)
    atypes = torch.tensor([0, 0], dtype=torch.long)
    kw = {"coef": torch.tensor([10.0], dtype=torch.float64)}
    for bad_scale in (0.0, -1.0, float("nan"), float("inf")):
        try:
            RepulsionCGForce(pair_idx, atom_idx, sys_idx, None, atypes, kw, scale=bad_scale)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for scale={bad_scale!r}")
    for bad_cut in (float("nan"), torch.tensor([float("nan")])):
        try:
            RepulsionCGForce(pair_idx, atom_idx, sys_idx, None, atypes, {**kw, "cutoff": bad_cut})
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for cutoff={bad_cut!r}")
    # +inf in per-pair cutoff tensor remains allowed (mixed-cutoff batches)
    rf_inf = RepulsionCGForce(pair_idx, atom_idx, sys_idx, None, atypes, {**kw, "cutoff": torch.tensor([float("inf")])})
    assert rf_inf.cutoff.shape == (1,)


if __name__ == "__main__":
    run_tests(globals())
