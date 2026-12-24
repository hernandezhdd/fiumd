"""Custom Force subclasses must plug into System/Ensemble without editing Ensemble.

Covers:
- A custom 3-body bonded force (`HarmonicAngleForce`) consuming deduplicated
  `Parameters.angle_params` (`{"idx", "map", "params"}`) with zero edits to
  `Ensemble` and zero pair-list allocation.
- A custom 1-body map-less topology force (`OriginRestraintForce`) returning
  `{"idx", "k"}` directly without a `"map"` tensor, plus invalid-idx validation.
- A custom pairwise nonbonded force (`ShiftedLJForce`, `uses_pair_list = True`)
  using `Ensemble.lookup_pair_matrix` for heterogeneous-shape `(n_types, n_types)`
  `A` and `B` matrices, topology exclusions, cutoff-vs-box validation/warnings,
  and coexistence with `RepulsionCGForce` in the same ensemble.
"""
import warnings

import numpy as np
import torch
import torch.nn as nn

import fiumd.utils
from _helpers import (
    DTYPE,
    FakeFF,
    build_ensemble,
    chain,
    molecule_from_bonds,
    run_tests,
)
from fiumd.ensembles import Ensemble
from fiumd.forces import Force, _require_params
from fiumd.parameters import Parameters
from fiumd.systems import System


class _AngleFakeFF(FakeFF):
    """FakeFF extended with distinct per-triplet angle parameters."""

    _ANGLE_K = {"CAA": 40.0, "CAG": 55.0, "CAW": 70.0}
    _ANGLE_THETA0 = {"CAA": 1.85, "CAG": 2.00, "CAW": 2.15}

    def get_angle(self, a, b, c):
        # Symmetric in terminal types (a, c), distinct across center/terminal combinations
        k = self._ANGLE_K[b] + 5.0 * (a == c)
        theta0 = self._ANGLE_THETA0[b] + 0.05 * (a == "CAW" or c == "CAW")
        return (k, theta0)


class HarmonicAngleForce(Force):
    """Custom 3-body harmonic angle potential V = k (theta - theta0)^2."""

    def __init__(
        self,
        term_to_pair,
        global_atom_idx,
        term_to_system,
        term_to_param_idx,
        atom_types,
        kwarg_params,
    ):
        super().__init__("HarmonicAngle")
        self.global_atom_idx = nn.parameter.Buffer(global_atom_idx, persistent=True)
        self.term_to_system = nn.parameter.Buffer(term_to_system, persistent=True)
        self.k = nn.parameter.Buffer(kwarg_params["params"][:, 0], persistent=True)
        self.theta0 = nn.parameter.Buffer(kwarg_params["params"][:, 1], persistent=True)

    @classmethod
    def build_params(cls, system):
        return _require_params(
            system,
            cls.__name__,
            system.params.angle_params,
            param_term="Angles",
            topology_attr="angles",
        )

    def forward(self, ensemble, inplace=True):
        with torch.inference_mode():
            pos = ensemble.positions
            idx = self.global_atom_idx
            u = pos[idx[:, 0]] - pos[idx[:, 1]]
            v = pos[idx[:, 2]] - pos[idx[:, 1]]
            if ensemble._any_periodic:
                box = ensemble.box[self.term_to_system]
                nonperiodic = ensemble.nonperiodic_mask(self.term_to_system)
                fiumd.utils.minimum_image_(u, box, torch.empty_like(u), nonperiodic)
                fiumd.utils.minimum_image_(v, box, torch.empty_like(v), nonperiodic)

            ru = u.norm(dim=-1).clamp_min(1e-8)
            rv = v.norm(dim=-1).clamp_min(1e-8)
            u_hat = u / ru.unsqueeze(-1)
            v_hat = v / rv.unsqueeze(-1)

            cos_t = (u_hat * v_hat).sum(dim=-1).clamp(-1.0, 1.0)
            sin_t = torch.cross(u_hat, v_hat, dim=-1).norm(dim=-1).clamp_min(1e-8)
            theta = torch.atan2(sin_t, cos_t)

            dtheta = theta - self.theta0
            pot = self.k * dtheta * dtheta
            dV_dtheta = 2.0 * self.k * dtheta

            dtheta_du = (cos_t.unsqueeze(-1) * u_hat - v_hat) / (ru * sin_t).unsqueeze(-1)
            dtheta_dv = (cos_t.unsqueeze(-1) * v_hat - u_hat) / (rv * sin_t).unsqueeze(-1)
            fa = -dV_dtheta.unsqueeze(-1) * dtheta_du
            fc = -dV_dtheta.unsqueeze(-1) * dtheta_dv
            fb = -(fa + fc)

        if inplace:
            ensemble.energy.index_add_(0, self.term_to_system, pot)
            ensemble.forces.index_add_(0, idx[:, 0], fa)
            ensemble.forces.index_add_(0, idx[:, 1], fb)
            ensemble.forces.index_add_(0, idx[:, 2], fc)
            return None

        energy = torch.zeros_like(ensemble.energy)
        forces = torch.zeros_like(ensemble.forces)
        energy.index_add_(0, self.term_to_system, pot)
        forces.index_add_(0, idx[:, 0], fa)
        forces.index_add_(0, idx[:, 1], fb)
        forces.index_add_(0, idx[:, 2], fc)
        return energy, forces


class OriginRestraintForce(Force):
    """Custom 1-body topology force returning 1-to-1 `idx` and `k` without a `map`."""

    def __init__(
        self,
        term_to_pair,
        global_atom_idx,
        term_to_system,
        term_to_param_idx,
        atom_types,
        kwarg_params,
    ):
        super().__init__("OriginRestraint")
        self.global_atom_idx = nn.parameter.Buffer(global_atom_idx, persistent=True)
        self.term_to_system = nn.parameter.Buffer(term_to_system, persistent=True)
        self.k = nn.parameter.Buffer(kwarg_params["k"], persistent=True)

    @classmethod
    def build_params(cls, system):
        # Restrain atoms 0 and 2 with distinct spring constants (no "map" key)
        atoms = torch.tensor([[0], [2]], dtype=torch.long)
        k = torch.tensor([1.5, 3.0], dtype=torch.float64)
        return {"idx": atoms, "k": k}

    def forward(self, ensemble, inplace=True):
        with torch.inference_mode():
            idx = self.global_atom_idx[:, 0]
            r = ensemble.positions[idx]
            pot = 0.5 * self.k * (r * r).sum(dim=-1)
            f = -self.k.unsqueeze(-1) * r

        if inplace:
            ensemble.energy.index_add_(0, self.term_to_system, pot)
            ensemble.forces.index_add_(0, idx, f)
            return None

        energy = torch.zeros_like(ensemble.energy)
        forces = torch.zeros_like(ensemble.forces)
        energy.index_add_(0, self.term_to_system, pot)
        forces.index_add_(0, idx, f)
        return energy, forces


class ShiftedLJForce(Force):
    """Custom pairwise nonbonded Lennard-Jones force with optional energy shift at cutoff."""

    uses_pair_list = True

    def __init__(
        self,
        term_to_pair,
        global_atom_idx,
        term_to_system,
        term_to_param_idx,
        atom_types,
        kwarg_params,
    ):
        super().__init__("ShiftedLJ")
        self.term_to_pair = nn.parameter.Buffer(term_to_pair, persistent=True)
        self.global_atom_idx = nn.parameter.Buffer(global_atom_idx, persistent=True)
        self.term_to_system = nn.parameter.Buffer(term_to_system, persistent=True)
        self.A = nn.parameter.Buffer(kwarg_params["A"], persistent=True)
        self.B = nn.parameter.Buffer(kwarg_params["B"], persistent=True)
        cutoff = kwarg_params.get("cutoff")
        self.cutoff = (
            nn.parameter.Buffer(cutoff, persistent=True)
            if isinstance(cutoff, torch.Tensor)
            else cutoff
        )

    @classmethod
    def build_params(cls, system):
        _require_params(system, cls.__name__, system.params.nonbonded_params, param_term="LJ")
        A, B = system.params.get_AB()
        return {"A": A, "B": B, "cutoff": getattr(system, "cutoff", None)}

    @classmethod
    def prepare_kwarg_params(cls, ensemble, force_name, *, exclude_keys=()):
        excluded = set(exclude_keys) | {"A", "B"}
        kwarg_params = super().prepare_kwarg_params(
            ensemble, force_name, exclude_keys=excluded
        )
        kwarg_params["A"] = ensemble.lookup_pair_matrix(force_name, "A")
        kwarg_params["B"] = ensemble.lookup_pair_matrix(force_name, "B")
        return kwarg_params

    def forward(self, ensemble, inplace=True):
        with torch.inference_mode():
            r = ensemble.pairs_distances[self.term_to_pair]
            u = ensemble.pairs_unitvec[self.term_to_pair]
            rinv = r.reciprocal()
            rinv6 = rinv.pow(6)
            rinv12 = rinv6 * rinv6

            pot = self.A * rinv12 - self.B * rinv6
            # dV/dr = -12 A / r^13 + 6 B / r^7
            dV_dr = (-12.0 * self.A * rinv12 + 6.0 * self.B * rinv6) * rinv

            if self.cutoff is not None:
                rc_inv = self.cutoff.reciprocal()
                rc_inv6 = rc_inv.pow(6)
                v_shift = self.A * (rc_inv6 * rc_inv6) - self.B * rc_inv6
                pot = pot - v_shift
                outside = r >= self.cutoff
                pot = pot.masked_fill(outside, 0.0)
                dV_dr = dV_dr.masked_fill(outside, 0.0)

            pair_forces = dV_dr.unsqueeze(-1) * u

        if inplace:
            ensemble.energy.index_add_(0, self.term_to_system, pot)
            ensemble.forces.index_add_(0, self.global_atom_idx[:, 0], -pair_forces)
            ensemble.forces.index_add_(0, self.global_atom_idx[:, 1], +pair_forces)
            return None

        energy = torch.zeros_like(ensemble.energy)
        forces = torch.zeros_like(ensemble.forces)
        energy.index_add_(0, self.term_to_system, pot)
        forces.index_add_(0, self.global_atom_idx[:, 0], -pair_forces)
        forces.index_add_(0, self.global_atom_idx[:, 1], +pair_forces)
        return energy, forces


def _angle_system(mol, force_terms, param_terms=("Bonds", "Angles", "RepulsionCG", "Dihedrals"),
                  side=None, cutoff=None, exclusions=1):
    params = Parameters(_AngleFakeFF(), mol, list(param_terms), precision=DTYPE)
    box = None if side is None else torch.full((3,), side, dtype=DTYPE)
    return System(
        molecule=mol,
        force_terms=force_terms,
        params=params,
        box=box,
        cutoff=cutoff,
        exclusions=exclusions,
    )


def _finite_diff_forces(ens, xyz, h=1e-6):
    fd = torch.zeros_like(xyz)
    for i in range(xyz.shape[0]):
        for d in range(3):
            xp, xm = xyz.clone(), xyz.clone()
            xp[i, d] += h
            xm[i, d] -= h
            ens.set_positions(xp)
            ep = float(ens.energy.sum())
            ens.set_positions(xm)
            em = float(ens.energy.sum())
            fd[i, d] = -(ep - em) / (2 * h)
    ens.set_positions(xyz)
    return fd


def test_custom_harmonic_angle_force_deduplicated_params_and_pbc():
    # Branched topology with repeated atom types so Parameters._make_angles deduplicates params
    bonds = [[0, 1], [1, 2], [2, 3], [3, 4], [1, 5], [5, 6], [3, 7], [7, 8]]
    types = ["CAA", "CAG", "CAA", "CAG", "CAA", "CAW", "CAA", "CAW", "CAA"]
    mol = molecule_from_bonds(bonds, types)
    rng = np.random.default_rng(42)
    xyz = torch.tensor(rng.uniform(-4.0, 4.0, size=(len(types), 3)), dtype=DTYPE)

    for side in (None, 30.0):
        s = _angle_system(mol, ["HarmonicAngleForce"], param_terms=("Bonds", "Angles"), side=side)
        # Confirm deduplication actually occurred (more angle terms than unique param rows)
        assert s.params.angle_params["params"].shape[0] < s.params.angle_params["map"].shape[0]

        ens = build_ensemble([(s, xyz)])
        assert ens.n_pairs == 0, "bonded custom force must not allocate pair list"

        forces = ens.forces.clone()
        fd = _finite_diff_forces(ens, xyz)
        scale = max(1.0, float(forces.abs().max()))
        assert float((forces - fd).abs().max()) < 1e-6 * scale

        # Invariance under periodic box shifts when periodic
        if side is not None:
            shift = torch.tensor(rng.integers(-2, 3, size=xyz.shape), dtype=DTYPE) * side
            ens_shifted = build_ensemble([(s, xyz + shift)])
            assert torch.allclose(ens.energy, ens_shifted.energy, atol=1e-11)
            assert torch.allclose(ens.forces, ens_shifted.forces, atol=1e-11)

        # inplace=False matches inplace=True
        out = ens.compute_forces(inplace=False)
        assert list(out.keys()) == ["HarmonicAngle"]
        assert torch.allclose(out["HarmonicAngle"][0], ens.energy, atol=1e-12)
        assert torch.allclose(out["HarmonicAngle"][1], ens.forces, atol=1e-12)


def test_custom_angle_force_heterogeneous_ensemble():
    mol1, xyz1 = chain(8, 1)
    mol1.angles = np.array([[i, i + 1, i + 2] for i in range(6)], dtype=np.uint32)
    mol2, xyz2 = chain(6, 2)
    mol2.angles = np.array([[i, i + 1, i + 2] for i in range(4)], dtype=np.uint32)
    mol3, xyz3 = chain(7, 3)

    items = [
        (_angle_system(mol1, ["BondForce", "HarmonicAngleForce"], side=None), xyz1),
        (_angle_system(mol2, ["HarmonicAngleForce"], side=25.0), xyz2),
        (_angle_system(mol3, ["BondForce"], side=None), xyz3),
    ]
    ens = build_ensemble(items)
    assert ens.n_pairs == 0

    forces = ens.split_by_system(ens.forces)
    for k, item in enumerate(items):
        alone = build_ensemble([item])
        assert torch.allclose(ens.energy[k], alone.energy[0], atol=1e-12), k
        assert torch.allclose(forces[k], alone.forces, atol=1e-12), k

    out = ens.compute_forces(inplace=False)
    assert set(out.keys()) == {"Bond", "HarmonicAngle"}
    assert torch.allclose(out["Bond"][0] + out["HarmonicAngle"][0], ens.energy, atol=1e-12)
    assert torch.allclose(out["Bond"][1] + out["HarmonicAngle"][1], ens.forces, atol=1e-12)


def test_custom_mapless_one_body_force_and_idx_validation():
    mol1, xyz1 = chain(5, 10)
    mol2, xyz2 = chain(6, 11)
    s1 = _angle_system(mol1, ["OriginRestraintForce"], param_terms=("Bonds",), side=None)
    s2 = _angle_system(mol2, ["BondForce", "OriginRestraintForce"], param_terms=("Bonds",), side=None)

    ens = build_ensemble([(s1, xyz1), (s2, xyz2)])
    assert ens.n_pairs == 0
    assert ens.term_to_param_idx_by_force["OriginRestraintForce"] is None

    expected_e0 = 0.5 * (1.5 * (xyz1[0] ** 2).sum() + 3.0 * (xyz1[2] ** 2).sum())
    assert torch.allclose(ens.energy[0], expected_e0, atol=1e-12)
    fd = _finite_diff_forces(ens, torch.cat([xyz1, xyz2]))
    assert torch.allclose(ens.forces, fd, atol=1e-6)

    # 1-D idx must raise a clear ValueError
    class _BadIdxForce(Force):
        @classmethod
        def build_params(cls, system):
            return {"idx": torch.tensor([0, 1], dtype=torch.long)}

    try:
        s_bad = _angle_system(mol1, ["_BadIdxForce"], param_terms=("Bonds",), side=None)
        Ensemble([s_bad], dtype=DTYPE)
    except ValueError as e:
        assert "2-D" in str(e), str(e)
    else:
        raise AssertionError("expected ValueError for 1-D idx")
    finally:
        Force.registry.pop("_BadIdxForce", None)


def test_custom_pair_force_fd_exclusions_and_cutoff_validation():
    mol, xyz = chain(8, 20)
    # 1. Finite-difference gradient check with shifted cutoff (both vacuum and periodic)
    for side, cutoff in ((None, 8.0), (24.0, 9.0)):
        s = _angle_system(
            mol, ["ShiftedLJForce"], param_terms=("LJ",), side=side, cutoff=cutoff, exclusions=2
        )
        ens = build_ensemble([(s, xyz)])
        forces = ens.forces.clone()
        fd = _finite_diff_forces(ens, xyz)
        scale = max(1.0, float(forces.abs().max()))
        assert float((forces - fd).abs().max()) < 1e-5 * scale, (side, cutoff)

    # 2. Exclusions 0 / 1 / 2 / 3 / explicit apply identically to custom pair-list forces
    n = mol.numAtoms
    for k, n_excl in ((0, 0), (1, n - 1), (2, 2 * n - 3), (3, 3 * n - 6)):
        s = _angle_system(mol, ["ShiftedLJForce"], param_terms=("LJ",), side=None, exclusions=k)
        ens = build_ensemble([(s, xyz)])
        assert ens.global_atom_idx_by_force["ShiftedLJForce"].shape[0] == n * (n - 1) // 2 - n_excl

    # 3. Cutoff > min(box)/2 raises in __init__ and set_box naming ShiftedLJForce
    s_bad = _angle_system(mol, ["ShiftedLJForce"], param_terms=("LJ",), side=14.0, cutoff=8.0)
    try:
        Ensemble([s_bad], dtype=DTYPE)
    except ValueError as e:
        assert "ShiftedLJForce cutoff" in str(e), str(e)
    else:
        raise AssertionError("expected ValueError for ShiftedLJForce cutoff > half box")

    s_ok = _angle_system(mol, ["ShiftedLJForce"], param_terms=("LJ",), side=20.0, cutoff=8.0)
    ens_ok = build_ensemble([(s_ok, xyz)])
    try:
        ens_ok.set_box(torch.tensor([[14.0, 14.0, 14.0]], dtype=DTYPE))
    except ValueError as e:
        assert "ShiftedLJForce cutoff" in str(e), str(e)
    else:
        raise AssertionError("expected ValueError on set_box for ShiftedLJForce cutoff")

    # 4. Periodic system without cutoff emits a warning naming ShiftedLJForce; vacuum does not
    s_nocut_per = _angle_system(mol, ["ShiftedLJForce"], param_terms=("LJ",), side=30.0, cutoff=None)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        build_ensemble([(s_nocut_per, xyz)])
    assert len(w) == 1 and "ShiftedLJForce" in str(w[0].message)

    s_nocut_vac = _angle_system(mol, ["ShiftedLJForce"], param_terms=("LJ",), side=None, cutoff=None)
    with warnings.catch_warnings(record=True) as w_vac:
        warnings.simplefilter("always")
        build_ensemble([(s_nocut_vac, xyz)])
    assert len(w_vac) == 0


def test_custom_pair_force_coexists_with_repulsion_and_heterogeneous_types():
    # Build systems with DIFFERENT numbers of unique atom types (1, 2, and 3)
    # so per-system A and B matrices have incompatible shapes (1x1, 2x2, 3x3).
    mol0, xyz0 = chain(8, 30)
    mol0.atomtype[:] = ["CAA"] * 8  # 1 unique type -> 1x1 matrix

    mol1, xyz1 = chain(9, 31)
    mol1.atomtype[:] = ["CAA", "CAG"] * 4 + ["CAA"]  # 2 unique types -> 2x2 matrix

    mol2, xyz2 = chain(10, 32)
    mol2.atomtype[:] = ["CAA", "CAG", "CAW"] * 3 + ["CAA"]  # 3 unique types -> 3x3 matrix

    mol3, xyz3 = chain(7, 33)
    mol3.angles = np.array([[i, i + 1, i + 2] for i in range(5)], dtype=np.uint32)

    items = [
        (_angle_system(mol0, ["BondForce", "RepulsionCGForce"], side=24.0, cutoff=9.0, exclusions=1), xyz0),
        (_angle_system(mol1, ["BondForce", "ShiftedLJForce"], side=None, cutoff=8.0, exclusions=2), xyz1),
        (
            _angle_system(
                mol2,
                ["BondForce", "RepulsionCGForce", "ShiftedLJForce"],
                side=26.0,
                cutoff=10.0,
                exclusions=1,
            ),
            xyz2,
        ),
        (_angle_system(mol3, ["BondForce", "HarmonicAngleForce"], side=None), xyz3),
    ]
    ens = build_ensemble(items)

    # Bonded-only system 3 must not appear in the pair list at all
    assert 3 not in set(ens.pair_to_system.tolist())
    assert set(ens.pair_to_system.tolist()) == {0, 1, 2}

    # Every system in the mixed batch must match running alone
    forces = ens.split_by_system(ens.forces)
    for k, item in enumerate(items):
        alone = build_ensemble([item])
        assert torch.allclose(ens.energy[k], alone.energy[0], atol=1e-11), k
        assert torch.allclose(forces[k], alone.forces, atol=1e-11), k

    # Per-force breakdown sums to total
    out = ens.compute_forces(inplace=False)
    assert set(out.keys()) == {"Bond", "RepulsionCG", "ShiftedLJ", "HarmonicAngle"}
    e_sum = sum(v[0] for v in out.values())
    f_sum = sum(v[1] for v in out.values())
    assert torch.allclose(e_sum, ens.energy, atol=1e-11)
    assert torch.allclose(f_sum, ens.forces, atol=1e-11)


if __name__ == "__main__":
    run_tests(globals())
