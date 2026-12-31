"""Shared helpers for the FiuMD tests: small synthetic CA-like systems built with
a fake force field through the real Parameters / System / Ensemble code.

No downloaded inputs are needed. The tests run with pytest
(`python -m pytest tests`) or as plain scripts (`python tests/test_xxx.py`).
"""
import traceback

import numpy as np
import torch
from moleculekit.molecule import Molecule

from fiumd.ensembles import Ensemble
from fiumd.parameters import Parameters
from fiumd.systems import System

DTYPE = torch.float64
ALL_FORCES = ["BondForce", "RepulsionCGForce", "DihedralForce"]
ALL_PARAM_TERMS = ["Bonds", "RepulsionCG", "Dihedrals"]
# Force class name -> Force.name (key of Ensemble.compute_forces(inplace=False))
FORCE_LABEL = {"BondForce": "Bond", "RepulsionCGForce": "RepulsionCG", "DihedralForce": "Dihedral"}


class FakeFF:
    """Minimal force field with the methods Parameters uses."""
    prm = None

    def get_LJ(self, at):
        return {"CAA": (4.0, 0.3), "CAG": (3.6, 0.2), "CAW": (4.4, 0.5)}[at]

    def get_bond(self, a, b):
        return (100.0, 3.8)

    def get_dihedral(self, a, b, c, d):
        return [(0.5, 0.0, 1.0), (0.2, 0.3, 2.0)]


def chain(n, seed):
    """Linear chain of n beads with random bead types and helix-like coordinates."""
    rng = np.random.default_rng(seed)
    mol = Molecule().empty(n)
    mol.atomtype[:] = rng.choice(["CAA", "CAG", "CAW"], n)
    mol.masses = np.full(n, 12.0, dtype=np.float32)
    mol.charge[:] = 0.0
    mol.bonds = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.uint32).reshape(-1, 2)
    mol.dihedrals = np.array([[i, i + 1, i + 2, i + 3] for i in range(n - 3)],
                             dtype=np.uint32).reshape(-1, 4)
    t = np.arange(n)
    xyz = np.stack([2.3 * np.cos(1.7 * t), 2.3 * np.sin(1.7 * t), 1.5 * t], 1)
    xyz += 0.2 * rng.standard_normal(xyz.shape)
    return mol, torch.tensor(xyz, dtype=DTYPE)


def molecule_from_bonds(bonds, types):
    """Molecule with the given bond graph (any topology: branches, rings, several
    molecules); angles and dihedrals are derived from the bonds."""
    from moleculekit.util import calculateAnglesAndDihedrals

    n = len(types)
    mol = Molecule().empty(n)
    mol.atomtype[:] = types
    mol.masses = np.full(n, 12.0, dtype=np.float32)
    mol.charge[:] = 0.0
    mol.bonds = np.asarray(bonds, dtype=np.uint32).reshape(-1, 2)
    if len(mol.bonds):
        mol.angles, mol.dihedrals = calculateAnglesAndDihedrals(mol.bonds)
    return mol


def system_from_molecule(mol, force_terms, param_terms=ALL_PARAM_TERMS, side=60.0, cutoff=None,
                         exclusions=1, cutoff_mode="hard"):
    """side=None gives a non-periodic system."""
    params = Parameters(FakeFF(), mol, param_terms, precision=DTYPE)
    box = None if side is None else torch.full((3,), side, dtype=DTYPE)
    return System(molecule=mol, force_terms=force_terms, params=params, box=box, cutoff=cutoff,
                  exclusions=exclusions, cutoff_mode=cutoff_mode)


def make_system(n, seed, force_terms, cutoff=None, side=60.0, exclusions=1, cutoff_mode="hard"):
    """Return (System, positions) for a linear chain."""
    mol, xyz = chain(n, seed)
    return system_from_molecule(mol, force_terms, side=side, cutoff=cutoff,
                                exclusions=exclusions, cutoff_mode=cutoff_mode), xyz


def build_ensemble(systems_and_positions, device="cpu"):
    """Ensemble from [(System, positions), ...], with positions set (forces computed)."""
    systems = [s for s, _ in systems_and_positions]
    ens = Ensemble(systems, device=device, dtype=DTYPE)
    ens.set_positions(torch.cat([x for _, x in systems_and_positions]).to(device))
    return ens


def run_tests(namespace):
    """Plain-python runner: call every `test_*` function in `namespace`."""
    failed = 0
    for name, fn in sorted(namespace.items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception:
                failed += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    print("ALL OK" if not failed else f"{failed} FAILED")
    raise SystemExit(1 if failed else 0)
