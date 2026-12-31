import math
import torch
import torch.nn as nn
import fiumd.forces
import fiumd.utils
import fiumd.parameters
import numpy as np
import moleculekit.molecule
from typing import Optional

class System(nn.Module):
    def __init__(self,
                 molecule: Optional[moleculekit.molecule.Molecule],
                 force_terms: list[str],
                 params: fiumd.parameters.Parameters,
                 box,
                 cutoff: Optional[float] = None,
                 exclusions=1,
                 cutoff_mode: str = "hard",
                ):
        """
        Parameters
        ----------
        molecule : moleculekit.molecule.Molecule or None
            Molecule defining topology (bonds, dihedrals, atom types), or None
            when topology comes solely from ``params``.
        force_terms : list of str
            Names of fiumd.forces.Force subclasses active for this system,
            e.g. ['BondForce', 'RepulsionCGForce', 'DihedralForce'].
        params : fiumd.parameters.Parameters
            Force-field and mass parameters for this system.
        box : array-like or torch.Tensor of shape (3,), or None
            Side lengths (Å) of the orthorhombic periodic box. None for a
            non-periodic (isolated, vacuum) system.
        cutoff : float or None, optional
            Cutoff distance (in Å) for nonbonded interactions in this system (default: None).
        exclusions : int or array-like of shape (n_excl, 2), optional
            Nonbonded pair exclusions for pairwise forces such as RepulsionCGForce
            (default: 1).
            - int >= 0: maximum bond separation to exclude along the molecular graph
              given by `topology_bonds()` (0 = no exclusions, 1 = 1-2 bonded pairs,
              2 = up to 1-3 pairs, 3 = up to 1-4 pairs, ...).
            - array-like / Tensor of shape (n_excl, 2): explicit local atom index
              pairs to exclude.
        cutoff_mode : {'hard', 'shift', 'force_shift'}, optional
            Cutoff truncation mode for ``RepulsionCGForce`` when ``cutoff`` is set
            (default: ``'hard'``). ``'shift'`` applies a C^0 potential shift;
            ``'force_shift'`` applies a C^1 shifted-force potential so both energy
            and force vanish smoothly at ``r == cutoff``. Ignored when ``cutoff=None``.
        """
        super().__init__()

        if cutoff is not None:
            if isinstance(cutoff, bool):
                raise TypeError("cutoff must be a float, int, scalar Tensor, or None, got bool")
            if isinstance(cutoff, torch.Tensor):
                if cutoff.dtype == torch.bool:
                    raise TypeError("cutoff tensor must be numeric, not bool")
                if cutoff.ndim != 0:
                    raise ValueError(f"System cutoff must be a scalar, got tensor of shape {tuple(cutoff.shape)}")
                cutoff = float(cutoff.item())
            elif isinstance(cutoff, (float, int)):
                cutoff = float(cutoff)
            else:
                raise TypeError(f"cutoff must be a float, int, scalar Tensor, or None, got {type(cutoff)}")
            if not (math.isfinite(cutoff) and cutoff > 0):
                raise ValueError(f"cutoff must be finite and positive, got {cutoff}")

        if box is None:
            self.periodic = False
            box = torch.zeros(3, dtype=torch.float64)   # internal convention: zeros = no box
        else:
            self.periodic = True
            raw_box = torch.as_tensor(box)
            if raw_box.dtype == torch.bool:
                raise TypeError("box must be numeric, not bool.")
            box = torch.as_tensor(box, dtype=torch.float64).detach()
            if box.shape != (3,):
                raise ValueError(f"box must have shape (3,) (or be None for a non-periodic "
                                 f"system), got {tuple(box.shape)}")
            if not bool(torch.all(torch.isfinite(box) & (box > 0))):
                raise ValueError(f"box side lengths must be positive and finite, got "
                                 f"{box.tolist()}. Use box=None for a non-periodic system.")

        if isinstance(force_terms, str):
            raise TypeError(
                f"force_terms must be a list of force names (e.g. [{force_terms!r}]), not a str."
            )
        if isinstance(force_terms, (set, frozenset)):
            force_terms = sorted(force_terms)
        else:
            force_terms = list(dict.fromkeys(force_terms))

        if not isinstance(cutoff_mode, str) or cutoff_mode not in fiumd.forces.VALID_CUTOFF_MODES:
            raise ValueError(
                f"cutoff_mode must be one of {fiumd.forces.VALID_CUTOFF_MODES}, got {cutoff_mode!r}"
            )

        self.molecule = molecule
        self.box = nn.parameter.Buffer(box)               # (3,)
        self.force_terms = force_terms  # per-interaction type
        self.params = params
        self.cutoff = cutoff
        self.cutoff_mode = cutoff_mode
        self.natoms = len(params.masses)
        self.exclusions = self._validate_exclusions(exclusions)
        self.params_by_force = self._build_force_params()

    def _validate_exclusions(self, exclusions):
        if isinstance(exclusions, (bool, float, np.floating, str)) or exclusions is None:
            raise TypeError(
                "exclusions must be a non-negative int (0 = none, 1 = 1-2, 2 = up to 1-3, "
                "3 = up to 1-4, ...) or an (n_excl, 2) array/Tensor of local atom index pairs, "
                f"got {type(exclusions).__name__}."
            )
        if isinstance(exclusions, (int, np.integer)):
            exclusions = int(exclusions)
            if exclusions < 0:
                raise ValueError(f"exclusions must be >= 0, got {exclusions}.")
            return exclusions

        pairs = torch.as_tensor(exclusions)
        if pairs.numel() == 0:
            if pairs.ndim not in (1, 2) or (pairs.ndim == 2 and pairs.shape[1] != 2):
                raise ValueError(
                    f"Explicit exclusions must have shape (n_excl, 2), got {tuple(pairs.shape)}."
                )
            return torch.empty((0, 2), dtype=torch.long)
        if pairs.is_floating_point() or pairs.dtype == torch.bool:
            raise TypeError(
                f"Explicit exclusions must have integer atom indices, got dtype {pairs.dtype}."
            )
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError(
                f"Explicit exclusions must have shape (n_excl, 2), got {tuple(pairs.shape)}."
            )
        pairs = pairs.detach().cpu().long()
        bad = (pairs < 0).any(dim=1) | (pairs >= self.natoms).any(dim=1) | (pairs[:, 0] == pairs[:, 1])
        if bool(bad.any()):
            shown = ", ".join(f"({int(i)}, {int(j)})" for i, j in pairs[bad][:10].tolist())
            raise ValueError(
                f"Explicit exclusions contain {int(bad.sum())} invalid pairs for {self.natoms} "
                f"atoms (index out of range or atom paired with itself): {shown}."
            )
        return torch.unique(torch.sort(pairs, dim=1).values, dim=0)

    def __repr__(self):
        return f"<System: {self.natoms} atoms{'' if self.periodic else ', non-periodic'}>"

        
    def _build_force_params(self):

        params_by_force = {}

        for force_name in self.force_terms:
            if force_name not in fiumd.forces.Force.registry:
                raise KeyError(
                    f"Unknown force term {force_name!r}. Registered forces: "
                    f"{sorted(fiumd.forces.Force.registry)}."
                )
            force_cls = fiumd.forces.Force.registry[force_name]
            params = force_cls.build_params(self)
            params_by_force[force_name] = params

        return params_by_force

    def topology_bonds(self) -> torch.Tensor:
        """
        Bonds of the molecular graph, as local atom indices.

        Taken from `molecule.bonds` (falls back to `params.bond_params["idx"]` if
        there is no molecule). This is the topology only: it does not depend on
        whether the system has BondForce in its force_terms.

        Returns
        -------
        torch.Tensor, shape (nbonds, 2), dtype long
            Unique pairs with i < j. Empty (0, 2) if the system has no bonds.
        """
        bonds = None
        if self.molecule is not None and getattr(self.molecule, "bonds", None) is not None:
            bonds = torch.as_tensor(np.asarray(self.molecule.bonds, dtype=np.int64))
        elif getattr(self.params, "bond_params", None) is not None:
            bonds = self.params.bond_params["idx"].detach().cpu().long()

        if bonds is None or bonds.numel() == 0:
            return torch.empty((0, 2), dtype=torch.long)
        return torch.unique(torch.sort(bonds.reshape(-1, 2), dim=1).values, dim=0)

    def exclusion_pairs(self) -> torch.Tensor:
        """
        Atom pairs excluded from pairwise nonbonded forces (e.g. RepulsionCGForce),
        as local atom indices.

        Controlled by `self.exclusions`:
        - If an int `k >= 0`: excludes all pairs at shortest-path bond distance
          `1 <= d <= k` in the molecular graph given by `topology_bonds()`
          (0 = none, 1 = 1-2, 2 = up to 1-3, 3 = up to 1-4, ...).
        - If a Tensor of shape (n_excl, 2): returns those explicit pairs directly.

        Returns
        -------
        torch.Tensor, shape (nexcl, 2), dtype long
            Unique pairs with i < j.
        """
        if isinstance(self.exclusions, torch.Tensor):
            return self.exclusions.clone()
        if self.exclusions == 0:
            return torch.empty((0, 2), dtype=torch.long)

        bonds = self.topology_bonds()
        if bonds.shape[0] == 0 or self.exclusions == 1:
            return bonds

        # Build undirected adjacency list from topology_bonds() and BFS up to
        # self.exclusions hops from each bonded atom to collect unique (u < v) pairs.
        adj: dict[int, list[int]] = {}
        self_pairs = []
        for u, v in bonds.tolist():
            if u == v:
                self_pairs.append((u, v))
                continue
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)

        excluded = set(self_pairs)
        max_hops = self.exclusions
        for start in adj:
            visited = {start}
            frontier = [start]
            for _ in range(max_hops):
                next_frontier = []
                for node in frontier:
                    for nbr in adj[node]:
                        if nbr not in visited:
                            visited.add(nbr)
                            next_frontier.append(nbr)
                            if start < nbr:
                                excluded.add((start, nbr))
                if not next_frontier:
                    break
                frontier = next_frontier

        if not excluded:
            return torch.empty((0, 2), dtype=torch.long)
        return torch.tensor(sorted(excluded), dtype=torch.long)


    def attrs_info(self):
        fiumd.utils.attrs_info(self)

    def methods_info(self):
        fiumd.utils.methods_info(self)
