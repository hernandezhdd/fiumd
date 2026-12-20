import torch
import torch.nn as nn
# from fiumd.forces import Force
import fiumd.forces
import fiumd.utils
import fiumd.parameters
import numpy as np
from typing import Type
import moleculekit.molecule
from typing import Optional

class System(nn.Module):
    def __init__(self,
                 molecule: Optional[moleculekit.molecule.Molecule],
                 force_terms: list[str],
                 # params: dict[str, dict[str, torch.Tensor]],
                 params: fiumd.parameters.Parameters,
                 box,
                 cutoff: Optional[float] = None,
                ):
        """
        Parameters
        ----------

        box : torch.Tensor, shape (3,), or None
            Side lengths (Å) of the orthorhombic periodic box. None for a
            non-periodic (isolated, vacuum) system.
        molecule: molecule in system (moleculekit.molecule.Molecule)
        force_terms : list of str
            Names of fiumd.forces.Force subclasses active for this system,
            e.g. ['BondForce', 'RepulsionCGForce', 'DihedralForce'].
        params: fiumd.parameters.Parameters
        cutoff : float or None, optional
            Cutoff distance (in Å) for nonbonded interactions in this system (default: None).
        """
        super().__init__()

        if cutoff is not None:
            if isinstance(cutoff, torch.Tensor):
                if cutoff.ndim != 0:
                    raise ValueError(f"System cutoff must be a scalar, got tensor of shape {tuple(cutoff.shape)}")
                cutoff = float(cutoff.item())
            elif isinstance(cutoff, (float, int)):
                cutoff = float(cutoff)
            else:
                raise TypeError(f"cutoff must be a float, int, scalar Tensor, or None, got {type(cutoff)}")
            if cutoff <= 0:
                raise ValueError(f"cutoff must be positive, got {cutoff}")

        if box is None:
            self.periodic = False
            box = torch.zeros(3)                # internal convention: zeros = no box
        else:
            self.periodic = True
            box = torch.as_tensor(box)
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

        self.molecule = molecule
        self.box = nn.parameter.Buffer(box)               # (3,)
        self.force_terms = force_terms  # per-interaction type
        self.params = params
        self.cutoff = cutoff
        self.natoms = len(params.masses)
        self.params_by_force = self._build_force_params()

    def __repr__(self):
        return f"<System: {self.natoms} atoms{'' if self.periodic else ', non-periodic'}>"

        
    def _build_force_params(self):

        params_by_force = {}

        for force_name in self.force_terms:

            force_cls = fiumd.forces.Force.registry[force_name]
            # kwargs = self.params[force_name]

            params = force_cls.build_params(self)# , **kwargs)
            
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

        Currently the 1-2 pairs: atoms directly bonded in the topology
        (see `topology_bonds`).

        TODO (configurable exclusions): this is the single place that decides the
        exclusions; the Ensemble only consumes its output. To support 1-2-3,
        1-2-3-4, ... exclusions, add an option to System (e.g. the maximum bond
        separation to exclude, 1 = 1-2, 2 = up to 1-3, 3 = up to 1-4) and build the
        pairs here from the graph given by `topology_bonds()`.

        Returns
        -------
        torch.Tensor, shape (nexcl, 2), dtype long
            Unique pairs with i < j.
        """
        return self.topology_bonds()


    def attrs_info(self):
        fiumd.utils.attrs_info(self)

    def methods_info(self):
        fiumd.utils.methods_info(self)
