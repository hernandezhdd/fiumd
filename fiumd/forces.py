from __future__ import annotations
import math
import torch
import torch.nn as nn
import fiumd.systems
import fiumd.utils

class Force(nn.Module):
    """
    Abstract base class for a force term (bond, angle, torsion, nonbonded pair,
    NNP, etc.). Each subclass must implement ``forward()``; topology and pair
    forces registered via ``System(force_terms=...)`` must also implement
    ``build_params(cls, system)``.
    """
    registry = {}
    # True for forces that read the ensemble's all-pairs geometry (pairs_distances,
    # pairs_unitvec, ...). The Ensemble only builds pairs for systems with such a force.
    uses_pair_list = False

    def __init__(self, name):
        super().__init__()
        self.name = name

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        Force.registry[cls.__name__] = cls

    @classmethod
    def build_params(cls, system: fiumd.systems.System) -> dict:
        raise NotImplementedError("Subclasses must implement build_params(system)")

    @classmethod
    def prepare_kwarg_params(cls, ensemble, force_name: str, *, exclude_keys=()) -> dict:
        """
        Assemble batched ``kwarg_params`` for this force from per-system
        ``system.params_by_force[force_name]`` dictionaries.

        Default behavior:
        - Keys in ``exclude_keys`` are skipped (subclasses can handle
          non-concatenable structures such as per-system type-pair matrices).
        - ``"cutoff"`` (or per-system ``system.cutoff`` when ``cls.uses_pair_list``
          is True) is expanded to shape ``(n_terms,)`` via ``term_to_system``, or
          ``None`` if no active system sets a cutoff.
        - For topology-indexed forces (``not cls.uses_pair_list``), ``"params"``
          is gathered via ``map[:, 1]`` when ``"map"`` is also present, supporting
          deduplicated parameter tables (bonds, angles, dihedrals, impropers).
        - Remaining keys are concatenated along ``dim=0`` across active systems
          and moved to ``ensemble.device`` (and ``ensemble.dtype`` if floating).
        """
        excluded = set(exclude_keys)
        param_keys = list(ensemble._param_names_by_force[force_name])
        force_systems = [s for s in ensemble.systems if force_name in s.params_by_force]
        term_to_system = ensemble.term_to_system_by_force[force_name]

        kwarg_params = {}
        for key in param_keys:
            if key in excluded or key == "cutoff":
                continue
            if key == "params" and not cls.uses_pair_list and "map" in param_keys:
                key_list = [
                    s.params_by_force[force_name]["params"][
                        s.params_by_force[force_name]["map"][:, 1]
                    ]
                    for s in force_systems
                ]
            else:
                key_list = [s.params_by_force[force_name][key] for s in force_systems]
            cat_tensor = torch.cat(key_list, dim=0)
            if cat_tensor.is_floating_point():
                kwarg_params[key] = cat_tensor.to(device=ensemble.device, dtype=ensemble.dtype)
            else:
                kwarg_params[key] = cat_tensor.to(device=ensemble.device)

        if ("cutoff" in param_keys or cls.uses_pair_list) and "cutoff" not in excluded:
            sys_cutoffs = [
                s.params_by_force[force_name].get("cutoff", getattr(s, "cutoff", None))
                if force_name in s.params_by_force else None
                for s in ensemble.systems
            ]
            if any(c is not None for c in sys_cutoffs):
                cutoff_per_sys = torch.tensor(
                    [float(c) if c is not None else float("inf") for c in sys_cutoffs],
                    device=ensemble.device,
                    dtype=ensemble.dtype,
                )
                kwarg_params["cutoff"] = cutoff_per_sys[term_to_system]
            else:
                kwarg_params["cutoff"] = None

        return kwarg_params

    def forward(self, ensemble, inplace=True):
        """
        Compute energy and forces for this term.

        Parameters
        ----------
        ensemble : Ensemble
            An ensemble object containing current positions and precomputed quantities.
        inplace : bool, optional
            If True, accumulate into ``ensemble.energy`` and ``ensemble.forces``
            and return ``None``. If False, return ``(energy, forces)``.

        Returns
        -------
        None or tuple[torch.Tensor, torch.Tensor]
            ``None`` if ``inplace=True``; otherwise ``(energy, forces)`` with
            shapes ``(nsystems,)`` and ``(total_atoms, 3)``.
        """
        raise NotImplementedError("Subclasses must implement forward()")

def _require_params(system, force_name, params, param_term, topology_attr=None):
    """
    Raise a clear error when `force_name` is in a system's force_terms but the
    system's Parameters has nothing for it (Parameters stores None in that case).

    Parameters
    ----------
    system : fiumd.systems.System
    force_name : str
        Name of the Force subclass, e.g. "BondForce".
    params : dict or None
        What the force would use, e.g. system.params.bond_params.
    param_term : str
        Term that must be passed to fiumd.parameters.Parameters, e.g. "Bonds".
    topology_attr : str or None
        Molecule attribute holding the topology terms, e.g. "bonds". If the
        molecule has none, the error says so instead of blaming Parameters.
    """
    if params is not None:
        return params

    mol = getattr(system, "molecule", None)
    if topology_attr is not None and mol is not None \
            and len(getattr(mol, topology_attr, [])) == 0:
        reason = (f"its molecule has no {topology_attr}, so there are no {force_name} "
                  f"terms to compute")
    else:
        reason = (f"its Parameters has no parameters for this term (was Parameters "
                  f"built with {param_term!r} in `terms`?)")
    raise ValueError(
        f"{system!r} lists {force_name!r} in force_terms, but {reason}. "
        f"Remove {force_name!r} from this system's force_terms (systems in an "
        f"ensemble can have different force terms) or fix its molecule/Parameters."
    )


class BondForce(Force):
    def __init__(self,
                 term_to_pair: torch.Tensor,
                 global_atom_idx: torch.Tensor,
                 term_to_system: torch.Tensor,
                 term_to_param_idx: torch.Tensor,
                 atom_types: torch.Tensor,
                 kwarg_params: dict[str, torch.Tensor]):
        """
        Initialize the BondForce object.

        Parameters:
        - term_to_pair: Unused (None). Bonds compute their own bond vectors from
          positions, so they do not depend on the ensemble pair list or on the
          order of the two atoms in a bond.
        - global_atom_idx (Tensor): (nbonds, 2) global atom indices [a, b] of each bond.
        - term_to_system (Tensor): Maps each bond to its system index (which system it belongs to).
        - kwarg_params: 'params' tensor (nbonds, 2) with [k, r0] per bond.
        """
        super().__init__("Bond")

        self.global_atom_idx = nn.parameter.Buffer(global_atom_idx, persistent=True)
        self.term_to_system = nn.parameter.Buffer(term_to_system, persistent=True)
        self.term_to_param_idx = (
            nn.parameter.Buffer(term_to_param_idx, persistent=True)
            if term_to_param_idx is not None else None
        )

        self.r0 = nn.parameter.Buffer(kwarg_params['params'][:, 1], persistent=True)
        self.k = nn.parameter.Buffer(kwarg_params['params'][:, 0], persistent=True)

        # Temporary buffers (non-persistent) matching parameter device and dtype
        nterms = self.global_atom_idx.shape[0]
        buf_device = self.k.device
        buf_dtype = self.k.dtype
        self.pot = nn.parameter.Buffer(torch.empty(nterms, device=buf_device, dtype=buf_dtype), persistent=False)
        self.x = nn.parameter.Buffer(torch.empty(nterms, device=buf_device, dtype=buf_dtype), persistent=False)
        self.forces = nn.parameter.Buffer(torch.empty((nterms, 3), device=buf_device, dtype=buf_dtype), persistent=False)
        self.vec = nn.parameter.Buffer(torch.empty((nterms, 3), device=buf_device, dtype=buf_dtype), persistent=False)
        self._pbc_offset = nn.parameter.Buffer(torch.empty((nterms, 3), device=buf_device, dtype=buf_dtype), persistent=False)

    @classmethod
    def build_params(cls,
                     system: fiumd.systems.System,
                     ) -> dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        system : fiumd.systems.System
    
        Returns
        -------
        kwarg_params : dict[str, torch.Tensor]
        """
        return _require_params(system, cls.__name__, system.params.bond_params,
                               param_term="Bonds", topology_attr="bonds")

    def forward(self, ensemble, inplace=True):
        """
        Harmonic bonds, V = k (r - r0)^2, with r = |r_a - r_b| (minimum image).

        Parameters
        ----------
        ensemble : Ensemble
            Uses ensemble.positions and ensemble.box.
        inplace : bool
            If True, add energy/forces into the ensemble; otherwise return them.

        Returns
        -------
        None if inplace, else (energy (nsystems,), forces (natoms, 3))
        """
        with torch.inference_mode():
            # Bond vector r_a - r_b in the bond's own atom order, with minimum image
            pos = ensemble.positions
            torch.sub(pos[self.global_atom_idx[:, 0]], pos[self.global_atom_idx[:, 1]], out=self.vec)
            if ensemble._any_periodic:
                fiumd.utils.minimum_image_(self.vec, ensemble.box[self.term_to_system], self._pbc_offset,
                                           ensemble.nonperiodic_mask(self.term_to_system))

            self.x.copy_(self.vec.norm(dim=-1))                                  # r (nbonds,)
            self.forces.copy_(self.vec)
            self.forces.div_(self.x.unsqueeze(-1).clamp_min(1e-8))               # unit vector, a <- b
            self.x.sub_(self.r0)                                                 # r - r0

            # self.pot initially holds k*x, becomes k*x^2 after mul_
            self.pot.copy_(self.x)        # (nbonds,)
            self.pot.mul_(self.k)

            self.forces.mul_( 2 * self.pot.unsqueeze(-1) ) # here self.pot is just k*x
    
            self.pot.mul_(self.x)
        
        if inplace:
            # Accumulate bond potential energy into the ensemble's energy tensor,
            # indexing energy by the system the bond belongs to
            ensemble.energy.index_add_(0, self.term_to_system, self.pot)

            # Accumulate forces on the atoms involved in each bond:
            # For the first atom in the pair, subtract the bond force vector
            ensemble.forces.index_add_(0, self.global_atom_idx[:, 0], -self.forces)

            # For the second atom in the pair, add the bond force vector
            ensemble.forces.index_add_(0, self.global_atom_idx[:, 1], +self.forces)

            # No return needed since ensemble is updated in-place
            return None
        else:
            # Return computed potentials and bond forces without modifying ensemble

            # Accumulate bond potential energy into the ensemble's energy tensor,
            # indexing energy by the system the bond belongs to
            energy = torch.zeros_like(ensemble.energy)
            forces = torch.zeros_like(ensemble.forces)
            energy.index_add_(0, self.term_to_system, self.pot)

            # Accumulate forces on the atoms involved in each bond:
            # For the first atom in the pair, subtract the bond force vector
            forces.index_add_(0, self.global_atom_idx[:, 0], -self.forces)

            # For the second atom in the pair, add the bond force vector
            forces.index_add_(0, self.global_atom_idx[:, 1], +self.forces)
            return energy, forces
            
    def attrs_info(self):
        fiumd.utils.attrs_info(self)

    def methods_info(self):
        fiumd.utils.methods_info(self)


VALID_CUTOFF_MODES = ("hard", "shift", "force_shift")


class RepulsionCGForce(Force):
    uses_pair_list = True

    def __init__(self,
                 term_to_pair: torch.Tensor,
                 global_atom_idx: torch.Tensor,
                 term_to_system: torch.Tensor,
                 term_to_param_idx: torch.Tensor,
                 atom_types: torch.Tensor,
                 kwarg_params: dict[str, torch.Tensor],
                 scale=1.0,
                 cutoff_mode: str | None = None):
        """
        Repulsion force using a coarse-grained ``r^-6`` repulsion model.

        Parameters
        ----------
        term_to_pair : torch.Tensor
            Maps the relevant repulsion pair indices to the global pair list.
        global_atom_idx : torch.Tensor
            Atom index pairs of shape ``(npairs, 2)``.
        term_to_system : torch.Tensor
            Maps each pair to its system index.
        term_to_param_idx : torch.Tensor or None
            Unused (``None``).
        atom_types : torch.Tensor
            Atom type index for each atom, shape ``(total_atoms,)``.
        kwarg_params : dict
            Contains precomputed per-pair ``'coef'`` tensor of shape ``(npairs,)``,
            and optionally ``'cutoff'`` (scalar or ``(npairs,)`` tensor) and
            ``'cutoff_mode'`` (``'hard'``, ``'shift'``, or ``'force_shift'``).
        scale : float, optional
            Positive scaling divisor for energy/force (default: ``1.0``).
        cutoff_mode : {'hard', 'shift', 'force_shift'} or None, optional
            Truncation mode when a cutoff is active. If ``None``, read from
            ``kwarg_params.get('cutoff_mode', 'hard')``.
            - ``'hard'``: abrupt truncation at ``r_c`` (default, legacy behavior).
            - ``'shift'``: C^0 potential shift ``(B/s)(r^-6 - r_c^-6)`` for ``r <= r_c``.
            - ``'force_shift'``: C^1 shifted-force potential
              ``(B/s)(r^-6 - r_c^-6 + 6 r_c^-7 (r - r_c))`` for ``r <= r_c``.
        """
        super().__init__("RepulsionCG")

        if cutoff_mode is None:
            cutoff_mode = kwarg_params.get("cutoff_mode", "hard")
        if not isinstance(cutoff_mode, str) or cutoff_mode not in VALID_CUTOFF_MODES:
            raise ValueError(
                f"cutoff_mode must be one of {VALID_CUTOFF_MODES}, got {cutoff_mode!r}"
            )
        self.cutoff_mode = cutoff_mode

        # Persistent buffers
        self.term_to_pair = nn.parameter.Buffer(term_to_pair, persistent=True)
        self.global_atom_idx = nn.parameter.Buffer(global_atom_idx, persistent=True)
        self.term_to_system = nn.parameter.Buffer(term_to_system, persistent=True)
        self.term_to_param_idx = (
            nn.parameter.Buffer(term_to_param_idx, persistent=True)
            if term_to_param_idx is not None else None
        )
        self.atom_types = nn.parameter.Buffer(atom_types, persistent=True)
        if isinstance(scale, bool) or not isinstance(scale, (float, int)):
            raise TypeError(f"scale must be a float or int, got {type(scale).__name__}")
        scale = float(scale)
        if not (scale > 0.0 and math.isfinite(scale)):
            raise ValueError(f"scale must be finite and positive, got {scale}")
        self.scale = scale

        if "coef" not in kwarg_params:
            raise ValueError(
                "RepulsionCGForce requires a per-pair 'coef' tensor in kwarg_params "
                "(see fiumd.ensembles.lookup_pair_matrix / build_repulsion_coefs)."
            )
        if kwarg_params["coef"].shape != (self.term_to_pair.shape[0],):
            raise ValueError(
                f"'coef' must have shape ({self.term_to_pair.shape[0]},), "
                f"got {tuple(kwarg_params['coef'].shape)}"
            )
        self.coef = nn.parameter.Buffer(kwarg_params["coef"], persistent=True)  # (npairs,)

        # Temporary buffers (non-persistent) matching coef's device and dtype
        npairs = self.term_to_pair.shape[0]
        buf_device = self.coef.device
        buf_dtype = self.coef.dtype
        self.pot = nn.parameter.Buffer(torch.empty(npairs, device=buf_device, dtype=buf_dtype), persistent=False)
        self.forces = nn.parameter.Buffer(torch.empty((npairs, 3), device=buf_device, dtype=buf_dtype), persistent=False)
        self.rinv1 = nn.parameter.Buffer(torch.empty(npairs, device=buf_device, dtype=buf_dtype), persistent=False)
        self.rinv6 = nn.parameter.Buffer(torch.empty(npairs, device=buf_device, dtype=buf_dtype), persistent=False)

        cutoff = kwarg_params.get("cutoff")
        if cutoff is not None:
            if isinstance(cutoff, bool):
                raise TypeError("cutoff must be float, int, Tensor, or None, got bool")
            if isinstance(cutoff, (float, int)):
                cutoff_f = float(cutoff)
                if cutoff_f != cutoff_f or cutoff_f <= 0:
                    raise ValueError(f"cutoff must be positive and non-NaN, got {cutoff}")
                self.cutoff = cutoff_f
            elif isinstance(cutoff, torch.Tensor):
                if cutoff.dtype == torch.bool:
                    raise TypeError("cutoff tensor must be numeric, not bool")
                if bool(torch.isnan(cutoff).any()) or bool((cutoff <= 0).any()):
                    raise ValueError("cutoff values must be positive and non-NaN.")
                if cutoff.ndim == 0:
                    self.cutoff = float(cutoff.item())
                elif cutoff.shape == (npairs,):
                    self.cutoff = nn.parameter.Buffer(
                        cutoff.to(device=buf_device, dtype=buf_dtype), persistent=True
                    )
                else:
                    raise ValueError(
                        f"cutoff tensor must be scalar or have shape ({npairs},), "
                        f"got {tuple(cutoff.shape)}"
                    )
            else:
                raise TypeError(f"cutoff must be float, int, Tensor, or None, got {type(cutoff)}")
            self.cutoff_mask = nn.parameter.Buffer(
                torch.empty(npairs, device=buf_device, dtype=torch.bool), persistent=False
            )
        else:
            self.cutoff = None
            self.cutoff_mask = None

        self._update_cutoff_shift_buffers()

    def _update_cutoff_shift_buffers(self):
        """Precompute cutoff shift terms (handling +inf entries in mixed-cutoff batches)."""
        if self.cutoff is None or self.cutoff_mode == "hard":
            self._rc_inv6 = None
            self._rc_inv7 = None
            self._rc_finite_cutoff = None
            return
        if isinstance(self.cutoff, torch.Tensor):
            if self.cutoff.device.type == "meta":
                return
            finite = torch.isfinite(self.cutoff)
            rc_safe = torch.where(finite, self.cutoff, torch.ones_like(self.cutoff))
            rc_inv = torch.where(finite, rc_safe.reciprocal(), torch.zeros_like(self.cutoff))
            rc_inv6 = rc_inv.pow(6)
            if "_rc_inv6" not in self._buffers:
                self.register_buffer("_rc_inv6", rc_inv6, persistent=False)
            else:
                self._rc_inv6.copy_(rc_inv6)
            if self.cutoff_mode == "force_shift":
                rc_inv7 = rc_inv6 * rc_inv
                rc_fin = torch.where(finite, self.cutoff, torch.zeros_like(self.cutoff))
                if "_rc_inv7" not in self._buffers:
                    self.register_buffer("_rc_inv7", rc_inv7, persistent=False)
                    self.register_buffer("_rc_finite_cutoff", rc_fin, persistent=False)
                else:
                    self._rc_inv7.copy_(rc_inv7)
                    self._rc_finite_cutoff.copy_(rc_fin)
            else:
                self._rc_inv7 = None
                self._rc_finite_cutoff = None
        else:
            if math.isfinite(self.cutoff):
                rc_inv = 1.0 / self.cutoff
                self._rc_inv6 = rc_inv ** 6
                if self.cutoff_mode == "force_shift":
                    self._rc_inv7 = self._rc_inv6 * rc_inv
                    self._rc_finite_cutoff = self.cutoff
                else:
                    self._rc_inv7 = None
                    self._rc_finite_cutoff = None
            else:
                self._rc_inv6 = 0.0
                if self.cutoff_mode == "force_shift":
                    self._rc_inv7 = 0.0
                    self._rc_finite_cutoff = 0.0
                else:
                    self._rc_inv7 = None
                    self._rc_finite_cutoff = None

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._update_cutoff_shift_buffers()
        return self

    @classmethod
    def build_params(cls,
                     system: fiumd.systems.System,
                     ) -> dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        system : fiumd.systems.System

        Returns
        -------
        nonbonded_params : dict[str, torch.Tensor]
        """
        kwarg_params = dict(_require_params(system, cls.__name__,
                                            system.params.nonbonded_params,
                                            param_term="RepulsionCG"))

        _, kwarg_params['B'] = system.params.get_AB()
        kwarg_params['cutoff'] = getattr(system, 'cutoff', None)
        kwarg_params['cutoff_mode'] = getattr(system, 'cutoff_mode', 'hard')

        return kwarg_params

    @classmethod
    def prepare_kwarg_params(cls, ensemble, force_name: str, *, exclude_keys=()) -> dict:
        excluded = set(exclude_keys) | {"B", "cutoff_mode"}
        kwarg_params = super().prepare_kwarg_params(
            ensemble, force_name, exclude_keys=excluded
        )
        kwarg_params["coef"] = ensemble.lookup_pair_matrix(force_name, "B")
        force_systems = [s for s in ensemble.systems if force_name in s.params_by_force]
        active_modes = {
            s.params_by_force[force_name].get("cutoff_mode", getattr(s, "cutoff_mode", "hard"))
            for s in force_systems
            if s.params_by_force[force_name].get("cutoff", getattr(s, "cutoff", None)) is not None
        }
        if len(active_modes) > 1:
            raise ValueError(
                f"{force_name}: all systems with a finite cutoff must share the same "
                f"cutoff_mode, got {sorted(active_modes)}."
            )
        if len(active_modes) == 1:
            kwarg_params["cutoff_mode"] = next(iter(active_modes))
        else:
            all_modes = {
                s.params_by_force[force_name].get("cutoff_mode", getattr(s, "cutoff_mode", "hard"))
                for s in force_systems
            }
            kwarg_params["cutoff_mode"] = next(iter(all_modes)) if len(all_modes) == 1 else "hard"
        return kwarg_params

    def forward(self, ensemble, inplace=True):
        """
        Compute repulsion CG potentials and forces.

        Parameters:
        - ensemble: The Ensemble object containing distance and direction data.
        - inplace: Whether to write into the ensemble energy/force tensors directly.

        Returns:
        - None if inplace=True
        - Tuple (energy, forces) if inplace=False
        """
        with torch.inference_mode():
            dist = ensemble.pairs_distances[self.term_to_pair]             # (npairs,)
            self.rinv1.copy_(dist)
            if self.cutoff is not None:
                torch.gt(self.rinv1, self.cutoff, out=self.cutoff_mask)    # True where dist > cutoff
            self.rinv1.reciprocal_()                                       # 1/r
            if self.cutoff is not None:
                self.rinv1.masked_fill_(self.cutoff_mask, 0.0)             # 0 where dist > cutoff
            self.rinv6.copy_(self.rinv1).pow_(6)                           # 1/r^6 (0 where dist > cutoff)

            if self.cutoff is None or self.cutoff_mode == "hard":
                self.pot.copy_(self.coef).mul_(self.rinv6).div_(self.scale)   # V = (B/s) * r^-6
                # dV/dr = -6 * (B/s) * r^-7 = -6 * V / r
                self.forces.copy_(ensemble.pairs_unitvec[self.term_to_pair])
                self.forces.mul_(-6).mul_(self.pot.unsqueeze(-1)).mul_(self.rinv1.unsqueeze(-1))
            elif self.cutoff_mode == "shift":
                # Force is identical to hard cutoff; potential is shifted by -(B/s) * rc^-6 for r <= rc
                self.pot.copy_(self.coef).mul_(self.rinv6).div_(self.scale)
                self.forces.copy_(ensemble.pairs_unitvec[self.term_to_pair])
                self.forces.mul_(-6).mul_(self.pot.unsqueeze(-1)).mul_(self.rinv1.unsqueeze(-1))
                self.rinv6.sub_(self._rc_inv6)
                self.rinv6.masked_fill_(self.cutoff_mask, 0.0)
                self.pot.copy_(self.coef).mul_(self.rinv6).div_(self.scale)
            else:
                # force_shift (C^1):
                #   V(r)    = (B/s) * ((r^-6 - rc^-6) + 6 * rc^-7 * (r - rc))  for r <= rc
                #   dV/dr   = -6 * (B/s) * (r^-7 - rc^-7)                       for r <= rc
                self.pot.copy_(self.rinv6).mul_(self.rinv1)                    # r^-7
                self.pot.sub_(self._rc_inv7)                                   # r^-7 - rc^-7
                self.pot.masked_fill_(self.cutoff_mask, 0.0)
                self.pot.mul_(self.coef).mul_(-6.0 / self.scale)               # dV/dr
                self.forces.copy_(ensemble.pairs_unitvec[self.term_to_pair])
                self.forces.mul_(self.pot.unsqueeze(-1))

                self.rinv6.sub_(self._rc_inv6)                                 # r^-6 - rc^-6
                self.rinv1.copy_(dist).sub_(self._rc_finite_cutoff)            # r - rc (0 if rc=inf)
                self.rinv1.mul_(self._rc_inv7).mul_(6.0)                       # 6 * rc^-7 * (r - rc)
                self.rinv6.add_(self.rinv1)
                self.rinv6.masked_fill_(self.cutoff_mask, 0.0)
                self.pot.copy_(self.coef).mul_(self.rinv6).div_(self.scale)

        if inplace:
            ensemble.energy.index_add_(0, self.term_to_system, self.pot)
            ensemble.forces.index_add_(0, self.global_atom_idx[:, 0], -self.forces)
            ensemble.forces.index_add_(0, self.global_atom_idx[:, 1], +self.forces)
            return None
        else:
            energy = torch.zeros_like(ensemble.energy)
            forces = torch.zeros_like(ensemble.forces)
            energy.index_add_(0, self.term_to_system, self.pot)
            forces.index_add_(0, self.global_atom_idx[:, 0], -self.forces)
            forces.index_add_(0, self.global_atom_idx[:, 1], +self.forces)
            return energy, forces

    def attrs_info(self):
        fiumd.utils.attrs_info(self)

    def methods_info(self):
        fiumd.utils.methods_info(self)


class TorchMDNetForce(Force):
    def __init__(
        self,
        model: nn.Module,
        embeddings: torch.Tensor,
        batch: torch.Tensor,
        dtype=torch.float32,
        device="cpu",
        box=None,
        charges=None,
        spins=None,
    ):
        """
        Wrap a TorchMD-Net model as a batched FiuMD ``Force`` term.

        Parameters
        ----------
        model : nn.Module
            TorchMD-Net energy model taking ``(embeddings, pos, batch, box, ...)``.
        embeddings : array-like or torch.Tensor
            1-D integer bead/atomic embedding IDs of shape ``(total_atoms,)``.
        batch : torch.Tensor
            1-D integer tensor of shape ``(total_atoms,)`` mapping atoms to systems.
        dtype : torch.dtype, optional
            Floating-point precision for model evaluation (default: ``torch.float32``).
        device : str or torch.device, optional
            Target device for model and buffers (default: ``"cpu"``).
        box : torch.Tensor or None, optional
            Per-system diagonal box matrices of shape ``(nsystems, 3, 3)``, or ``None``.
        charges, spins : array-like or torch.Tensor, optional
            Per-system total molecular charge ``q`` and spin ``s``, shape
            ``(nsystems,)``. Distinct from per-atom ``Parameters.charges``.
            Passed to the model as ``q``/``s`` only when given (TensorNet uses
            ``q`` as a molecule-wise property and ignores ``s``; other
            TorchMD-Net models ignore them unless supported).
        """
        super().__init__("TorchMDNet")
        self.dtype = dtype
        # Put model in eval mode and move to device and dtype
        self.model = model.eval().to(device=device, dtype=self.dtype)
        # Freeze model parameters so only positions require grad
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Register buffers
        self.box = nn.parameter.Buffer(
            box.detach().to(device=device, dtype=self.dtype)
        ) if box is not None else None
        if batch.ndim != 1:
            raise ValueError(
                f"TorchMDNetForce batch must be 1-D, got shape {tuple(batch.shape)}."
            )
        emb = torch.as_tensor(embeddings).detach()
        if emb.is_floating_point() or emb.dtype == torch.bool:
            raise TypeError(
                f"TorchMDNetForce embeddings must have integer dtype, got {emb.dtype}."
            )
        if emb.ndim != 1 or emb.shape[0] != batch.shape[0]:
            raise ValueError(
                f"TorchMDNetForce embeddings must be 1-D with length {batch.shape[0]}, "
                f"got shape {tuple(emb.shape)}."
            )
        self.embeddings = nn.parameter.Buffer(emb.to(device=device, dtype=torch.long))
        self.batch = nn.parameter.Buffer(batch.detach().to(device=device, dtype=torch.long))
        nsystems = int(batch.max().item()) + 1 if batch.numel() else 0
        self.charges = self._per_system(charges, "charges", nsystems, device)
        self.spins = self._per_system(spins, "spins", nsystems, device)

    def _per_system(self, values, name, nsystems, device):
        if values is None:
            return None
        raw = torch.as_tensor(values).detach()
        if raw.dtype == torch.bool:
            raise TypeError(
                f"TorchMDNetForce {name} must be numeric, not bool."
            )
        t = torch.as_tensor(values, dtype=self.dtype, device=device).detach()
        if t.shape != (nsystems,):
            raise ValueError(
                f"TorchMDNetForce {name} must have shape ({nsystems},) (one value per system), "
                f"got {tuple(t.shape)}."
            )
        if not torch.isfinite(t).all():
            raise ValueError(f"TorchMDNetForce {name} must be finite.")
        return nn.parameter.Buffer(t)

    def _apply(self, fn, recurse=True):
        probe_device = self.embeddings.device
        super()._apply(fn, recurse=recurse)
        probe = fn(torch.empty(0, device=probe_device, dtype=self.dtype))
        if probe.is_floating_point():
            self.dtype = probe.dtype
        return self

    def forward(self, ensemble, inplace=True):
        # Enable autograd explicitly so Force evaluation still works inside torch.no_grad()
        with torch.enable_grad():
            pos = ensemble.positions.detach().to(dtype=self.dtype).clone().requires_grad_(True)

            # 1) Forward through model (normal grad tracking); q/s only when set,
            # so models without these arguments keep working
            extra = {}
            if self.charges is not None:
                extra["q"] = self.charges
            if self.spins is not None:
                extra["s"] = self.spins
            energy, _ = self.model(
                self.embeddings,
                pos,
                self.batch,
                self.box,
                **extra,
            )

            # 2) Compute forces as negative gradient w.r.t. positions
            forces = -torch.autograd.grad(
                energy,
                pos,
                grad_outputs=torch.ones_like(energy),
                create_graph=False,
                retain_graph=False,
            )[0]

        # 3) Accumulate into the ensemble
        energy = energy.detach().reshape(ensemble.nsystems).to(dtype=ensemble.energy.dtype)
        forces = forces.detach().to(dtype=ensemble.forces.dtype)
        if inplace:
            ensemble.energy.add_(energy)
            ensemble.forces.add_(forces)
            return None
        else:
            return energy, forces

    def attrs_info(self):
        fiumd.utils.attrs_info(self)

    def methods_info(self):
        fiumd.utils.methods_info(self)


class ExternalNNPForce(Force):
    """
    Generic wrapper for any differentiable PyTorch potential or NNP.

    Wraps a callable or ``nn.Module`` with signature::

        energy = model(pos, batch, box)          # returns_forces=False (default)
        energy, forces = model(pos, batch, box)  # returns_forces=True

    where:
    - ``pos``: ``(total_atoms, 3)`` tensor with ``requires_grad=True``
    - ``batch``: ``(total_atoms,)`` long tensor mapping each atom to its system index
    - ``box``: ``(nsystems, 3, 3)`` diagonal box matrices, or ``None`` if all systems
      are non-periodic
    - ``energy``: ``(nsystems,)`` or ``(nsystems, 1)`` per-system potential energies
    """
    def __init__(
        self,
        model,
        dtype=None,
        device=None,
        returns_forces: bool = False,
        cutoff: float | None = None,
        name: str = "ExternalNNP",
    ):
        super().__init__(name)
        if not callable(model):
            raise TypeError(f"model must be callable, got {type(model).__name__}")
        if cutoff is not None:
            if isinstance(cutoff, bool):
                raise TypeError("cutoff must be a float, int, or None, got bool")
            cutoff = float(cutoff)
            if not (math.isfinite(cutoff) and cutoff > 0):
                raise ValueError(f"cutoff must be finite and positive, got {cutoff}")
        self.dtype = dtype
        self.returns_forces = bool(returns_forces)
        self.cutoff_upper = cutoff
        self.model = model
        if device is not None or dtype is not None:
            self._bind(device=device, dtype=dtype)

    def _bind(self, device, dtype):
        if self.dtype is None:
            self.dtype = dtype
        if isinstance(self.model, nn.Module):
            self.model = self.model.eval()
            if device is not None or self.dtype is not None:
                self.model = self.model.to(device=device, dtype=self.dtype)
            for p in self.model.parameters():
                p.requires_grad_(False)

    def _apply(self, fn, recurse=True):
        probe_device = "cpu"
        if isinstance(self.model, nn.Module):
            first_tensor = next(
                (t for t in (*self.model.parameters(), *self.model.buffers())),
                None,
            )
            if first_tensor is not None:
                probe_device = first_tensor.device
        super()._apply(fn, recurse=recurse)
        if self.dtype is not None:
            probe = fn(torch.empty(0, device=probe_device, dtype=self.dtype))
            if probe.is_floating_point():
                self.dtype = probe.dtype
        return self

    def forward(self, ensemble, inplace=True):
        model_dtype = self.dtype or ensemble.dtype
        box = (
            None
            if ensemble._box_vectors is None
            else ensemble._box_vectors.detach().to(dtype=model_dtype)
        )
        batch = ensemble.atom_to_system

        # Enable autograd explicitly when forces come from -dE/dR so torch.no_grad()
        # does not silently zero out forces.
        with torch.enable_grad():
            pos = ensemble.positions.detach().to(dtype=model_dtype).clone().requires_grad_(True)
            if self.returns_forces:
                energy, forces = self.model(pos, batch, box)
            else:
                energy = self.model(pos, batch, box)
                if energy.requires_grad:
                    forces = -torch.autograd.grad(
                        energy,
                        pos,
                        grad_outputs=torch.ones_like(energy),
                        create_graph=False,
                        retain_graph=False,
                    )[0]
                else:
                    forces = torch.zeros_like(pos)

        energy = energy.detach().reshape(ensemble.nsystems).to(dtype=ensemble.energy.dtype)
        forces = forces.detach().to(dtype=ensemble.forces.dtype)
        if inplace:
            ensemble.energy.add_(energy)
            ensemble.forces.add_(forces)
            return None
        else:
            return energy, forces

    def attrs_info(self):
        fiumd.utils.attrs_info(self)

    def methods_info(self):
        fiumd.utils.methods_info(self)
        
class DihedralForce(Force):
    def __init__(self,
                 term_to_pair: torch.Tensor,
                 global_atom_idx: torch.Tensor,
                 term_to_system: torch.Tensor,
                 term_to_param_idx: torch.Tensor,
                 atom_types: torch.Tensor,
                 kwarg_params: dict[str, torch.Tensor],
                 ):
        """
        Dihedral (torsion) terms on atoms [a, b, c, d] (global_atom_idx, shape (nterms, 4)).

        term_to_pair is unused (None): the three bond vectors of each dihedral are
        computed from positions in the dihedral's own atom order, so the result
        does not depend on how atoms are numbered.
        """
        super().__init__("Dihedral")

        self.global_atom_idx = nn.parameter.Buffer(global_atom_idx, persistent=True)
        self.term_to_system = nn.parameter.Buffer(term_to_system, persistent=True)
        self.term_to_param_idx = (
            nn.parameter.Buffer(term_to_param_idx, persistent=True)
            if term_to_param_idx is not None else None
        )

        self.k = nn.parameter.Buffer(kwarg_params['params'][:, 0], persistent=True)
        self.phi0 = nn.parameter.Buffer(kwarg_params['params'][:, 1], persistent=True)
        self.periodicity = nn.parameter.Buffer(kwarg_params['params'][:, 2], persistent=True)

        # Temporary buffers (non-persistent) matching parameter device and dtype
        nterms = self.global_atom_idx.shape[0]
        buf_device = self.k.device
        buf_dtype = self.k.dtype
        self.pot = nn.parameter.Buffer(torch.empty(nterms, device=buf_device, dtype=buf_dtype), persistent=False)
        self.forces = nn.parameter.Buffer(torch.empty((nterms, 4, 3), device=buf_device, dtype=buf_dtype), persistent=False)
        # Bond vectors [r_a - r_b, r_b - r_c, r_c - r_d] of each dihedral
        self.vecs = nn.parameter.Buffer(torch.empty((nterms, 3, 3), device=buf_device, dtype=buf_dtype), persistent=False)
        self._pbc_offset = nn.parameter.Buffer(
            torch.empty((nterms, 3, 3), device=buf_device, dtype=buf_dtype),
            persistent=False,
        )


    @classmethod
    def build_params(cls, system):
        return _require_params(system, cls.__name__, system.params.dihedral_params,
                               param_term="Dihedrals", topology_attr="dihedrals")

    def forward(self, ensemble, inplace=True):
        with torch.inference_mode():
            # vecs[:, i] = r_i - r_{i+1} for the atoms (a, b, c, d) of each dihedral,
            # with minimum image
            pos = ensemble.positions
            torch.sub(pos[self.global_atom_idx[:, :3]], pos[self.global_atom_idx[:, 1:]], out=self.vecs)
            if ensemble._any_periodic:
                nonperiodic = ensemble.nonperiodic_mask(self.term_to_system)
                fiumd.utils.minimum_image_(self.vecs, ensemble.box[self.term_to_system].unsqueeze(1),
                                           self._pbc_offset,
                                           None if nonperiodic is None else nonperiodic.unsqueeze(1))
            evaluate_torsion_into(
                self.pot,
                self.forces,
                r12=self.vecs[:, 0],
                r23=self.vecs[:, 1],
                r34=self.vecs[:, 2],
                k=self.k,
                phi0=self.phi0,
                periodicity=self.periodicity,
            )
    
        if inplace:
            ensemble.energy.index_add_(0, self.term_to_system, self.pot)
            ensemble.forces.index_add_(0,
                                       self.global_atom_idx.view(-1),
                                       self.forces.view(-1, 3)
                                       )
            return None
        else:
            energy = torch.zeros_like(ensemble.energy)
            forces = torch.zeros_like(ensemble.forces)
            energy.index_add_(0, self.term_to_system, self.pot)
            forces.index_add_(0,
                              self.global_atom_idx.view(-1),
                              self.forces.view(-1, 3)
                              )
            return energy, forces

    def attrs_info(self):
        fiumd.utils.attrs_info(self)

    def methods_info(self):
        fiumd.utils.methods_info(self)


def evaluate_torsion_into(
    pot: torch.Tensor,
    forces: torch.Tensor,  # shape (n_terms, 4, 3)
    *,
    r12: torch.Tensor,                  # shape (n_terms, 3), r_a - r_b
    r23: torch.Tensor,                  # shape (n_terms, 3), r_b - r_c
    r34: torch.Tensor,                  # shape (n_terms, 3), r_c - r_d
    k: torch.Tensor,
    phi0: torch.Tensor,
    periodicity: torch.Tensor,
):
    """
    Computes torsion energy and forces for a set of dihedral terms (a, b, c, d),
    from the three bond vectors in the dihedral's own atom order.
    forces[:, i] is the force on atom i of (a, b, c, d).
    """
    eps = 1e-8

    crossA = torch.cross(r12, r23, dim=1)
    crossB = torch.cross(r23, r34, dim=1)
    crossC = torch.cross(r23, crossA, dim=1)

    normA = crossA.norm(dim=1).clamp(min=eps)
    normB = crossB.norm(dim=1).clamp(min=eps)
    normC = crossC.norm(dim=1).clamp(min=eps)

    crossB_normed = crossB / normB.unsqueeze(1)

    cos_phi = (crossA * crossB_normed).sum(dim=1) / normA
    sin_phi = (crossC * crossB_normed).sum(dim=1) / normC
    phi = -torch.atan2(sin_phi, cos_phi)

    is_amber = periodicity > 0
    angle_diff = torch.where(
        is_amber,
        periodicity * phi - phi0,
        ((phi - phi0 + torch.pi) % (2 * torch.pi)) - torch.pi
    )

    pot.copy_(
        torch.where(
            is_amber,
            k * (1 + torch.cos(angle_diff)),
            k * angle_diff**2
        )
    )

    coeff = torch.where(
        is_amber,
        -periodicity * k * torch.sin(angle_diff),
        2 * k * angle_diff
    )

    norm_r23 = r23.norm(dim=-1)
    norm_r23_sq = norm_r23.pow(2).clamp(min=eps)

    dot12 = (r12 * r23).sum(dim=1)
    dot34 = (r34 * r23).sum(dim=1)

    force_factor0 = (-coeff * norm_r23) / normA.pow(2)
    force_factor1 = dot12 / norm_r23_sq
    force_factor2 = dot34 / norm_r23_sq
    force_factor3 = (coeff * norm_r23) / normB.pow(2)

    force0vec = force_factor0.unsqueeze(1) * crossA
    force3vec = force_factor3.unsqueeze(1) * crossB
    s = force_factor1.unsqueeze(1) * force0vec - force_factor2.unsqueeze(1) * force3vec

    forces[:, 0] = -force0vec
    forces[:, 1] = force0vec + s
    forces[:, 2] = force3vec - s
    forces[:, 3] = -force3vec
