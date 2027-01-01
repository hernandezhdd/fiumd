import math
import warnings
import torch
import torch.nn as nn
import fiumd.forces
import fiumd.utils


class NonFiniteStateError(RuntimeError):
    """
    Raised by ``Ensemble.check_finite()`` when one or more systems contain
    ``NaN`` or ``inf`` values in positions, velocities, forces, or energy.

    Attributes
    ----------
    system_indices : list[int]
        Sorted indices of systems with non-finite state.
    fields : dict[int, list[str]]
        Mapping from each offending system index to the non-finite field names
        (subset of ``("positions", "velocities", "forces", "energy")``).
    """

    def __init__(self, system_indices: list[int], fields: dict[int, list[str]]):
        self.system_indices = sorted(int(i) for i in system_indices)
        self.fields = {int(k): list(v) for k, v in fields.items()}
        details = ", ".join(
            f"system {idx} ({', '.join(self.fields[idx])})"
            for idx in self.system_indices
        )
        super().__init__(f"Non-finite ensemble state detected in {details}.")


class Ensemble(nn.Module):    
    """
    Batched molecular dynamics ensemble for simulating multiple molecular systems in parallel.

    The Ensemble class aggregates atomic data, topologies, and force field parameters from multiple 
    `System` instances and enables efficient batched computations of forces and energies. It handles 
    device and dtype consistency, tracks global and per-system atom indexing, and supports various 
    force terms (e.g., bonds, repulsions) via a modular force registry.

    Features:
    ---------
    - Parallel simulation of multiple systems with support for variable atom counts.
    - Efficient global indexing for per-system bonded/nonbonded interactions.
    - Force term construction via force class registry and parameter dictionaries.
    - Device and dtype-aware tensor management.
    - In-place updates for performance-critical geometry and force operations.
    - Utility methods for data introspection, geometry reduction, and system-level grouping.

    Parameters:
    -----------
    systems : List[System]
        List of `System` instances to include in the ensemble.
    device : str or torch.device, optional
        Device to allocate all tensors on (default: "cpu").
    dtype : torch.dtype, optional
        Floating-point precision for numerical tensors (default: torch.float32).
    nnp_model : nn.Module or Force, optional
        Optional TorchMD-Net model (wrapped automatically in `TorchMDNetForce`)
        or a prebuilt `Force` instance (e.g., `TorchMDNetForce` or `ExternalNNPForce`).
    nnp_embeddings : array-like or torch.Tensor, optional
        1-D integer bead/atomic embedding IDs of length `total_atoms`. Required
        when passing a raw TorchMD-Net model as `nnp_model`.
    nnp_charges : array-like or torch.Tensor, optional
        Per-system total molecular charges `q`, shape `(nsystems,)`, forwarded to
        `TorchMDNetForce(charges=...)`. Distinct from per-atom `Parameters.charges`.
    nnp_spins : array-like or torch.Tensor, optional
        Per-system total spins `s`, shape `(nsystems,)`, forwarded to
        `TorchMDNetForce(spins=...)`.

    Attributes:
    -----------
    systems : List[System]
        The list of individual molecular systems.
    natoms_per_system : torch.Tensor
        Number of atoms in each system.
    total_atoms : int
        Total number of atoms across all systems.
    atom_offsets : torch.Tensor
        Cumulative atom offset for indexing global tensors by system.
    atom_to_system : torch.Tensor
        Map from atom index to its system index.
    atom_types : List[str]
        List of atom type names across all systems.
    atom_type_map : dict
        Mapping from atom type string to unique integer index.
    atom_type_indices : torch.Tensor
        Per-atom tensor of type indices for embedding/lookup.
    positions, velocities, forces : torch.Tensor
        Tensor of shape (total_atoms, 3) storing simulation data.
    energy : torch.Tensor
        Per-system potential energy values.
    box : torch.Tensor
        Per-system simulation box dimensions, shape (nsystems, 3).
    global_pair_idx : torch.Tensor
        Tensor of shape (n_pairs, 2) indexing atom pairs globally.
    pair_to_system : torch.Tensor
        Map from each global pair to its parent system index.
    force_modules : nn.ModuleList
        Registered force modules, compatible with PyTorch.
    pairs_relative_positions, pairs_distances, pairs_unitvec : torch.Tensor
        Buffers for pairwise geometry used in force calculations.
    
    Properties:
    -----------
    centers_of_mass : torch.Tensor
        Center of mass for each system, shape (nsystems, 3).
    centers_of_geom : torch.Tensor
        Center of geometry for each system, shape (nsystems, 3).
    nnp_model : nn.Module or Force or None
        The NNP model or prebuilt NNP ``Force`` attached to this ensemble, if any.

    Methods:
    --------
    set_positions(tensor)
        Set new positions while enforcing device/dtype.
    set_velocities(tensor)
        Set new velocities while enforcing device/dtype.
    set_box(tensor)
        Set new box dimensions per system.
    split_by_system(tensor)
        Split a global tensor (shape: [total_atoms, ...]) into per-system chunks.
    reduce_by_system(tensor, reduce_fn, **kwargs)
        Reduce a global tensor per system (e.g., torch.mean over atoms).
    compute_forces(inplace=True)
        Compute all force contributions and update energy/forces.
    nonfinite_systems()
        Return sorted indices of systems with NaN/inf in positions, velocities, forces, or energy.
    check_finite()
        Raise NonFiniteStateError if any system has NaN/inf state (for graceful shutdown).
    attrs_info() / methods_info()
        Print internal attributes (shapes, dtypes, devices) or public methods for quick inspection.

    Example:
    --------
    >>> ensemble = Ensemble(systems=my_systems, device="cuda", dtype=torch.float64)
    >>> ensemble.set_positions(new_positions)
    >>> ensemble.compute_forces()
    >>> print(ensemble.energy)
    >>> ensemble.attrs_info()
    """
    def __init__(self, systems: list, device="cpu",
                 dtype=torch.float32,
                 nnp_model=None, nnp_embeddings=None, 
                 nnp_charges=None, nnp_spins=None):
        super().__init__()
        if not systems:
            raise ValueError("Ensemble requires at least one System.")
        self.device = torch.device(device)
        self.dtype = dtype
        self.systems = systems
        self.nsystems = len(systems)
        self.cutoffs = [getattr(s, "cutoff", None) for s in systems]
        self._nnp_force_idx = None
        self._nnp_wrapped = False
        self.nnp_embeddings = nnp_embeddings
        self.nnp_charges = nnp_charges
        self.nnp_spins = nnp_spins
        
        self.natoms_per_system = nn.parameter.Buffer(
            torch.tensor([s.natoms for s in systems], device=self.device, dtype=torch.long),
            persistent=True,
        )
        self.total_atoms = int(self.natoms_per_system.sum().item())

        self.atom_offsets = nn.parameter.Buffer(
            torch.tensor([0] + [s.natoms for s in systems][:-1], device=self.device, dtype=torch.long).cumsum(0),
            persistent=True,
        )
        self.atom_to_system = nn.parameter.Buffer(
            torch.repeat_interleave(
                torch.arange(self.nsystems, device=self.device, dtype=torch.long),
                self.natoms_per_system,
            ),
            persistent=True,
        )

        self.atom_types = sum([s.params.atomtypes.tolist() for s in systems], [])
        self.atom_type_map = {t: i for i, t in enumerate(sorted(set(self.atom_types)))}
        self.atom_type_indices = nn.parameter.Buffer(
            torch.tensor([self.atom_type_map[t] for t in self.atom_types], device=self.device, dtype=torch.long),
            persistent=True,
        )

        self.masses = nn.parameter.Buffer(
            torch.cat([s.params.masses.to(self.device, self.dtype) for s in systems], dim=0),
            persistent=True,
        )
        self.inv_masses = nn.parameter.Buffer(1.0 / self.masses, persistent=True)

        self.positions = nn.parameter.Buffer(
            torch.zeros((self.total_atoms, 3), requires_grad=False, device=self.device, dtype=self.dtype),
            persistent=True,
        )
        self._positions_set = False
        self.velocities = nn.parameter.Buffer(torch.zeros_like(self.positions), persistent=True)
        self.forces = nn.parameter.Buffer(torch.zeros_like(self.positions), persistent=True)
        self.energy = nn.parameter.Buffer(
            torch.zeros(self.nsystems, device=self.device, dtype=self.dtype),
            persistent=True,
        )

        # Box side lengths per system; non-periodic systems (System(box=None)) have zeros.
        self.box = nn.parameter.Buffer(
            torch.stack([s.box.to(self.device, self.dtype) for s in systems], dim=0),
            persistent=True,
        )
        self._periodic_flags = [bool(s.periodic) for s in systems]
        self.periodic = nn.parameter.Buffer(
            torch.tensor(self._periodic_flags, device=self.device, dtype=torch.bool),
            persistent=True,
        )
        self._any_periodic = any(self._periodic_flags)
        self._any_nonperiodic = not all(self._periodic_flags)

        self._build_global_pairs_and_maps()

        self._box_expanded = nn.parameter.Buffer(
            self.box[self.pair_to_system], persistent=False
        )  # shape: (n_pairs, 3)
        # Mask for minimum_image_ (None when all systems are periodic: no extra work)
        self.register_buffer(
            "_pair_nonperiodic",
            self.nonperiodic_mask(self.pair_to_system),
            persistent=False,
        )
        self.register_buffer(
            "_box_vectors",
            self._nnp_box_vectors(),
            persistent=False,
        )

        self.n_pairs = int(self.global_pair_idx.shape[0])

        self.pairs_distances = nn.parameter.Buffer(
            torch.empty((self.n_pairs,), device=self.device, dtype=self.dtype),
            persistent=False,
        )
        self.pairs_unitvec = nn.parameter.Buffer(
            torch.empty((self.n_pairs, 3), device=self.device, dtype=self.dtype),
            persistent=False,
        )
        self.pairs_relative_positions = nn.parameter.Buffer(
            torch.empty((self.n_pairs, 3), device=self.device, dtype=self.dtype),
            persistent=False,
        )
        self._pbc_offset = nn.parameter.Buffer(
            torch.empty((self.n_pairs, 3), device=self.device, dtype=self.dtype),
            persistent=False,
        )

        self.force_modules = nn.ModuleList(self._build_force_terms(nnp_model))
        self._check_cutoffs_vs_box()

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        for mapping in (
            self.term_to_pair_by_force,
            self.global_atom_idx_by_force,
            self.term_to_system_by_force,
            self.term_to_param_idx_by_force,
        ):
            for key, val in mapping.items():
                if isinstance(val, torch.Tensor):
                    mapping[key] = fn(val)
        self.device = self.positions.device
        self.dtype = self.positions.dtype
        self.inv_masses.copy_(1.0 / self.masses)
        if self._positions_set and self.positions.device.type != "meta":
            self._update_pairs_geometry_()
        return self

    def nonperiodic_mask(self, term_to_system: torch.Tensor):
        """
        Bool mask (n_terms, 1), True for terms of non-periodic systems, for
        fiumd.utils.minimum_image_. None if every system is periodic.
        """
        if not self._any_nonperiodic:
            return None
        return (~self.periodic)[term_to_system].unsqueeze(-1)

    def _nnp_box_vectors(self):
        """
        Box vectors (nsystems, 3, 3) for the NNP, or None if no system is periodic.

        TorchMD-Net applies PBC to all systems of a call or to none. In a mixed
        ensemble, non-periodic systems get a box so large (NNP_NONPERIODIC_BOX)
        that no minimum-image shift ever happens, which is equivalent to no box.
        """
        if not self._any_periodic:
            return None
        box = self.box.clone()
        box[~self.periodic] = NNP_NONPERIODIC_BOX
        return box.unsqueeze(-1) * torch.eye(3, device=self.device, dtype=self.dtype)

    def _check_cutoffs_vs_box(self, box=None):
        """
        Minimum image is only valid for interactions shorter than half the box.
        For each periodic system: raise if any pair-list force cutoff or the NNP
        cutoff is larger than min(box)/2; warn if a pair-list force has no cutoff.
        """
        if box is None:
            box = self.box
        registry = fiumd.forces.Force.registry
        nnp_cutoff = _nnp_cutoff(self.nnp_model)
        no_cutoff_by_force: dict[str, list[int]] = {}
        for k, (s, periodic) in enumerate(zip(self.systems, self._periodic_flags)):
            if not periodic:
                continue
            half_box = float(box[k].min()) / 2
            for force_name, params in s.params_by_force.items():
                if not registry[force_name].uses_pair_list:
                    continue
                c = params.get("cutoff", s.cutoff)
                if c is None:
                    no_cutoff_by_force.setdefault(force_name, []).append(k)
                else:
                    c_val = float(c)
                    if not (math.isfinite(c_val) and c_val > 0):
                        raise ValueError(
                            f"System {k} ({s!r}): {force_name} cutoff must be finite and "
                            f"positive, got {c_val}."
                        )
                    if c_val > half_box:
                        raise ValueError(
                            f"System {k} ({s!r}): {force_name} cutoff {c_val:g} Å is larger than "
                            f"half the smallest box side ({half_box:g} Å). Use a cutoff <= "
                            f"{half_box:g} Å or a larger box."
                        )
            if nnp_cutoff is not None and nnp_cutoff > half_box:
                raise ValueError(
                    f"System {k} ({s!r}): the NNP cutoff {nnp_cutoff:g} Å is larger than half "
                    f"the smallest box side ({half_box:g} Å). Use a box with all sides >= "
                    f"{2 * nnp_cutoff:g} Å, or box=None for an isolated molecule."
                )
        for force_name, sys_idxs in no_cutoff_by_force.items():
            warnings.warn(
                f"Periodic systems {sys_idxs} have {force_name} without a cutoff: each "
                f"pair only interacts through its nearest periodic image (a cube-shaped "
                f"truncation), and the pair force reverses direction when the distance crosses "
                f"half the box. Set a cutoff <= min(box)/2, or use box=None for an isolated "
                f"molecule.",
                stacklevel=3,
            )

    @property
    def nnp_model(self):
        """
        The NNP model or prebuilt NNP ``Force`` attached to this ensemble, or ``None``.

        Exposed as a read-only property backed by ``force_modules`` so the NNP is
        registered only once as a PyTorch submodule (avoiding duplicate entries in
        ``state_dict()`` and duplicate ``_apply()`` traversals).
        """
        if self._nnp_force_idx is None:
            return None
        force_module = self.force_modules[self._nnp_force_idx]
        return force_module.model if self._nnp_wrapped else force_module

    @property
    def centers_of_geom(self):
        self.centers_of_geom_ = self.reduce_by_system(self.positions, torch.mean, dim=0)  # atomwise mean xyz
        return self.centers_of_geom_

    @property
    def centers_of_mass(self):
        total_system_inv_mass = 1.0 / self.reduce_by_system(self.masses, torch.sum, dim=0)
        self.centers_of_mass_ = total_system_inv_mass * self.reduce_by_system(self.positions * self.masses, torch.sum, dim=0)
        return self.centers_of_mass_

    def _build_global_pairs_and_maps(self):
        device = self.device

        # Force terms may differ between systems: each system only gets the terms
        # listed in its own `force_terms`. Kept as an ordered list (first-seen order)
        # instead of a set so the force modules are built and summed in a
        # deterministic order, independent of PYTHONHASHSEED.
        self._force_terms = []
        self.term_to_pair_by_force = {}
        self.global_atom_idx_by_force = {}
        self.term_to_system_by_force = {}
        self.term_to_param_idx_by_force = {}
        self._param_names_by_force = {}

        for s in self.systems:
            for force_name, params in s.params_by_force.items():
                if force_name not in self._param_names_by_force:
                    self._force_terms.append(force_name)
                    self._param_names_by_force[force_name] = params.keys()

        # Build all (i < j) intra-system pairs, only for the systems that have a force
        # using the pair list (Force.uses_pair_list, e.g. RepulsionCGForce). Systems with
        # only bonded and/or NNP forces get no pairs: the pair list costs O(N^2) memory.
        registry = fiumd.forces.Force.registry
        all_pairs_by_system = []
        for s in self.systems:
            if any(registry[f].uses_pair_list for f in s.params_by_force):
                i, j = torch.triu_indices(s.natoms, s.natoms, offset=1)   # row-major, i < j
                all_pairs_by_system.append(torch.stack([i, j], dim=1))
            else:
                all_pairs_by_system.append(torch.empty((0, 2), dtype=torch.long))

        global_pair_idx, pair_to_system = local_to_global_idxs(
            all_pairs_by_system, self.natoms_per_system, device=device
        )
        self.global_pair_idx = nn.parameter.Buffer(global_pair_idx, persistent=True)
        self.pair_to_system = nn.parameter.Buffer(pair_to_system, persistent=True)
        pair_list_forces = []
        for force_name in self._force_terms:
            if registry[force_name].uses_pair_list:
                pair_list_forces.append(force_name)
                continue

            # Systems without this force contribute zero terms (empty tensors), so
            # list positions still match system indices in local_to_global_idxs.
            ref = next(s.params_by_force[force_name] for s in self.systems
                       if force_name in s.params_by_force)
            if ref["idx"].ndim != 2:
                raise ValueError(
                    f"{force_name}: 'idx' must be a 2-D tensor of shape (n_terms, n_body), "
                    f"got shape {tuple(ref['idx'].shape)}."
                )
            n_body = ref["idx"].shape[1]
            has_map = "map" in ref
            has_params = "params" in ref
            local_idxs, local_param_idxs = [], []
            for s in self.systems:
                if force_name in s.params_by_force:
                    p = s.params_by_force[force_name]
                    if has_map:
                        local_map = p["map"]
                        local_idxs.append(p["idx"][local_map[:, 0]])
                        local_param_idxs.append(local_map[:, 1])
                    else:
                        local_idxs.append(p["idx"])
                else:
                    local_idxs.append(torch.empty((0, n_body), dtype=torch.long))
                    if has_map:
                        local_param_idxs.append(torch.empty((0,), dtype=torch.long))

            global_atom_idx, term_to_system = local_to_global_idxs(
                local_idxs, self.natoms_per_system, device=device
            )

            # Bonded/topology terms compute their own vectors from positions
            # (in the order of global_atom_idx), so they are not mapped onto the
            # pair list (no term_to_pair). Only pairwise nonbonded forces use it.
            self.term_to_pair_by_force[force_name] = None
            self.global_atom_idx_by_force[force_name] = global_atom_idx
            self.term_to_system_by_force[force_name] = term_to_system

            if has_map and has_params:
                nparams_per_system = torch.tensor(
                    [s.params_by_force[force_name]["params"].shape[0]
                     if force_name in s.params_by_force else 0
                     for s in self.systems],
                    device=self.device,
                    dtype=torch.long,
                )
                term_to_param_idx, _ = local_to_global_idxs(
                    local_param_idxs, nparams_per_system, device=device
                )
                self.term_to_param_idx_by_force[force_name] = term_to_param_idx
            else:
                self.term_to_param_idx_by_force[force_name] = None

        if not pair_list_forces:
            return

        # Pair-list forces act on all intra-system pairs minus each system's
        # exclusions (System.exclusion_pairs(), topology based, independent of
        # BondForce), restricted to the systems where each force is active.
        any_pair_force = [
            any(f in s.params_by_force for f in pair_list_forces)
            for s in self.systems
        ]
        local_exclusions = [
            s.exclusion_pairs() if has_pf else torch.empty((0, 2), dtype=torch.long)
            for s, has_pf in zip(self.systems, any_pair_force)
        ]
        for k, (s, excl) in enumerate(zip(self.systems, local_exclusions)):
            _check_local_pairs(excl, s.natoms, f"System {k} ({s!r}) exclusion pairs")
        global_exclusions, _ = local_to_global_idxs(
            local_exclusions, self.natoms_per_system, device=device
        )
        non_excluded_mask = torch.ones(
            self.global_pair_idx.shape[0], dtype=torch.bool, device=device
        )
        if global_exclusions.shape[0] > 0:
            excluded_pairs = match_pair_indices(
                self.global_pair_idx, global_exclusions, self.total_atoms
            )
            non_excluded_mask[excluded_pairs] = False

        for force_name in pair_list_forces:
            active_systems = torch.tensor(
                [k for k, s in enumerate(self.systems) if force_name in s.params_by_force],
                dtype=torch.long,
                device=device,
            )
            pair_mask = torch.isin(self.pair_to_system, active_systems) & non_excluded_mask
            force_pair_idx = torch.nonzero(pair_mask, as_tuple=True)[0]

            self.term_to_pair_by_force[force_name] = force_pair_idx
            self.global_atom_idx_by_force[force_name] = self.global_pair_idx[force_pair_idx]
            self.term_to_system_by_force[force_name] = self.pair_to_system[force_pair_idx]
            self.term_to_param_idx_by_force[force_name] = None

    def lookup_pair_matrix(self, force_name: str, matrix_key: str) -> torch.Tensor:
        """
        Look up per-pair coefficients for `force_name` from each system's
        `(n_types, n_types)` matrix stored under `matrix_key`.
        """
        return lookup_pair_matrix(
            systems=self.systems,
            force_name=force_name,
            matrix_key=matrix_key,
            global_atom_idx=self.global_atom_idx_by_force[force_name],
            term_to_system=self.term_to_system_by_force[force_name],
            atom_offsets=self.atom_offsets,
            device=self.device,
            dtype=self.dtype,
        )

    def _build_force_terms(self, nnp_model=None):
        force_modules_list = []
        self._nnp_force_idx = None
        self._nnp_wrapped = False

        for force_name in self._force_terms:
            force_cls = fiumd.forces.Force.registry[force_name]
            kwarg_params = force_cls.prepare_kwarg_params(self, force_name)

            force_module = force_cls(
                term_to_pair=self.term_to_pair_by_force[force_name],
                global_atom_idx=self.global_atom_idx_by_force[force_name],
                term_to_system=self.term_to_system_by_force[force_name],
                term_to_param_idx=self.term_to_param_idx_by_force.get(force_name),
                atom_types=self.atom_type_indices,
                kwarg_params=kwarg_params,
            )

            force_module.eval()

            force_modules_list.append(force_module)

        if nnp_model is None:
            if self.nnp_charges is not None or self.nnp_spins is not None:
                raise ValueError(
                    "nnp_charges/nnp_spins require nnp_model to be set to a TorchMD-Net model."
                )
        elif isinstance(nnp_model, fiumd.forces.Force):
            if self.nnp_charges is not None or self.nnp_spins is not None:
                raise ValueError(
                    "nnp_charges/nnp_spins apply only when nnp_model is a TorchMD-Net model; "
                    "for a prebuilt Force, pass them to TorchMDNetForce(charges=, spins=)."
                )

            force_module = nnp_model
            if isinstance(force_module, fiumd.forces.ExternalNNPForce):
                force_module._bind(device=self.device, dtype=self.dtype)
            self._nnp_force_idx = len(force_modules_list)
            self._nnp_wrapped = False
            force_modules_list.append(force_module)
        else:
            if self.nnp_embeddings is None:
                raise ValueError(
                    "nnp_embeddings is required when passing a TorchMD-Net model to Ensemble. "
                    "For a custom PyTorch potential taking (pos, batch, box), wrap it in "
                    "fiumd.forces.ExternalNNPForce(model)."
                )
            force_module = fiumd.forces.TorchMDNetForce(
                model=nnp_model,
                embeddings=self.nnp_embeddings,
                batch=self.atom_to_system,
                dtype=self.dtype,
                device=self.device,
                box=self._box_vectors,
                charges=self.nnp_charges,
                spins=self.nnp_spins,
            )
            self._nnp_force_idx = len(force_modules_list)
            self._nnp_wrapped = True
            force_modules_list.append(force_module)

        return force_modules_list



    def _update_pairs_geometry_(self):
        """
        Updates pairwise distances, directions, and relative vectors
        for all defined interactions, in-place.
    
        This method:

            - Computes relative vectors with PBC: `self.pairs_relative_positions`
            - Computes pairwise distances: `self.pairs_distances`
            - Computes unit direction vectors: `self.pairs_unitvec`

        Does nothing when no system has a force that uses the pair list.
        """
        if self.n_pairs == 0:
            return

        # Compute relative vectors
        self.pairs_relative_positions.copy_(self.positions[self.global_pair_idx[:, 0]])
        self.pairs_relative_positions.sub_(self.positions[self.global_pair_idx[:, 1]])
    
        # Apply PBC (minimum image) using the preallocated offset buffer
        if self._any_periodic:
            fiumd.utils.minimum_image_(self.pairs_relative_positions, self._box_expanded, self._pbc_offset,
                                       self._pair_nonperiodic)
    
        # Compute distances
        self.pairs_distances.copy_(self.pairs_relative_positions.norm(dim=-1))
    
        # Compute unit vectors (re-using pairs_relative_positions buffer to avoid temp)
        self.pairs_unitvec.copy_(self.pairs_relative_positions)
        self.pairs_unitvec.div_(self.pairs_distances.unsqueeze(-1).clamp_min(1e-8))  # Avoid division by 0


    def compute_forces(self, inplace=True):
        """
        Compute forces and potential energy for all force terms.
    
        Parameters
        ----------
        inplace : bool
            If True, updates ensemble.forces and ensemble.energy in-place.
            If False, returns a dict of results for each force term.
    
        Returns
        -------
        None if inplace=True,
        else dict of {force_name: (energy, force)} for each term.
        """
        if inplace:
            self.zero_energy_()
            self.zero_forces_()
            for f in self.force_modules:
                f(self, inplace=True)
            return None
        else:
            results = {}
            for f in self.force_modules:
                pot, force_tensor = f(self, inplace=False)
                results[f.name] = (pot, force_tensor)
                        
            return results
        
    def set_positions(self, positions: torch.Tensor):
        if positions.shape != self.positions.shape:
            raise ValueError(
                f"Expected shape {tuple(self.positions.shape)}, got {tuple(positions.shape)}"
            )
        self.positions.copy_(positions.detach().to(self.device, self.dtype))
        self.positions.requires_grad_(False)
        self._positions_set = True

        self._update_pairs_geometry_()
        self.compute_forces()  # Initialize forces consistent with the new positions
        self.forces.requires_grad_(False)

    def set_velocities(self, velocities: torch.Tensor):
        if velocities.shape != self.velocities.shape:
            raise ValueError(
                f"Expected shape {tuple(self.velocities.shape)}, got {tuple(velocities.shape)}"
            )
        self.velocities.copy_(velocities.detach().to(self.device, self.dtype))
        self.velocities.requires_grad_(False)


    def set_box(self, box: torch.Tensor):
        """
        Update the simulation box for each system, shape (nsystems, 3).
        Rows of non-periodic systems must stay zero (a system cannot switch
        between periodic and non-periodic). Validates the new box and cutoffs
        before mutating state, then updates the per-pair box, NNP box, and
        (if positions have been set) pairwise geometry and forces.
        """
        raw_box = torch.as_tensor(box)
        if raw_box.dtype == torch.bool:
            raise TypeError("set_box: box must be numeric, not bool.")
        box = torch.as_tensor(box, dtype=self.dtype, device=self.device).detach()
        if box.shape != self.box.shape:
            raise ValueError(f"Expected shape {tuple(self.box.shape)}, got {tuple(box.shape)}")
        if bool((box[~self.periodic] != 0).any()) or not bool(
            (torch.isfinite(box[self.periodic]) & (box[self.periodic] > 0)).all()
        ):
            raise ValueError("set_box: periodic systems need positive, finite box sides and "
                             "non-periodic systems must keep a box of zeros.")
        self._check_cutoffs_vs_box(box)

        self.box.copy_(box)

        # Update expanded per-pair box values in place to preserve non-persistent buffers
        self._box_expanded.copy_(self.box[self.pair_to_system])
        new_box_vectors = self._nnp_box_vectors()
        if self._box_vectors is not None and new_box_vectors is not None:
            self._box_vectors.copy_(new_box_vectors)
        for f in self.force_modules:
            if isinstance(f, fiumd.forces.TorchMDNetForce) and self._box_vectors is not None:
                synced = self._box_vectors.to(device=f.embeddings.device, dtype=f.dtype)
                if f.box is not None:
                    f.box.copy_(synced)
                else:
                    f.register_buffer("box", synced, persistent=True)

        if self._positions_set:
            self._update_pairs_geometry_()
            self.compute_forces()
            self.forces.requires_grad_(False)

    def _update_positions_(self, new_positions: torch.Tensor):
        """
        In-place update of atom positions.
    
        Parameters
        ----------
        new_positions : torch.Tensor
            Shape: (n_all_atoms, 3)
            The updated atom positions (e.g., after integration).
        """
        self.positions.copy_(new_positions)
        self._positions_set = True

    def _update_velocities_(self, new_velocities: torch.Tensor):
        """
        In-place update of atom velocities.
    
        Parameters
        ----------
        new_velocities : torch.Tensor
            Shape: (n_all_atoms, 3)
        """
        self.velocities.copy_(new_velocities)
    
    
    def _update_forces_(self, new_forces: torch.Tensor):
        """
        In-place update of atom forces.
    
        Parameters
        ----------
        new_forces : torch.Tensor
            Shape: (n_all_atoms, 3)
        """
        self.forces.copy_(new_forces)

    def zero_forces_(self):
        """
        Zeros the force tensor in-place.
        """
        self.forces.zero_()

    def zero_energy_(self):
        """
        Zeros the energy tensor in-place.
        """
        self.energy.zero_()

    def split_by_system(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        """
        Splits a global tensor (e.g., positions, velocities) by system.
    
        Args:
            tensor (torch.Tensor): A tensor with shape (total_atoms, ...) where the first dimension
                                   corresponds to all atoms stacked across systems.
    
        Returns:
            List[torch.Tensor]: A list of per-system tensors.
        """
    
        split_tensors = [tensor[offset:offset + natoms] 
                         for offset, natoms in zip(self.atom_offsets, self.natoms_per_system)]
    
        return split_tensors

    def reduce_by_system(self, tensor: torch.Tensor, reduce_fn: callable, **kwargs) -> torch.Tensor:
        """
        Applies a reduction function (e.g., torch.mean, torch.sum) per system.
    
        Args:
            tensor (torch.Tensor): Tensor of shape (total_atoms, ...), stacked across systems.
            reduce_fn (callable): Function like torch.mean, torch.sum, or a custom reduction.
            **kwargs: Extra keyword arguments passed to reduce_fn (e.g., dim=0).
    
        Returns:
            torch.Tensor: Shape (nsystems, ...) with reduced values per system.
        """
        result = [
            reduce_fn(tensor[offset:offset + natoms], **kwargs)
            for offset, natoms in zip(self.atom_offsets, self.natoms_per_system)
        ]
        return torch.stack(result, dim=0)
        

    def _nonfinite_fields(self) -> dict[int, list[str]]:
        """
        Return ``{sys_idx: [field_names...]}`` for every system with ``NaN``/``inf``
        in ``positions``, ``velocities``, ``forces``, or ``energy`` (empty dict when
        all tensors are finite).
        """
        # Single combined finite check on the healthy fast path (one device sync).
        all_ok = (
            torch.isfinite(self.positions).all()
            & torch.isfinite(self.velocities).all()
            & torch.isfinite(self.forces).all()
            & torch.isfinite(self.energy).all()
        )
        if bool(all_ok):
            return {}

        fields_by_sys: dict[int, list[str]] = {}
        for name, tensor in (
            ("positions", self.positions),
            ("velocities", self.velocities),
            ("forces", self.forces),
        ):
            bad_atoms = ~torch.isfinite(tensor).all(dim=-1)
            if bool(bad_atoms.any()):
                bad_sys = torch.unique(self.atom_to_system[bad_atoms]).tolist()
                for idx in bad_sys:
                    fields_by_sys.setdefault(int(idx), []).append(name)

        bad_energy = ~torch.isfinite(self.energy)
        if bool(bad_energy.any()):
            for idx in torch.nonzero(bad_energy, as_tuple=True)[0].tolist():
                fields_by_sys.setdefault(int(idx), []).append("energy")

        return {idx: fields_by_sys[idx] for idx in sorted(fields_by_sys)}

    def nonfinite_systems(self) -> list[int]:
        """
        Return sorted indices of systems with non-finite (``NaN`` or ``inf``)
        values in ``positions``, ``velocities``, ``forces``, or ``energy``.

        Uses a single combined finite check on the fast path so periodic checks
        inside an MD loop incur minimal overhead.
        """
        return list(self._nonfinite_fields().keys())

    def check_finite(self) -> None:
        """
        Verify that ``positions``, ``velocities``, ``forces``, and ``energy``
        are finite for every system; otherwise raise :class:`NonFiniteStateError`.

        Designed for graceful MD shutdown::

            try:
                for step in range(n_steps):
                    integrator()
                    if step % 100 == 0:
                        ensemble.check_finite()
            except NonFiniteStateError as exc:
                save_checkpoint(ensemble, bad_systems=exc.system_indices)
        """
        bad = self._nonfinite_fields()
        if bad:
            raise NonFiniteStateError(list(bad.keys()), bad)

    def attrs_info(self):
        fiumd.utils.attrs_info(self)

    def methods_info(self):
        fiumd.utils.methods_info(self)


# Box side (Å) given to the NNP for non-periodic systems in an ensemble that also has
# periodic ones: large enough that minimum image never shifts an intra-system vector.
NNP_NONPERIODIC_BOX = 1.0e6


def _nnp_cutoff(model):
    """Upper cutoff (Å) of an NNP model (TorchMD-Net or ExternalNNPForce), or None."""
    if model is None:
        return None
    inner = getattr(model, "model", None)
    for owner in (model, getattr(model, "representation_model", None),
                  inner, getattr(inner, "representation_model", None)):
        c = getattr(owner, "cutoff_upper", None)
        if c is not None:
            return float(c)
    return None


def _check_local_pairs(pairs: torch.Tensor, natoms: int, what: str):
    """
    Raise a ValueError if local atom pairs of one system are invalid: atom index
    outside [0, natoms) (e.g. a bond to an atom that is not in the system) or an
    atom paired with itself.
    """
    if pairs.numel() == 0:
        return
    bad = (pairs < 0).any(dim=1) | (pairs >= natoms).any(dim=1) | (pairs[:, 0] == pairs[:, 1])
    if bool(bad.any()):
        shown = ", ".join(f"({int(i)}, {int(j)})" for i, j in pairs[bad][:10].tolist())
        raise ValueError(
            f"{what}: {int(bad.sum())} invalid pairs for {natoms} atoms (index out of range "
            f"or atom paired with itself): {shown}. Check the molecule's bonds."
        )


def match_pair_indices(unique_pairs: torch.Tensor,
                       target_pairs: torch.Tensor,
                       max_atom: int):
    """
    Find the row of `unique_pairs` that holds each pair of `target_pairs`.
    Pairs are unordered: (i, j) matches (j, i).

    Parameters
    ----------
    unique_pairs : torch.Tensor, shape (n_unique, 2)
        Pair list without duplicates (e.g. Ensemble.global_pair_idx).
    target_pairs : torch.Tensor, shape (n_target, 2)
        Pairs to look up.
    max_atom : int
        Number of atoms; all atom indices must be in [0, max_atom).

    Returns
    -------
    index_map : torch.Tensor, shape (n_target,)
        unique_pairs[index_map[k]] is the pair target_pairs[k].

    Raises
    ------
    ValueError
        If an atom index is out of range or a target pair is not in unique_pairs.
    """
    max_atom = int(max_atom)
    for name, pairs in (("unique_pairs", unique_pairs), ("target_pairs", target_pairs)):
        if pairs.numel() and (int(pairs.min()) < 0 or int(pairs.max()) >= max_atom):
            raise ValueError(
                f"match_pair_indices: {name} has atom indices outside [0, {max_atom})."
            )
    if target_pairs.shape[0] == 0:
        return torch.empty((0,), dtype=torch.long, device=unique_pairs.device)

    # Make sure both are sorted so (i,j) == (j,i)
    unique_pairs = torch.sort(unique_pairs, dim=-1).values
    target_pairs = torch.sort(target_pairs, dim=-1).values

    # Compute hashes (unique for indices in [0, max_atom))
    unique_hashes = unique_pairs[:, 0] * max_atom + unique_pairs[:, 1]
    target_hashes = target_pairs[:, 0] * max_atom + target_pairs[:, 1]
    # Sort unique hashes
    sorted_hashes, sorted_indices = torch.sort(unique_hashes)

    # Map target to sorted unique hashes. searchsorted returns the insertion
    # point, which is a valid match only if the hash there is the target's.
    index_in_sorted = torch.searchsorted(sorted_hashes, target_hashes)
    if sorted_hashes.shape[0] == 0:
        found = torch.zeros_like(target_hashes, dtype=torch.bool)
    else:
        index_in_sorted.clamp_(max=sorted_hashes.shape[0] - 1)
        found = sorted_hashes[index_in_sorted] == target_hashes
    if not bool(found.all()):
        missing = target_pairs[~found]
        shown = ", ".join(f"({int(i)}, {int(j)})" for i, j in missing[:10].tolist())
        more = f" and {missing.shape[0] - 10} more" if missing.shape[0] > 10 else ""
        raise ValueError(
            f"match_pair_indices: {missing.shape[0]} of {target_pairs.shape[0]} pairs are "
            f"not in the pair list: {shown}{more}."
        )

    # Use sorted_indices to get original positions
    index_map = sorted_indices[index_in_sorted]
    return index_map

def local_to_global_idxs(local_pair_lists, natoms_per_system, device="cpu"):
    """
    Convert per-system local atom (or parameter) index tensors to global indices.

    Parameters
    ----------
    local_pair_lists : list of torch.Tensor
        Per-system local index tensors of shape ``(n_terms_in_system, ...)``.
    natoms_per_system : torch.Tensor
        Number of atoms (or parameters) in each system, length ``nsystems``.
    device : str or torch.device, optional
        Target device for the returned tensors (default: ``"cpu"``).

    Returns
    -------
    global_idx : torch.Tensor
        Shape ``(total_terms, ...)``, offset global indices.
    term_to_system : torch.Tensor
        Shape ``(total_terms,)``, maps each entry to its system index.
    """
    atom_offsets = torch.cumsum(torch.cat([natoms_per_system.new_zeros(1), natoms_per_system[:-1]]), dim=0).to(device)

    global_pair_idx = []
    pair_to_system = []

    for system_idx, (offset, local_pairs) in enumerate(zip(atom_offsets, local_pair_lists)):
        global_pairs = local_pairs.to(device) + offset  # broadcast add
        global_pair_idx.append(global_pairs)
        pair_to_system.append(torch.full((local_pairs.shape[0],), system_idx, dtype=torch.long, device=device))

    return torch.cat(global_pair_idx, dim=0), torch.cat(pair_to_system, dim=0)


def lookup_pair_matrix(
    systems: list,
    force_name: str,
    matrix_key: str,
    global_atom_idx: torch.Tensor,
    term_to_system: torch.Tensor,
    atom_offsets: torch.Tensor,
    device="cpu",
    dtype=torch.float32,
) -> torch.Tensor:
    """
    Look up per-pair scalar coefficients from each system's local ``(n_types, n_types)``
    matrix stored at ``system.params_by_force[force_name][matrix_key]`` and local
    atom-type indices, preserving per-system parameter isolation and dtype.

    Parameters
    ----------
    systems : list of System
        The list of molecular systems in the ensemble.
    force_name : str
        Force key in ``system.params_by_force`` (e.g. ``"RepulsionCGForce"``).
    matrix_key : str
        Matrix key inside ``system.params_by_force[force_name]`` (e.g. ``"A"``, ``"B"``).
    global_atom_idx : torch.Tensor
        Shape ``(n_pairs, 2)``, global atom indices for each nonbonded pair.
    term_to_system : torch.Tensor
        Shape ``(n_pairs,)``, system index for each nonbonded pair.
    atom_offsets : torch.Tensor
        Shape ``(nsystems,)``, cumulative atom index offset per system.
    device : str or torch.device
        Target device for the output coefficient tensor.
    dtype : torch.dtype
        Target floating-point dtype for the output coefficient tensor.

    Returns
    -------
    coef : torch.Tensor
        Shape ``(n_pairs,)``, coefficient ``M[type_i, type_j]`` for each pair.
    """
    # NaN-initialised so that any pair not assigned below is immediately visible
    coef = torch.full((global_atom_idx.shape[0],), float("nan"), device=device, dtype=dtype)

    for sys_idx, system in enumerate(systems):
        sys_mask = term_to_system == sys_idx
        if not torch.any(sys_mask):
            continue

        if force_name not in system.params_by_force or matrix_key not in system.params_by_force[force_name]:
            raise KeyError(
                f"System {sys_idx}: missing pair matrix {matrix_key!r} for force {force_name!r}."
            )

        local_pairs = global_atom_idx[sys_mask] - atom_offsets[sys_idx]

        # Per-atom index into this system's pair matrix. Must use the same type
        # ordering as system.params.get_AB().
        mapped = getattr(system.params, "mapped_atom_types", None)
        if mapped is not None:
            mapped_types = torch.as_tensor(mapped, device=device, dtype=torch.long)
        else:
            local_types = list(system.params.atomtypes)
            local_type_to_idx = {t: i for i, t in enumerate(sorted(set(local_types)))}
            mapped_types = torch.tensor(
                [local_type_to_idx[t] for t in local_types], device=device, dtype=torch.long
            )

        mat_local = torch.as_tensor(
            system.params_by_force[force_name][matrix_key], device=device, dtype=dtype
        )

        if mapped_types.shape[0] != system.natoms:
            raise ValueError(
                f"System {sys_idx}: got {mapped_types.shape[0]} atom-type indices "
                f"for {system.natoms} atoms."
            )
        if mat_local.ndim != 2 or mat_local.shape[0] != mat_local.shape[1] \
                or mat_local.shape[0] <= int(mapped_types.max()):
            raise ValueError(
                f"System {sys_idx}: {matrix_key!r} matrix of shape {tuple(mat_local.shape)} is "
                f"inconsistent with atom-type indices (max index {int(mapped_types.max())})."
            )

        type_i = mapped_types[local_pairs[:, 0]]
        type_j = mapped_types[local_pairs[:, 1]]
        coef[sys_mask] = mat_local[type_i, type_j]

    if torch.isnan(coef).any():
        raise RuntimeError(
            f"lookup_pair_matrix({force_name!r}, {matrix_key!r}): "
            f"some pairs were not assigned a finite coefficient."
        )

    return coef


def build_repulsion_coefs(
    systems: list,
    global_atom_idx: torch.Tensor,
    term_to_system: torch.Tensor,
    atom_offsets: torch.Tensor,
    device="cpu",
    dtype=torch.float32,
) -> torch.Tensor:
    """
    Build per-pair repulsion coefficients directly from each system's local B matrix.
    Thin backward-compatible wrapper around :func:`lookup_pair_matrix`.
    """
    return lookup_pair_matrix(
        systems=systems,
        force_name="RepulsionCGForce",
        matrix_key="B",
        global_atom_idx=global_atom_idx,
        term_to_system=term_to_system,
        atom_offsets=atom_offsets,
        device=device,
        dtype=dtype,
    )
