# Changelog

All notable changes to FiuMD are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `BAOABLangevinIntegrator` implementing symmetric `B(dt/2) -> A(dt/2) -> O(dt) -> A(dt/2) -> force(R) -> B(dt/2)` Langevin dynamics with per-system `gamma`, `temperature`, `dt`, and optional `torch.Generator` RNG isolation.
- Optional `generator: torch.Generator | None = None` support on `LangevinThermostat` and `maxwell_boltzmann`.
- Opt-in shifted (`cutoff_mode="shift"`, $C^0$) and force-shifted (`cutoff_mode="force_shift"`, $C^1$) truncation modes on `System` and `RepulsionCGForce` (default `"hard"` for backwards compatibility).
- Graceful non-finite state detection via `Ensemble.nonfinite_systems()`, `Ensemble.check_finite()`, and `NonFiniteStateError`.
- `ExternalNNPForce` wrapper for arbitrary differentiable PyTorch potentials or NNPs (with or without explicit forces and optional upper cutoff).
- Per-system total charge (`nnp_charges` / `q`) and spin (`nnp_spins` / `s`) forwarding for `TorchMDNetForce` and `Ensemble`.
- Non-periodic (`box=None`) and mixed periodic/non-periodic ensembles, plus cutoff-vs-half-box validation and warnings.
- Configurable per-system nonbonded pair exclusions (`System(..., exclusions=...)`: bond-hop distance `0, 1, 2, 3, ...` or explicit pair lists).
- Generic decoupled `Force` / `Ensemble` extensibility (`Force.prepare_kwarg_params`, `Force.uses_pair_list`, `Ensemble.lookup_pair_matrix`) supporting arbitrary custom bonded and pairwise forces without hardcoding force names.
- Minimal AMARO v1 heavy-atom (`noh`) example (`examples/amaro_noh.py`) and AMARO v1 validation/benchmark suite under `paper/benchmark/amaro/`.
- Automated CPU unit test suite under `tests/`, blocking `flake8` hygiene checks in `.github/workflows/test_and_publish.yml`, and `.gitattributes` (`export-subst`) for Versioneer archive provenance.

### Changed
- `Parameters` now constructs all floating-point tensors in `torch.float64` before casting via `precision_()`, preserving full 64-bit precision when `precision=torch.float64`.
- `Ensemble`, `VelocityVerletIntegrator`, `LangevinThermostat`, `BAOABLangevinIntegrator`, `TorchMDNetForce`, `ExternalNNPForce`, and `WrapperEnsemble` now properly register buffers and synchronize devices/dtypes in `_apply()`, enabling `.to(device, dtype)` after initialization.
- `Ensemble.nnp_model` is now a read-only property backed by `force_modules` so NNP parameters are registered only once in `state_dict()` and traversed only once by `_apply()`.
- `Ensemble` now builds the $O(N^2)$ pair list only for systems that use a pair-list force (`Force.uses_pair_list`).
- `System.force_terms` is normalized to a deterministic ordered list (independent of `PYTHONHASHSEED`).
- `LangevinThermostat` and `BAOABLangevinIntegrator` compute the exact Ornstein–Uhlenbeck variance factor via `-torch.expm1(-2 * gamma * dt)` for numerical stability at small $\gamma \Delta t$.
- `YamlForcefield` now loads YAML files with `yaml.safe_load`.
- Updated `pyproject.toml` dependencies (`+numpy`, `+parmed`, removed unused `pandas`, added version bounds).

### Fixed
- Fixed `TorchMDNetForce` and `ExternalNNPForce` autograd compatibility when invoked inside `torch.no_grad()`.
- Fixed silent 1-D `(3,)` broadcasting bug in `fiumd.integrator.maxwell_boltzmann` and added input validation.
- Fixed remaining Python-list `float32` pre-truncation in `System(box=...)`, `Ensemble.set_box(...)`, and `TorchMDNetForce` charges/spins, and ensured `Parameters.to_()` moves `nonbonded_params["idx"]`.
- Fixed non-conservative `DihedralForce` edge-orientation bug on arbitrary/non-monotonic/branched/cyclic topologies by computing bonded vectors directly in each term's own atom order.
- Fixed crashes on heterogeneous per-system force subsets (e.g., 3-bead molecules with zero dihedrals) and unbonded systems.
- Fixed `Ensemble.set_box()` to validate cutoffs atomically and synchronize classical `_box_expanded`, `_box_vectors`, `TorchMDNetForce.box`, geometry, and forces.
- Fixed `Ensemble.centers_of_mass` broadcasting shape `(M, M, 3) -> (M, 3)` and converted `Ensemble.total_atoms` to Python `int`.
- Fixed `Ensemble.compute_forces(inplace=False)` and `WrapperEnsemble` with `molecule=None` or non-periodic systems.
- Hardened input validation and edge cases across `System`, `Ensemble`, `RepulsionCGForce`, `TorchMDNetForce`, `ExternalNNPForce`, `Parameters`, `ForceField.create`, `ParmedForcefield.get_14`, `match_pair_indices`, `VelocityVerletIntegrator`, and `LangevinThermostat`.
- Restored `fiumd.__version__` and fixed Versioneer `tag_prefix` alignment.
- Guarded `examples/two_proteins.py` against `ZeroDivisionError` when `--steps < 10`.

### Removed
- Removed obsolete legacy TorchMD modules (`run.py`, `bin/fiumd`, `minimizers.py`, `batch_forces.py`, `neighbours.py`, `mycalc.py`, `npzmol.py`, `*_orig.py`) and unused legacy helpers (`ensembles.update_pairs_geometry_`, `ensembles.calc_dists`, `parameters.get_AB_14`, `parameters.get_sigma_epsilon`, `utils.LogWriter`, `utils.LoadFromFile`, `utils.save_argparse`, `utils.xyz_writer`).

## [0.1.0] - 2026-11-14

### Added
- Initial release of FiuMD accompanying arXiv:2611.20429v1 (*FiuMD: Heterogeneous Batching for Coarse-Grained Molecular Dynamics with Neural Network Potentials*): heterogeneous batched `Ensemble`, classical `BondForce`, `RepulsionCGForce`, and `DihedralForce`, shared `TorchMDNetForce`, `VelocityVerletIntegrator`, and `LangevinThermostat`.
