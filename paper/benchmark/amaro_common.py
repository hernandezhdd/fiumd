"""Shared constants, data loaders, and FiuMD builders for AMARO v1 benchmarks.

Mirrors the structure of paper/benchmark/heterogeneous_ensemble.py for
all-heavy-atom ("noh") AMARO v1 TensorNet simulations (no classical priors,
box=None by default, zero classical pairs).
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from moleculekit.molecule import Molecule
from torchmdnet.models.model import load_model

import fiumd
from fiumd.ensembles import Ensemble
from fiumd.integrator import LangevinThermostat, VelocityVerletIntegrator
from fiumd.parameters import Parameters
from fiumd.systems import System

PAPER_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATOS_DIR = PAPER_ROOT / "datos" / "amaro"
DEFAULT_RESULTS_DIR = PAPER_ROOT / "results" / "v0.2" / "amaro"

SPECIES_ORDER = ["cln", "trp", "bbl", "lambda"]
STRUCTURES_DIR = PAPER_ROOT / "datos" / "experimental_structures"
SPECIES_STRUCTURE = {
    "cln": "chignolin_cln025.pdb",
    "trp": "trpcage_2jof.pdb",
    "bbl": "bbl_2wxc.pdb",
    "lambda": "lambda_1lmb.pdb",
}

NOH_CG_MAP = {
    "CH0": 1, "CH1": 2, "CH2": 3, "CH3": 4,
    "NH0": 5, "NH1": 6, "NH2": 7, "NH3": 8,
    "OH0": 9, "OH1": 10, "SH0": 11, "SH1": 12,
}

PRECISIONS = {"float32": torch.float32, "float64": torch.float64}
BOLTZMANN = 0.001987191  # kcal/mol/K


def parse_composition(spec: str) -> list[str]:
    """Parse 'cln:8,trp:8,bbl:4,lambda:4' into a flat list of species keys."""
    composition: list[str] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        key, count_str = item.split(":")
        key = key.strip()
        if key not in SPECIES_ORDER:
            raise ValueError(f"Unknown AMARO species {key!r}; expected one of {SPECIES_ORDER}")
        count = int(count_str)
        if count < 0:
            raise ValueError(f"Negative replica count for {key!r}: {count}")
        composition.extend([key] * count)
    if not composition:
        raise ValueError("Empty composition")
    return composition


def parse_per_species(spec: str, composition: list[str], default: float) -> np.ndarray:
    """Parse optional 'cln:1.0,bbl:0.5' overrides into a per-system float64 array."""
    overrides: dict[str, float] = {}
    if spec:
        for item in spec.split(","):
            item = item.strip()
            if not item:
                continue
            key, val = item.split(":")
            key = key.strip()
            if key not in SPECIES_ORDER:
                raise ValueError(f"Unknown AMARO species {key!r}; expected one of {SPECIES_ORDER}")
            overrides[key] = float(val)
    return np.array([overrides.get(k, default) for k in composition], dtype=np.float64)


def derive_noh_atomtypes(mol: Molecule) -> np.ndarray:
    """Derive AMARO NOH bead labels (CH0..SH1) from all-atom elements and bonds."""
    if len(mol.bonds) == 0:
        mol.guessBonds()
    h_counts = np.zeros(mol.numAtoms, dtype=np.int32)
    for i, j in mol.bonds:
        if mol.element[i] == "H" and mol.element[j] != "H":
            h_counts[j] += 1
        elif mol.element[j] == "H" and mol.element[i] != "H":
            h_counts[i] += 1
    return np.array(
        ["H" if el == "H" else f"{el}H{h_counts[i]}" for i, el in enumerate(mol.element)]
    )


def load_amaro_molecules(species_keys, datos_dir: str | Path = DEFAULT_DATOS_DIR, use_minimized: bool = True):
    """Load prepared NOH Molecule, embeddings, and starting coordinates per species."""
    root = Path(datos_dir)
    unique_keys = list(dict.fromkeys(species_keys))
    commons = {}
    for key in unique_keys:
        sdir = root / key
        pdb = sdir / f"{key}_noh.pdb"
        psf = sdir / f"{key}_noh.psf"
        emb_path = sdir / f"{key}_noh_embeddings.npy"
        min_path = sdir / f"{key}_minimized_coords.npy"
        if not pdb.exists() or not psf.exists() or not emb_path.exists():
            raise FileNotFoundError(
                f"Missing prepared AMARO inputs for {key!r} under {sdir}. "
                f"Run prepare_amaro_data.py first."
            )
        mol = Molecule(str(pdb))
        mol.read(str(psf))
        emb = np.load(emb_path).astype(np.int64)
        if use_minimized:
            if not min_path.exists():
                raise FileNotFoundError(
                    f"Missing minimized coordinates {min_path}. Run prepare_amaro_data.py first."
                )
            coords = np.load(min_path).astype(np.float64)
        else:
            coords = np.array(mol.coords[:, :, 0], dtype=np.float64)
        assert coords.shape == (mol.numAtoms, 3), f"{key}: coords shape {coords.shape} vs {mol.numAtoms}"
        assert emb.shape == (mol.numAtoms,), f"{key}: embeddings shape {emb.shape} vs {mol.numAtoms}"
        masses = np.asarray(mol.masses, dtype=np.float64)
        assert np.all(np.isfinite(masses) & (masses > 0)), f"{key}: invalid masses"
        commons[key] = {
            "mol": mol,
            "embeddings": emb,
            "coords": coords,
            "masses": masses,
        }
    return commons


def load_amaro_model(
    datos_dir: str | Path = DEFAULT_DATOS_DIR,
    device: str | torch.device = "cpu",
    derivative: bool = False,
    dtype: torch.dtype = torch.float32,
    max_num_neighbors: int = 128,
):
    """Load amaro_v1.0.ckpt via stock TorchMD-Net load_model."""
    ckpt = Path(datos_dir) / "amaro_v1.0.ckpt"
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt}. Run prepare_amaro_data.py first."
        )
    model = load_model(
        str(ckpt),
        derivative=derivative,
        max_num_neighbors=int(max_num_neighbors),
    )
    model = model.to(device=device, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def split_by_system(tensor: torch.Tensor, natoms_per_system) -> list[torch.Tensor]:
    """Split a global (N_tot, ...) tensor into per-system slices."""
    splits = []
    offset = 0
    for n in natoms_per_system:
        n = int(n)
        splits.append(tensor[offset:offset + n])
        offset += n
    return splits


def build_amaro_fiumd(
    commons: dict,
    composition: list[str],
    pos_list: list[torch.Tensor],
    nnp_model,
    device: str | torch.device,
    dtype: torch.dtype,
    boxes: list | None = None,
    vel_flat: torch.Tensor | None = None,
    dt: float | np.ndarray | torch.Tensor = 1.0,
    gamma: float | np.ndarray | torch.Tensor = 0.0,
    temps: float | np.ndarray | torch.Tensor = 300.0,
):
    """Build an NNP-only (force_terms=[]) FiuMD Ensemble + optional integrators."""
    device = torch.device(device)
    systems = []
    embs = []
    for idx, key in enumerate(composition):
        mol = commons[key]["mol"]
        params = Parameters(None, mol, terms=[], precision=dtype, device=device)
        box_i = None if boxes is None or boxes[idx] is None else torch.as_tensor(boxes[idx], dtype=dtype)
        systems.append(System(molecule=mol, force_terms=[], params=params, box=box_i))
        embs.append(torch.from_numpy(commons[key]["embeddings"]))

    z = torch.cat(embs, dim=0).to(device=device, dtype=torch.long)
    ens = Ensemble(
        systems,
        device=device,
        dtype=dtype,
        nnp_model=nnp_model.to(device=device, dtype=dtype),
        nnp_embeddings=z,
    )
    assert ens.n_pairs == 0, f"NNP-only ensemble unexpectedly built {ens.n_pairs} classical pairs"
    ens.eval()

    pos_flat = torch.cat([p.detach().to(device=device, dtype=dtype) for p in pos_list], dim=0)
    ens.set_positions(pos_flat)

    if vel_flat is not None:
        ens.set_velocities(vel_flat.detach().to(device=device, dtype=dtype))

    nsys = len(composition)

    def _to_sys_tensor(val):
        if isinstance(val, (int, float)):
            return torch.full((nsys,), float(val), device=device, dtype=dtype)
        return torch.as_tensor(val, device=device, dtype=dtype)

    dt_t = _to_sys_tensor(dt)
    verlet = VelocityVerletIntegrator(dt=dt_t, ensemble=ens).to(device).eval()

    gamma_t = _to_sys_tensor(gamma)
    thermo = None
    if bool((gamma_t > 0).any()):
        temps_t = _to_sys_tensor(temps)
        thermo = LangevinThermostat(gamma=gamma_t, temperature=temps_t, dt=dt_t, ensemble=ens).to(device).eval()

    def step():
        verlet()
        if thermo is not None:
            thermo()

    return {
        "ensemble": ens,
        "integrator": verlet,
        "thermostat": thermo,
        "step": step,
        "natoms_per_system": np.array([commons[k]["mol"].numAtoms for k in composition], dtype=np.int64),
    }


def temperature_per_system(masses_flat: torch.Tensor, vel_flat: torch.Tensor, natoms_per_system) -> np.ndarray:
    """Instantaneous kinetic temperature (K) per system: 2 E_kin / (3 N k_B)."""
    m = masses_flat.reshape(-1).double()
    v2 = (vel_flat.double() ** 2).sum(dim=-1)
    ekin_atom = 0.5 * m * v2
    temps = []
    for chunk in split_by_system(ekin_atom, natoms_per_system):
        temps.append(float(2.0 * chunk.sum().item() / (3.0 * len(chunk) * BOLTZMANN)))
    return np.array(temps, dtype=np.float64)


def collect_run_metadata(args, extra: dict | None = None) -> dict:
    """Record git commit, package versions, GPU, and CLI args for config.json."""
    import moleculekit
    import torchmdnet

    git_commit = subprocess.run(
        ["git", "-C", str(Path(fiumd.__file__).parent), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip() or None
    git_dirty = bool(
        subprocess.run(
            ["git", "-C", str(Path(fiumd.__file__).parent), "status", "--porcelain"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    meta = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "fiumd_version": getattr(fiumd, "__version__", None),
        "fiumd_commit": git_commit,
        "fiumd_dirty": git_dirty,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "torchmdnet_version": getattr(torchmdnet, "__version__", None),
        "moleculekit_version": getattr(moleculekit, "__version__", None),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra:
        meta.update(extra)
    return meta


def write_json(path: str | Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
