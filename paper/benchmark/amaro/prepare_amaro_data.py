"""Download and prepare AMARO v1 inputs for the FiuMD benchmark suite.

Outputs under paper/datos/amaro/ (gitignored):
  amaro_v1.0.ckpt
  <key>/<key>_noh.pdb             clean heavy-atom NOH structure
  <key>/<key>_noh.psf             matching NOH topology with CH0..SH1 types & masses
  <key>/<key>_noh_embeddings.npy  int64 NOH species IDs (1..12)
  <key>/<key>_minimized_coords.npy float64 L-BFGS minimized coordinates (Å)
  <key>/<key>_minimized.pdb       minimized structure for visualization/inspection
  manifest.json                   atom counts, energies, max|F|, min_dist, MD5s

Can download directly from Hugging Face (compsciencelab/AMARO) and GitHub
(compsciencelab/amaro@amaro_v1.0), or reuse local files via --ckpt_src / --noh_src.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from moleculekit.molecule import Molecule
from scipy.optimize import minimize as scipy_minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amaro_common import (
    DEFAULT_DATOS_DIR,
    NOH_CG_MAP,
    SPECIES_ORDER,
    SPECIES_UPSTREAM_STEM,
    build_amaro_fiumd,
    derive_noh_atomtypes,
    load_amaro_model,
    write_json,
)

CKPT_URL = "https://huggingface.co/compsciencelab/AMARO/resolve/main/amaro_v1.0.ckpt"
GH_NOH_BASE = (
    "https://raw.githubusercontent.com/compsciencelab/amaro/"
    "amaro_v1.0/data/ff_proteins/noh"
)
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    if data.lstrip()[:20].lower().startswith(b"<!doctype html"):
        raise RuntimeError(f"{url} returned HTML instead of file data")
    dest.write_bytes(data)


def ensure_checkpoint(outdir: Path, ckpt_src: Path | None) -> Path:
    dest = outdir / "amaro_v1.0.ckpt"
    if dest.exists():
        print(f"  [ok] checkpoint already exists: {dest}")
        return dest
    if ckpt_src is not None:
        src = Path(ckpt_src)
        if not src.exists():
            raise FileNotFoundError(f"--ckpt_src not found: {src}")
        shutil.copy2(src, dest)
        print(f"  [copy] {src} -> {dest}")
        return dest
    print(f"  [download] {CKPT_URL} -> {dest}")
    download_file(CKPT_URL, dest)
    return dest


def fetch_raw_noh(stem: str, raw_dir: Path, noh_src: Path | None) -> tuple[Path, Path]:
    pdb_dest = raw_dir / f"{stem}.pdb"
    psf_dest = raw_dir / f"{stem}.psf"
    for ext, dest in (("pdb", pdb_dest), ("psf", psf_dest)):
        if dest.exists():
            continue
        if noh_src is not None:
            src = Path(noh_src) / f"{stem}.{ext}"
            if not src.exists():
                raise FileNotFoundError(f"Expected {src} in --noh_src")
            shutil.copy2(src, dest)
        else:
            url = f"{GH_NOH_BASE}/{stem}.{ext}"
            print(f"  [download] {url}")
            download_file(url, dest)
    return pdb_dest, psf_dest


def min_interatomic_distance(coords: np.ndarray) -> float:
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(dmat, np.inf)
    return float(dmat.min())


def relax_compressed_bonds(mol: Molecule, coords: np.ndarray, threshold: float = 1.12, target: float = 1.35) -> tuple[np.ndarray, int]:
    """Gently stretch unphysically compressed bonds (e.g. 1.00 Å dummy cap bonds) before NNP minimization.

    AMARO v1 has no explicit short-range ZBL prior, so starting bonds at r <= 1.0 Å
    can sit outside the training distribution where the NNP gradient points inward.
    Only touches structures that have a bonded pair shorter than `threshold`.
    """
    bonds = np.asarray(mol.bonds, dtype=np.int64).reshape(-1, 2)
    if len(bonds) == 0:
        return coords, 0
    vecs = coords[bonds[:, 0]] - coords[bonds[:, 1]]
    dists = np.linalg.norm(vecs, axis=-1)
    n_short = int(np.sum(dists < threshold))
    if n_short == 0:
        return coords, 0

    # Keep all existing normal bonds at their current length, stretch only compressed ones to `target`
    r0 = np.where(dists < threshold, target, dists)

    def loss_and_grad(x_flat: np.ndarray):
        x = x_flat.reshape(-1, 3)
        v = x[bonds[:, 0]] - x[bonds[:, 1]]
        r = np.linalg.norm(v, axis=-1).clip(min=1e-8)
        diff = r - r0
        # Soft anchor on atoms not involved in short bonds so the rest of the protein stays fixed
        short_atoms = np.unique(bonds[dists < threshold].reshape(-1))
        anchor_mask = np.ones(len(x), dtype=bool)
        anchor_mask[short_atoms] = False
        anchor_diff = x - coords
        anchor_diff[~anchor_mask] = 0.0
        val = 0.5 * float(np.sum(diff ** 2)) + 5.0 * float(np.sum(anchor_diff ** 2))

        g = 10.0 * anchor_diff
        edge_g = (diff / r)[:, None] * v
        np.add.at(g, bonds[:, 0], edge_g)
        np.add.at(g, bonds[:, 1], -edge_g)
        return val, g.reshape(-1)

    res = scipy_minimize(loss_and_grad, coords.reshape(-1), method="L-BFGS-B", jac=True, options={"maxiter": 100})
    return res.x.reshape(-1, 3).astype(np.float64), n_short


def minimize_protein(
    mol: Molecule,
    emb: np.ndarray,
    coords0: np.ndarray,
    model,
    device,
    max_iter: int,
    sd_steps: int = 50,
    sd_max_disp: float = 0.02,
):
    """Deterministic float64 bond-clash fix (if needed) + step-clamped SD + L-BFGS minimization."""
    dtype = torch.float64
    coords_pre, n_fixed = relax_compressed_bonds(mol, coords0)
    commons = {
        "x": {
            "mol": mol,
            "embeddings": emb,
            "coords": coords_pre,
            "masses": np.asarray(mol.masses, dtype=np.float64),
        }
    }
    pos = torch.tensor(coords_pre, dtype=dtype, device=device)
    eng = build_amaro_fiumd(commons, ["x"], [pos], model, device, dtype)
    ens = eng["ensemble"]

    e_init = float(ens.energy[0].item())
    f_init = float(ens.forces.norm(dim=-1).max().item())

    if max_iter <= 0:
        return coords_pre.copy(), e_init, f_init, e_init, f_init, 0, n_fixed

    # Gentle step-clamped steepest descent with backtracking on energy increase
    step_scale = 1.0e-3
    for _ in range(sd_steps):
        e_cur = float(ens.energy[0].item())
        f_cur = ens.forces.detach().clone()
        f_max = float(f_cur.norm(dim=-1).max().item())
        if f_max < 5.0:
            break
        disp = f_cur * step_scale
        max_d = float(disp.norm(dim=-1).max().item())
        if max_d > sd_max_disp:
            disp = disp * (sd_max_disp / max_d)
        pos_try = ens.positions.detach() + disp
        ens.set_positions(pos_try)
        if float(ens.energy[0].item()) > e_cur:
            ens.set_positions(pos_try - disp)
            step_scale *= 0.5
        else:
            step_scale = min(step_scale * 1.1, 1.0e-2)

    coords_sd = ens.positions.detach().cpu().numpy().astype(np.float64)
    shape = ens.positions.shape

    def fun_and_grad(x_flat: np.ndarray):
        p = torch.tensor(x_flat.reshape(shape), dtype=dtype, device=device)
        ens.set_positions(p)
        e_val = float(ens.energy.sum().item())
        grad = (-ens.forces).detach().cpu().numpy().astype(np.float64).reshape(-1)
        return e_val, grad

    res = scipy_minimize(
        fun_and_grad,
        coords_sd.reshape(-1),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-3},
    )
    coords_min = res.x.reshape(shape).astype(np.float64)
    ens.set_positions(torch.tensor(coords_min, dtype=dtype, device=device))
    e_final = float(ens.energy[0].item())
    f_final = float(ens.forces.norm(dim=-1).max().item())
    d_final = min_interatomic_distance(coords_min)
    if d_final < 1.10:
        raise RuntimeError(
            f"Minimization collapsed interatomic distance to {d_final:.3f} Å (max|F|={f_final:.2f})"
        )
    return coords_min, e_init, f_init, e_final, f_final, int(res.nit), n_fixed


def prepare_species(key: str, raw_dir: Path, outdir: Path, noh_src: Path | None, model, device, max_iter: int) -> dict:
    stem = SPECIES_UPSTREAM_STEM[key]
    raw_pdb, raw_psf = fetch_raw_noh(stem, raw_dir, noh_src)

    mol = Molecule(str(raw_pdb))
    mol.read(str(raw_psf))
    stripped_h = 0
    if np.any(mol.element == "H"):
        stripped_h = int(np.sum(mol.element == "H"))
        mol.atomtype = derive_noh_atomtypes(mol)
        mol.filter("not element H")

    bad_types = sorted({t for t in mol.atomtype if t not in NOH_CG_MAP})
    if bad_types:
        raise ValueError(f"{key}: unsupported NOH atom types {bad_types}")

    emb = np.array([NOH_CG_MAP[t] for t in mol.atomtype], dtype=np.int64)
    masses = np.asarray(mol.masses, dtype=np.float64)
    if not np.all(np.isfinite(masses) & (masses > 0)):
        raise ValueError(f"{key}: invalid masses in {raw_psf}")

    sdir = outdir / key
    sdir.mkdir(parents=True, exist_ok=True)
    pdb_out = sdir / f"{key}_noh.pdb"
    psf_out = sdir / f"{key}_noh.psf"
    emb_out = sdir / f"{key}_noh_embeddings.npy"
    min_npy = sdir / f"{key}_minimized_coords.npy"
    min_pdb = sdir / f"{key}_minimized.pdb"

    if stripped_h == 0:
        shutil.copy2(raw_pdb, pdb_out)
        shutil.copy2(raw_psf, psf_out)
    else:
        mol.write(str(pdb_out))
        mol.write(str(psf_out))

    np.save(emb_out, emb)

    coords0 = np.array(mol.coords[:, :, 0], dtype=np.float64)
    d_init = min_interatomic_distance(coords0)
    coords_min, e_init, f_init, e_final, f_final, nit, n_fixed = minimize_protein(
        mol, emb, coords0, model, device, max_iter=max_iter
    )
    d_final = min_interatomic_distance(coords_min)
    np.save(min_npy, coords_min)

    mol_min = mol.copy()
    mol_min.coords = coords_min.astype(np.float32)[:, :, None]
    mol_min.write(str(min_pdb))

    print(
        f"  {key:7s} ({stem:17s}): N={mol.numAtoms:3d} (stripped_H={stripped_h:2d}, fixed_bonds={n_fixed})  "
        f"d_min {d_init:.3f}->{d_final:.3f} A  "
        f"E {e_init:9.2f}->{e_final:9.2f}  "
        f"max|F| {f_init:6.1f}->{f_final:5.2f} ({nit} iters)"
    )

    return {
        "upstream_stem": stem,
        "natoms": int(mol.numAtoms),
        "stripped_hydrogens": stripped_h,
        "fixed_compressed_bonds": n_fixed,
        "unique_noh_types": sorted(set(mol.atomtype.tolist())),
        "mass_range": [float(masses.min()), float(masses.max())],
        "initial": {"min_dist_A": d_init, "energy_kcal_mol": e_init, "max_force_kcal_mol_A": f_init},
        "minimized": {
            "iterations": nit,
            "min_dist_A": d_final,
            "energy_kcal_mol": e_final,
            "max_force_kcal_mol_A": f_final,
        },
        "md5": {
            pdb_out.name: md5_file(pdb_out),
            psf_out.name: md5_file(psf_out),
            emb_out.name: md5_file(emb_out),
            min_npy.name: md5_file(min_npy),
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outdir", default=str(DEFAULT_DATOS_DIR), help="Target datos/amaro directory")
    p.add_argument("--species", nargs="+", choices=SPECIES_ORDER, default=list(SPECIES_ORDER))
    p.add_argument("--ckpt_src", default=None, help="Optional local path to amaro_v1.0.ckpt")
    p.add_argument("--noh_src", default=None, help="Optional local dir with *_noh.{pdb,psf}")
    p.add_argument("--minimize_iter", type=int, default=200, help="Float64 L-BFGS max iterations per protein")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    outdir = Path(args.outdir)
    raw_dir = outdir / "_raw"
    outdir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    print("=== AMARO v1 Checkpoint ===")
    ckpt_path = ensure_checkpoint(outdir, Path(args.ckpt_src) if args.ckpt_src else None)
    model = load_amaro_model(outdir, device=args.device, derivative=False, dtype=torch.float64)

    print(f"\n=== Preparing NOH Proteins (device={args.device}, L-BFGS max_iter={args.minimize_iter}) ===")
    manifest = {
        "checkpoint": {"file": ckpt_path.name, "md5": md5_file(ckpt_path), "source": CKPT_URL},
        "minimize_iter": args.minimize_iter,
        "species": {},
    }
    for key in args.species:
        manifest["species"][key] = prepare_species(
            key,
            raw_dir=raw_dir,
            outdir=outdir,
            noh_src=Path(args.noh_src) if args.noh_src else None,
            model=model,
            device=args.device,
            max_iter=args.minimize_iter,
        )

    write_json(outdir / "manifest.json", manifest)
    print(f"\nWrote manifest: {outdir / 'manifest.json'}")


if __name__ == "__main__":
    main()
