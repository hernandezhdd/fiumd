"""
Check the input files of the paper benchmarks before launching GPU runs.

Every subfolder of the data folder that holds a .psf is a protein and must have:

    <mol>/<mol>.psf                               CG topology
    <mol>/<mol>_prior_force_field.yaml            prior parameters
    <mol>/<mol>_kcenters_32clusters_coords.xtc    32 starting frames
    <mol>/<long>_ca_embeddings.npy                NNP embedding per bead

Every subfolder that holds a model.ckpt is an NNP checkpoint (multiprotein/ in
v0.2, one per protein in the v1 data) and needs a
model_modified.ckpt next to it: TorchMD-Net 3 reads the aggregation from
hyper_parameters['aggr'], while these checkpoints store it in 'reduce_op'.

    python benchmark/check_benchmark_data.py                          # files exist
    python benchmark/check_benchmark_data.py --fix --deep             # write model_modified.ckpt, open every file

Exits with 1 if anything is missing or broken.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

PAPER_DIR = Path(__file__).resolve().parent.parent

PROTEIN_FILES = {
    "psf": "{mol}/{mol}.psf",
    "forcefield": "{mol}/{mol}_prior_force_field.yaml",
    "xtc": "{mol}/{mol}_kcenters_32clusters_coords.xtc",
    "embeddings": "{mol}/{long}_ca_embeddings.npy",
}


def long_name(folder):
    """cln -> chignolin, read from <long>_ca_embeddings.npy."""
    found = sorted(folder.glob("*_ca_embeddings.npy"))
    return found[0].name[: -len("_ca_embeddings.npy")] if found else folder.name


def check_protein(folder, deep):
    """Return a list of problems for one protein folder."""
    mol, long = folder.name, long_name(folder)
    paths = {k: folder.parent / v.format(mol=mol, long=long) for k, v in PROTEIN_FILES.items()}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing or not deep:
        return [f"missing {m}" for m in missing]

    import yaml
    from moleculekit.molecule import Molecule
    from heterogeneous_ensemble import EMBEDDINGS

    problems = []
    m = Molecule(str(paths["psf"]))
    m.read(str(paths["xtc"]))

    # psf files from torchmd-protein-thermodynamics ship with zero masses:
    # the initial velocities become inf and the dynamics NaN from step one.
    masses = np.asarray(m.masses, dtype=float)
    if not (np.isfinite(masses).all() and (masses > 0).all()):
        problems.append(f"{mol}.psf has non-positive or non-finite masses")

    if m.coords.shape[0] != m.numAtoms or m.coords.shape[2] == 0:
        problems.append(f"xtc has {m.coords.shape[0]} beads x {m.coords.shape[2]} frames, psf has {m.numAtoms} beads")

    # The drivers build the embeddings from the psf atom types; they must match the .npy.
    emb = np.load(paths["embeddings"]).astype(int)
    unknown = sorted(set(m.atomtype) - set(EMBEDDINGS))
    if unknown:
        problems.append(f"atom types with no embedding: {unknown}")
    else:
        diff = sorted({(t, int(e), EMBEDDINGS[t]) for t, e in zip(m.atomtype, emb) if e != EMBEDDINGS[t]})
        if diff:
            problems.append("embeddings .npy differ from the psf atom types (type, npy, drivers): "
                            + ", ".join(f"{t} {e}->{d}" for t, e, d in diff))

    ff = yaml.safe_load(paths["forcefield"].read_text())
    absent = [k for k in ("bonds", "dihedrals") if k not in (ff or {})]
    if absent:
        problems.append(f"force field has no {', '.join(absent)}")

    if not problems:
        print(f"  {mol:<8} {m.numAtoms} beads, {m.coords.shape[2]} frames, masses {masses.min():g}-{masses.max():g}")
    return problems


def check_model(folder, fix, deep):
    """Return a list of problems for one checkpoint folder."""
    import torch

    original, modified = folder / "model.ckpt", folder / "model_modified.ckpt"
    if fix and not modified.exists():
        ckpt = torch.load(original, map_location="cpu", weights_only=False)
        ckpt["hyper_parameters"]["aggr"] = ckpt["hyper_parameters"]["reduce_op"]
        torch.save(ckpt, modified)
        print(f"  wrote {modified.relative_to(folder.parent)}")
    if not modified.exists():
        return [f"missing {folder.name}/model_modified.ckpt (run with --fix)"]
    if not deep:
        return []

    hp = torch.load(modified, map_location="cpu", weights_only=False)["hyper_parameters"]
    if hp.get("aggr") is None:
        return [f"{folder.name}/model_modified.ckpt has aggr=None (delete it and run with --fix)"]
    print(f"  {folder.name:<12} {hp['model']}, cutoff {hp['cutoff_lower']}-{hp['cutoff_upper']} A, "
          f"{hp['num_layers']} layers, aggr={hp['aggr']}")
    return []


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos_dir", "--datos-dir", default=str(PAPER_DIR / "datos"))
    p.add_argument("--deep", action="store_true", help="open every file and check it is consistent")
    p.add_argument("--fix", action="store_true", help="write the missing model_modified.ckpt files")
    args = p.parse_args()

    datos = Path(args.datos_dir).resolve()
    if not datos.is_dir():
        sys.exit(f"no data folder {datos}")
    folders = sorted(d for d in datos.iterdir() if d.is_dir())
    proteins = [d for d in folders if (d / f"{d.name}.psf").exists()]
    models = [d for d in folders if (d / "model.ckpt").exists() or (d / "model_modified.ckpt").exists()]

    problems = {}
    print(f"{datos}\nproteins:")
    for d in proteins:
        problems[d.name] = check_protein(d, args.deep)
    print("checkpoints:")
    for d in models:
        problems[d.name + "/ckpt"] = check_model(d, args.fix, args.deep)
    if not models:
        problems["checkpoints"] = ["no folder with model.ckpt"]

    bad = {k: v for k, v in problems.items() if v}
    for name, items in bad.items():
        for item in items:
            print(f"FAIL {name}: {item}")
    print("all inputs OK" if not bad else f"{len(bad)} folder(s) with problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
