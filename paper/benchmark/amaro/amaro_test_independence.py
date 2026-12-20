"""Force & energy independence test for AMARO v1 (TensorNet) inside FiuMD.

Mirrors paper/benchmark/test_independencie.py (Fig. 3), adapted for NNP-only
all-heavy-atom ("noh") AMARO v1 simulations (force_terms=[], box=None by
default, zero classical pairs), and evaluated in both float64 and float32.

For each (precision, box_set), builds a heterogeneous batch of spatially
overlapping proteins (all centered at the origin with unique small coordinate
perturbations so no two replicas are identical) and compares energies and
forces against:
  1. repeat (noise floor): evaluating the same batch twice
  2. mixed vs isolated FiuMD: each system evaluated alone in FiuMD (B=1)
  3. mixed vs standalone TorchMD-Net: each system evaluated directly through
     TorchMD_Net(..., derivative=True) without FiuMD (independent reference)
  4. permuted: random permutation of system order in the batch
  5. others with <k> moved: perturbing one system and verifying all others
     are unchanged
  6. MUST FAIL: mutating one bead embedding in the isolated reference and
     verifying the comparison detects it above the threshold.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amaro_common import (
    DEFAULT_DATOS_DIR,
    DEFAULT_RESULTS_DIR,
    PRECISIONS,
    build_amaro_fiumd,
    collect_run_metadata,
    load_amaro_model,
    load_amaro_molecules,
    parse_composition,
    split_by_system,
    write_json,
)

# Per-species periodic box sides (Å) when testing periodic or mixed modes.
# All sides >= 2 * cutoff_upper (10 Å) and comfortably larger than protein diameter.
PERIODIC_BOXES = {"cln": 60.0, "trp": 65.0, "villin": 80.0, "a3d": 100.0}

# Relative error targets per precision (limit = max(target, NOISE_FACTOR * repeat_floor))
TARGETS = {
    "float64": {"forces": 1e-13, "energy": 1e-13},
    "float32": {"forces": 1e-5, "energy": 1e-5},
}
NOISE_FACTOR = 10.0

# Small Gaussian coordinate noise (Å) so replicas are distinct without creating heavy-atom clashes
POSITION_NOISE = 0.05

CSV_COLUMNS = [
    "precision", "box_set", "comparison", "quantity", "species",
    "worst", "system", "moved", "limit", "floor", "result",
]


def make_boxes(composition: list[str], box_set: str):
    """Build per-system box list: None for vacuum, (3,) sides for periodic, alternating for mixed."""
    if box_set == "vacuum":
        return None
    if box_set == "periodic":
        return [np.full(3, PERIODIC_BOXES[k], dtype=np.float64) for k in composition]
    if box_set == "mixed":
        # Even indices vacuum (None), odd indices periodic
        return [
            None if idx % 2 == 0 else np.full(3, PERIODIC_BOXES[k], dtype=np.float64)
            for idx, k in enumerate(composition)
        ]
    raise ValueError(f"Unknown box_set: {box_set}")


def sample_positions(commons: dict, composition: list[str], rng: np.random.Generator) -> list[torch.Tensor]:
    """One perturbed, origin-centered heavy-atom frame per system (all spatially overlap)."""
    pos = []
    for key in composition:
        q = commons[key]["coords"].copy()
        q = q + rng.normal(0.0, POSITION_NOISE, q.shape)
        q = q - q.mean(axis=0, keepdims=True)
        pos.append(torch.from_numpy(q))
    return pos


def read_fiumd(eng: dict) -> tuple[list[torch.Tensor], torch.Tensor]:
    ens = eng["ensemble"]
    forces = split_by_system(ens.forces.detach().cpu().double().clone(), eng["natoms_per_system"])
    energy = ens.energy.detach().reshape(-1).cpu().double().clone()
    return forces, energy


def eval_fiumd(commons, composition, pos_list, boxes, model, device, dtype):
    eng = build_amaro_fiumd(commons, composition, pos_list, model, device, dtype, boxes=boxes)
    forces, energy = read_fiumd(eng)
    return eng, forces, energy


def eval_standalone_torchmdnet(common: dict, q: torch.Tensor, box_sides, model_deriv, device, dtype, emb_override=None):
    """Independent reference: call TorchMD_Net(derivative=True) directly without FiuMD."""
    z_arr = common["embeddings"] if emb_override is None else emb_override
    z = torch.as_tensor(z_arr, dtype=torch.long, device=device)
    pos = q.detach().to(device=device, dtype=dtype).clone().requires_grad_(True)
    batch = torch.zeros_like(z)
    if box_sides is None:
        box = None
    else:
        box = torch.diag(torch.as_tensor(box_sides, dtype=dtype, device=device)).unsqueeze(0)
    energy, forces = model_deriv(z, pos, batch, box)
    return forces.detach().cpu().double().clone(), float(energy.detach().reshape(-1)[0].cpu().double().item())


def rel_err_force(f: torch.Tensor, ref: torch.Tensor) -> float:
    return float((f - ref).norm() / max(float(ref.norm()), 1e-12))


def rel_err_energy(e: float, ref: float) -> float:
    return float(abs(float(e) - float(ref)) / max(abs(float(ref)), 1.0))


def worst_per_species(errors: dict[int, float], composition: list[str]) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    for idx, err in errors.items():
        key = composition[idx]
        if key not in out or err > out[key][0]:
            out[key] = (err, idx)
    return out


def run_case(box_set, commons, composition, pos, model_energy, model_deriv, rng, device, dtype):
    boxes = make_boxes(composition, box_set)
    nsys = len(composition)
    rows = []

    perm = rng.permutation(nsys)
    moved = int(rng.integers(nsys))
    pos_moved = list(pos)
    pos_moved[moved] = pos[moved] + torch.from_numpy(rng.normal(0.0, 0.1, tuple(pos[moved].shape)))

    eng, mixed_f, mixed_e = eval_fiumd(commons, composition, pos, boxes, model_energy, device, dtype)

    # 1. Repeat evaluation (noise floor)
    eng["ensemble"].set_positions(torch.cat([p.to(device=device, dtype=dtype) for p in pos], dim=0))
    rep_f, rep_e = read_fiumd(eng)
    rows.append(("repeat (noise floor)", "forces", {i: rel_err_force(rep_f[i], mixed_f[i]) for i in range(nsys)}, False))
    rows.append(("repeat (noise floor)", "energy", {i: rel_err_energy(rep_e[i], mixed_e[i]) for i in range(nsys)}, False))

    # 2. Mixed vs isolated FiuMD (B=1)
    iso_f, iso_e = {}, {}
    for i, key in enumerate(composition):
        box_i = None if boxes is None else [boxes[i]]
        _, f_i, e_i = eval_fiumd(commons, [key], [pos[i]], box_i, model_energy, device, dtype)
        iso_f[i] = rel_err_force(mixed_f[i], f_i[0])
        iso_e[i] = rel_err_energy(mixed_e[i], e_i[0])
    rows.append(("mixed vs isolated FiuMD", "forces", iso_f, False))
    rows.append(("mixed vs isolated FiuMD", "energy", iso_e, False))

    # 3. Mixed vs standalone TorchMD-Net (derivative=True, independent of FiuMD)
    tmd_f, tmd_e = {}, {}
    for i, key in enumerate(composition):
        box_i = None if boxes is None else boxes[i]
        f_i, e_i = eval_standalone_torchmdnet(commons[key], pos[i], box_i, model_deriv, device, dtype)
        tmd_f[i] = rel_err_force(mixed_f[i], f_i)
        tmd_e[i] = rel_err_energy(mixed_e[i], e_i)
    rows.append(("mixed vs standalone TorchMD-Net", "forces", tmd_f, False))
    rows.append(("mixed vs standalone TorchMD-Net", "energy", tmd_e, False))

    # 4. Random permutation of system order
    comp_perm = [composition[j] for j in perm]
    boxes_perm = None if boxes is None else [boxes[j] for j in perm]
    _, perm_f, perm_e = eval_fiumd(
        commons, comp_perm, [pos[j] for j in perm], boxes_perm, model_energy, device, dtype
    )
    rows.append(("permuted", "forces", {int(j): rel_err_force(perm_f[n], mixed_f[j]) for n, j in enumerate(perm)}, False))
    rows.append(("permuted", "energy", {int(j): rel_err_energy(perm_e[n], mixed_e[j]) for n, j in enumerate(perm)}, False))

    # 5. Perturb one system; confirm it changes and all others remain unaffected
    eng["ensemble"].set_positions(torch.cat([p.to(device=device, dtype=dtype) for p in pos_moved], dim=0))
    mov_f, mov_e = read_fiumd(eng)
    if rel_err_force(mov_f[moved], mixed_f[moved]) < 1e-3:
        sys.exit(f"Moved system {moved} did not change forces when perturbed")
    if rel_err_energy(mov_e[moved], mixed_e[moved]) < 1e-5:
        sys.exit(f"Moved system {moved} did not change energy when perturbed")
    label = f"others with {moved} ({composition[moved]}) moved"
    rows.append((label, "forces", {i: rel_err_force(mov_f[i], mixed_f[i]) for i in range(nsys) if i != moved}, False))
    rows.append((label, "energy", {i: rel_err_energy(mov_e[i], mixed_e[i]) for i in range(nsys) if i != moved}, False))

    # 6. MUST FAIL control: mutate 1 atom's NOH bead type on one system per species
    seen_species = set()
    wrong_f, wrong_e = {}, {}
    for i, key in enumerate(composition):
        if key in seen_species:
            continue
        seen_species.add(key)
        bad_emb = commons[key]["embeddings"].copy()
        bad_emb[0] = 1 if bad_emb[0] != 1 else 2
        box_i = None if boxes is None else boxes[i]
        f_bad, e_bad = eval_standalone_torchmdnet(
            commons[key], pos[i], box_i, model_deriv, device, dtype, emb_override=bad_emb
        )
        wrong_f[i] = rel_err_force(mixed_f[i], f_bad)
        wrong_e[i] = rel_err_energy(mixed_e[i], e_bad)
    rows.append(("MUST FAIL: mutated 1 bead embedding", "forces", wrong_f, True))
    rows.append(("MUST FAIL: mutated 1 bead embedding", "energy", wrong_e, True))

    return rows, perm, moved


def print_and_record(precision_name, box_set, rows, composition, moved):
    targets = TARGETS[precision_name]
    floor = {
        q: max(e for name, qty, errs, _ in rows if qty == q and name.startswith("repeat") for e in errs.values())
        for q in ("forces", "energy")
    }
    limit = {q: max(targets[q], NOISE_FACTOR * floor[q]) for q in ("forces", "energy")}
    species = list(dict.fromkeys(composition))

    print(f"\n[{precision_name} | box_set={box_set}]")
    print(f"{'comparison':<38} {'qty':<8}" + "".join(f"{k:>10}" for k in species) + f"{'limit':>10}  result")

    failed = 0
    records = []
    for name, qty, errs, must_fail in rows:
        worst = worst_per_species(errs, composition)
        cells = "".join(f"{worst[k][0]:>10.1e}" if k in worst else f"{'-':>10}" for k in species)
        top = max(errs.values())

        if name.startswith("repeat"):
            result = ""
        elif must_fail:
            ok = top > limit[qty]
            result = "FAIL as expected" if ok else "PASSED: control not detected"
            failed += int(not ok)
        else:
            ok = top <= limit[qty]
            result = "pass" if ok else f"FAIL (system {max(errs, key=errs.get)})"
            failed += int(not ok)

        print(f"{name:<38} {qty:<8}{cells}{limit[qty]:>10.1e}  {result}")

        base = "others moved" if name.startswith("others with") else name
        for k in species:
            if k in worst:
                records.append(
                    {
                        "precision": precision_name,
                        "box_set": box_set,
                        "comparison": base,
                        "quantity": qty,
                        "species": k,
                        "worst": f"{worst[k][0]:.6e}",
                        "system": worst[k][1],
                        "moved": moved if base == "others moved" else "",
                        "limit": f"{limit[qty]:.6e}",
                        "floor": f"{floor[qty]:.6e}",
                        "result": result or "noise floor",
                    }
                )
    return failed, records


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--composition", default="cln:8,trp:8,villin:4,a3d:4")
    p.add_argument("--precisions", nargs="+", choices=list(PRECISIONS), default=["float64", "float32"])
    p.add_argument("--boxes", nargs="+", choices=["vacuum", "periodic", "mixed"], default=["vacuum"])
    p.add_argument("--max_num_neighbors", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--datos_dir", default=str(DEFAULT_DATOS_DIR))
    p.add_argument("--outdir", default=str(DEFAULT_RESULTS_DIR / "independence"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    composition = parse_composition(args.composition)
    commons = load_amaro_molecules(composition, args.datos_dir, use_minimized=True)
    species = list(dict.fromkeys(composition))

    rng = np.random.default_rng(args.seed)
    pos = sample_positions(commons, composition, rng)

    total_beads = sum(commons[k]["mol"].numAtoms for k in composition)
    counts = {k: composition.count(k) for k in species}
    print(
        f"AMARO v1 independence test: {len(composition)} systems {counts} "
        f"({total_beads} NOH beads), device={args.device}, seed={args.seed}"
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    write_json(
        outdir / "config.json",
        collect_run_metadata(
            args,
            extra={
                "targets": TARGETS,
                "noise_factor": NOISE_FACTOR,
                "position_noise_A": POSITION_NOISE,
                "periodic_boxes_A": PERIODIC_BOXES,
                "total_systems": len(composition),
                "total_beads": total_beads,
                "species_counts": counts,
            },
        ),
    )

    total_failed = 0
    all_records = []
    for prec_name in args.precisions:
        dtype = PRECISIONS[prec_name]
        model_energy = load_amaro_model(
            args.datos_dir, device=args.device, derivative=False, dtype=dtype, max_num_neighbors=args.max_num_neighbors
        )
        model_deriv = load_amaro_model(
            args.datos_dir, device=args.device, derivative=True, dtype=dtype, max_num_neighbors=args.max_num_neighbors
        )
        for box_set in args.boxes:
            rows, perm, moved = run_case(
                box_set, commons, composition, pos, model_energy, model_deriv, rng, args.device, dtype
            )
            n_fail, recs = print_and_record(prec_name, box_set, rows, composition, moved)
            total_failed += n_fail
            all_records.extend(recs)

            with open(outdir / "amaro_forces.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                writer.writerows(all_records)

            errors = np.full((len(rows), len(composition)), np.nan)
            for r_idx, (_, _, errs, _) in enumerate(rows):
                for sys_idx, val in errs.items():
                    errors[r_idx, sys_idx] = val
            np.savez(
                outdir / f"amaro_forces_{prec_name}_{box_set}.npz",
                errors=errors,
                comparison=np.array([r[0] for r in rows]),
                quantity=np.array([r[1] for r in rows]),
                must_fail=np.array([r[3] for r in rows]),
                composition=np.array(composition),
                perm=perm,
                moved=moved,
                precision=prec_name,
                box_set=box_set,
                periodic_boxes=json.dumps(PERIODIC_BOXES),
            )

    print(f"\nSaved outputs to {outdir}")
    print(f"{total_failed} failed" if total_failed else "ALL PASSED")
    sys.exit(1 if total_failed else 0)


if __name__ == "__main__":
    main()
