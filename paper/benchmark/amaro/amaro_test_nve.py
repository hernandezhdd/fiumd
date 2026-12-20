"""Deterministic NVE trajectory & energy-conservation validation for AMARO v1 in FiuMD.

Mirrors paper/benchmark/test_multiple_systems.py (Fig. 4) for NNP-only
all-heavy-atom ("noh") AMARO v1 simulations (force_terms=[], box=None by
default, zero classical pairs), and additionally records total energy
conservation ΔE(t) per system.

Checks:
  1. Heterogeneous batch vs. isolated FiuMD (B=1) over `--steps` Velocity Verlet
     steps in float64, with per-system timesteps (default 1.0 fs for cln/trp,
     0.5 fs for villin/a3d) and spatially overlapping starting positions.
  2. Max atomic displacement across all systems <= THRESHOLD (1e-8 Å).
  3. Total energy conservation ΔE(t) = E_tot(t) - E_tot(0) per system (both
     absolute kcal/mol and normalized kcal/mol/bead), plus batched vs. isolated
     E_tot agreement.
  4. Must-fail control: running one system isolated with the wrong timestep
     must diverge well above THRESHOLD.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amaro_common import (
    BOLTZMANN,
    DEFAULT_DATOS_DIR,
    DEFAULT_RESULTS_DIR,
    PRECISIONS,
    build_amaro_fiumd,
    collect_run_metadata,
    load_amaro_model,
    load_amaro_molecules,
    parse_composition,
    parse_per_species,
    split_by_system,
    write_json,
)

DEFAULT_DT_SPEC = "cln:1.0,trp:1.0,villin:0.5,a3d:0.5"
DEFAULT_TEMP_SPEC = "cln:300,trp:340,villin:380,a3d:420"
PERIODIC_BOXES = {"cln": 60.0, "trp": 65.0, "villin": 80.0, "a3d": 100.0}

# Small coordinate noise (Å) around minimized geometry so replicas are distinct without clashes
POSITION_NOISE = 0.05
THRESHOLD = 1e-8  # Å, matching Fig. 4

SUMMARY_COLUMNS = [
    "box_set", "system", "species", "natoms", "dt_fs", "init_temp_K",
    "max_disp_final_A", "max_disp_ever_A",
    "max_etot_drift_kcal_mol", "max_etot_drift_per_bead",
    "rms_etot_drift_kcal_mol", "max_etot_diff_vs_alone_kcal_mol",
    "result",
]


def make_boxes(composition: list[str], box_set: str):
    if box_set == "vacuum":
        return None
    if box_set == "periodic":
        return [np.full(3, PERIODIC_BOXES[k], dtype=np.float64) for k in composition]
    if box_set == "mixed":
        return [
            None if idx % 2 == 0 else np.full(3, PERIODIC_BOXES[k], dtype=np.float64)
            for idx, k in enumerate(composition)
        ]
    raise ValueError(f"Unknown box_set: {box_set}")


def make_initial_state(commons: dict, composition: list[str], temps: np.ndarray, seed: int):
    """Build origin-centered overlapping positions + zero-COM Maxwell-Boltzmann velocities."""
    rng = np.random.default_rng(seed)
    pos_list = []
    vel_list = []
    for key, temp in zip(composition, temps):
        q = commons[key]["coords"].copy()
        q = q + rng.normal(0.0, POSITION_NOISE, q.shape)
        q = q - q.mean(axis=0, keepdims=True)
        pos_list.append(torch.from_numpy(q))

        m = commons[key]["masses"]  # (N,)
        sigma = np.sqrt(BOLTZMANN * float(temp) / m)[:, None]
        v = rng.normal(0.0, 1.0, q.shape) * sigma
        # Remove center-of-mass drift per system
        v = v - (v * m[:, None]).sum(axis=0, keepdims=True) / m.sum()
        vel_list.append(torch.from_numpy(v))

    return pos_list, vel_list


def kinetic_energy_per_system(ens) -> torch.Tensor:
    m = ens.masses.reshape(-1)
    ekin_atom = 0.5 * m * (ens.velocities ** 2).sum(dim=-1)
    return torch.stack([chunk.sum() for chunk in ens.split_by_system(ekin_atom)])


def run_nve_fiumd(commons, composition, pos_list, vel_list, dt_arr, boxes, model, steps, device, dtype):
    """Run Velocity Verlet for `steps` and record trajectories + per-system energies."""
    vel_flat = torch.cat(vel_list, dim=0)
    eng = build_amaro_fiumd(
        commons,
        composition,
        pos_list,
        model,
        device=device,
        dtype=dtype,
        boxes=boxes,
        vel_flat=vel_flat,
        dt=dt_arr,
        gamma=0.0,
    )
    ens = eng["ensemble"]
    verlet = eng["integrator"]
    nsys = len(composition)

    traj = torch.empty((steps + 1, ens.positions.shape[0], 3), dtype=torch.float64)
    epot = np.empty((steps + 1, nsys), dtype=np.float64)
    ekin = np.empty((steps + 1, nsys), dtype=np.float64)

    traj[0] = ens.positions.detach().cpu().double()
    epot[0] = ens.energy.detach().reshape(-1).cpu().double().numpy()
    ekin[0] = kinetic_energy_per_system(ens).detach().cpu().double().numpy()

    for step in range(1, steps + 1):
        verlet()
        traj[step] = ens.positions.detach().cpu().double()
        epot[step] = ens.energy.detach().reshape(-1).cpu().double().numpy()
        ekin[step] = kinetic_energy_per_system(ens).detach().cpu().double().numpy()

    return traj, epot, ekin, eng["natoms_per_system"]


def max_displacement(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """(steps+1, N, 3) twice -> (steps+1,) largest atomic displacement per step."""
    return (a - b).norm(dim=-1).max(dim=-1).values.numpy()


def run_box_set(box_set, commons, composition, pos_list, vel_list, dt_arr, temps, model, steps, device, dtype):
    boxes = make_boxes(composition, box_set)
    nsys = len(composition)

    t0 = time.perf_counter()
    traj_all, epot_mixed, ekin_mixed, natoms = run_nve_fiumd(
        commons, composition, pos_list, vel_list, dt_arr, boxes, model, steps, device, dtype
    )
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    print(f"  mixed FiuMD ({nsys} systems, {int(natoms.sum())} beads, {steps} steps): {time.perf_counter() - t0:.1f} s",
          flush=True)

    # Split (steps+1, N_tot, 3) into list of (steps+1, N_i, 3)
    mixed_trajs = [t.transpose(0, 1) for t in split_by_system(traj_all.transpose(0, 1), natoms)]
    etot_mixed = epot_mixed + ekin_mixed

    div_fiumd = np.empty((steps + 1, nsys), dtype=np.float64)
    etot_alone = np.empty((steps + 1, nsys), dtype=np.float64)

    t1 = time.perf_counter()
    for i, key in enumerate(composition):
        box_i = None if boxes is None else [boxes[i]]
        traj_i, ep_i, ek_i, _ = run_nve_fiumd(
            commons, [key], [pos_list[i]], [vel_list[i]], dt_arr[i:i + 1], box_i, model, steps, device, dtype
        )
        div_fiumd[:, i] = max_displacement(mixed_trajs[i], traj_i)
        etot_alone[:, i] = (ep_i + ek_i)[:, 0]
        if (i + 1) % max(1, nsys // 4) == 0 or i == nsys - 1:
            print(f"  isolated {i + 1}/{nsys} ({key}): {time.perf_counter() - t1:.1f} s elapsed", flush=True)

    # Must-fail control: run the last system isolated with a wrong timestep
    ctl_idx = nsys - 1
    ctl_key = composition[ctl_idx]
    wrong_dt = 1.0 if abs(float(dt_arr[ctl_idx]) - 1.0) > 1e-6 else 0.5
    box_ctl = None if boxes is None else [boxes[ctl_idx]]
    traj_ctl, _, _, _ = run_nve_fiumd(
        commons,
        [ctl_key],
        [pos_list[ctl_idx]],
        [vel_list[ctl_idx]],
        np.array([wrong_dt], dtype=np.float64),
        box_ctl,
        model,
        steps,
        device,
        dtype,
    )
    control = {
        "system": ctl_idx,
        "species": ctl_key,
        "true_dt": float(dt_arr[ctl_idx]),
        "wrong_dt": wrong_dt,
        "div": max_displacement(mixed_trajs[ctl_idx], traj_ctl),
    }

    return {
        "natoms": natoms,
        "div_fiumd": div_fiumd,
        "epot_mixed": epot_mixed,
        "ekin_mixed": ekin_mixed,
        "etot_mixed": etot_mixed,
        "etot_alone": etot_alone,
        "control": control,
    }


def summarize_and_check(box_set, res, composition, dt_arr, temps, steps):
    natoms = res["natoms"]
    div = res["div_fiumd"]
    etot_m = res["etot_mixed"]
    etot_a = res["etot_alone"]
    ctl = res["control"]

    species = list(dict.fromkeys(composition))
    print(f"\n[box_set={box_set}] NVE {steps} steps: max displacement mixed vs isolated (Å) & ΔE_tot conservation")
    print(
        f"  {'species':<8} {'N':>4} {'dt(fs)':>6}  "
        f"{'max_disp(step ' + str(steps) + ')':>18} {'max_disp(ever)':>14}  "
        f"{'max|ΔE|/N':>11} {'rms(ΔE)':>10} {'|ΔE_b-a|':>10}  result"
    )

    failed = 0
    rows = []
    for k in species:
        idxs = [i for i, c in enumerate(composition) if c == k]
        disp_final = max(float(div[-1, i]) for i in idxs)
        disp_ever = max(float(div[:, i].max()) for i in idxs)
        drifts_per_bead = [float(np.abs(etot_m[:, i] - etot_m[0, i]).max()) / int(natoms[i]) for i in idxs]
        rms_drifts = [float(np.sqrt(np.mean((etot_m[:, i] - etot_m[0, i]) ** 2))) for i in idxs]
        etot_diffs = [float(np.abs(etot_m[:, i] - etot_a[:, i]).max()) for i in idxs]

        ok = disp_ever <= THRESHOLD
        failed += int(not ok)
        tag = "pass" if ok else "FAIL"
        print(
            f"  {k:<8} {int(natoms[idxs[0]]):>4} {float(dt_arr[idxs[0]]):>6.2f}  "
            f"{disp_final:>18.2e} {disp_ever:>14.2e}  "
            f"{max(drifts_per_bead):>11.5f} {max(rms_drifts):>10.4f} {max(etot_diffs):>10.2e}  {tag}"
        )

    for i, key in enumerate(composition):
        drift_vec = etot_m[:, i] - etot_m[0, i]
        max_drift = float(np.abs(drift_vec).max())
        rms_drift = float(np.sqrt(np.mean(drift_vec ** 2)))
        etot_diff = float(np.abs(etot_m[:, i] - etot_a[:, i]).max())
        disp_ever_i = float(div[:, i].max())
        rows.append(
            {
                "box_set": box_set,
                "system": i,
                "species": key,
                "natoms": int(natoms[i]),
                "dt_fs": float(dt_arr[i]),
                "init_temp_K": float(temps[i]),
                "max_disp_final_A": f"{float(div[-1, i]):.6e}",
                "max_disp_ever_A": f"{disp_ever_i:.6e}",
                "max_etot_drift_kcal_mol": f"{max_drift:.6f}",
                "max_etot_drift_per_bead": f"{max_drift / int(natoms[i]):.6f}",
                "rms_etot_drift_kcal_mol": f"{rms_drift:.6f}",
                "max_etot_diff_vs_alone_kcal_mol": f"{etot_diff:.6e}",
                "result": "pass" if disp_ever_i <= THRESHOLD else "FAIL",
            }
        )

    ctl_step1 = float(ctl["div"][1])
    ctl_last = float(ctl["div"][-1])
    ctl_ok = ctl_last > THRESHOLD
    failed += int(not ctl_ok)
    print(
        f"  MUST FAIL control: system {ctl['system']} ({ctl['species']}) dt={ctl['wrong_dt']} vs {ctl['true_dt']} fs -> "
        f"step1={ctl_step1:.2e} Å, final={ctl_last:.2e} Å  "
        f"{'FAIL as expected' if ctl_ok else 'PASSED: control not detected'}"
    )
    return failed, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--composition", default="cln:4,trp:4,villin:2,a3d:2")
    p.add_argument("--boxes", nargs="+", choices=["vacuum", "periodic", "mixed"], default=["vacuum"])
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--dts", default=DEFAULT_DT_SPEC, help="Per-species dt in fs, e.g. cln:1.0,villin:0.5")
    p.add_argument("--dt", type=float, default=1.0, help="Default dt in fs")
    p.add_argument("--temps", default=DEFAULT_TEMP_SPEC, help="Initial Maxwell-Boltzmann T (K) per species")
    p.add_argument("--temp", type=float, default=300.0, help="Default initial T (K)")
    p.add_argument("--precision", choices=list(PRECISIONS), default="float64")
    p.add_argument("--max_num_neighbors", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--datos_dir", default=str(DEFAULT_DATOS_DIR))
    p.add_argument("--outdir", default=str(DEFAULT_RESULTS_DIR / "nve"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    dtype = PRECISIONS[args.precision]
    composition = parse_composition(args.composition)
    commons = load_amaro_molecules(composition, args.datos_dir, use_minimized=True)
    dt_arr = parse_per_species(args.dts, composition, args.dt)
    temps = parse_per_species(args.temps, composition, args.temp)
    pos_list, vel_list = make_initial_state(commons, composition, temps, args.seed)

    model = load_amaro_model(
        args.datos_dir,
        device=args.device,
        derivative=False,
        dtype=dtype,
        max_num_neighbors=args.max_num_neighbors,
    )

    species = list(dict.fromkeys(composition))
    counts = {k: composition.count(k) for k in species}
    total_beads = sum(commons[k]["mol"].numAtoms for k in composition)
    print(
        f"AMARO v1 NVE test: {len(composition)} systems {counts} ({total_beads} NOH beads), "
        f"{args.steps} steps, {args.precision}, {args.device}, seed={args.seed}",
        flush=True,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    write_json(
        outdir / "config.json",
        collect_run_metadata(
            args,
            extra={
                "threshold_A": THRESHOLD,
                "position_noise_A": POSITION_NOISE,
                "periodic_boxes_A": PERIODIC_BOXES,
                "species_counts": counts,
                "total_beads": total_beads,
            },
        ),
    )

    total_failed = 0
    all_rows = []
    for box_set in args.boxes:
        print(f"\n--- Running box_set={box_set} ---", flush=True)
        res = run_box_set(
            box_set, commons, composition, pos_list, vel_list, dt_arr, temps, model, args.steps, args.device, dtype
        )
        n_fail, rows = summarize_and_check(box_set, res, composition, dt_arr, temps, args.steps)
        total_failed += n_fail
        all_rows.extend(rows)

        with open(outdir / "amaro_nve_summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
            writer.writeheader()
            writer.writerows(all_rows)

        np.savez(
            outdir / f"amaro_nve_{box_set}.npz",
            steps=np.arange(args.steps + 1),
            composition=np.array(composition),
            natoms=res["natoms"],
            dt=dt_arr,
            init_temps=temps,
            div_fiumd=res["div_fiumd"],
            epot_mixed=res["epot_mixed"],
            ekin_mixed=res["ekin_mixed"],
            etot_mixed=res["etot_mixed"],
            etot_alone=res["etot_alone"],
            control_div=res["control"]["div"],
            control_meta=json.dumps({k: v for k, v in res["control"].items() if k != "div"}),
        )

    print(f"\nSaved outputs to {outdir}")
    print(f"{total_failed} failed" if total_failed else "ALL PASSED")
    sys.exit(1 if total_failed else 0)


if __name__ == "__main__":
    main()
