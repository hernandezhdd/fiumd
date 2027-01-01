"""Per-system NVT thermostat & structural-observable validation for AMARO v1 in FiuMD.

Mirrors paper/benchmark/run_temperature_ladder.sh + fig_temperature_ladder.py (Figs. 5-6)
for NNP-only all-heavy-atom ("noh") AMARO v1 simulations (force_terms=[],
box=None, zero classical pairs), and additionally compares structural
observables (mass-weighted radius of gyration Rg and Kabsch-aligned heavy-atom
RMSD) between a heterogeneous multi-temperature batch and isolated homogeneous
FiuMD runs at the same target temperatures.

Modes:
  default        1 heterogeneous batch with 4 distinct temperatures
                 (cln:300, trp:340, bbl:380, lambda:420 K) plus 4 homogeneous
                 reference runs (one per protein at its matching temperature).
  --latin_square 4 heterogeneous batches rotating the 4 temperatures across all
                 4 proteins (full 4x4 temperature ladder, matching Fig. 5), plus
                 optional --with_homogeneous for all 16 homogeneous references.

Outputs under paper/results/v0.2/amaro/nvt/:
  config.json
  amaro_nvt_<run_name>.npz       per-run time series (temp, epot, rg, rmsd)
  amaro_nvt_summary.csv          statistical summary (block SEM, bootstrap sigma,
                                 Gamma KS p-value, Rg, RMSD, het vs hom z-scores)
"""
from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import gamma as gamma_dist, kstest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heterogeneous_ensemble import runtime_info, set_numerics
from amaro_common import (
    BOLTZMANN,
    DEFAULT_DATOS_DIR,
    DEFAULT_RESULTS_DIR,
    PRECISIONS,
    SPECIES_ORDER,
    build_amaro_fiumd,
    collect_run_metadata,
    load_amaro_model,
    load_amaro_molecules,
    parse_composition,
    parse_per_species,
    split_by_system,
    temperature_per_system,
    write_json,
)

DEFAULT_TEMP_SPEC = "cln:300,trp:340,bbl:380,lambda:420"
LATIN_SQUARE_TEMPS = [
    "cln:300,trp:340,bbl:380,lambda:420",
    "cln:340,trp:380,bbl:420,lambda:300",
    "cln:380,trp:420,bbl:300,lambda:340",
    "cln:420,trp:300,bbl:340,lambda:380",
]

N_BOOT = 2000
MIN_BLOCKS = 8

SUMMARY_COLUMNS = [
    "mode", "run_name", "species", "natoms", "n_replicas", "target_T_K",
    "prod_ps", "mean_T_K", "dT_K", "dT_sem_K", "tau_T_ps",
    "sigma_T_ratio", "sigma_T_ratio_sem", "ks_gamma_p",
    "epot_mean", "epot_sem",
    "rg_mean_A", "rg_sem_A", "rg_std_A",
    "rmsd_mean_A", "rmsd_sem_A", "rmsd_std_A",
    "z_dT_vs_hom", "z_rg_vs_hom", "z_rmsd_vs_hom",
]


def kabsch_rmsd(coords: np.ndarray, ref_centered: np.ndarray) -> float:
    """Heavy-atom Kabsch-aligned RMSD (Å) between coords (N, 3) and centered ref (N, 3)."""
    p = coords - coords.mean(axis=0, keepdims=True)
    cov = p.T @ ref_centered
    u, _, vt = np.linalg.svd(cov)
    d = np.linalg.det(vt.T @ u.T)
    rot = vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ u.T
    aligned = p @ rot.T
    diff = aligned - ref_centered
    return float(np.sqrt(np.mean(np.sum(diff ** 2, axis=-1))))


def radius_of_gyration(coords: np.ndarray, masses: np.ndarray) -> float:
    """Mass-weighted radius of gyration Rg (Å)."""
    w = masses / masses.sum()
    com = (w[:, None] * coords).sum(axis=0, keepdims=True)
    sq = np.sum((coords - com) ** 2, axis=-1)
    return float(np.sqrt(np.sum(w * sq)))


def make_initial_state(commons: dict, composition: list[str], temps: np.ndarray, seed: int):
    pos_list = []
    vel_list = []
    count = {}
    for key, temp in zip(composition, temps):
        # the state depends only on (seed, protein, T, replica), so the mixed and
        # the homogeneous runs start from the same one
        replica = count.get(key, 0)
        count[key] = replica + 1
        rng = np.random.default_rng([seed, SPECIES_ORDER.index(key), int(round(temp)), replica])
        q = commons[key]["coords"].copy()
        q = q - q.mean(axis=0, keepdims=True)
        pos_list.append(torch.from_numpy(q))

        m = commons[key]["masses"]
        sigma = np.sqrt(BOLTZMANN * float(temp) / m)[:, None]
        v = rng.normal(0.0, 1.0, q.shape) * sigma
        v = v - (v * m[:, None]).sum(axis=0, keepdims=True) / m.sum()
        vel_list.append(torch.from_numpy(v))
    return pos_list, torch.cat(vel_list, dim=0)


def block_sem(x: np.ndarray, frame_ps: float, block_ps: float) -> tuple[float, int]:
    """Flyvbjerg-Petersen block SEM across (n_frames, n_replicas)."""
    per_block = max(1, int(round(block_ps / frame_ps)))
    nblocks = x.shape[0] // per_block
    if nblocks < 1:
        return float("nan"), 0
    blocks = x[:nblocks * per_block].reshape(nblocks, per_block, -1).mean(axis=1).ravel()
    if blocks.size < 2:
        return float("nan"), int(blocks.size)
    return float(blocks.std(ddof=1) / np.sqrt(blocks.size)), int(blocks.size)


def block_mean(x: np.ndarray, frame_ps: float, plateau_ps: tuple[float, ...]) -> tuple[float, float]:
    """Mean and its error: the largest SEM over the plateau block lengths."""
    sems = []
    for block_ps in plateau_ps:
        sem, n = block_sem(x, frame_ps, block_ps)
        if n < MIN_BLOCKS:
            raise RuntimeError(f"blocks of {block_ps} ps leave {n} blocks, fewer than {MIN_BLOCKS}: "
                               "use a longer run or shorter --plateau_ps")
        sems.append(sem)
    return float(x.mean()), float(max(sems))


def tau_int(x: np.ndarray, frame_ps: float) -> float:
    """Integrated autocorrelation time (ps) averaged over replicas."""
    d = x - x.mean(axis=0, keepdims=True)
    n = d.shape[0]
    if n < 4:
        return float("nan")
    f = np.fft.rfft(d, 2 * n, axis=0)
    acf = np.fft.irfft(f * np.conj(f), axis=0)[:n].mean(axis=1)
    if acf[0] <= 0:
        return float("nan")
    acf = acf / acf[0]
    neg = np.flatnonzero(acf < 0)
    cut = int(neg[0]) if len(neg) else n
    return float(frame_ps * (0.5 + acf[1:cut].sum()))


def replica_mean_sem(x: np.ndarray) -> tuple[float, float]:
    """Mean and across-replica SEM for x of shape (n_frames, n_replicas)."""
    rep_m = x.mean(axis=0)
    if rep_m.size < 2:
        return float(rep_m.mean()), float("nan")
    return float(rep_m.mean()), float(rep_m.std(ddof=1) / np.sqrt(rep_m.size))


def run_nvt_trajectory(
    run_name: str,
    mode: str,
    commons: dict,
    composition: list[str],
    temps: np.ndarray,
    model,
    device: torch.device,
    dtype: torch.dtype,
    dt_fs: float,
    gamma: float,
    steps: int,
    save_every: int,
    seed: int,
    state_seed: int,
    outdir: Path,
    resume: bool,
) -> Path:
    out_npz = outdir / f"amaro_nvt_{run_name}.npz"
    if resume and out_npz.exists():
        print(f"  [resume] already complete: {out_npz.name}", flush=True)
        return out_npz

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    pos_list, vel_flat = make_initial_state(commons, composition, temps, state_seed)
    eng = build_amaro_fiumd(
        commons,
        composition,
        pos_list,
        model,
        device=device,
        dtype=dtype,
        boxes=None,
        vel_flat=vel_flat,
        dt=dt_fs,
        gamma=gamma,
        temps=temps,
    )
    ens = eng["ensemble"]
    step_fn = eng["step"]
    natoms = eng["natoms_per_system"]
    nsys = len(composition)

    refs_centered = {
        k: commons[k]["coords"] - commons[k]["coords"].mean(axis=0, keepdims=True)
        for k in dict.fromkeys(composition)
    }

    n_frames = steps // save_every + 1
    saved_steps = np.empty(n_frames, dtype=np.int64)
    temp_hist = np.empty((n_frames, nsys), dtype=np.float64)
    epot_hist = np.empty((n_frames, nsys), dtype=np.float64)
    rg_hist = np.empty((n_frames, nsys), dtype=np.float64)
    rmsd_hist = np.empty((n_frames, nsys), dtype=np.float64)

    masses_cpu = ens.masses.detach().cpu()

    def record(frame_idx: int, step_num: int, ens):
        saved_steps[frame_idx] = step_num
        vel_cpu = ens.velocities.detach().cpu()
        pos_cpu = ens.positions.detach().cpu().double()
        temp_hist[frame_idx] = temperature_per_system(masses_cpu, vel_cpu, natoms)
        epot_hist[frame_idx] = ens.energy.detach().reshape(-1).cpu().double().numpy()
        pos_splits = split_by_system(pos_cpu, natoms)
        for sys_i, (key, p_t) in enumerate(zip(composition, pos_splits)):
            p_np = p_t.numpy()
            rg_hist[frame_idx, sys_i] = radius_of_gyration(p_np, commons[key]["masses"])
            rmsd_hist[frame_idx, sys_i] = kabsch_rmsd(p_np, refs_centered[key])

    t0 = time.perf_counter()
    record(0, 0, ens)
    frame_i = 1
    report_every = max(save_every, (steps // 5 // save_every) * save_every) if steps >= 5 * save_every else steps
    for s in range(1, steps + 1):
        step_fn()
        if s % save_every == 0:
            record(frame_i, s, ens)
            frame_i += 1
        if report_every > 0 and s % report_every == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            ms_step = elapsed * 1000.0 / s
            print(f"    {run_name:<18} step {s:6d}/{steps} ({ms_step:.2f} ms/step, {elapsed:.1f}s)", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_s = time.perf_counter() - t0
    assert np.all(np.isfinite(temp_hist)) and np.all(np.isfinite(epot_hist)) and np.all(np.isfinite(rg_hist))

    np.savez(
        out_npz,
        mode=mode,
        run_name=run_name,
        composition=np.array(composition),
        natoms=natoms,
        target_temps=temps,
        dt_fs=dt_fs,
        gamma=gamma,
        steps=saved_steps,
        time_ps=saved_steps * dt_fs / 1000.0,
        temp=temp_hist,
        epot=epot_hist,
        rg=rg_hist,
        rmsd=rmsd_hist,
        wall_seconds=total_s,
    )
    del eng, ens, step_fn
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_npz


def analyze_runs(run_files: list[Path], discard_ps: float, plateau_ps: tuple[float, ...], seed: int) -> list[dict]:
    rng = np.random.default_rng(seed + 12345)
    raw_stats = []

    for path in run_files:
        d = np.load(path, allow_pickle=False)
        mode = str(d["mode"])
        run_name = str(d["run_name"])
        comp = d["composition"].tolist()
        natoms = d["natoms"]
        t_targets = d["target_temps"]
        time_ps = d["time_ps"]
        keep = time_ps >= discard_ps - 1e-12
        if keep.sum() < 4:
            raise RuntimeError(f"{path.name}: --discard_ps {discard_ps} leaves only {keep.sum()} frames")

        t_prod = time_ps[keep]
        frame_ps = float(t_prod[1] - t_prod[0])
        prod_ps = float(t_prod[-1] - t_prod[0])

        # Group systems by (species, target_T)
        groups: dict[tuple[str, float], list[int]] = {}
        for idx, (sp, t0) in enumerate(zip(comp, t_targets)):
            groups.setdefault((sp, float(t0)), []).append(idx)

        for (sp, t0), idxs in groups.items():
            n = int(natoms[idxs[0]])
            temp = d["temp"][keep][:, idxs]
            epot = d["epot"][keep][:, idxs]
            rg = d["rg"][keep][:, idxs]
            rmsd_arr = d["rmsd"][keep][:, idxs]

            mean_t, sem_t = block_mean(temp, frame_ps, plateau_ps)
            tau_t = tau_int(temp, frame_ps)
            sigma_can = t0 * np.sqrt(2.0 / (3.0 * n))
            nrep = temp.shape[1]
            boot_stds = [temp[:, rng.integers(0, nrep, nrep)].std() for _ in range(N_BOOT)]
            sigma_ratio = float(temp.std() / sigma_can)
            sigma_ratio_sem = float(np.std(boot_stds) / sigma_can)

            # Subsample by >= max(2 * tau_T, 1.0 ps) for independent Gamma KS test
            ks_step = max(1, int(round(max(2.0 * (tau_t if np.isfinite(tau_t) else 0.5), 1.0) / frame_ps)))
            canonical = gamma_dist(a=1.5 * n, scale=2.0 * t0 / (3.0 * n))
            ks_p = float(kstest(temp[::ks_step].ravel(), canonical.cdf).pvalue)

            ep_m, ep_s = replica_mean_sem(epot)
            rg_m, rg_s = replica_mean_sem(rg)
            rmsd_m, rmsd_s = replica_mean_sem(rmsd_arr)

            raw_stats.append(
                {
                    "mode": mode,
                    "run_name": run_name,
                    "species": sp,
                    "natoms": n,
                    "n_replicas": nrep,
                    "target_T_K": t0,
                    "prod_ps": prod_ps,
                    "mean_T_K": mean_t,
                    "dT_K": mean_t - t0,
                    "dT_sem_K": sem_t,
                    "tau_T_ps": tau_t,
                    "sigma_T_ratio": sigma_ratio,
                    "sigma_T_ratio_sem": sigma_ratio_sem,
                    "ks_gamma_p": ks_p,
                    "epot_mean": ep_m,
                    "epot_sem": ep_s,
                    "rg_mean_A": rg_m,
                    "rg_sem_A": rg_s,
                    "rg_std_A": float(rg.std()),
                    "rmsd_mean_A": rmsd_m,
                    "rmsd_sem_A": rmsd_s,
                    "rmsd_std_A": float(rmsd_arr.std()),
                }
            )

    # Index homogeneous references by (species, target_T_K) for z-score comparison
    hom_lookup = {(r["species"], r["target_T_K"]): r for r in raw_stats if r["mode"] == "hom"}

    def z_diff(m1, s1, m2, s2):
        comb = np.sqrt(s1 ** 2 + s2 ** 2)
        if not np.isfinite(comb) or comb <= 0:
            return float("nan")
        return float((m1 - m2) / comb)

    for r in raw_stats:
        ref = hom_lookup.get((r["species"], r["target_T_K"])) if r["mode"] == "het" else None
        if ref is not None:
            r["z_dT_vs_hom"] = z_diff(r["mean_T_K"], r["dT_sem_K"], ref["mean_T_K"], ref["dT_sem_K"])
            r["z_rg_vs_hom"] = z_diff(r["rg_mean_A"], r["rg_sem_A"], ref["rg_mean_A"], ref["rg_sem_A"])
            r["z_rmsd_vs_hom"] = z_diff(r["rmsd_mean_A"], r["rmsd_sem_A"], ref["rmsd_mean_A"], ref["rmsd_sem_A"])
        else:
            r["z_dT_vs_hom"] = float("nan")
            r["z_rg_vs_hom"] = float("nan")
            r["z_rmsd_vs_hom"] = float("nan")

    return raw_stats


def print_summary(stats: list[dict]):
    print("\n=== AMARO v1 NVT Kinetic Temperature & Structural Equivalence Summary ===")
    print(
        f"{'mode':<4} {'sp':<6} {'T0':>4} {'rep':>3} | "
        f"{'<T>-T0 (K)':>14} {'sig/sig_c':>13} {'KS_p':>6} | "
        f"{'Rg (A)':>13} {'RMSD (A)':>13} | {'z_T':>5} {'z_Rg':>5} {'z_RMS':>5}"
    )
    for r in stats:
        dt_str = f"{r['dT_K']:+5.2f}±{r['dT_sem_K']:.2f}"
        sig_str = f"{r['sigma_T_ratio']:.3f}±{r['sigma_T_ratio_sem']:.3f}"
        rg_str = f"{r['rg_mean_A']:.3f}±{r['rg_sem_A']:.3f}"
        rmsd_str = f"{r['rmsd_mean_A']:.3f}±{r['rmsd_sem_A']:.3f}"
        zt = f"{r['z_dT_vs_hom']:+5.2f}" if np.isfinite(r["z_dT_vs_hom"]) else "    -"
        zrg = f"{r['z_rg_vs_hom']:+5.2f}" if np.isfinite(r["z_rg_vs_hom"]) else "    -"
        zrm = f"{r['z_rmsd_vs_hom']:+5.2f}" if np.isfinite(r["z_rmsd_vs_hom"]) else "    -"
        print(
            f"{r['mode']:<4} {r['species']:<6} {r['target_T_K']:>4.0f} {r['n_replicas']:>3d} | "
            f"{dt_str:>14} {sig_str:>13} {r['ks_gamma_p']:>6.3f} | "
            f"{rg_str:>13} {rmsd_str:>13} | {zt:>5} {zrg:>5} {zrm:>5}"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--composition", default="cln:8,trp:8,bbl:8,lambda:8")
    p.add_argument("--temps", default=DEFAULT_TEMP_SPEC, help="Target temperatures (K) per species")
    p.add_argument("--latin_square", action="store_true", help="Run all 4 rotated temperature assignments (4x4 ladder)")
    p.add_argument("--skip_homogeneous", action="store_true", help="Skip isolated homogeneous reference runs")
    p.add_argument("--steps", type=int, default=100000, help="MD steps per run (100000 = 200 ps at dt=2 fs)")
    p.add_argument("--dt", type=float, default=2.0, help="Timestep (fs)")
    p.add_argument("--gamma", type=float, default=1.0, help="Langevin friction (ps^-1)")
    p.add_argument("--save_every", type=int, default=50, help="Record observables every N steps")
    p.add_argument("--discard_ps", type=float, default=50.0, help="Equilibration time (ps) discarded in analysis")
    p.add_argument("--plateau_ps", type=float, nargs="+", default=[5.0, 10.0, 15.0], help="Block lengths (ps) for SEM")
    p.add_argument("--precision", choices=list(PRECISIONS), default="float32")
    p.add_argument("--max_num_neighbors", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="Skip runs whose .npz already exists")
    p.add_argument("--datos_dir", default=str(DEFAULT_DATOS_DIR))
    p.add_argument("--outdir", default=str(DEFAULT_RESULTS_DIR / "nvt"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    set_numerics()
    device = torch.device(args.device)
    dtype = PRECISIONS[args.precision]
    composition = parse_composition(args.composition)
    commons = load_amaro_molecules(composition, args.datos_dir, use_minimized=True)
    model = load_amaro_model(
        args.datos_dir,
        device=device,
        derivative=False,
        dtype=dtype,
        max_num_neighbors=args.max_num_neighbors,
    )

    species = list(dict.fromkeys(composition))
    counts = {k: composition.count(k) for k in species}
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    write_json(
        outdir / "config.json",
        collect_run_metadata(
            args,
            extra={
                "species_counts": counts,
                "total_beads": sum(int(commons[k]["mol"].numAtoms) for k in composition),
                "numerics": runtime_info(),
            },
        ),
    )

    temp_specs = LATIN_SQUARE_TEMPS if args.latin_square else [args.temps]
    run_files: list[Path] = []
    needed_hom: list[tuple[str, float]] = []

    print(
        f"AMARO v1 NVT validation: {counts}, steps={args.steps} ({args.steps * args.dt / 1000.0:.1f} ps), "
        f"dt={args.dt} fs, gamma={args.gamma} ps^-1, {args.precision}, {device}",
        flush=True,
    )

    for run_idx, t_spec in enumerate(temp_specs, start=1):
        temps = parse_per_species(t_spec, composition, 300.0)
        run_name = f"het_{run_idx}" if args.latin_square else "het"
        print(f"\n--- Heterogeneous run {run_name} ({t_spec}) ---", flush=True)
        npz = run_nvt_trajectory(
            run_name=run_name,
            mode="het",
            commons=commons,
            composition=composition,
            temps=temps,
            model=model,
            device=device,
            dtype=dtype,
            dt_fs=args.dt,
            gamma=args.gamma,
            steps=args.steps,
            save_every=args.save_every,
            seed=args.seed + run_idx * 100,
            state_seed=args.seed,
            outdir=outdir,
            resume=args.resume,
        )
        run_files.append(npz)
        for sp in species:
            t_sp = float(temps[composition.index(sp)])
            if (sp, t_sp) not in needed_hom:
                needed_hom.append((sp, t_sp))

    if not args.skip_homogeneous:
        for h_idx, (sp, t_sp) in enumerate(needed_hom, start=1):
            comp_h = [sp] * counts[sp]
            temps_h = np.full(len(comp_h), t_sp, dtype=np.float64)
            run_name = f"hom_{sp}_T{int(round(t_sp))}"
            print(f"\n--- Homogeneous reference {run_name} ({len(comp_h)} replicas @ {t_sp:.0f} K) ---", flush=True)
            npz = run_nvt_trajectory(
                run_name=run_name,
                mode="hom",
                commons=commons,
                composition=comp_h,
                temps=temps_h,
                model=model,
                device=device,
                dtype=dtype,
                dt_fs=args.dt,
                gamma=args.gamma,
                steps=args.steps,
                save_every=args.save_every,
                seed=args.seed + 10000 + h_idx * 100,
                state_seed=args.seed,
                outdir=outdir,
                resume=args.resume,
            )
            run_files.append(npz)

    stats = analyze_runs(run_files, discard_ps=args.discard_ps, plateau_ps=tuple(args.plateau_ps), seed=args.seed)
    print_summary(stats)

    csv_path = outdir / "amaro_nvt_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for r in stats:
            writer.writerow({k: (f"{r[k]:.6g}" if isinstance(r[k], float) else r[k]) for k in SUMMARY_COLUMNS})
    print(f"\nSaved summary to {csv_path}")


if __name__ == "__main__":
    main()
