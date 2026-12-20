"""GPU wall-time, speedup, VRAM, and cuda.Event breakdown for AMARO v1 in FiuMD.

Mirrors paper/benchmark/bench_heterogeneous_ensemble.py (Fig. 7) for NNP-only
all-heavy-atom ("noh") AMARO v1 TensorNet simulations (force_terms=[], box=None,
zero classical pairs), and adds a separate torch.cuda.Event profiling pass
splitting each MD step into NNP forward+backward, Velocity Verlet updates, and
Langevin thermostat updates.

For M systems (k = M/4 replicas per species: cln, trp, villin, a3d):
  het        one heterogeneous FiuMD ensemble with cln:k,trp:k,villin:k,a3d:k
  fiumd_seq  four sequential homogeneous FiuMD ensembles of k replicas each
             (wall times summed, peak VRAM = max of the four)
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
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
    temperature_per_system,
    write_json,
)

MODES = ["het", "fiumd_seq"]
DT = 1.0      # fs
GAMMA = 1.0   # ps^-1
TEMP = 300.0  # K
POSITION_NOISE = 0.05  # Å


class OutOfMemory(Exception):
    pass


def make_het_state(commons: dict, k: int, seed: int):
    """Build identical starting conformations and velocities for k replicas per species."""
    rng = np.random.default_rng(seed)
    composition = parse_composition(",".join(f"{key}:{k}" for key in SPECIES_ORDER))
    pos_by_species: dict[str, list[torch.Tensor]] = {key: [] for key in SPECIES_ORDER}
    vel_by_species: dict[str, list[torch.Tensor]] = {key: [] for key in SPECIES_ORDER}

    for key in SPECIES_ORDER:
        base_q = commons[key]["coords"]
        m = commons[key]["masses"]
        sigma = np.sqrt(BOLTZMANN * TEMP / m)[:, None]
        for _ in range(k):
            q = base_q + rng.normal(0.0, POSITION_NOISE, base_q.shape)
            q = q - q.mean(axis=0, keepdims=True)
            v = rng.normal(0.0, 1.0, base_q.shape) * sigma
            v = v - (v * m[:, None]).sum(axis=0, keepdims=True) / m.sum()
            pos_by_species[key].append(torch.from_numpy(q))
            vel_by_species[key].append(torch.from_numpy(v))

    pos_all = [p for key in SPECIES_ORDER for p in pos_by_species[key]]
    vel_all = torch.cat([v for key in SPECIES_ORDER for v in vel_by_species[key]], dim=0)
    return {
        "composition": composition,
        "pos_all": pos_all,
        "vel_all": vel_all,
        "pos_by_species": pos_by_species,
        "vel_by_species": vel_by_species,
    }


def time_steps_clean(step_fn, nsteps: int, n_repeats: int, warmup: int, device: torch.device):
    """Zero-overhead synchronized wall-clock timing + peak VRAM."""
    for _ in range(warmup):
        step_fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    per_repeat_ms = []
    for _ in range(n_repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(nsteps):
            step_fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        per_repeat_ms.append((time.perf_counter() - t0) * 1000.0 / nsteps)

    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        if device.type == "cuda"
        else float("nan")
    )
    return np.array(per_repeat_ms, dtype=np.float64), float(peak_mem_mb)


def profile_step_breakdown(eng: dict, nsteps: int, device: torch.device) -> dict[str, float]:
    """Measure per-step NNP vs. Verlet vs. Langevin times via torch.cuda.Event (or perf_counter on CPU)."""
    if nsteps <= 0:
        return {"nnp_ms": float("nan"), "verlet_ms": float("nan"), "thermo_ms": float("nan")}

    ens = eng["ensemble"]
    verlet = eng["integrator"]
    thermo = eng["thermostat"]
    orig_compute_forces = ens.compute_forces

    if device.type == "cuda":
        ev_v0 = [torch.cuda.Event(enable_timing=True) for _ in range(nsteps)]
        ev_v1 = [torch.cuda.Event(enable_timing=True) for _ in range(nsteps)]
        ev_n0 = [torch.cuda.Event(enable_timing=True) for _ in range(nsteps)]
        ev_n1 = [torch.cuda.Event(enable_timing=True) for _ in range(nsteps)]
        ev_t0 = [torch.cuda.Event(enable_timing=True) for _ in range(nsteps)]
        ev_t1 = [torch.cuda.Event(enable_timing=True) for _ in range(nsteps)]

        step_idx = [0]

        def hooked_compute_forces(inplace=True):
            i = step_idx[0]
            ev_n0[i].record()
            out = orig_compute_forces(inplace=inplace)
            ev_n1[i].record()
            return out

        ens.compute_forces = hooked_compute_forces
        try:
            torch.cuda.synchronize(device)
            for i in range(nsteps):
                step_idx[0] = i
                ev_v0[i].record()
                verlet()
                ev_v1[i].record()
                if thermo is not None:
                    ev_t0[i].record()
                    thermo()
                    ev_t1[i].record()
            torch.cuda.synchronize(device)
        finally:
            ens.compute_forces = orig_compute_forces

        nnp_times = [ev_n0[i].elapsed_time(ev_n1[i]) for i in range(nsteps)]
        verlet_total = [ev_v0[i].elapsed_time(ev_v1[i]) for i in range(nsteps)]
        verlet_only = [vt - nt for vt, nt in zip(verlet_total, nnp_times)]
        thermo_times = [ev_t0[i].elapsed_time(ev_t1[i]) for i in range(nsteps)] if thermo is not None else [0.0]
        return {
            "nnp_ms": float(np.median(nnp_times)),
            "verlet_ms": float(np.median(verlet_only)),
            "thermo_ms": float(np.median(thermo_times)),
        }

    # CPU fallback
    nnp_times, verlet_only, thermo_times = [], [], []
    cur_nnp = [0.0]

    def hooked_cpu(inplace=True):
        t0 = time.perf_counter()
        out = orig_compute_forces(inplace=inplace)
        cur_nnp[0] = (time.perf_counter() - t0) * 1000.0
        return out

    ens.compute_forces = hooked_cpu
    try:
        for _ in range(nsteps):
            t0 = time.perf_counter()
            verlet()
            v_tot = (time.perf_counter() - t0) * 1000.0
            nnp_times.append(cur_nnp[0])
            verlet_only.append(v_tot - cur_nnp[0])
            if thermo is not None:
                t1 = time.perf_counter()
                thermo()
                thermo_times.append((time.perf_counter() - t1) * 1000.0)
            else:
                thermo_times.append(0.0)
    finally:
        ens.compute_forces = orig_compute_forces
    return {
        "nnp_ms": float(np.median(nnp_times)),
        "verlet_ms": float(np.median(verlet_only)),
        "thermo_ms": float(np.median(thermo_times)),
    }


def run_timed_engine(
    commons, composition, pos_list, vel_flat, model, device: torch.device, dtype, timing: dict, profile_steps: int
):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    try:
        eng = build_amaro_fiumd(
            commons,
            composition,
            pos_list,
            model,
            device=device,
            dtype=dtype,
            boxes=None,
            vel_flat=vel_flat,
            dt=DT,
            gamma=GAMMA,
            temps=TEMP,
        )
        ms, peak_mem_mb = time_steps_clean(
            eng["step"],
            nsteps=timing["nsteps"],
            n_repeats=timing["n_repeats"],
            warmup=timing["warmup"],
            device=device,
        )
        breakdown = profile_step_breakdown(eng, profile_steps, device)
        total_beads = int(eng["natoms_per_system"].sum())
        del eng
        return ms, peak_mem_mb, breakdown, total_beads
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"    [OOM] {e}", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            raise OutOfMemory(str(e)) from e
        raise


def make_row(M, k, total_beads, mode, species, ms, mem_mb, breakdown):
    ms_med = float(np.median(ms))
    # DT is in fs; 1 day = 86400 s = 8.64e7 ms -> ns/day per system = (DT * 1e-6 ns/step) * (8.64e7 ms/day / ms_med)
    ns_per_day = (DT * 86.4) / ms_med if ms_med > 0 else float("nan")
    n_sys_in_row = M if species == "total" else k
    return {
        "M": M,
        "k": k,
        "total_beads": total_beads,
        "mode": mode,
        "species": species,
        "ms_median": ms_med,
        "ms_min": float(ms.min()),
        "ms_max": float(ms.max()),
        "peak_mem_mb": float(mem_mb),
        "ns_per_day_per_sys": ns_per_day,
        "agg_ns_per_day": ns_per_day * n_sys_in_row,
        "nnp_ms": breakdown["nnp_ms"],
        "verlet_ms": breakdown["verlet_ms"],
        "thermo_ms": breakdown["thermo_ms"],
    }


def make_nan_row(M, k, total_beads, mode):
    return {
        "M": M,
        "k": k,
        "total_beads": total_beads,
        "mode": mode,
        "species": "total",
        "ms_median": np.nan,
        "ms_min": np.nan,
        "ms_max": np.nan,
        "peak_mem_mb": np.nan,
        "ns_per_day_per_sys": np.nan,
        "agg_ns_per_day": np.nan,
        "nnp_ms": np.nan,
        "verlet_ms": np.nan,
        "thermo_ms": np.nan,
    }


def measure_mode(mode, M, commons, model, device, dtype, seed, timing, profile_steps):
    k = M // 4
    state = make_het_state(commons, k, seed)

    if mode == "het":
        ms, mem, brk, nbeads = run_timed_engine(
            commons, state["composition"], state["pos_all"], state["vel_all"], model, device, dtype, timing, profile_steps
        )
        return [make_row(M, k, nbeads, mode, "total", ms, mem, brk)]

    rows = []
    for key in SPECIES_ORDER:
        comp_s = [key] * k
        pos_s = state["pos_by_species"][key]
        vel_s = torch.cat(state["vel_by_species"][key], dim=0)
        ms, mem, brk, nbeads = run_timed_engine(
            commons, comp_s, pos_s, vel_s, model, device, dtype, timing, profile_steps
        )
        rows.append(make_row(M, k, nbeads, mode, key, ms, mem, brk))

    # Sequential total: times sum across the 4 species; peak VRAM is the largest of the 4
    tot_med = sum(r["ms_median"] for r in rows)
    ns_per_day = (DT * 86.4) / tot_med if tot_med > 0 else float("nan")
    rows.append(
        {
            "M": M,
            "k": k,
            "total_beads": sum(r["total_beads"] for r in rows),
            "mode": mode,
            "species": "total",
            "ms_median": tot_med,
            "ms_min": sum(r["ms_min"] for r in rows),
            "ms_max": sum(r["ms_max"] for r in rows),
            "peak_mem_mb": max(r["peak_mem_mb"] for r in rows),
            "ns_per_day_per_sys": ns_per_day,
            "agg_ns_per_day": ns_per_day * M,
            "nnp_ms": sum(r["nnp_ms"] for r in rows),
            "verlet_ms": sum(r["verlet_ms"] for r in rows),
            "thermo_ms": sum(r["thermo_ms"] for r in rows),
        }
    )
    return rows


def run_check(commons, model, device, dtype, seed, nsteps=10):
    state = make_het_state(commons, 1, seed)
    cases = [("het", state["composition"], state["pos_all"], state["vel_all"])]
    for key in SPECIES_ORDER:
        cases.append((f"fiumd_seq {key}", [key], state["pos_by_species"][key], state["vel_by_species"][key][0]))
    for name, comp, pos_l, vel_f in cases:
        eng = build_amaro_fiumd(commons, comp, pos_l, model, device, dtype, boxes=None, vel_flat=vel_f, dt=DT, gamma=GAMMA, temps=TEMP)
        for _ in range(nsteps):
            eng["step"]()
        ens = eng["ensemble"]
        t_kin = temperature_per_system(ens.masses.detach().cpu(), ens.velocities.detach().cpu(), eng["natoms_per_system"])
        finite = bool(torch.isfinite(ens.positions).all() and torch.isfinite(ens.forces).all())
        print(f"  {name:<18} N={int(eng['natoms_per_system'].sum()):4d}  n_pairs={ens.n_pairs}  finite={finite}  T={np.round(t_kin, 1)} K")
        assert finite


def print_summary(df: pd.DataFrame):
    tot = df[df["species"] == "total"].copy()
    het = tot[tot["mode"] == "het"].set_index("M")
    seq = tot[tot["mode"] == "fiumd_seq"].set_index("M")
    t_single_4 = float(seq.loc[4, "ms_median"]) if 4 in seq.index else float("nan")

    print("\n=== AMARO v1 GPU Timing Summary ===")
    print(
        f"{'M':>4} {'beads':>7} | {'het (ms)':>9} {'seq (ms)':>9} {'seq/het':>8} {'1x/het':>8} | "
        f"{'NNP%':>6} {'Verlet':>7} {'Thermo':>7} | {'het VRAM':>9} {'agg ns/d':>9}"
    )
    for M in het.index:
        h = het.loc[M]
        s = seq.loc[M] if M in seq.index else None
        h_ms = float(h["ms_median"])
        s_ms = float(s["ms_median"]) if s is not None else float("nan")
        sp_seq = s_ms / h_ms if np.isfinite(s_ms) and np.isfinite(h_ms) else float("nan")
        k = int(h["k"])
        sp_1x = (k * t_single_4) / h_ms if np.isfinite(t_single_4) and np.isfinite(h_ms) else float("nan")
        nnp_pct = 100.0 * float(h["nnp_ms"]) / h_ms if np.isfinite(h_ms) and np.isfinite(h["nnp_ms"]) else float("nan")
        print(
            f"{M:>4d} {int(h['total_beads']):>7d} | {h_ms:>9.2f} {s_ms:>9.2f} {sp_seq:>7.2f}x {sp_1x:>7.2f}x | "
            f"{nnp_pct:>5.1f}% {float(h['verlet_ms']):>6.2f}m {float(h['thermo_ms']):>6.2f}m | "
            f"{float(h['peak_mem_mb']):>7.1f}MB {float(h['agg_ns_per_day']):>9.1f}"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--M", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128, 256])
    p.add_argument("--nsteps", type=int, default=100)
    p.add_argument("--n_repeats", type=int, default=5)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--profile_steps", type=int, default=50, help="Steps for torch.cuda.Event step breakdown (0 disables)")
    p.add_argument("--precision", choices=list(PRECISIONS), default="float32")
    p.add_argument("--max_num_neighbors", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--datos_dir", default=str(DEFAULT_DATOS_DIR))
    p.add_argument("--outdir", default=str(DEFAULT_RESULTS_DIR / "timing"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--check", action="store_true", help="M=4, 10 steps per mode sanity check and exit")
    args = p.parse_args()

    if any(m % 4 != 0 or m <= 0 for m in args.M):
        sys.exit(f"--M values must be positive multiples of 4, got {args.M}")

    device = torch.device(args.device)
    dtype = PRECISIONS[args.precision]
    commons = load_amaro_molecules(SPECIES_ORDER, args.datos_dir, use_minimized=True)
    model = load_amaro_model(
        args.datos_dir,
        device=device,
        derivative=False,
        dtype=dtype,
        max_num_neighbors=args.max_num_neighbors,
    )

    if args.check:
        print(f"AMARO v1 timing smoke check ({args.precision}, {device}):")
        run_check(commons, model, device, dtype, args.seed)
        return

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    write_json(
        outdir / "config.json",
        collect_run_metadata(
            args,
            extra={
                "species": SPECIES_ORDER,
                "beads_per_species": {k: int(commons[k]["mol"].numAtoms) for k in SPECIES_ORDER},
                "dt_fs": DT,
                "gamma_ps_inv": GAMMA,
                "temp_K": TEMP,
                "position_noise_A": POSITION_NOISE,
            },
        ),
    )

    beads_per_quartet = sum(int(commons[k]["mol"].numAtoms) for k in SPECIES_ORDER)
    timing = {"nsteps": args.nsteps, "n_repeats": args.n_repeats, "warmup": args.warmup}
    rows = []
    dead: set[str] = set()

    for idx, M in enumerate(args.M):
        order = MODES[idx % len(MODES):] + MODES[:idx % len(MODES)]
        k = M // 4
        nbeads = k * beads_per_quartet
        print(f"M = {M:3d} (k={k:2d}/species, {nbeads:5d} beads): order={order}", flush=True)

        for mode in order:
            if mode in dead:
                rows.append(make_nan_row(M, k, nbeads, mode))
                continue
            try:
                new_rows = measure_mode(mode, M, commons, model, device, dtype, args.seed, timing, args.profile_steps)
                rows.extend(new_rows)
                tot = new_rows[-1]
                print(
                    f"  {mode:<10} {tot['ms_median']:8.2f} ms/step  "
                    f"(NNP={tot['nnp_ms']:.2f}, Verlet={tot['verlet_ms']:.2f}, Thermo={tot['thermo_ms']:.2f})  "
                    f"VRAM={tot['peak_mem_mb']:.1f} MiB",
                    flush=True,
                )
            except OutOfMemory:
                print(f"  {mode:<10} OOM (skipping larger M for this mode)", flush=True)
                dead.add(mode)
                rows.append(make_nan_row(M, k, nbeads, mode))

            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        pd.DataFrame(rows).to_csv(outdir / "amaro_b1.csv", index=False)

    df = pd.DataFrame(rows)
    print_summary(df)
    print(f"\nSaved outputs to {outdir}")


if __name__ == "__main__":
    main()
