"""Publication figures and LaTeX tables for the AMARO v1 (TensorNet) suite.

Matches the visual style of paper/benchmark/fig_batch_agreement.py, fig_temperature_ladder.py,
and fig_batch_timing.py (170 mm double-column width, 300 DPI PDF + PNG, identical
typography, grid/spine colors, and species/mode palette).

Reads outputs under paper/results/v0.2/amaro/{independence,nve,timing,nvt} (and
paper/datos/amaro/manifest.json) and writes figures + amaro_tables.tex under
paper/results/v0.2/amaro/figures/. Missing subfolders are skipped cleanly.

Generated figures:
  amaro_independence                2x2 fp64 & fp32 force/energy equivalence
  amaro_independence_scatter_fp64   per-system dot plot (Fig. 3 style, vacuum fp64)
  amaro_nve                         1x2 NVE trajectory divergence & ΔE_tot/N conservation
  amaro_timing                      2x2 step time, speedup, peak VRAM & cuda.Event breakdown
  amaro_timing_step_time                standalone step-time panel (Fig. 7a style)
  amaro_timing_speedup                  standalone speedup panel (Fig. 7b style)
  amaro_nvt_distribution            2x2 T/T_target vs analytical canonical Gamma(3N/2)
  amaro_nvt_observables             2x2 <T>-T0, sigma_T/sigma_can, Rg, and RMSD (het vs hom)
  amaro_tables.tex                  booktabs LaTeX tables for all completed runs
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import gamma as gamma_dist

logging.getLogger("fontTools").setLevel(logging.WARNING)

PAPER_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATOS_DIR = PAPER_DIR / "datos" / "amaro"
DEFAULT_RESULTS_DIR = PAPER_DIR / "results" / "v0.2" / "amaro"
SPECIES_ORDER = ("cln", "trp", "bbl", "lambda")

# Exact style constants from fig_batch_agreement.py / fig_temperature_ladder.py / fig_batch_timing.py
SPECIES = {
    "cln":    ("Chignolin",  "#2a78d6", "o", 93),
    "trp":    ("Trp-cage",   "#eb6834", "s", 148),
    "bbl":    ("BBL",        "#1baf7a", "^", 352),
    "lambda": (r"$\lambda$-repressor", "#eda100", "D", 614),
}

MODES = {
    "het":        ("FiuMD, one heterogeneous batch", "#2a78d6", "o"),
    "fiumd_seq":  ("FiuMD, four sequential batches", "#1baf7a", "s"),
    "single_seq": (r"Sequential isolated ($B=1$)",   "#eb6834", "^"),
}

NVT_MODES = {
    "het": ("Heterogeneous batch", "#2a78d6", "-",  "o"),
    "hom": ("Homogeneous isolated", "#1baf7a", "--", "s"),
}

BOX_STYLE = {
    "vacuum":   ("#2a78d6", "o", r"non-periodic ($\mathrm{box}=\mathrm{None}$)"),
    "mixed":    ("#eb6834", "s", "mixed vacuum + periodic"),
    "periodic": ("#1baf7a", "^", "periodic"),
}

TEXT = "#52514e"
GRID = "#b8b8b3"
MM = 1.0 / 25.4
WIDTH = 170 * MM
DPI = 300
EPS64 = float(np.finfo(np.float64).eps)
EPS32 = float(np.finfo(np.float32).eps)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.frameon": False,
    "mathtext.default": "regular",
    "pdf.fonttype": 42,
    "figure.dpi": 150,
})


def axes_style(ax):
    ax.grid(alpha=0.3, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(0.8)
    ax.tick_params(colors=TEXT)


def save(fig, outdir: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{name}.{ext}", dpi=DPI)
    plt.close(fig)
    print(f"  wrote {outdir / (name + '.png')}")


def decades(ax, lo: float, hi: float, zero: float | None = None):
    e_lo = int(np.floor(np.log10(lo)))
    e_hi = int(np.ceil(np.log10(hi)))
    step = max(1, int(np.ceil((e_hi - e_lo) / 6)))
    exps = list(range(e_hi, e_lo - 1, -step))
    ticks = [10.0 ** e for e in exps]
    labels = [f"$10^{{{e}}}$" for e in exps]
    if zero is not None:
        ticks.append(zero)
        labels.append("0")
    ax.set_yticks(ticks, labels)
    ax.set_yticks([], minor=True)


def short_comp_label(name: str) -> str:
    if name.startswith("repeat"):
        return "Repeated\neval."
    if "isolated FiuMD" in name:
        return "Isolated\nFiuMD"
    if "standalone TorchMD-Net" in name:
        return "Standalone\nTMD-Net"
    if name.startswith("permuted"):
        return "Permuted\norder"
    if name.startswith("others"):
        return "Perturbed\nsystem"
    if name.startswith("MUST FAIL"):
        return "Negative\ncontrol"
    return name


# ---------------------------------------------------------------------------
# 1. Force & energy independence figures
# ---------------------------------------------------------------------------

def plot_independence(ind_dir: Path, outdir: Path):
    cfg_path = ind_dir / "config.json"
    if not cfg_path.exists():
        return
    cfg = json.loads(cfg_path.read_text())
    targets = cfg.get("targets", {"float64": {"forces": 1e-13, "energy": 1e-13},
                                  "float32": {"forces": 1e-5, "energy": 1e-5}})

    # Per-system Fig. 3 style scatter for vacuum float64 (if present)
    vac64 = ind_dir / "amaro_forces_float64_vacuum.npz"
    if vac64.exists():
        _plot_independence_scatter(vac64, targets["float64"], outdir)

    # Combined 2x2 summary: float64 & float32, forces & energy, across available box sets
    precisions = [p for p in ("float64", "float32")
                  if any((ind_dir / f"amaro_forces_{p}_{b}.npz").exists() for b in ("vacuum", "mixed", "periodic"))]
    if not precisions:
        return

    fig, axes = plt.subplots(len(precisions), 2, figsize=(WIDTH, (62 * len(precisions) + 12) * MM),
                             layout="constrained", squeeze=False)
    letters = iter("abcd")

    for row_i, prec in enumerate(precisions):
        eps = EPS64 if prec == "float64" else EPS32
        box_sets = [b for b in ("vacuum", "mixed", "periodic")
                    if (ind_dir / f"amaro_forces_{prec}_{b}.npz").exists()]

        for col_i, qty in enumerate(("forces", "energy")):
            ax = axes[row_i, col_i]
            letter = next(letters)
            limit = float(targets[prec][qty])
            zero_line = 1e-18 if prec == "float64" else 1e-9
            has_zero = False
            labels = []

            for j, bset in enumerate(box_sets):
                d = np.load(ind_dir / f"amaro_forces_{prec}_{bset}.npz")
                color, marker, _ = BOX_STYLE[bset]
                r_idxs = [r for r in np.where(d["quantity"] == qty)[0] if not bool(d["must_fail"][r])]
                labels = [short_comp_label(str(d["comparison"][r])) for r in r_idxs]
                offset = (j - (len(box_sets) - 1) / 2.0) * 0.24
                for x, r in enumerate(r_idxs):
                    err = d["errors"][r]
                    err = err[~np.isnan(err)]
                    med = float(np.median(err))
                    mx = float(err.max())
                    if med == 0.0:
                        med, has_zero = zero_line, True
                    if mx == 0.0:
                        mx, has_zero = zero_line, True
                    xs = x + offset
                    ax.plot([xs, xs], [med, mx], color=color, lw=1.0)
                    ax.plot(xs, med, "_", color=color, ms=7, mew=1.3)
                    ax.plot(xs, mx, marker, color=color, ms=4.5, mew=0)

            ax.axhline(limit, color=TEXT, lw=0.8, ls="--")
            ax.text(len(labels) - 0.55, limit * 1.35, "tolerance", color=TEXT, ha="right", va="bottom", fontsize=6.5)
            ax.axhline(eps, color=TEXT, lw=0.6, ls=":")
            ax.text(len(labels) - 0.55, eps * 0.72, r"$\epsilon_{\mathrm{mach}}$",
                    color=TEXT, ha="right", va="top", fontsize=6.5)

            lo_tick = 1e-17 if prec == "float64" else 1e-8
            hi_val = limit * 100.0
            ax.set_yscale("log")
            ax.set_ylim(zero_line / 3.0 if has_zero else lo_tick / 5.0, hi_val)
            decades(ax, lo_tick, limit * 10.0, zero=zero_line if has_zero else None)

            ax.set_xticks(range(len(labels)), labels, fontsize=6.4)
            ax.set_xlim(-0.5, len(labels) - 0.5)
            ax.tick_params(axis="x", length=0)
            if col_i == 0:
                ax.set_ylabel(r"Rel. force error $\|F - F_{\mathrm{ref}}\|/\|F_{\mathrm{ref}}\|$")
            else:
                ax.set_ylabel(r"Rel. energy error $|E - E_{\mathrm{ref}}|/\max(|E_{\mathrm{ref}}|,1)$")
            qty_title = "Forces" if qty == "forces" else "Potential energy"
            ax.set_title(f"{qty_title} ({prec})")
            ax.set_title(letter, loc="left", fontweight="bold")
            axes_style(ax)
            ax.grid(False, axis="x")

            if row_i == 0 and col_i == 0:
                handles = [
                    Line2D([], [], color=BOX_STYLE[b][0], marker=BOX_STYLE[b][1], ls="", ms=4.5,
                           mew=0, label=BOX_STYLE[b][2])
                    for b in box_sets
                ]
                handles.append(Line2D([], [], color=TEXT, marker="_", ls="", ms=7, mew=1.2, label="median / max"))
                ax.legend(handles=handles, loc="upper left", fontsize=6.5, handletextpad=0.3)

    save(fig, outdir, "amaro_independence")


def _plot_independence_scatter(npz_path: Path, targets: dict, outdir: Path):
    """Per-system scatter plot for vacuum float64 (including negative control), matching Fig. 3."""
    d = np.load(npz_path)
    composition = d["composition"]
    present = [k for k in SPECIES_ORDER if k in composition]
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 76 * MM), layout="constrained")
    for ax, qty, letter in zip(axes, ("forces", "energy"), "ab"):
        r_idxs = np.where(d["quantity"] == qty)[0]
        errs = d["errors"][r_idxs]
        pos_min = float(np.nanmin(errs[errs > 0]))
        bottom = 10.0 ** np.floor(np.log10(pos_min))
        has_zero = bool((errs == 0).any())
        zero_line = bottom / 10.0
        width = 0.78 / len(present)

        for x, r in enumerate(r_idxs):
            for j, key in enumerate(present):
                e = d["errors"][r, composition == key]
                e = e[~np.isnan(e)]
                xs = x - 0.39 + (j + 0.5) * width + rng.uniform(-0.28, 0.28, e.size) * width
                _, color, marker, _ = SPECIES[key]
                zero = e == 0
                ax.plot(xs[~zero], e[~zero], marker, color=color, ms=3.2, mew=0, alpha=0.8)
                if zero.any():
                    ax.plot(xs[zero], np.full(int(zero.sum()), zero_line), marker,
                            mfc="none", mec=color, ms=3.2, mew=0.6)

        limit = float(targets[qty])
        ax.axhline(limit, color=TEXT, lw=0.8, ls="--")
        ax.text(len(r_idxs) - 0.55, limit * 1.4, "tolerance", color=TEXT, ha="right", va="bottom", fontsize=6.5)
        ax.axhline(EPS64, color=TEXT, lw=0.6, ls=":")
        ax.text(len(r_idxs) - 0.55, EPS64 * 0.7, r"$\epsilon_{\mathrm{mach}}$",
                color=TEXT, ha="right", va="top", fontsize=6.5)

        top = max(limit, float(np.nanmax(errs)))
        ax.set_yscale("log")
        ax.set_ylim(zero_line / 3.0 if has_zero else bottom / 4.0, top * 30.0)
        decades(ax, bottom, top * 10.0, zero=zero_line if has_zero else None)

        ax.set_xticks(range(len(r_idxs)), [short_comp_label(str(d["comparison"][r])) for r in r_idxs], fontsize=6.0)
        ax.set_xlim(-0.5, len(r_idxs) - 0.5)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel(r"Rel. force error" if qty == "forces" else r"Rel. energy error")
        ax.set_title("Forces (float64, vacuum)" if qty == "forces" else "Potential energy (float64, vacuum)")
        ax.set_title(letter, loc="left", fontweight="bold")
        axes_style(ax)
        ax.grid(False, axis="x")

    handles = [
        Line2D([], [], color=SPECIES[k][1], marker=SPECIES[k][2], ls="", ms=4.5, mew=0,
               label=f"{SPECIES[k][0]} ({SPECIES[k][3]})")
        for k in present
    ]
    axes[0].legend(handles=handles, ncol=2, loc="upper left", fontsize=6.5, handletextpad=0.2, columnspacing=0.8)
    save(fig, outdir, "amaro_independence_scatter_fp64")


# ---------------------------------------------------------------------------
# 2. NVE trajectory divergence & total energy conservation
# ---------------------------------------------------------------------------

def plot_nve(nve_dir: Path, outdir: Path):
    npz_path = nve_dir / "amaro_nve_vacuum.npz"
    if not npz_path.exists():
        matches = sorted(nve_dir.glob("amaro_nve_*.npz"))
        if not matches:
            return
        npz_path = matches[0]

    d = np.load(npz_path)
    steps = d["steps"]
    comp = d["composition"]
    natoms = d["natoms"]
    dt = d["dt"]
    div = d["div_fiumd"]           # (steps+1, nsys)
    etot_m = d["etot_mixed"]       # (steps+1, nsys)
    ctl_div = d["control_div"]
    ctl_meta = json.loads(str(d["control_meta"]))
    present = [k for k in SPECIES_ORDER if k in comp]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 74 * MM), layout="constrained")

    # Panel (a): max atomic displacement mixed vs isolated
    pos_vals = div[div > 0]
    lo_d = 10.0 ** np.floor(np.log10(float(pos_vals.min()))) if pos_vals.size else 1e-16
    zero_d = lo_d / 10.0
    for i, key in enumerate(comp):
        _, color, _, _ = SPECIES[str(key)]
        y = np.where(div[:, i] > 0, div[:, i], zero_d)
        ax1.plot(steps[1:], y[1:], color=color, lw=0.85, alpha=0.8)

    # Wrong-dt negative control
    ax1.plot(steps[1:], ctl_div[1:], color=TEXT, lw=1.0, ls="--",
             label=f"Control ({SPECIES[ctl_meta['species']][0]}, wrong $\\Delta t$)")
    ax1.axhline(1e-8, color=TEXT, lw=0.8, ls=":")
    ax1.text(steps[-1] * 0.98, 1.4e-8, "tolerance ($10^{-8}$ Å)", color=TEXT, ha="right", va="bottom", fontsize=6.5)

    ax1.set_yscale("log")
    ax1.set_ylim(zero_d / 3.0, max(10.0, float(ctl_div.max()) * 5.0))
    decades(ax1, lo_d, 10.0, zero=zero_d)
    ax1.set_xlim(0, steps[-1])
    ax1.set_xlabel("Integration step")
    ax1.set_ylabel(r"Max $\|\mathbf{R}_i^{\mathrm{batch}} - \mathbf{R}_i^{\mathrm{alone}}\|$ (Å)")
    ax1.set_title("Batched vs. isolated NVE trajectories")
    ax1.set_title("a", loc="left", fontweight="bold")
    axes_style(ax1)

    handles = [
        Line2D([], [], color=SPECIES[k][1], lw=1.2,
               label=f"{SPECIES[k][0]} ($\\Delta t={float(dt[np.where(comp == k)[0][0]]):g}$ fs)")
        for k in present
    ]
    handles.append(Line2D([], [], color=TEXT, lw=1.0, ls="--", label=r"Control (wrong $\Delta t$)"))
    ax1.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.85),
               ncol=2, fontsize=5.9, handlelength=1.3, columnspacing=0.8, handletextpad=0.4)

    # Panel (b): total energy drift per bead |ΔE_tot(t)| / N
    for i, key in enumerate(comp):
        _, color, _, _ = SPECIES[str(key)]
        drift_pb = np.abs(etot_m[:, i] - etot_m[0, i]) / float(natoms[i])
        ax2.plot(steps, drift_pb, color=color, lw=0.8, alpha=0.8)

    ax2.set_xlim(0, steps[-1])
    ax2.set_ylim(0, None)
    ax2.set_xlabel("Integration step")
    ax2.set_ylabel(r"$|E_{\mathrm{tot}}(t) - E_{\mathrm{tot}}(0)|\,/\,N$ (kcal mol$^{-1}$ bead$^{-1}$)")
    ax2.set_title(r"Energy conservation ($O(\Delta t^2)$)")
    ax2.set_title("b", loc="left", fontweight="bold")
    axes_style(ax2)

    save(fig, outdir, "amaro_nve")


# ---------------------------------------------------------------------------
# 3. GPU timing, speedup, memory & cuda.Event breakdown
# ---------------------------------------------------------------------------

def plot_timing(timing_dir: Path, outdir: Path):
    csv_path = timing_dir / "amaro_timing.csv"
    cfg_path = timing_dir / "config.json"
    if not csv_path.exists():
        return
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    gpu_name = cfg.get("gpu", "GPU")
    gpu_short = gpu_name.replace("NVIDIA GeForce ", "")

    with open(csv_path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["species"] == "total"]

    M = np.array(sorted({int(r["M"]) for r in rows}))
    cols = ["ms_median", "ms_min", "ms_max", "peak_mem_mb", "nnp_ms", "verlet_ms", "thermo_ms", "agg_ns_per_day"]
    t = {c: {m: np.full(M.size, np.nan) for m in ("het", "fiumd_seq")} for c in cols}
    beads = np.zeros(M.size, dtype=int)
    for r in rows:
        idx = int(np.searchsorted(M, int(r["M"])))
        beads[idx] = int(r["total_beads"])
        mode = r["mode"]
        if mode in t["ms_median"]:
            for c in cols:
                val = r.get(c, "")
                t[c][mode][idx] = float(val) if val not in ("", "nan", "NaN") else np.nan

    # Derived sequential single-system (B=1) baseline: k * fiumd_seq(M=4)
    idx4 = int(np.searchsorted(M, 4))
    t_single_4 = t["ms_median"]["fiumd_seq"][idx4] if M[idx4] == 4 else np.nan
    single_seq_ms = (M / 4.0) * t_single_4

    # Keep only M values where at least one mode ran (drop pure-OOM trailing M)
    valid_m = np.isfinite(t["ms_median"]["het"]) | np.isfinite(t["ms_median"]["fiumd_seq"])
    M_v = M[valid_m]
    single_v = single_seq_ms[valid_m]
    tv = {c: {m: v[valid_m] for m, v in d.items()} for c, d in t.items()}

    # Combined 2x2 paper figure
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 118 * MM), layout="constrained")
    ax_time, ax_sp, ax_mem, ax_brk = axes.flat

    # (a) Wall time per step
    for mode in ("het", "fiumd_seq"):
        label, color, marker = MODES[mode]
        med = tv["ms_median"][mode]
        ok = np.isfinite(med)
        ax_time.plot(M_v[ok], med[ok], marker=marker, color=color, lw=1.2, ms=4, label=label)
        ax_time.fill_between(M_v[ok], tv["ms_min"][mode][ok], tv["ms_max"][mode][ok],
                             color=color, alpha=0.2, lw=0)
    ok_h = np.isfinite(tv["ms_median"]["het"])
    ax_time.plot(M_v[ok_h], single_v[ok_h], marker=MODES["single_seq"][2], color=MODES["single_seq"][1],
                 lw=1.0, ls="--", ms=3.5, label=MODES["single_seq"][0])
    ax_time.set_xscale("log", base=2)
    ax_time.set_yscale("log")
    ax_time.set_xticks(M_v, [str(m) for m in M_v])
    ax_time.set_xticks([], minor=True)
    ax_time.set_ylabel("Wall time per step (ms)")
    ax_time.set_title(f"Step wall time ({gpu_short})")
    ax_time.set_title("a", loc="left", fontweight="bold")
    ax_time.legend(loc="upper left", fontsize=6.4)
    axes_style(ax_time)

    # (b) Speedup (only M values where het succeeded)
    sp_seq = tv["ms_median"]["fiumd_seq"] / tv["ms_median"]["het"]
    sp_1x = single_v / tv["ms_median"]["het"]
    M_sp = M_v[np.isfinite(tv["ms_median"]["het"])]
    for y_sp, mode_key, dy in ((sp_seq, "fiumd_seq", -11), (sp_1x, "single_seq", 5)):
        ok = np.isfinite(y_sp)
        label, color, marker = MODES[mode_key]
        ls = "-" if mode_key == "fiumd_seq" else "--"
        ax_sp.plot(M_v[ok], y_sp[ok], marker=marker, color=color, lw=1.2, ls=ls, ms=4, label=f"over {label}")
        for m_val, s_val in zip(M_v[ok], y_sp[ok]):
            # Avoid overlapping label at M=4 where sp_seq == sp_1x
            if mode_key == "fiumd_seq" and m_val == 4:
                continue
            ax_sp.annotate(f"{s_val:.2f}×" if s_val < 10 else f"{s_val:.1f}×",
                           (m_val, s_val), xytext=(0, dy), textcoords="offset points",
                           ha="center", fontsize=6.3, color=color)
    ax_sp.axhline(1.0, color=TEXT, lw=0.8, ls=":")
    ax_sp.set_xscale("log", base=2)
    ax_sp.set_xticks(M_sp, [str(m) for m in M_sp])
    ax_sp.set_xticks([], minor=True)
    top_sp = float(np.nanmax(np.concatenate([sp_seq, sp_1x])))
    ax_sp.set_ylim(0.58, max(4.2, top_sp * 1.28))
    ax_sp.set_ylabel(r"Speedup  $t_{\mathrm{baseline}}\,/\,t_{\mathrm{het}}$")
    ax_sp.set_title("Heterogeneous batching speedup")
    ax_sp.set_title("b", loc="left", fontweight="bold")
    ax_sp.legend(loc="upper left", fontsize=6.4)
    axes_style(ax_sp)

    # (c) Peak GPU memory
    for mode in ("het", "fiumd_seq"):
        label, color, marker = MODES[mode]
        mem = tv["peak_mem_mb"][mode] / 1024.0
        ok = np.isfinite(mem)
        ax_mem.plot(M_v[ok], mem[ok], marker=marker, color=color, lw=1.2, ms=4, label=label)
    ax_mem.set_xscale("log", base=2)
    ax_mem.set_yscale("log")
    ax_mem.set_xticks(M_v, [str(m) for m in M_v])
    ax_mem.set_xticks([], minor=True)
    ax_mem.set_xlabel("Ensemble size $M$ (systems, $M/4$ per protein)")
    ax_mem.set_ylabel("Peak GPU memory (GiB)")
    ax_mem.set_title("Peak allocated GPU memory")
    ax_mem.set_title("c", loc="left", fontweight="bold")
    ax_mem.legend(loc="upper left", fontsize=6.4)
    axes_style(ax_mem)

    # (d) torch.cuda.Event step breakdown (heterogeneous batch, log scale so Verlet & Thermo are visible!)
    ok_h = np.isfinite(tv["nnp_ms"]["het"])
    M_h = M_v[ok_h]
    nnp_h = tv["nnp_ms"]["het"][ok_h]
    ver_h = tv["verlet_ms"]["het"][ok_h]
    thm_h = tv["thermo_ms"]["het"][ok_h]
    ax_brk.plot(M_h, nnp_h, marker="o", color="#2a78d6", lw=1.2, ms=4, label="AMARO TensorNet (fwd + bwd)")
    ax_brk.plot(M_h, ver_h, marker="s", color="#1baf7a", lw=1.2, ms=4, label="Velocity Verlet")
    ax_brk.plot(M_h, thm_h, marker="^", color="#eb6834", lw=1.2, ms=4, label="Langevin thermostat")
    for m_val, nt, vt, tt in zip(M_h, nnp_h, ver_h, thm_h):
        pct = 100.0 * nt / (nt + vt + tt)
        ax_brk.annotate(f"{pct:.1f}%", (m_val, nt), xytext=(0, 5), textcoords="offset points",
                        ha="center", fontsize=6.2, color="#2a78d6")
    ax_brk.set_xscale("log", base=2)
    ax_brk.set_yscale("log")
    ax_brk.set_xticks(M_h, [str(m) for m in M_h])
    ax_brk.set_xticks([], minor=True)
    ax_brk.set_ylim(3e-3, float(nnp_h.max()) * 4.0)
    ax_brk.set_xlabel("Ensemble size $M$ (systems, $M/4$ per protein)")
    ax_brk.set_ylabel("Component GPU time (ms / step)")
    ax_brk.set_title(r"Per-step GPU breakdown (\texttt{cuda.Event})".replace(r"\texttt{cuda.Event}", "cuda.Event"))
    ax_brk.set_title("d", loc="left", fontweight="bold")
    ax_brk.legend(loc="center right", fontsize=6.4)
    axes_style(ax_brk)

    save(fig, outdir, "amaro_timing")

    # Standalone single-row panels matching fig_batch_timing.py naming
    _save_standalone_timing(M_v, tv, single_v, outdir)


def _save_standalone_timing(M_v, tv, single_v, outdir: Path):
    height = 75 * MM
    # Step time
    fig, ax = plt.subplots(figsize=(WIDTH, height), layout="constrained")
    for mode in ("het", "fiumd_seq"):
        label, color, marker = MODES[mode]
        med = tv["ms_median"][mode]
        ok = np.isfinite(med)
        ax.plot(M_v[ok], med[ok], marker=marker, color=color, lw=1.2, ms=4, label=label)
        ax.fill_between(M_v[ok], tv["ms_min"][mode][ok], tv["ms_max"][mode][ok], color=color, alpha=0.2, lw=0)
    ok_h = np.isfinite(tv["ms_median"]["het"])
    ax.plot(M_v[ok_h], single_v[ok_h], marker=MODES["single_seq"][2], color=MODES["single_seq"][1],
            lw=1.0, ls="--", ms=3.5, label=MODES["single_seq"][0])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(M_v, [str(m) for m in M_v])
    ax.set_xticks([], minor=True)
    ax.set_xlabel("Ensemble size $M$ (systems, $M/4$ per protein)")
    ax.set_ylabel("Time per step (ms)")
    ax.set_title("AMARO v1 wall time per integration step")
    ax.legend(loc="upper left")
    axes_style(ax)
    save(fig, outdir, "amaro_timing_step_time")

    # Speedup
    fig, ax = plt.subplots(figsize=(WIDTH, height), layout="constrained")
    sp_seq = tv["ms_median"]["fiumd_seq"] / tv["ms_median"]["het"]
    sp_1x = single_v / tv["ms_median"]["het"]
    M_sp = M_v[ok_h]
    for y_sp, key, dy in ((sp_seq, "fiumd_seq", -11), (sp_1x, "single_seq", 5)):
        ok = np.isfinite(y_sp)
        label, color, marker = MODES[key]
        ax.plot(M_v[ok], y_sp[ok], marker=marker, color=color, lw=1.2,
                ls="-" if key == "fiumd_seq" else "--", ms=4, label=f"over {label}")
        for m_val, s_val in zip(M_v[ok], y_sp[ok]):
            if key == "fiumd_seq" and m_val == 4:
                continue
            ax.annotate(f"{s_val:.2f}×", (m_val, s_val), xytext=(0, dy),
                        textcoords="offset points", ha="center", fontsize=6.5, color=color)
    ax.axhline(1.0, color=TEXT, lw=0.8, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_xticks(M_sp, [str(m) for m in M_sp])
    ax.set_xticks([], minor=True)
    ax.set_ylim(0.58, max(4.2, float(np.nanmax(np.concatenate([sp_seq, sp_1x]))) * 1.25))
    ax.set_xlabel("Ensemble size $M$ (systems, $M/4$ per protein)")
    ax.set_ylabel(r"Speedup  $t_{\mathrm{baseline}}\,/\,t_{\mathrm{het}}$")
    ax.set_title("Speedup of the AMARO v1 heterogeneous batch")
    ax.legend(loc="upper left")
    axes_style(ax)
    save(fig, outdir, "amaro_timing_speedup")


# ---------------------------------------------------------------------------
# 4. NVT canonical temperature & structural observables
# ---------------------------------------------------------------------------

def plot_nvt(nvt_dir: Path, outdir: Path):
    summary_csv = nvt_dir / "amaro_nvt_summary.csv"
    cfg_path = nvt_dir / "config.json"
    if not summary_csv.exists():
        return
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    discard_ps = float(cfg.get("args", {}).get("discard_ps", 5.0))

    with open(summary_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # --- Figure 4a: T / T_target distributions vs analytical canonical Gamma(3N/2) ---
    npz_files = sorted(nvt_dir.glob("amaro_nvt_*.npz"))
    pooled: dict[tuple[str, str], list[np.ndarray]] = {}
    temps_seen: dict[str, set[float]] = {}
    for p in npz_files:
        d = np.load(p, allow_pickle=False)
        mode = str(d["mode"])
        comp = d["composition"].tolist()
        t_targets = d["target_temps"]
        keep = d["time_ps"] >= discard_ps - 1e-12
        for idx, (sp, t0) in enumerate(zip(comp, t_targets)):
            pooled.setdefault((sp, mode), []).append((d["temp"][keep, idx] / float(t0)))
            temps_seen.setdefault(sp, set()).add(float(t0))

    present = [k for k in SPECIES_ORDER if k in temps_seen]
    if present:
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 110 * MM), layout="constrained")
        for ax, sp, letter in zip(axes.flat, present, "abcd"):
            label_sp, _, _, n = SPECIES[sp]
            canonical = gamma_dist(a=1.5 * n, scale=2.0 / (3.0 * n))
            lo, hi = canonical.ppf([1e-4, 1.0 - 1e-4])
            bins = np.linspace(lo, hi, 38)
            for mode in ("het", "hom"):
                arrs = pooled.get((sp, mode))
                if arrs:
                    _, color, ls, _ = NVT_MODES[mode]
                    ax.hist(np.concatenate(arrs), bins=bins, density=True, histtype="step",
                            color=color, lw=1.25, ls=ls)
            grid = np.linspace(lo, hi, 400)
            ax.plot(grid, canonical.pdf(grid), color=TEXT, lw=1.0, ls=":")

            ts_sorted = sorted(temps_seen[sp])
            t_str = f"{ts_sorted[0]:.0f} K" if len(ts_sorted) == 1 else f"{ts_sorted[0]:.0f}–{ts_sorted[-1]:.0f} K"
            ax.set_title(f"{label_sp} ($N={n}$, {t_str})")
            ax.set_title(letter, loc="left", fontweight="bold")
            ax.set_xlim(lo, hi)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
            axes_style(ax)

            # Annotate KS p-values from summary CSV
            sp_rows = [r for r in rows if r["species"] == sp]
            ks_lines = []
            for mode in ("het", "hom"):
                pvals = [float(r["ks_gamma_p"]) for r in sp_rows if r["mode"] == mode]
                if pvals:
                    ks_lines.append(f"{mode}: $p={np.median(pvals):.2f}$")
            if ks_lines:
                ax.text(0.97, 0.94, "\n".join(ks_lines), transform=ax.transAxes,
                        ha="right", va="top", fontsize=6.3, color=TEXT)

        for ax in axes[-1]:
            ax.set_xlabel(r"$T\,/\,T_{\mathrm{target}}$")
        for ax in axes[:, 0]:
            ax.set_ylabel("Probability density")
        handles = [
            Line2D([], [], color=NVT_MODES["het"][1], ls=NVT_MODES["het"][2], lw=1.25, label=NVT_MODES["het"][0]),
            Line2D([], [], color=NVT_MODES["hom"][1], ls=NVT_MODES["hom"][2], lw=1.25, label=NVT_MODES["hom"][0]),
            Line2D([], [], color=TEXT, ls=":", lw=1.0, label=r"Canonical $\Gamma(3N/2)$"),
        ]
        fig.legend(handles=handles, loc="outside upper center", ncol=3, fontsize=7.0,
                   columnspacing=1.4, handletextpad=0.5)
        save(fig, outdir, "amaro_nvt_distribution")

    # --- Figure 4b: 2x2 summary of <T>-T0, sigma_T/sigma_can, Rg, RMSD (het vs hom) ---
    # Group by (species, target_T) sorted in canonical species order
    keys_sorted = sorted(
        {(r["species"], float(r["target_T_K"])) for r in rows},
        key=lambda x: (SPECIES_ORDER.index(x[0]), x[1]),
    )
    x_pos = np.arange(len(keys_sorted), dtype=float)
    x_labels = [f"{SPECIES[sp][0]}\n({t0:.0f} K)" for sp, t0 in keys_sorted]
    lookup = {(r["mode"], r["species"], float(r["target_T_K"])): r for r in rows}

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 114 * MM), layout="constrained")
    specs = [
        ("a", "dT_K", "dT_sem_K", r"$\langle T \rangle - T_{\mathrm{target}}$ (K)", "Mean kinetic temperature", 0.0),
        ("b", "sigma_T_ratio", "sigma_T_ratio_sem", r"$\sigma_T\,/\,\sigma_T^{\mathrm{canonical}}$",
         "Temperature fluctuation width", 1.0),
        ("c", "rg_mean_A", "rg_sem_A", r"Mean $R_g$ (Å)", "Radius of gyration (structural)", None),
        ("d", "rmsd_mean_A", "rmsd_sem_A", r"Mean heavy-atom RMSD (Å)", "Heavy-atom RMSD (structural)", None),
    ]
    shift = {"het": -0.13, "hom": +0.13}

    for ax, (letter, col_m, col_e, ylabel, title, ref) in zip(axes.flat, specs):
        for mode in ("het", "hom"):
            label, color, _, marker = NVT_MODES[mode]
            xs, ys, es = [], [], []
            for xi, (sp, t0) in zip(x_pos, keys_sorted):
                r = lookup.get((mode, sp, t0))
                if r is not None:
                    xs.append(xi + shift[mode])
                    ys.append(float(r[col_m]))
                    es.append(float(r[col_e]))
            if xs:
                ax.errorbar(xs, ys, yerr=es, fmt=marker, color=color, ms=5, mew=0,
                            elinewidth=1.0, capsize=2.5, label=label, zorder=3)
        if ref is not None:
            ax.axhline(ref, color=TEXT, lw=0.8, ls="--", zorder=1)
        if col_m == "dT_K":
            lim = max(10.5, max(abs(v) for v in ax.get_ylim()) * 1.2)
            ax.set_ylim(-lim, lim)
        elif col_m == "sigma_T_ratio":
            ax.set_ylim(0.80, 1.20)
        ax.set_xticks(x_pos, x_labels, fontsize=6.6)
        ax.set_xlim(-0.5, len(keys_sorted) - 0.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_title(letter, loc="left", fontweight="bold")
        axes_style(ax)
        ax.grid(False, axis="x")

    axes.flat[0].legend(loc="upper right", fontsize=6.5)
    save(fig, outdir, "amaro_nvt_observables")


# ---------------------------------------------------------------------------
# 5. LaTeX booktabs tables
# ---------------------------------------------------------------------------

def _parse_float(val) -> float:
    if val is None or val == "":
        return float("nan")
    try:
        return float(val)
    except ValueError:
        return float("nan")


def _fmt_sci(val: float, digits: int = 1) -> str:
    if not np.isfinite(val):
        return "--"
    if val == 0.0:
        return "0"
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0 ** exp)
    return rf"${mant:.{digits}f}\times 10^{{{exp}}}$"


def write_latex_tables(results_root: Path, datos_dir: Path, outdir: Path):
    sections = [
        "% Auto-generated by paper/benchmark/fig_amaro.py",
        "% Requires \\usepackage{booktabs}",
        "",
    ]

    # Table 1: Prepared AMARO v1 systems
    manifest_path = datos_dir / "manifest.json"
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text())
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{AMARO v1 all-heavy-atom (\texttt{noh}) protein systems used for validation and benchmarking.}",
            r"\label{tab:amaro_systems}",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Protein & Beads ($N$) & $d_{\min}$ (\AA) & $E_{\mathrm{min}}$ (kcal mol$^{-1}$) & $\max|\mathbf{F}|$ (kcal mol$^{-1}$ \AA$^{-1}$) \\",
            r"\midrule",
        ]
        for k in SPECIES_ORDER:
            s = man.get("species", {}).get(k)
            if not s:
                continue
            m = s["minimized"]
            lines.append(
                f"{SPECIES[k][0]} & {s['natoms']} & {m['min_dist_A']:.3f} & "
                f"${m['energy_kcal_mol']:.1f}$ & {m['max_force_kcal_mol_A']:.2f} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        sections.extend(lines)

    # Table 2: Independence summary (worst across all 4 species)
    ind_csv = results_root / "independence" / "amaro_forces.csv"
    if ind_csv.exists():
        with open(ind_csv, encoding="utf-8") as f:
            irows = list(csv.DictReader(f))
        grouped: dict[tuple[str, str, str, str], float] = {}
        order_keys = []
        for r in irows:
            k = (r["precision"], r["box_set"], r["comparison"], r["quantity"])
            if k not in grouped:
                grouped[k] = float(r["worst"])
                order_keys.append(k)
            else:
                grouped[k] = max(grouped[k], float(r["worst"]))
        # Pair forces + energy rows
        seen = []
        for prec, bset, comp, _ in order_keys:
            if (prec, bset, comp) not in seen:
                seen.append((prec, bset, comp))
        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{AMARO v1 heterogeneous-batch force and energy independence (worst relative error across 24 systems).}",
            r"\label{tab:amaro_independence}",
            r"\begin{tabular}{lllrr}",
            r"\toprule",
            r"Precision & Box set & Comparison & Max rel.\ force error & Max rel.\ energy error \\",
            r"\midrule",
        ]
        prev_prec = None
        for prec, bset, comp in seen:
            if prev_prec is not None and prec != prev_prec:
                lines.append(r"\midrule")
            prev_prec = prec
            ef = grouped.get((prec, bset, comp, "forces"), np.nan)
            ee = grouped.get((prec, bset, comp, "energy"), np.nan)
            comp_tex = comp.replace("_", r"\_")
            lines.append(f"{prec} & {bset} & {comp_tex} & {_fmt_sci(ef)} & {_fmt_sci(ee)} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
        sections.extend(lines)

    # Table 3: NVE summary
    nve_csv = results_root / "nve" / "amaro_nve_summary.csv"
    if nve_csv.exists():
        with open(nve_csv, encoding="utf-8") as f:
            nrows = list(csv.DictReader(f))
        lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{AMARO v1 1000-step double-precision NVE validation (worst system per species; energies in kcal mol$^{-1}$ and per-bead drift in kcal mol$^{-1}$ bead$^{-1}$).}",
            r"\label{tab:amaro_nve}",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Protein & $N$ & $\Delta t$ (fs) & $\max|\Delta \mathbf{R}|$ (\AA) & $\max|\Delta E_{\mathrm{tot}}|/N$ & $\max|E_{\mathrm{tot}}^{\mathrm{b}}-E_{\mathrm{tot}}^{\mathrm{a}}|$ \\",
            r"\midrule",
        ]
        for k in SPECIES_ORDER:
            sub = [r for r in nrows if r["species"] == k]
            if not sub:
                continue
            disp = max(float(r["max_disp_ever_A"]) for r in sub)
            drift_pb = max(float(r["max_etot_drift_per_bead"]) for r in sub)
            ediff = max(float(r["max_etot_diff_vs_alone_kcal_mol"]) for r in sub)
            lines.append(
                f"{SPECIES[k][0]} & {sub[0]['natoms']} & {float(sub[0]['dt_fs']):.1f} & "
                f"{_fmt_sci(disp)} & {drift_pb:.4f} & {_fmt_sci(ediff)} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        sections.extend(lines)

    # Table 4: GPU timing summary
    timing_csv = results_root / "timing" / "amaro_timing.csv"
    timing_cfg = results_root / "timing" / "config.json"
    if timing_csv.exists():
        gpu = json.loads(timing_cfg.read_text()).get("gpu", "GPU") if timing_cfg.exists() else "GPU"
        with open(timing_csv, encoding="utf-8") as f:
            brows = [r for r in csv.DictReader(f) if r["species"] == "total"]
        by_m: dict[int, dict[str, dict]] = {}
        for r in brows:
            by_m.setdefault(int(r["M"]), {})[r["mode"]] = r
        t4_seq = _parse_float(by_m[4]["fiumd_seq"]["ms_median"]) if 4 in by_m and "fiumd_seq" in by_m[4] else np.nan
        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            rf"\caption{{AMARO v1 wall time per step, speedup, peak GPU memory, and \texttt{{cuda.Event}} breakdown on one {gpu} (single precision).}}",
            r"\label{tab:amaro_timing}",
            r"\begin{tabular}{rrrrrrrrr}",
            r"\toprule",
            r"$M$ & Beads & $t_{\mathrm{het}}$ (ms) & $t_{\mathrm{seq}}$ (ms) & $t_{\mathrm{seq}}/t_{\mathrm{het}}$ & $t_{1\times}/t_{\mathrm{het}}$ & NNP (ms) & Int.+Th.\ (ms) & VRAM (MiB) \\",
            r"\midrule",
        ]
        for m in sorted(by_m):
            h = by_m[m].get("het")
            s = by_m[m].get("fiumd_seq")
            if h is None and s is None:
                continue
            ref = h if h is not None else s
            h_ms = _parse_float(h["ms_median"]) if h is not None else np.nan
            s_ms = _parse_float(s["ms_median"]) if s is not None else np.nan
            if not np.isfinite(h_ms) and not np.isfinite(s_ms):
                continue
            k = int(ref["k"])
            sp_seq = f"{s_ms / h_ms:.2f}$\\times$" if np.isfinite(s_ms) and np.isfinite(h_ms) else "--"
            sp_1x = f"{(k * t4_seq) / h_ms:.2f}$\\times$" if np.isfinite(t4_seq) and np.isfinite(h_ms) else "--"
            h_str = f"{h_ms:.2f}" if np.isfinite(h_ms) else "OOM"
            s_str = f"{s_ms:.2f}" if np.isfinite(s_ms) else "OOM"
            nnp_val = _parse_float(h["nnp_ms"]) if h is not None else np.nan
            ver_val = _parse_float(h["verlet_ms"]) if h is not None else np.nan
            thm_val = _parse_float(h["thermo_ms"]) if h is not None else np.nan
            mem_val = _parse_float(h["peak_mem_mb"]) if h is not None else np.nan
            nnp_s = f"{nnp_val:.2f}" if np.isfinite(nnp_val) else "--"
            it_ms = ver_val + thm_val
            it_s = f"{it_ms:.2f}" if np.isfinite(it_ms) else "--"
            vram_s = f"{mem_val:.0f}" if np.isfinite(mem_val) else "--"
            lines.append(
                f"{m} & {ref['total_beads']} & {h_str} & {s_str} & {sp_seq} & {sp_1x} & {nnp_s} & {it_s} & {vram_s} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
        sections.extend(lines)

    # Table 5: NVT summary
    nvt_csv = results_root / "nvt" / "amaro_nvt_summary.csv"
    if nvt_csv.exists():
        with open(nvt_csv, encoding="utf-8") as f:
            vrows = list(csv.DictReader(f))
        lines = [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{AMARO v1 NVT kinetic temperature and structural observables: heterogeneous batch (\texttt{het}) vs.\ isolated homogeneous runs (\texttt{hom}).}",
            r"\label{tab:amaro_nvt}",
            r"\begin{tabular}{llrrrrrrr}",
            r"\toprule",
            r"Mode & Protein & $T_0$ (K) & $\langle T\rangle - T_0$ (K) & $\sigma_T/\sigma_T^{\mathrm{can}}$ & KS $p$ & $R_g$ (\AA) & RMSD (\AA) & $z_{R_g}$ \\",
            r"\midrule",
        ]
        prev_mode = None
        for r in vrows:
            if prev_mode is not None and r["mode"] != prev_mode:
                lines.append(r"\midrule")
            prev_mode = r["mode"]
            zrg = _parse_float(r["z_rg_vs_hom"])
            z_s = f"${zrg:+.2f}$" if np.isfinite(zrg) else "--"
            lines.append(
                f"\\texttt{{{r['mode']}}} & {SPECIES[r['species']][0]} & {float(r['target_T_K']):.0f} & "
                f"${float(r['dT_K']):+.2f} \\pm {float(r['dT_sem_K']):.2f}$ & "
                f"${float(r['sigma_T_ratio']):.3f} \\pm {float(r['sigma_T_ratio_sem']):.3f}$ & "
                f"{float(r['ks_gamma_p']):.2f} & "
                f"${float(r['rg_mean_A']):.2f} \\pm {float(r['rg_sem_A']):.2f}$ & "
                f"${float(r['rmsd_mean_A']):.2f} \\pm {float(r['rmsd_sem_A']):.2f}$ & {z_s} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
        sections.extend(lines)

    tex_path = outdir / "amaro_tables.tex"
    tex_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"  wrote {tex_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(DEFAULT_RESULTS_DIR), help="Folder with independence/, nve/, timing/, nvt/")
    p.add_argument("--datos_dir", default=str(DEFAULT_DATOS_DIR), help="Folder with manifest.json")
    p.add_argument("--outdir", default=None, help="Output folder for figures and LaTeX tables (default: <results>/figures)")
    args = p.parse_args()

    results_root = Path(args.results)
    outdir = Path(args.outdir) if args.outdir else results_root / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Building AMARO v1 paper figures and tables -> {outdir}")
    plot_independence(results_root / "independence", outdir)
    plot_nve(results_root / "nve", outdir)
    plot_timing(results_root / "timing", outdir)
    plot_nvt(results_root / "nvt", outdir)
    write_latex_tables(results_root, Path(args.datos_dir), outdir)


if __name__ == "__main__":
    main()
