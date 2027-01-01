'''
Paper figures of the temperature ladder: FiuMD, TorchMD and AMARO. One figure per file,
one panel per protein, target temperature on the x axis.

  ladder_mean_T         <T> minus the target temperature (has to be zero)
  ladder_sigma          std of T over the canonical value T sqrt(2/3N) (has to be one)
  ladder_distribution   density of T / T_target against the canonical Gamma(3N/2), the four T pooled
  ladder_epot           mean potential energy (CG model only: the AMARO energy has another zero)
  ladder_rmsd           mean C-alpha RMSD to the experimental structure
  ladder_angles         frames with a CA-CA-CA angle above 170 degrees (CG model only)

Also writes ladder.csv, one row per (protein, target T, engine).

Reads what run_temperature_ladder.sh leaves in results/v0.2; the engines that are missing are skipped:

  fiumd/temperature_ladder/run_{1..4}      CG model, mixed batches in FiuMD
  torchmd/temperature_ladder/run_{1..4}    CG model, one batch per protein in TorchMD
  amaro/temperature_ladder/run_{1..4}      AMARO, mixed batches in FiuMD
  amaro/temperature_ladder/ref_*           AMARO, one batch per protein in FiuMD

FiuMD against TorchMD compares engines; AMARO mixed against AMARO per protein compares batches.
The CG model and AMARO share only T: do not compare their Epot or RMSD. The trajectories are not
paired: what is compared are averages, each with its own error.

    python benchmark/fig_temperature_ladder.py
    python benchmark/fig_temperature_ladder.py --engines fiumd torchmd --discard_ps 100
'''
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from scipy.stats import gamma as gamma_dist, kstest

# Same style as the batch agreement and temperature-spike figures
from fig_batch_agreement import MM, SPECIES, TEXT, WIDTH, axes_style, save
from fig_temperature_spikes import ENGINES as CG_ENGINES, GAP_PS, QUANTILE, find_spikes
from fig_sistemas_multiples import REFERENCIAS, REPO_ROOT, leer_corrida, referencia_ca, rmsd

HEIGHT = 115 * MM
# Engines are shifted this much in x so that their error bars do not overlap
SHIFT_K = {'fiumd': -6.0, 'torchmd': -2.0, 'amaro': 2.0, 'amaro_ref': 6.0}
ENGINES = {**CG_ENGINES,
           'amaro':     ('AMARO, mixed',       '#1b9e77', '-',         '^'),
           'amaro_ref': ('AMARO, per protein', '#7a5195', (0, (4, 3)), 'D')}
# Engine that each one is compared with
REFERENCE = {'fiumd': 'torchmd', 'amaro': 'amaro_ref'}
# Same angle as results/temp_spikes/notes_causa_picos.md
ANGLE_DEG = 170.0
N_BOOT = 2000
# Error of <T>: plateau of the block curve over these block lengths (ps), each has to leave at
# least MIN_BLOCKS blocks. BLOCK_CURVE_PS are the lengths drawn in ladder_block_sem
PLATEAU_PS = (10.0, 25.0, 50.0)
MIN_BLOCKS = 10
BLOCK_CURVE_PS = (0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0)
# One frame every this much for the KS test, so that the samples are independent (tau_int of T
# is 0.4 to 0.9 ps in these runs)
KS_EVERY_PS = 5.0


def max_angle(pos):
    '''
    pos (frame, replica, atom, 3) -> largest CA-CA-CA angle of each replica (frame, replica), degrees.
    Close to 180 the force of the dihedral prior diverges (it divides by |r12 x r23|^2), which is
    what triggers the temperature spikes
    '''
    pos = pos.astype(np.float64)
    a = pos[:, :, :-2] - pos[:, :, 1:-1]
    b = pos[:, :, 2:] - pos[:, :, 1:-1]
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).max(-1)


def ca_index(key):
    '''
    Positions of the C-alphas in the heavy-atom AMARO structure
    '''
    from moleculekit.molecule import Molecule
    return np.flatnonzero(Molecule(str(REPO_ROOT / 'datos' / 'amaro' / key / f'{key}_noh.pdb')).name == 'CA')


def load(base, device, engines, discard_ps, discard_ps_amaro):
    '''
    results/v0.2 -> {(protein, target T, engine): dict} with temp, epot and angle (frame, replica)
    and rmsd (replica, frame). The first `discard_ps` are dropped: Epot and RMSD start far from
    the equilibrium of each temperature
    '''
    groups = {}
    for engine in engines:
        folder, pattern = ('amaro', 'ref_*') if engine == 'amaro_ref' else (engine, 'run_*')
        amaro = folder == 'amaro'
        discard = discard_ps_amaro if amaro else discard_ps
        for run_dir in sorted((Path(base) / folder / 'temperature_ladder').glob(pattern)):
            if not (run_dir / 'COMPLETED').exists():
                print(f'skipping {folder}/temperature_ladder/{run_dir.name}: no COMPLETED file')
                continue
            cfg, trajs = leer_corrida(run_dir)
            if cfg['engine'] != folder:
                raise SystemExit(f"{run_dir} is a {cfg['engine']} run")
            for key, d in trajs.items():
                group = (key, float(d['temp_obj']), engine)
                if group in groups:
                    raise SystemExit(f'{group} is in two runs ({run_dir.name})')
                ref = referencia_ca(REPO_ROOT / 'datos' / 'experimental_structures' / REFERENCIAS[key])
                ca = d['pos'][:, :, ca_index(key)] if amaro else d['pos']
                if ca.shape[2] != ref.shape[2]:
                    raise SystemExit(f'{group}: {ca.shape[2]} C-alphas, the structure has {ref.shape[2]}')
                time_ps = d['steps'] * d['dt'] / 1000.0
                keep = time_ps > discard
                if keep.sum() < 2:
                    raise SystemExit(f'{group}: discarding {discard} ps leaves no frames')
                groups[group] = dict(
                    natoms=d['pos'].shape[2], run=run_dir.name, time_ps=time_ps[keep],
                    temp=d['temp'][keep].astype(np.float64), epot=d['epot'][keep].astype(np.float64),
                    rmsd=rmsd(ca, ref, device)[:, keep], angle=max_angle(ca)[keep])
    if not groups:
        raise SystemExit(f'no complete ladder runs of {engines} in {base}')
    return groups


def block_sem(x, frame_ps, block_ps):
    '''
    Standard error of the mean of x (frame, replica) from blocks of `block_ps` inside each
    replica, the blocks of all replicas pooled. Also returns the number of blocks
    '''
    per_block = max(1, int(round(block_ps / frame_ps)))
    nblocks = x.shape[0] // per_block
    if nblocks == 0:
        return np.nan, 0
    blocks = x[:nblocks * per_block].reshape(nblocks, per_block, -1).mean(1).ravel()
    return blocks.std(ddof=1) / np.sqrt(blocks.size), blocks.size


def block_mean(x, time_ps, plateau_ps):
    '''
    Mean of x (frame, replica) and its error at the plateau of the block curve (Flyvbjerg and
    Petersen): the largest block SEM over the block lengths in `plateau_ps`. Stops if one of
    them leaves less than MIN_BLOCKS blocks. Valid when those blocks are much longer than the correlation time: true
    for T (tau_int 0.4 to 0.9 ps in these runs), not for Epot or RMSD
    '''
    frame_ps = time_ps[1] - time_ps[0]
    sems = [block_sem(x, frame_ps, b) for b in plateau_ps]
    for b, (_, n) in zip(plateau_ps, sems):
        if n < MIN_BLOCKS:
            raise SystemExit(f'blocks of {b:g} ps leave {n} blocks, the minimum is {MIN_BLOCKS}: '
                             f'change --plateau_ps or --discard_ps')
    return x.mean(), max(s for s, _ in sems)


def tau_int(x, frame_ps):
    '''
    Integrated autocorrelation time of x (frame, replica), the autocorrelation averaged over
    replicas and summed up to its first negative value
    '''
    d = x - x.mean(0)
    n = d.shape[0]
    f = np.fft.rfft(d, 2 * n, axis=0)
    acf = np.fft.irfft(f * np.conj(f), axis=0)[:n].mean(1)
    acf /= acf[0]
    cut = int(np.argmax(acf < 0)) if (acf < 0).any() else n
    return frame_ps * (0.5 + acf[1:cut].sum())


def replica_mean(x):
    '''
    Mean and standard error of x (replica, frame) with each replica as one independent sample.
    For what decorrelates slowly (Epot, RMSD, angles)
    '''
    m = x.mean(1)
    return m.mean(), m.std(ddof=1) / np.sqrt(m.size)


def half_drift(x):
    '''
    Mean of the second half minus mean of the first one, x (frame, replica), with its error over
    replicas. Far from zero: the run was still relaxing after the discarded time
    '''
    half = x.shape[0] // 2
    return replica_mean((x[half:].mean(0) - x[:half].mean(0))[:, None])


def analyse(groups, plateau_ps, rng):
    '''
    Adds to each group the (value, error) pairs that the figures plot
    '''
    for (key, t0, engine), g in groups.items():
        n = g['natoms']
        canonical = gamma_dist(a=1.5 * n, scale=2 * t0 / (3 * n))
        sigma = t0 * np.sqrt(2 / (3 * n))
        frame_ps = g['time_ps'][1] - g['time_ps'][0]
        temp = g['temp']

        # Replicas are resampled, not frames: the frames of one replica are correlated
        nrep = temp.shape[1]
        boot = [temp[:, rng.integers(0, nrep, nrep)].std() for _ in range(N_BOOT)]
        count, mask = find_spikes(temp, canonical.ppf(1 - QUANTILE), int(round(GAP_PS / frame_ps)))
        ks = kstest(temp[::max(1, int(round(KS_EVERY_PS / frame_ps)))].ravel(), canonical.cdf)

        mean, err = block_mean(temp, g['time_ps'], plateau_ps)
        # Block curve normalised by the frame-level SEM; blocks shorter than a frame are skipped
        curve = [(b, block_sem(temp, frame_ps, b)) for b in BLOCK_CURVE_PS if b >= frame_ps - 1e-9]
        g.update(mean_T=(mean - t0, err), tau_T=tau_int(temp, frame_ps),
                 block_curve=[(b, s / curve[0][1][0], n) for b, (s, n) in curve], sigma=(temp.std() / sigma, np.std(boot) / sigma),
                 sigma_no_spikes=temp[~mask].std() / sigma, spikes=int(count.sum()), max_T=temp.max(),
                 ks_p=ks.pvalue, epot=replica_mean(g['epot'].T), epot_drift=half_drift(g['epot']), rmsd_mean=replica_mean(g['rmsd']),
                 angles=replica_mean(100.0 * (g['angle'] > ANGLE_DEG).T))
    return groups


def table(groups):
    '''
    One row per (protein, target T, engine). The mixed rows also carry the difference with their
    REFERENCE over its combined error
    '''
    rows = []
    for key in SPECIES:
        for t0 in sorted({t for k, t, _ in groups if k == key}):
            for engine in ENGINES:
                g = groups.get((key, t0, engine))
                if g is None:
                    continue
                row = dict(protein=key, target_T=t0, engine=engine, run=g['run'], replicas=g['temp'].shape[1],
                           analysed_ps=g['time_ps'][-1] - g['time_ps'][0],
                           mean_T_minus_target=g['mean_T'][0], mean_T_err=g['mean_T'][1],
                           z_target=g['mean_T'][0] / g['mean_T'][1], tau_T_ps=g['tau_T'],
                           sigma_over_canonical=g['sigma'][0], sigma_err=g['sigma'][1],
                           sigma_no_spikes=g['sigma_no_spikes'], spikes=g['spikes'], max_T=g['max_T'],
                           ks_p=g['ks_p'], epot=g['epot'][0], epot_err=g['epot'][1],
                           epot_drift=g['epot_drift'][0], epot_drift_err=g['epot_drift'][1],
                           rmsd=g['rmsd_mean'][0], rmsd_err=g['rmsd_mean'][1],
                           pct_frames_angle=g['angles'][0], pct_frames_angle_err=g['angles'][1])
                other = groups.get((key, t0, REFERENCE.get(engine)))
                for name, field in (('z_reference_T', 'mean_T'), ('z_reference_epot', 'epot'),
                                    ('z_reference_rmsd', 'rmsd_mean'), ('z_reference_angle', 'angles')):
                    row[name] = ''
                    if other is not None:
                        err = np.hypot(g[field][1], other[field][1])
                        row[name] = (g[field][0] - other[field][0]) / err if err > 0 else ''
                rows.append(row)
    return rows


def panel_title(ax, groups, key, letter):
    temps = sorted({t for k, t, _ in groups if k == key})
    nrep = ' / '.join(str(groups[(key, temps[0], e)]['temp'].shape[1])
                      for e in ENGINES if (key, temps[0], e) in groups)
    ax.set_title(f'{SPECIES[key][0]}, {nrep} replicas')
    ax.set_title(letter, loc='left', fontweight='bold')
    return temps


def engine_handles(groups):
    return [Line2D([], [], color=color, marker=marker, ls='', ms=5, mew=0, label=label)
            for engine, (label, color, _, marker) in ENGINES.items() if any(e == engine for _, _, e in groups)]


def plot_against_T(groups, field, ylabel, outdir, name, reference=None, symmetric=False,
                  engines=tuple(ENGINES)):
    '''
    `field` (value, error) against the target temperature, one panel per protein. `reference` is
    the horizontal line of what it has to give; without one, a thin line joins the points
    '''
    groups = {g: v for g, v in groups.items() if g[2] in engines}
    if not groups:
        return
    species = [k for k in SPECIES if any(kk == k for kk, _, _ in groups)]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, HEIGHT), layout='constrained')
    for ax, key, letter in zip(axes.flat, species, 'abcd'):
        temps = panel_title(ax, groups, key, letter)
        for engine, (label, color, ls, marker) in ENGINES.items():
            points = [(t, *groups[(key, t, engine)][field]) for t in temps if (key, t, engine) in groups]
            if not points:
                continue
            t, y, err = map(np.array, zip(*points))
            ax.errorbar(t + SHIFT_K[engine], y, yerr=err, fmt=marker, color=color, ms=5, mew=0,
                        elinewidth=1.0, capsize=2.5, zorder=3)
            if reference is None:
                ax.plot(t + SHIFT_K[engine], y, color=color, ls=ls, lw=0.8, zorder=2)
        if reference is not None:
            ax.axhline(reference, color=TEXT, lw=0.8, ls='--', zorder=1)
        if symmetric:
            top = max(abs(v) for v in ax.get_ylim())
            ax.set_ylim(-top, top)
        ax.set_xticks(temps)
        ax.set_xlim(temps[0] - 20, temps[-1] + 20)
        axes_style(ax)
    for ax in axes[-1]:
        ax.set_xlabel('Target temperature (K)')
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    axes.flat[0].legend(handles=engine_handles(groups), ncol=2, loc='best')
    save(fig, outdir, name)


def plot_distribution(groups, outdir):
    '''
    T / T_target of the four temperatures pooled. Divided by its target, the instantaneous
    temperature of a protein follows the same Gamma at any temperature: if the thermostat gave a
    system the temperature of another one, the pooled histogram would be wider or have two peaks.
    The canonical curve is not a fit
    '''
    species = [k for k in SPECIES if any(kk == k for kk, _, _ in groups)]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, HEIGHT), layout='constrained')
    for ax, key, letter in zip(axes.flat, species, 'abcd'):
        panel_title(ax, groups, key, letter)
        # The CG model and AMARO have different number of atoms: one canonical curve each
        sizes = sorted({g['natoms'] for (k, _, _), g in groups.items() if k == key})
        canonical = [gamma_dist(a=1.5 * n, scale=2 / (3 * n)) for n in sizes]
        lo, hi = canonical[0].ppf([1e-4, 1 - 1e-4])
        bins = np.linspace(lo, hi, 45 if len(sizes) == 1 else 120)
        for engine, (label, color, ls, _) in ENGINES.items():
            ratio = [(g['temp'] / t0).ravel() for (k, t0, e), g in groups.items() if k == key and e == engine]
            if ratio:
                ax.hist(np.concatenate(ratio), bins=bins, density=True, histtype='step', color=color, lw=1.2, ls=ls)
        grid = np.linspace(lo, hi, 400)
        for c in canonical:
            ax.plot(grid, c.pdf(grid), color=TEXT, lw=1.0, ls=':')
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, None)
        axes_style(ax)
    for ax in axes[-1]:
        ax.set_xlabel(r'$T\,/\,T_{target}$')
    for ax in axes[:, 0]:
        ax.set_ylabel('Probability density')
    axes.flat[0].legend(handles=[Line2D([], [], color=c, ls=ls, lw=1.2, label=l)
                                 for e, (l, c, ls, _) in ENGINES.items() if any(e == ee for _, _, ee in groups)]
                        + [Line2D([], [], color=TEXT, lw=1.0, ls=':', label='canonical')], loc='upper right')
    save(fig, outdir, 'ladder_distribution')


def plot_block_curve(groups, outdir):
    '''
    SEM of <T> against block length, over the SEM with one frame per block, one line per
    (target T, engine). The error of ladder_mean_T is the largest value over PLATEAU_PS (shaded):
    a curve still rising there would mean blocks too short for the correlation time
    '''
    species = [k for k in SPECIES if any(kk == k for kk, _, _ in groups)]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, HEIGHT), layout='constrained', sharex=True)
    for ax, key, letter in zip(axes.flat, species, 'abcd'):
        temps = panel_title(ax, groups, key, letter)
        for engine, (label, color, ls, marker) in ENGINES.items():
            for t0 in temps:
                g = groups.get((key, t0, engine))
                if g is None:
                    continue
                b, r, n = map(np.array, zip(*g['block_curve']))
                ok = n >= MIN_BLOCKS
                ax.plot(b[ok], r[ok], color=color, ls=ls, lw=0.9, marker=marker, ms=3, mew=0, alpha=0.8)
        ax.axvspan(min(PLATEAU_PS), max(PLATEAU_PS), color=TEXT, alpha=0.08, lw=0, zorder=0)
        ax.axhline(1.0, color=TEXT, lw=0.8, ls=':', zorder=1)
        ax.set_xscale('log')
        ax.set_xticks(BLOCK_CURVE_PS, [f'{b:g}' for b in BLOCK_CURVE_PS])
        ax.set_ylim(0.5, None)
        axes_style(ax)
    for ax in axes[-1]:
        ax.set_xlabel('Block length (ps)')
    for ax in axes[:, 0]:
        ax.set_ylabel(r'SEM$(\langle T\rangle)$ / SEM$_{\mathrm{frame}}$')
    axes.flat[0].legend(handles=engine_handles(groups), ncol=2, loc='lower right')
    save(fig, outdir, 'ladder_block_sem')


if __name__ == '__main__':
    base = REPO_ROOT / 'results' / 'v0.2'
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base', default=str(base), help='folder with <engine>/temperature_ladder')
    p.add_argument('--engines', nargs='+', choices=list(ENGINES), default=list(ENGINES))
    p.add_argument('--outdir', default=str(base / 'figures' / 'temperature_ladder'))
    p.add_argument('--discard_ps', type=float, default=100.0, help='equilibration that is not analysed')
    p.add_argument('--discard_ps_amaro', type=float, default=50.0, help='same, for the AMARO runs')
    p.add_argument('--plateau_ps', type=float, nargs='+', default=list(PLATEAU_PS),
                   help='block lengths whose largest SEM is the error of <T>')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    groups = analyse(load(args.base, args.device, args.engines, args.discard_ps, args.discard_ps_amaro), args.plateau_ps, np.random.default_rng(0))

    plot_against_T(groups, 'mean_T', r'$\langle T \rangle - T_{target}$ (K)', outdir, 'ladder_mean_T',
                   reference=0.0, symmetric=True)
    plot_against_T(groups, 'sigma', r'$\sigma_T\,/\,\sigma_T^{canonical}$', outdir, 'ladder_sigma', reference=1.0)
    plot_distribution(groups, outdir)
    plot_block_curve(groups, outdir)
    plot_against_T(groups, 'epot', 'Mean potential energy (kcal/mol)', outdir, 'ladder_epot',
                   engines=tuple(CG_ENGINES))
    plot_against_T(groups, 'rmsd_mean', r'Mean C$\alpha$ RMSD (Å)', outdir, 'ladder_rmsd')
    plot_against_T(groups, 'angles', f'Frames with angle > {ANGLE_DEG:g}° (%)', outdir, 'ladder_angles',
                   engines=tuple(CG_ENGINES))

    rows = table(groups)
    with open(outdir / 'ladder.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(outdir / 'ladder.csv')

    print(f"\n{'protein':8s} {'T':>4s} {'engine':9s} {'rep':>4s} {'<T>-T':>7s} {'err':>5s} {'z':>6s} "
          f"{'sigma':>6s} {'no spk':>6s} {'spikes':>6s} {'max T':>6s} {'KS p':>6s} {'Epot':>9s} {'drift':>6s} {'err':>5s} {'RMSD':>6s} {'angle %':>8s}")
    for r in rows:
        print(f"{r['protein']:8s} {r['target_T']:4.0f} {r['engine']:9s} {r['replicas']:4d} "
              f"{r['mean_T_minus_target']:7.2f} {r['mean_T_err']:5.2f} {r['z_target']:6.2f} "
              f"{r['sigma_over_canonical']:6.3f} {r['sigma_no_spikes']:6.3f} {r['spikes']:6d} {r['max_T']:6.0f} {r['ks_p']:6.3f} "
              f"{r['epot']:9.2f} {r['epot_drift']:6.2f} {r['epot_drift_err']:5.2f} {r['rmsd']:6.2f} {r['pct_frames_angle']:8.2f}")
