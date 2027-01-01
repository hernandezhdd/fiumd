'''
Where the time of one FiuMD step goes, for the mixed batches of bench_batch_timing.py.

bench_batch_timing.py measures how long a step takes; this script splits it.
For every (system set, M, config):

  1. ms/step without the profiler, timed as in bench_batch_timing.py. The profiler inflates the CPU
     time, so this is the reference number.
  2. GPU busy time per step: sum of the kernel durations.
  3. overhead = (1) - (2): time the GPU waits for Python and for kernel launches.
  4. kernels and CPU<->GPU synchronizations per step.
  5. the same per region, in SELF time (without the regions nested inside):

       integrator (VV)         position and velocity updates
       pair geometry           distances, unit vectors and minimum image
       forces: zero_           reset of energy and forces
       force: Bond, ...        each prior, with its index_add_
       NNP: forward            forward pass of the network, neighbour search included
       NNP: autograd + rest    backward pass, copies and accumulation
       thermostat              Langevin step

A kernel belongs to the region that was open when the CPU launched it. The nesting
reported by the profiler is not used: torch.autograd.grad runs the backward pass in
another thread, outside the region that called it.

System sets, same states as in bench_batch_timing.py for a given M and seed:
  het                     M systems, M/4 of each protein
  cln, trp, bbl, lambda   the M/4 replicas of that protein alone

    python benchmark/profiling_gpu_step.py --check          # smoke test, writes nothing
    python benchmark/profiling_gpu_step.py                  # het, M = 4 32 128 512
    python benchmark/profiling_gpu_step.py --systems het cln lambda --M 32 128
    python benchmark/profiling_gpu_step.py --M 4 --trace    # open the trace in https://ui.perfetto.dev

Writes to --outdir:
  config.json              arguments, commit, GPU and checkpoint MD5
  profiling_summary.csv    one row per (system set, M, config)
  profiling_regions.csv    one row per region of each of them
  trace_*.json             with --trace only, tens of MB each
'''
import argparse
import gc
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function, schedule

sys.path.insert(0, str(Path(__file__).resolve().parent))
from heterogeneous_ensemble import REPO_ROOT, PRECISIONS, NNP_CHOICES, DEFAULT_NNP, load_molecules, load_nnp, nnp_info, set_numerics, runtime_info
from bench_batch_timing import (SPECIES, DT, GAMMA, TEMP, het_composition, initial_state, species_state,
                                          fiumd_engine, time_full_steps)

STEP = 'step'

# CUDA runtime calls that block the CPU until the GPU is done. aten::_local_scalar_dense
# (.item()) is left out: it calls cudaStreamSynchronize and would be counted twice
SYNCS = {'cudaStreamSynchronize', 'cudaDeviceSynchronize', 'cudaEventSynchronize', 'cudaMemcpy'}

# GPU busy fraction below which the step is called overhead bound, and above which it
# is called compute bound. Reading aids, not physical limits
OVERHEAD_BOUND = 0.5
COMPUTE_BOUND = 0.8

# Profiled steps discarded before recording: they pay the start-up of the profiler
PROFILER_WAIT, PROFILER_WARMUP = 1, 2


def install_regions(eng):
    '''
    Opens a record_function around every stage of the step, without touching fiumd.
    Modules get forward hooks; the two ensemble methods are wrapped on the instance.
    Returns the region names and the hook handles. The NNP is shared by all the
    engines, so its hooks have to be removed after each measurement
    '''
    ens = eng['ensemble']
    names, handles = {STEP}, []

    def mark_module(module, name):
        opened = []

        def before(_module, _args):
            region = record_function(name)
            region.__enter__()
            opened.append(region)

        def after(_module, _args, _out):
            opened.pop().__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(before))
        handles.append(module.register_forward_hook(after))
        names.add(name)

    def mark_method(method, name):
        original = getattr(ens, method)

        def wrapped(*args, **kwargs):
            with record_function(name):
                return original(*args, **kwargs)

        setattr(ens, method, wrapped)
        names.add(name)

    mark_module(eng['integrator'], 'integrator (VV)')
    mark_module(eng['thermostat'], 'thermostat')
    mark_method('_update_pairs_geometry_', 'pair geometry')
    # compute_forces holds every force; its self time is zero_energy_ and zero_forces_
    mark_method('compute_forces', 'forces: zero_')

    for f in ens.force_modules:
        if f.name == 'TorchMDNet':
            # The network forward is nested inside; what is left is the backward pass
            mark_module(f, 'NNP: autograd + rest')
            mark_module(f.model, 'NNP: forward')
        else:
            mark_module(f, f'force: {f.name}')

    return names, handles


def analyse(prof, names):
    '''
    Kernels, CPU time and syncs of the innermost region open at each instant.
    Returns (regions, totals), per step
    '''
    events = prof.events()
    windows = [(e.time_range.start, e.time_range.end, e.name) for e in events
               if e.device_type == DeviceType.CPU and e.name in names]
    nsteps = sum(w[2] == STEP for w in windows)
    if nsteps == 0:
        raise RuntimeError('the profiler recorded no step')

    def innermost(start, end):
        '''
        Shortest window that covers [start, end] and is longer than it
        '''
        around = [w for w in windows if w[0] <= start and end <= w[1] and w[1] - w[0] > end - start]
        return min(around, key=lambda w: w[1] - w[0]) if around else None

    cpu, gpu = defaultdict(float), defaultdict(float)
    kernels, syncs = defaultdict(int), defaultdict(int)

    # Self CPU time: every window minus the ones directly inside it
    for w in windows:
        cpu[w[2]] += w[1] - w[0]
        parent = innermost(w[0], w[1])
        if parent is not None:
            cpu[parent[2]] -= w[1] - w[0]

    for e in events:
        # 'Activity Buffer Request' is internal to the profiler and repeats kernels
        if e.device_type != DeviceType.CPU or e.name == 'Activity Buffer Request':
            continue
        if not e.kernels and e.name not in SYNCS:
            continue
        w = innermost(e.time_range.start, e.time_range.start)
        if w is None:
            continue
        gpu[w[2]] += sum(k.duration for k in e.kernels)
        kernels[w[2]] += len(e.kernels)
        syncs[w[2]] += e.name in SYNCS

    # Nearly all the GPU time has to be in some region, and none of it twice
    assigned = sum(gpu.values())
    on_gpu = sum(e.time_range.end - e.time_range.start for e in events
                 if e.device_type == DeviceType.CUDA and not getattr(e, 'is_user_annotation', False))
    if on_gpu > 0 and not 0.95 <= assigned / on_gpu <= 1.05:
        print(f'  WARNING: the regions add up to {100 * assigned / on_gpu:.0f}% of the GPU time')

    regions = {n: dict(cpu_ms=cpu[n] / nsteps / 1000,
                       gpu_ms=gpu[n] / nsteps / 1000,
                       gpu_pct=100 * gpu[n] / assigned if assigned else np.nan,
                       kernels=kernels[n] / nsteps,
                       syncs=syncs[n] / nsteps) for n in names}
    totals = dict(profiled_steps=nsteps,
                  ms_profiled=sum(w[1] - w[0] for w in windows if w[2] == STEP) / nsteps / 1000,
                  gpu_ms=assigned / nsteps / 1000,
                  kernels=sum(kernels.values()) / nsteps,
                  syncs=sum(syncs.values()) / nsteps)
    return regions, totals


def measure(commons, state, model, dev, device, dtype, args, trace_path=None):
    '''
    One engine: timed first without the profiler and without marks, then profiled
    '''
    eng = fiumd_engine(commons, state, model, device, dtype)
    ms, peak_mem = time_full_steps(eng['step'], args.nsteps, args.n_repeats, args.warmup, dev)

    activities = [ProfilerActivity.CPU]
    if dev.type == 'cuda':
        activities.append(ProfilerActivity.CUDA)

    def save_trace(prof):
        if trace_path is not None:
            prof.export_chrome_trace(str(trace_path))

    names, handles = install_regions(eng)
    try:
        with profile(activities=activities, on_trace_ready=save_trace,
                     schedule=schedule(wait=PROFILER_WAIT, warmup=PROFILER_WARMUP, active=args.nsteps_prof,
                                       repeat=1)) as prof:
            for _ in range(PROFILER_WAIT + PROFILER_WARMUP + args.nsteps_prof):
                with record_function(STEP):
                    eng['step']()
                prof.step()
            if dev.type == 'cuda':
                torch.cuda.synchronize()
    finally:
        for h in handles:
            h.remove()

    regions, totals = analyse(prof, names)
    ms_median = float(np.median(ms))
    has_gpu = totals['gpu_ms'] > 0
    totals.update(ms_median=ms_median, ms_min=float(ms.min()), ms_max=float(ms.max()), peak_mem_mb=peak_mem,
                  overhead_ms=ms_median - totals['gpu_ms'] if has_gpu else np.nan,
                  gpu_fraction=totals['gpu_ms'] / ms_median if has_gpu else np.nan)
    totals['diagnosis'] = diagnosis(totals, regions)
    return regions, totals


def diagnosis(totals, regions):
    fraction = totals['gpu_fraction']
    if not np.isfinite(fraction):
        return 'no GPU data'
    top = max(regions, key=lambda n: regions[n]['gpu_ms'])
    kind = 'overhead bound' if fraction < OVERHEAD_BOUND else 'mixed' if fraction < COMPUTE_BOUND else 'compute bound'
    return f"{kind}: GPU busy {100 * fraction:.0f}% of the step; largest region {top} ({regions[top]['gpu_pct']:.0f}%)"


def print_table(title, regions, t):
    print(f'\n=== {title} ===')
    print(f"  ms/step        {t['ms_median']:9.3f}  ({t['ms_min']:.3f}-{t['ms_max']:.3f}; "
          f"{t['ms_profiled']:.3f} with the profiler)")
    print(f"  GPU busy       {t['gpu_ms']:9.3f} ms")
    print(f"  overhead       {t['overhead_ms']:9.3f} ms")
    print(f"  kernels/step   {t['kernels']:9.0f}")
    print(f"  syncs/step     {t['syncs']:9.1f}")
    # CPU times are inflated by the profiler: compare regions, do not add them to ms/step
    print(f"\n  {'region (self)':<24}{'CPU ms*':>9}{'GPU ms':>9}{'GPU %':>7}{'kernels':>9}{'syncs':>7}")
    for n in sorted(regions, key=lambda n: (-regions[n]['gpu_ms'], -regions[n]['cpu_ms'])):
        r = regions[n]
        print(f"  {n:<24}{r['cpu_ms']:9.3f}{r['gpu_ms']:9.3f}{r['gpu_pct']:7.1f}{r['kernels']:9.0f}{r['syncs']:7.1f}")
    print('  * with the profiler on')
    print(f"  -> {t['diagnosis']}", flush=True)


def write_config(args, outdir):
    '''
    Everything needed to repeat the run, written before it starts
    '''
    import fiumd

    config = dict(vars(args))
    config.update(nnp_info(args))
    config.update(runtime_info())
    config.update(dt_fs=DT, gamma=GAMMA, temp=TEMP)
    config['fiumd_commit'] = subprocess.run(['git', '-C', str(Path(fiumd.__file__).parent), 'rev-parse', 'HEAD'],
                                            capture_output=True, text=True).stdout.strip() or None
    config['torch_version'] = torch.__version__
    config['gpu'] = torch.cuda.get_device_name(0) if args.device.startswith('cuda') else None
    config['date'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(outdir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)


if __name__ == '__main__':

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--systems', nargs='+', choices=['het'] + SPECIES, default=['het'])
    p.add_argument('--M', type=int, nargs='+', default=[4, 32, 128, 512], help='systems of the mixed batch, as in bench_batch_timing.py')
    p.add_argument('--config', choices=['priors', 'nnp', 'both'], default='both',
                   help='priors only, priors + NNP, or one after the other')
    p.add_argument('--nsteps', type=int, default=100, help='steps per timing block, without the profiler')
    p.add_argument('--n_repeats', type=int, default=5)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--nsteps_prof', type=int, default=20, help='steps averaged with the profiler on')
    p.add_argument('--nnp', choices=NNP_CHOICES, default=DEFAULT_NNP)
    p.add_argument('--precision', choices=list(PRECISIONS), default='float32')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--datos_dir', default=str(REPO_ROOT / 'datos'))
    p.add_argument('--outdir', default=str(REPO_ROOT / 'results' / 'v0.2' / 'profiling'))
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--trace', action='store_true', help='save the trace of every measurement')
    p.add_argument('--check', action='store_true', help='M = 4 and a few steps, writes nothing')

    args = p.parse_args()
    set_numerics()
    
    if args.check:
        args.M, args.nsteps, args.n_repeats, args.warmup, args.nsteps_prof, args.trace = [4], 5, 2, 2, 3, False
    if any(M <= 0 or M % 4 for M in args.M):
        sys.exit(f'--M must be a positive multiple of 4, got {args.M}')
    if min(args.nsteps, args.n_repeats, args.nsteps_prof) < 1:
        sys.exit('--nsteps, --n_repeats and --nsteps_prof must be at least 1')

    dev = torch.device(args.device)
    dtype = PRECISIONS[args.precision]
    if dev.type != 'cuda':
        print('WARNING: without a GPU only the CPU columns mean something')

    commons = load_molecules(SPECIES, args.datos_dir)
    configs = {'priors': ['priors'], 'nnp': ['priors+nnp'], 'both': ['priors', 'priors+nnp']}[args.config]
    model = load_nnp(args.nnp, commons, args.datos_dir, args.device, False, dtype) if 'priors+nnp' in configs else None

    outdir = Path(args.outdir)
    if not args.check:
        outdir.mkdir(parents=True, exist_ok=True)
        write_config(args, outdir)

    summary, by_region = [], []
    for system in args.systems:
        for config in configs:
            for M in sorted(args.M):
                state = initial_state(commons, het_composition(M), args.seed)
                if system != 'het':
                    state = species_state(state, system)
                base = dict(systems=system, M=M, nsystems=len(state['composition']),
                            nbeads=int(state['natoms_per_system'].sum()), config=config)
                trace = outdir / f'trace_{system}_M{M}_{config}.json' if args.trace else None

                gc.collect()
                if dev.type == 'cuda':
                    torch.cuda.empty_cache()
                try:
                    regions, totals = measure(commons, state, model if config == 'priors+nnp' else None,
                                              dev, args.device, dtype, args, trace)
                except RuntimeError as e:
                    if 'out of memory' not in str(e).lower():
                        raise
                    print(f'\n=== {system} | {config} | M = {M} === out of memory, larger M skipped', flush=True)
                    summary.append(dict(base, diagnosis='out of memory'))
                    regions = None

                if regions is not None:
                    print_table(f"{system} | {config} | M = {M} ({base['nsystems']} systems, {base['nbeads']} beads)",
                                regions, totals)
                    summary.append(dict(base, **totals))
                    by_region += [dict(base, region=n, **r) for n, r in regions.items()]

                # Rewritten after every measurement, so a failure later keeps what is done
                if not args.check:
                    pd.DataFrame(summary).to_csv(outdir / 'profiling_summary.csv', index=False)
                    pd.DataFrame(by_region).to_csv(outdir / 'profiling_regions.csv', index=False)
                if regions is None:
                    break

    print('\ncheck done, nothing written' if args.check else f'\n{outdir}')
