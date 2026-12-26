'''
NVE energy drift: E_pot + E_kin

'''

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))
from heterogeneous_ensemble import (REPO_ROOT, PRECISIONS, NNP_CHOICES, DEFAULT_NNP, parse_composition, parse_temps, load_molecules, make_initial_state, build_fiumd, load_nnp, nnp_info, runtime_info, set_numerics)

def kinetic_energy(ens):
    '''
    (nsystems, ) in float64, so the sum adds no rounding of its own to the float32 runs
    '''

    ekin_atom = 0.5 * ens.masses.reshape(-1).double() * (ens.velocities.double() ** 2).sum(-1)

    out = torch.zeros(ens.nsystems, dtype = torch.float64, device = ekin_atom.device)

    return out.index_add_(0, ens.atom_to_system, ekin_atom)

def run_nve(commons, state, dt, nnp_model, nsteps, stride, device, dtype):
    '''
    
    time_ps(frame, ), epot and ekin (frame, system).
    Stops at the first non-finite energy
    '''
    eng = build_fiumd(commons, state, 0.0, dt, device, nnp_model, dtype)
    ens = eng['ensemble']

    steps, epot, ekin = [], [], []

    for n in range (nsteps + 1):
        if n > 0:
            eng['integrator']()
        if n % stride == 0:
            
            steps.append(n)
            epot.append(ens.energy.detach().reshape(-1).double().cpu().numpy().copy())
            ekin.append(kinetic_energy(ens).cpu().numpy())

            if not np.isfinite(epot[-1] + ekin[-1]).all():
                print (f'  non-finite energy at step {n}', flush=True)
                break

    return np.array(steps) * dt / 1000.0, np.array(epot), np.array(ekin)

def analyse(time_ps, etot, natoms):

    if not np.isfinite(etot).all():
        return np.nan, np.nan, np.nan

    slope, intercept = np.polyfit(time_ps, etot, 1)
    rms = np.sqrt(np.mean((etot - (slope* time_ps +intercept)) ** 2))

    return slope * 1000.0 / natoms, rms / natoms, np.abs(etot - etot[0]).max() / natoms 

def write_config(args, outdir):
    import fiumd

    config = dict(vars(args))
    config.update(nnp_info(args))
    config.update(runtime_info())
    config['fiumd_commit'] = subprocess.run(['git', '-C', str(Path(fiumd.__file__).parent), 'rev-parse', 'HEAD'],
                                            capture_output=True, text=True).stdout.strip() or None
    config['torch_version'] = torch.__version__
    config['gpu'] = torch.cuda.get_device_name(0) if args.device.startswith('cuda') else None
    config['date'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(outdir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)


if __name__ == '__main__':

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument('--composition', default='cln:4,trp:4,bbl:4,lambda:4')
    p.add_argument('--ps', type=float, default = 50.0, help='length of every run in ps' )

    p.add_argument('--dts', type=float, nargs='+', default=[0.25, 0.5, 1.0, 2.0], help='fs, one run each')
    p.add_argument('--save_fs', type=float, default=100.0, help='time between saved energies in fs')
    p.add_argument('--precisions', nargs='+', choices=list(PRECISIONS), default=list(PRECISIONS))
    p.add_argument('--temp', type=float, default=300.0)
    p.add_argument('--temps', default='', help='initial T by species, for example cln:300,trp:350')
    p.add_argument('--nnp', choices=NNP_CHOICES, default=DEFAULT_NNP)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--datos_dir', default=str(REPO_ROOT / 'datos'))
    p.add_argument('--outdir', default=str(REPO_ROOT / 'results' / 'v0.2' / 'nve_drift'))
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')

    args = p.parse_args()
    set_numerics()

    for dt in args.dts:     
        for name, fs in (('--save_fs', args.save_fs), ('--ps', args.ps * 1000)):
            if dt <= 0 or fs < dt or abs(fs/dt -round(fs/dt)) > 1e-6:
                sys.exit(f'{name} must be a multiple of dt {dt} fs')
    if args.ps * 1000 < 2 * args.save_fs:
        sys.exit('--ps must cover at least two saved energies')

    composition = parse_composition(args.composition)
    commons = load_molecules(composition, args.datos_dir)
    state = make_initial_state(commons, composition, parse_temps(args.temps, composition, args.temp), args.seed)
    natoms = state['natoms_per_system']

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    write_config(args, outdir)

    rows = []
    for precision in args.precisions:
        
        dtype = PRECISIONS[precision]
        model = load_nnp(args.nnp, commons, args.datos_dir, args.device, False, dtype)

        for dt in args.dts:
            t0 = time.time()
            time_ps, epot, ekin = run_nve(commons, state, dt, model, round(args.ps * 1000 / dt),
                                          round(args.save_fs / dt), args.device, dtype)
            np.savez(outdir / f'nve_drift_{precision}_dt{dt:g}.npz', time_ps=time_ps, epot=epot, ekin=ekin,
                     composition=np.array(composition), natoms=natoms, dt=dt, precision=precision)

            print(f'\n{precision}, dt {dt:g} fs ({time.time() - t0:.0f} s)')
            print(f"{'species':<8} {'mean drift':>12} {'worst |drift|':>14} {'worst rms':>12}")
            for i, key in enumerate(composition):
                drift, rms, largest = analyse(time_ps, epot[:, i] + ekin[:, i], natoms[i])
                rows.append(dict(precision=precision, dt_fs=dt, system=i, species=key, natoms=int(natoms[i]),
                                 drift_kcal_mol_ns_bead=drift, rms_kcal_mol_bead=rms, max_abs_dE_bead=largest))
            for key in dict.fromkeys(composition):
                sel = [r for r in rows if (r['precision'], r['dt_fs'], r['species']) == (precision, dt, key)]
                d = np.array([r['drift_kcal_mol_ns_bead'] for r in sel])
                print(f"{key:<8} {d.mean():>12.2e} {np.abs(d).max():>14.2e} "
                      f"{max(r['rms_kcal_mol_bead'] for r in sel):>12.2e}", flush=True)

            # Rewritten after every run, so a failure later keeps what is done
            with open(outdir / 'nve_drift.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    print(f'\n{outdir / "nve_drift.csv"}')
