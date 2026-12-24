"""Minimal FiuMD example: AMARO v1 heavy-atom ("noh") chignolin and Trp-cage in one batch.

Pure neural-network potential (TensorNet, no classical priors: ``force_terms=[]``),
non-periodic (``box=None``), zero classical pair list (``ensemble.n_pairs == 0``),
Velocity Verlet with a Langevin thermostat and a different temperature per protein.

Needs the prepared AMARO v1 inputs under ``paper/datos/amaro``:

    python paper/benchmark/amaro/prepare_amaro_data.py --species cln trp
    python examples/amaro_noh.py --datos paper/datos/amaro
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from moleculekit.molecule import Molecule
from torchmdnet.models.model import load_model

from fiumd.ensembles import Ensemble
from fiumd.integrator import LangevinThermostat, VelocityVerletIntegrator
from fiumd.parameters import Parameters
from fiumd.systems import System

BOLTZMANN = 0.001987191  # kcal/mol/K

# protein -> target temperature in K
PROTEINS = {"cln": 300.0, "trp": 350.0}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--datos", default="paper/datos/amaro")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--dt", type=float, default=1.0, help="fs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    datos = Path(args.datos)
    ckpt = datos / "amaro_v1.0.ckpt"
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt}. Run:\n"
            f"  python paper/benchmark/amaro/prepare_amaro_data.py --species cln trp"
        )

    dtype, device = torch.float32, args.device
    torch.manual_seed(0)

    systems, coords_list, emb_list, temps = [], [], [], []
    for key, temp in PROTEINS.items():
        sdir = datos / key
        mol = Molecule(str(sdir / f"{key}_noh.pdb"))
        mol.read(str(sdir / f"{key}_noh.psf"))
        # NNP-only: no classical force field or pair list needed
        params = Parameters(None, mol, terms=[], precision=dtype, device=device)
        systems.append(System(molecule=mol, force_terms=[], params=params, box=None))
        coords_list.append(np.load(sdir / f"{key}_minimized_coords.npy"))
        # NOH bead species IDs (CH0..SH1 -> 1..12)
        emb_list.append(np.load(sdir / f"{key}_noh_embeddings.npy"))
        temps.append(temp)

    # One shared AMARO v1 TensorNet for both proteins; FiuMD takes -dE/dR via autograd
    model = load_model(str(ckpt), derivative=False, max_num_neighbors=128)
    bead_ids = torch.tensor(np.concatenate(emb_list), dtype=torch.long, device=device)

    ensemble = Ensemble(
        systems,
        device=device,
        dtype=dtype,
        nnp_model=model.to(device, dtype=dtype),
        nnp_embeddings=bead_ids,
    )
    assert ensemble.n_pairs == 0
    ensemble.to(device).eval()

    # Concatenated positions and Maxwell-Boltzmann initial velocities: (N_total, 3)
    pos = torch.tensor(np.concatenate(coords_list), dtype=dtype, device=device)
    t_per_bead = torch.cat(
        [torch.full((s.natoms,), t) for s, t in zip(systems, temps)]
    ).to(device, dtype)
    masses = ensemble.masses.reshape(-1, 1)
    vel = torch.sqrt(BOLTZMANN * t_per_bead.unsqueeze(1) / masses) * torch.randn_like(pos)
    ensemble.set_positions(pos)  # also computes initial forces
    ensemble.set_velocities(vel)

    dt = torch.full((len(systems),), args.dt, dtype=dtype, device=device)
    verlet = VelocityVerletIntegrator(dt=dt, ensemble=ensemble).to(device).eval()
    thermostat = LangevinThermostat(
        gamma=1.0,
        temperature=torch.tensor(temps, dtype=dtype, device=device),
        dt=dt,
        ensemble=ensemble,
    ).to(device).eval()

    report_every = max(1, args.steps // 10)
    for step in range(1, args.steps + 1):
        verlet()
        thermostat()
        if step % report_every == 0 or step == args.steps:
            ekin = 0.5 * (masses * ensemble.velocities ** 2).sum(-1)
            t_kin = [
                float(2 * e.sum() / (3 * len(e) * BOLTZMANN))
                for e in ensemble.split_by_system(ekin)
            ]
            print(
                f"step {step:5d}  E_pot "
                + "  ".join(f"{e:9.2f}" for e in ensemble.energy.tolist())
                + "  kcal/mol   T_kin "
                + "  ".join(f"{t:6.1f}" for t in t_kin)
                + "  K"
            )

    final = ensemble.split_by_system(ensemble.positions)
    print("final positions:", [tuple(x.shape) for x in final])


if __name__ == "__main__":
    main()
