# Reproducing the FiuMD paper

Scripts and inputs behind *FiuMD: heterogeneous batching for coarse-grained
molecular dynamics with neural network potentials*.

This page describes v0.2, where the four proteins share the multiprotein network
of Majewski et al. (2023). The arXiv v1 paper used the lambda-repressor network:
to reproduce it, check out the tag `v0.1.0` and follow the README there.

## Layout

```
paper/
  benchmark/   drivers (simulations, tests, timing) and figure scripts
  datos/       inputs, one folder per protein (see datos/README.md)
  results/     raw outputs; not in git, download from Zenodo (see below)
```

Run every command from `paper/`. The scripts resolve `datos/` and `results/`
relative to this folder.

## Environment

Tested stack: Python 3.10.18, PyTorch 2.13.0+cu130 (CUDA 13.0), TorchMD 1.1.2,
TorchMD-Net 3.0.3, MoleculeKit, on one NVIDIA RTX 5060 Ti. TorchMD is needed
only for the reference runs (`--engine torchmd`, the B=1 force checks and the
`torchmd_seq` timing mode).

```bash
pip install -e ..            # FiuMD, from the repository root
pip install torchmd==1.1.2 scipy matplotlib pandas
```

## Inputs

```bash
python datos/download_data.py                          # ~45 MB, a few minutes
python benchmark/check_benchmark_data.py --fix --deep  # writes model_modified.ckpt, checks every file
```

`datos/README.md` lists the source and MD5 checksum of every input file. All
runs use one checkpoint, `--nnp multiprotein`, which is the default.

## Figures

| Fig. | Content | Driver(s) → raw output | Figure script → PNG |
|---|---|---|---|
| 3 | Energy and force agreement in a mixed batch (float64) | `test_batch_forces.py` → `results/v0.2/batch_forces/` | `fig_batch_agreement.py` → `energy_all_nnp.png`, `forces_all_nnp.png` |
| 4 | Deterministic trajectories, image contacts | `test_batch_trajectories.py` → `results/v0.2/batch_trajectories/` | `fig_batch_agreement.py` → `nve_images_fiumd.png`, `nve_final.png` |
| 5, 6 | Mean and width of the kinetic temperature | `run_temperature_ladder.sh` → `results/v0.2/<engine>/temperature_ladder/` | `fig_temperature_ladder.py` → `ladder_mean_T.png`, `ladder_sigma.png` |
| 7 | Wall time and speedup of a mixed job | `bench_batch_timing.py` → `results/v0.2/batch_timing/` | `fig_batch_timing.py` → `timing_step_time.png`, `timing_speedup.png` |

Figs. 1 and 2 are schematics and use no data.

### Fig. 3: energies and forces

```bash
python benchmark/test_batch_forces.py --composition cln:32,trp:16,bbl:8,lambda:4 \
    --boxes data report tight --nnp multiprotein --precision float64 --seed 0 \
    --outdir results/v0.2/batch_forces
```

### Fig. 4: deterministic trajectories

```bash
python benchmark/test_batch_trajectories.py --composition cln:32,trp:16,bbl:8,lambda:4 \
    --boxes report images --images_composition cln:3,trp:16,bbl:8,lambda:4 \
    --steps 1000 --temps cln:300,trp:350,bbl:370,lambda:400 \
    --nnp multiprotein --precision float64 --seed 0 --outdir results/v0.2/batch_trajectories
```

Figures 3 and 4 together

```bash
python benchmark/fig_batch_agreement.py --fuerzas results/v0.2/batch_forces \
    --nve results/v0.2/batch_trajectories --outdir results/v0.2/figures/batch_agreement
```

### Figs. 5 and 6: temperature ladder

Each engine runs on its own and writes in its own folder, `results/v0.2/<engine>/temperature_ladder/`:

```bash
bash benchmark/run_temperature_ladder.sh fiumd       # CG model, mixed batches in FiuMD
bash benchmark/run_temperature_ladder.sh torchmd     # CG model, one batch per protein in TorchMD
bash benchmark/run_temperature_ladder.sh amaro       # AMARO, mixed batches in FiuMD
bash benchmark/run_temperature_ladder.sh amaro_ref   # AMARO, one batch per protein in FiuMD
```

All of them follow the same Latin square: four runs with the four temperatures
at once, one per protein, and 8 replicas per protein. FiuMD and TorchMD start
from the same initial state. The CG runs last 1 ns (cln, trp) and 500 ps (bbl,
lambda); the AMARO runs, 200 ps. The script skips the finished runs and resumes
the interrupted ones; `CHECK=1` runs a 4-step smoke test.

The AMARO inputs are written by `python benchmark/prepare_amaro_data.py`.

```bash
python benchmark/fig_temperature_ladder.py    # results/v0.2/figures/temperature_ladder/; skips the missing engines
```

The timings of the ladder runs are not a benchmark. The paper takes timings only from
`bench_batch_timing.py`.

### Fig. 7: timing

```bash
python benchmark/bench_batch_timing.py --nnp multiprotein --precision float32 --seed 0 \
    --outdir results/v0.2/batch_timing
python benchmark/fig_batch_timing.py --timing results/v0.2/batch_timing --outdir results/v0.2/batch_timing/figures
```

Defaults: M = 4…512 systems (M/4 per protein), 20 warm-up steps, five
synchronized 100-step blocks per mode. `--check` runs a 10-step smoke test.

### Energy drift and time per step

```bash
python benchmark/nve_drift.py             # results/v0.2/nve_drift/
python benchmark/profiling_gpu_step.py    # results/v0.2/profiling/
```

`nve_drift.py` measures the NVE energy drift in float32 and float64 for several
time steps. `profiling_gpu_step.py` splits the GPU time of one step by region.

## Raw outputs

The raw outputs behind Figs. 3–7 of arXiv v1 are archived on Zenodo, one folder per figure
(**DOI: TODO**). Unpack the archive here, in `paper/`, and rebuild the figures
without rerunning the simulations:

```bash
python benchmark/fig_batch_agreement.py --fuerzas fiumd-v0.1.0-results/fig1_forces \
    --nve fiumd-v0.1.0-results/fig2_nve --outdir figures
python benchmark/fig_temperature_ladder.py --base fiumd-v0.1.0-results/fig3_temperature \
    --discard_ps 50 --plateau_ps 10 25 50 --outdir figures
python benchmark/fig_batch_timing.py --timing fiumd-v0.1.0-results/fig4_timing --outdir figures
```
