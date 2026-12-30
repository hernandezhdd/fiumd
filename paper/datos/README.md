# Inputs (v0.2, multi-protein NNP)

One folder per protein: `cln` (chignolin), `trp` (Trp-cage), `bbl`, `lambda`
(lambda-repressor), plus `multiprotein/` with the network shared by all four.
Everything comes from the protein-thermodynamics dataset of Majewski et al.,
*Nat. Commun.* 14, 5739 (2023):

- <https://github.com/torchmd/torchmd-protein-thermodynamics> (topologies, prior, starting clusters)
- <https://pub.htmd.org/protein_thermodynamics_data> (embeddings, `Models.zip`, CG trajectories)

The v0.2 runs use the multi-protein checkpoint. The drivers read this folder and
`--nnp multiprotein` by default. The arXiv v1 runs used the lambda-repressor
checkpoint; for its inputs and download script, check out the tag `v0.1.0`.

## Getting the files

The `.psf` files are in git, with the bead masses set to 12.0.
From `paper/`:

```bash
python datos/download_data.py
python benchmark/check_benchmark_data.py --fix --deep
```

The first command writes the prior, the starting structures and the embeddings
of each protein, and `multiprotein/model.ckpt` from `Models.zip`. The second command
writes `multiprotein/model_modified.ckpt` (these checkpoints keep the reduction
in `reduce_op`, while TorchMD-Net 3 reads `aggr`) and checks that every file
opens and is consistent with the topology.

## Files read by the drivers

| File (`<m>` = cln, trp, bbl, lambda; `<long>` = chignolin, trpcage, bbl, lambda) | Source |
|---|---|
| `<m>/<m>.psf` | `Tutorials/topology/`, with the bead masses changed from 0.0 to 12.0 |
| `<m>/<m>_prior_force_field.yaml` | `Tutorials/prior_force_field.yaml`, the same file for all four |
| `<m>/<m>_kcenters_32clusters_coords.xtc` | `Tutorials/starting_xtc/`, source of the initial states |
| `<m>/<long>_ca_embeddings.npy` | `training_data/`; checked against the psf atom types, which the drivers use |
| `multiprotein/model.ckpt`, `model_modified.ckpt` | `Models.zip`, multi-protein model (graph network, cutoff 3–12 Å, 4 layers, 18 RBF) |

**Masses.** The upstream `.psf` files give every bead mass 0.0. TorchMD takes
the masses from the topology before the YAML file, so the initial velocities
come out infinite.

**Prior.** Bonds, the r⁻⁶ CG repulsion and one general dihedral; no angles. As
in the official setup, the prior has no cutoff.

**Embeddings.** The drivers map each psf atom type to an embedding
(`EMBEDDINGS` in `benchmark/heterogeneous_ensemble.py`). For these four proteins
that map is the numbering of the training data. Other proteins of the dataset
number I, K, L and R differently (a3D, Protein B, Protein G, villin), so a new
protein needs its `.npy` checked first. An older Trp-cage file with K, L and R
renumbered circulates (MD5 `5706566548fd3b48a3c6be3af41ef3e0`); do not use it.

## Other files

- `cgtraj_multiprotein/`: the multi-protein CG trajectories of Majewski et al.
  (32 per protein, `traj_xtc/traj_N/traj_N.xtc`, ~1.3 GB). Reference for the
  structural comparison; not read by the drivers and not in git.
- `experimental_structures/`: native structures (2WXC, CLN025, 1LMB, 2JOF).
- `PROTOCOLO_MAJEWSKI2023.md`: notes on the training and simulation protocol.

## Checksums (MD5)

```
3aec29814e86992229eb86f17c0b9aa3  */<m>_prior_force_field.yaml   (all four)
7ad311707ac8ce04fdece00e5d982d82  cln/cln.psf
3ac77354aec90439bfbc4785586bc504  trp/trp.psf
995a825daf2861549f1b7e285d8e0daf  bbl/bbl.psf
18517b3f24d4d69717eda5132d0ec009  lambda/lambda.psf
0b7049b58da95a5e2ab277285f163605  cln/cln_kcenters_32clusters_coords.xtc
938d20f79087431bcd65b4b695279e1a  trp/trp_kcenters_32clusters_coords.xtc
75cd0125e6cecc99072104827a20fba3  bbl/bbl_kcenters_32clusters_coords.xtc
85f666a0a3b4856f463f7c289bb89ea9  lambda/lambda_kcenters_32clusters_coords.xtc
5cc21968e3aa57dde24135573e14d312  cln/chignolin_ca_embeddings.npy
5dc99e92fa6cca00735c9e3681a5192f  trp/trpcage_ca_embeddings.npy
85cb6b6c263c1a62764b0b6543665fed  bbl/bbl_ca_embeddings.npy
14bbc454996ebfa45999eef548b55661  lambda/lambda_ca_embeddings.npy
264f0912bc3e896ef887e55683fdc840  multiprotein/model.ckpt
ef5edb7192653037560edabb7fd4232f  multiprotein/model_modified.ckpt
```
