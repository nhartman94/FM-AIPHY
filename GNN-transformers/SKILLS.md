# Skills

## Dataset

## Task
1) Please train a fully connection GNN and a transformer model where the node updates for the GNN use multi head attention
2) I'd like you also to train a transformer for the same task
Use the public jet set 2 dataset
https://opendata.cern.ch/record/93940 

## Relevant literature
GNN for ftag: https://cds.cern.ch/record/2811135/files/ATL-PHYS-PUB-2022-027.pdf
transformers for ftag: https://arxiv.org/pdf/2505.19689

This is the atlas flavor tagging repo, but I would prefer you write very clean code from scratch
https://gitlab.cern.ch/aft/algorithms/salt

You can update this file as you work.

## Progress

- `data.py`, `models.py`, `train.py`, `smoke_test.py` written from scratch
  (no salt/PyG dependency) -- see README.md "Code" section for the layout.
- The real dataset's HDF5 schema (`jets`/`tracks` groups, `valid` track
  mask, `HadronConeExclTruthLabelID` truth label, impact-parameter field
  names) was confirmed from https://gitlab.cern.ch/atlas/open-data/transforming-jet-flavor
  (`vars_open.md` and the example notebook). Tau-jets (label 15) are
  dropped to keep it a 3-class light/charm/bottom problem.
- Note for this cluster: torch defaults to using every visible core
  (`torch.get_num_threads()` was 72 on a 144-core login node), which makes
  these small models far *slower*, not faster -- both `smoke_test.py` and
  `train.py` cap it. Found this the hard way: an untouched `train.py` run
  hung for 13+ CPU-minutes on just 5000 jets / 2 epochs before being killed
  and fixed.
- Downloaded the "small" JetSet split (2.85GB, ~5.6M jets,
  `mc-flavtag-ttbar-small.h5`, adler32 checksum verified) to
  `/raven/ptmp/nhartman/jetset/` -- ptmp scratch, not home (home was
  already at 210GB; ptmp is also where MPCDF expects large/transient data).
  The "medium" (13GB) and "large" (85GB) splits are not downloaded.
- Added `h5py` (pip) on top of the existing `gpu_env` conda env
  (`/u/nhartman/conda-envs/gpu_env`, torch 2.0.0+cu118, python 3.9) reused
  from `tutorial_mpcdf/` rather than building a new env.
- `slurm/train_job.sbatch` + `slurm/submit_sweep.sh` submit a 4-job
  comparison (gnn, transformer, gnn --no-residual, gnn --no-layer-norm) on
  200k real jets / 15 epochs / 1 A100 each to the `gpu` partition. First
  submitted 2026-06-19 as jobs 28177012-28177015.

