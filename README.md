# moment-spatiotemporal

**Research question:** When does explicit graph structure over channels improve time-series reconstruction beyond what a pre-trained foundation model alone achieves — and can we measure that benefit precisely?

This project fuses the [MOMENT](https://github.com/moment-timeseries-foundation-model/moment) time-series foundation model with graph neural networks (GCN) operating over the channel dimension, and studies the conditions (dataset synergy, graph prior quality, IC distance) under which the graph branch genuinely helps.

---

## Pipeline

```text
Input (B, C, T)
    │
    ├─── MOMENT (frozen / LoRA) ──────────────► h_moment (B, C, P, d_model)
    │                                                │
    └─── ChannelGCN (learned / prior adj.) ──► h_gcn ─┤  gate * Proj(h_gcn)
                                                       │
                                             h_fused = h_moment + gate * Proj(h_gcn)
                                                       │
                                             ReconstructionMLP ──► recon (B, C, T)
```

`gate` is a scalar parameter initialised to 0.  At training start the model is
identical to MOMENT-only.  Training opens the gate when the graph branch
reduces loss.  `diagnostics/gate_magnitude` is logged every epoch — this is the
primary diagnostic for graph utility.

---

## Repo map

```text
src/
  experiment/         # run() functions called by Hydra
    train_joined_gcn_moment_reconstruction.py   <- main training loop
    finetune_moment_reconstruction.py
    moment_reconstruction.py
    generate_linear_system_dataset.py
    train_sequential_gnn_moment_reconstruction.py
    train_joined_gcn_moment_forecasting.py

  models/
    gated_fusion.py           <- GatedResidualReconstructor  (Phase-3 model)
    concat_head_reconstruction.py  <- ModularReconstructor   (baseline)
    moment_gcn.py             <- MOMENTGCNReconstructor       (earlier design)
    joined_gcn_moment.py      <- SpatialGNN / PatchReconstructor
    moment_wrapper.py
    mutual_information_gnn.py
    gnn_{basic,enhanced,gat,temporal_reconstructor}.py
    sequential_head_reconstruction.py

  dataset/
    linear.py          <- Stable Spiral (synthetic, main benchmark)
    lmc.py             <- Linear Model of Coregionalization
    sere.py
    weather2k.py
    hungary_chickenpox.py

  loss/                <- MSE, MAE, cosine, spectral-consistency, Sinkhorn, KL
  metric/              <- LossVsICDistance, LossVsPercentage, NoiseSensitivity, ...
  utils/               <- wandb.py (setup_wandb, log_epoch, log_diagnostics)
                          hydra.py, checkpointing.py

  analysis/            <- W&B cross-run toolkit
    runs.py            <- fetch_runs, fetch_history, fetch_artifact_arrays
    plotting.py        <- grid_compare, plot_loss_vs_ic, acceptance_curves, ...

configs/
  train_joined_gcn_moment_reconstruction.yaml   <- main training config
  models/
    gated_fusion.yaml          <- GatedResidualReconstructor
    concat_head_reconstruction.yaml
    moment_gcn.yaml
    ...
  dataloader/{linear,lmc,weather2k,hungary_chickenpox}/
  loss/, metric/, optimizer/, fabric/, wandb/

notebooks/
  compare_runs.ipynb   <- fetch -> filter -> grid_compare demo

momentfm/              <- vendored MOMENT foundation model (do not edit)
```

---

## Experiments

All experiments are launched via `python src/main.py --config-name=<config>`.
Hydra writes outputs to `outputs/<date>/<time>/` and logs to W&B project
`moment-spatiotemporal`.

### Gated fusion (Phase 3 — primary experiment)

```bash
python src/main.py --config-name=train_joined_gcn_moment_reconstruction \
  models=gated_fusion \
  exp.epochs=50 \
  train_dataloader.dataset.synthetic_params.num_trajectories=1000
```

Watch `diagnostics/gate_magnitude` in W&B.  If it stays near 0, the graph
branch is not helping — that is the diagnostic for the null result.

### MOMENT-only baseline

```bash
python src/main.py --config-name=moment_reconstruction
```

### Modular concat baseline

```bash
python src/main.py --config-name=train_joined_gcn_moment_reconstruction \
  models=concat_head_reconstruction
```

### MOMENT fine-tune

```bash
python src/main.py --config-name=finetune_moment_reconstruction
```

### Smoke test (CPU, tiny dataset — CI canary)

```bash
python src/main.py --config-name=train_joined_gcn_moment_reconstruction \
  models=gated_fusion \
  train_dataloader.dataset.synthetic_params.num_trajectories=8 \
  test_dataloader.dataset.synthetic_params.num_trajectories=8 \
  exp.epochs=1 \
  fabric=single_gpu
```

---

## Setup

```bash
conda env create -f environment.yml
conda activate moment-spatiotemporal
pip install -e .          # installs the vendored momentfm package
```

> **PyTorch Geometric wheels** must match your CUDA version.
> See [https://data.pyg.org/whl/](https://data.pyg.org/whl/) and update `torch-scatter` / `torch-sparse`
> in `environment.yml` accordingly.

**Data:** datasets are not stored in this repo (see `.gitignore`).
Download or symlink them into `data/` before running real-data experiments.
Synthetic datasets (linear, LMC) are generated on-the-fly.

---

## Cross-run analysis

After running experiments, open `notebooks/compare_runs.ipynb` to:

1. Fetch all finished runs from W&B
2. Filter by backbone / dataset / graph prior
3. Plot `grid_compare` (loss + MAE side by side), gate magnitude, loss-vs-IC
   scatter, and acceptance curves — all on shared axes with stable colors

Or use the API directly:

```python
from analysis.runs import fetch_runs, fetch_history
from analysis.plotting import grid_compare

df = fetch_runs(filters={"config.cfg.cfg.dataset": "linear"})
history = fetch_history(df["id"].tolist(),
                        keys=["train/loss", "test/loss",
                               "diagnostics/gate_magnitude"])
history["group"] = history["run_id"].map(df.set_index("id")["group"])
fig = grid_compare(history, ["train/loss", "test/loss",
                              "diagnostics/gate_magnitude"], group_by="group")
```

---

## Key metrics (W&B naming)

| Key                          | Meaning                                     |
| ---------------------------- | ------------------------------------------- |
| `train/loss`, `test/loss`    | Primary reconstruction loss (epoch avg)     |
| `train/mae`, `test/mae`      | MAE (epoch avg)                             |
| `diagnostics/gate_magnitude` | abs(gate) — graph branch contribution       |
| `final/loss_vs_ic_*`         | Loss-vs-IC-distance analysis (end of run)   |
| `final/loss_vs_percentage_*` | Acceptance-rate curves                      |
| `cfg.*`                      | Flat config keys for W&B filtering          |

---

## Vendored dependency

`momentfm/` is a vendored copy of the MOMENT foundation model
(AutonLab/MOMENT-1-large, ICML 2024).  It is kept here for reproducibility
and should not be edited.  The pre-trained weights are downloaded from
HuggingFace Hub at runtime.
