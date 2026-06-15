import omegaconf
import wandb
import logging

log = logging.getLogger(__name__)


def setup_wandb(config):
    """Initialize a W&B run from a Hydra config.

    Flat, queryable keys are logged at the top level of wandb.config so every
    run can be filtered by backbone, fusion type, dataset, etc. in the W&B UI
    and via the analysis toolkit.
    """
    group, name = config.exp.log_dir.parts[-2:]

    # Full nested config for reproducibility
    wandb_config = omegaconf.OmegaConf.to_container(
        config, resolve=True, throw_on_missing=True
    )

    # Flat keys for easy filtering in W&B UI and fetch_runs()
    flat_keys = _extract_flat_keys(config)
    wandb_config.update(flat_keys)

    wandb.init(
        project=config.wandb.project,
        entity=config.wandb.entity,
        dir=config.exp.log_dir,
        group=group,
        name=name,
        config=wandb_config,
    )


def _extract_flat_keys(config) -> dict:
    """Pull the most-queried config fields to the top level of wandb.config."""
    flat = {}

    def _safe_get(cfg, *keys, default=None):
        try:
            val = cfg
            for k in keys:
                val = getattr(val, k)
            return val
        except Exception:
            return default

    flat["cfg.seed"] = _safe_get(config, "exp", "seed")
    flat["cfg.epochs"] = _safe_get(config, "exp", "epochs")
    flat["cfg.dataset"] = _safe_get(config, "exp", "dataset_name")
    flat["cfg.backbone"] = _safe_get(config, "models", "_target_", default="unknown")
    flat["cfg.loss"] = _safe_get(config, "loss", "_target_", default="unknown")
    flat["cfg.fusion"] = _safe_get(config, "models", "fusion", "_target_", default="concat")

    # Graph / prior type if present
    flat["cfg.graph_prior"] = _safe_get(config, "models", "graph_prior", default="learned")

    return {k: v for k, v in flat.items() if v is not None}


def log_epoch(fabric, split: str, metrics: dict, epoch: int):
    """Single logging entrypoint for epoch metrics.

    Use this instead of calling wandb.log() and fabric.log_dict() separately.
    Naming convention: {split}/{quantity}, e.g. train/loss, test/mae.
    """
    prefixed = {f"{split}/{k}": v for k, v in metrics.items()}
    prefixed["epoch"] = epoch
    fabric.log_dict(prefixed)


def log_diagnostics(fabric, metrics: dict, step: int):
    """Log model internals (gate magnitude, grad norms, etc.) under diagnostics/."""
    prefixed = {f"diagnostics/{k}": v for k, v in metrics.items()}
    prefixed["step"] = step
    fabric.log_dict(prefixed)
