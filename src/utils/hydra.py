from pathlib import Path
from omegaconf import DictConfig, OmegaConf


def extract_output_dir(config: DictConfig) -> Path:
    """
    Extracts path to output directory created by Hydra as pathlib.Path instance
    """
    date = "/".join(list(config._metadata.resolver_cache["now"].values()))
    output_dir = Path.cwd() / "outputs" / date
    return output_dir


def preprocess_config(config):
    """
    Sets config.exp.log_dir to date extracted from metadata.
    """
    config.exp.log_dir = extract_output_dir(config)


def save_config(config: DictConfig, path: Path) -> None:
    """Persist a resolved Hydra config to a YAML file for reproducibility."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, path, resolve=True)