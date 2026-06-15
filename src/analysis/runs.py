"""Cross-run W&B fetch toolkit.

Usage
-----
from analysis.runs import fetch_runs, fetch_history, fetch_artifact_arrays

df = fetch_runs("lb-niedzwiedzk", "moment-spatiotemporal",
                filters={"config.cfg.backbone": "moment_gcn"})

history = fetch_history("lb-niedzwiedzk", "moment-spatiotemporal",
                        run_ids=df["id"].tolist(),
                        keys=["train/loss", "test/loss", "diagnostics/gate_magnitude"])

arrays = fetch_artifact_arrays("lb-niedzwiedzk", "moment-spatiotemporal",
                               run_ids=df["id"].tolist(),
                               artifact_name="loss_vs_ic")
"""

import numpy as np
import pandas as pd
import wandb

ENTITY = "lb-niedzwiedzk"
PROJECT = "moment-spatiotemporal"


def fetch_runs(
    entity: str = ENTITY,
    project: str = PROJECT,
    filters: dict | None = None,
    include_crashed: bool = False,
) -> pd.DataFrame:
    """Return one row per run: flattened config + summary metrics + metadata.

    Parameters
    ----------
    entity:
        W&B entity (user or team).
    project:
        W&B project name.
    filters:
        MongoDB-style filter dict passed to wandb.Api().runs(), e.g.
        ``{"config.cfg.backbone": "moment_gcn", "state": "finished"}``.
    include_crashed:
        When False (default), exclude runs whose state is "crashed".

    Returns
    -------
    pd.DataFrame with columns:
        id, name, state, group, tags,
        cfg.*   (flattened wandb.config entries)
        sum.*   (numeric wandb.summary entries)
    """
    api = wandb.Api()
    runs = api.runs(f"{entity}/{project}", filters=filters or {})

    rows = []
    for r in runs:
        if not include_crashed and r.state == "crashed":
            continue

        row: dict = {
            "id": r.id,
            "name": r.name,
            "state": r.state,
            "group": r.group,
            "tags": r.tags,
            "created_at": r.created_at,
        }
        row.update({f"cfg.{k}": v for k, v in r.config.items()})
        row.update(
            {
                f"sum.{k}": v
                for k, v in r.summary.items()
                if isinstance(v, (int, float))
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)


def fetch_history(
    run_ids: list[str],
    keys: list[str],
    entity: str = ENTITY,
    project: str = PROJECT,
) -> pd.DataFrame:
    """Return per-step metric history for a set of runs in long format.

    Uses ``run.scan_history`` (not ``.history()``) so no sampling occurs.

    Returns
    -------
    pd.DataFrame with columns: run_id, run_name, step, key, value
    """
    api = wandb.Api()
    rows = []

    for run_id in run_ids:
        run = api.run(f"{entity}/{project}/{run_id}")
        for record in run.scan_history(keys=keys + ["_step"]):
            step = record.get("_step", None)
            for key in keys:
                if key in record:
                    rows.append(
                        {
                            "run_id": run_id,
                            "run_name": run.name,
                            "group": run.group,
                            "step": step,
                            "key": key,
                            "value": record[key],
                        }
                    )

    return pd.DataFrame(rows)


def fetch_artifact_arrays(
    run_ids: list[str],
    artifact_name: str,
    entity: str = ENTITY,
    project: str = PROJECT,
) -> dict[str, dict]:
    """Pull back numpy arrays logged as W&B artifacts.

    Each metric that calls ``_log_as_artifact()`` saves a versioned .npz.
    This retrieves the latest version for each run.

    Returns
    -------
    dict mapping run_id → dict of arrays (keys match the .npz file contents).
    """
    import tempfile, os

    api = wandb.Api()
    result: dict[str, dict] = {}

    for run_id in run_ids:
        try:
            artifact = api.artifact(
                f"{entity}/{project}/{artifact_name}:run-{run_id}-latest"
            )
        except Exception:
            try:
                artifacts = api.run(f"{entity}/{project}/{run_id}").logged_artifacts()
                artifact = next(
                    (a for a in artifacts if artifact_name in a.name), None
                )
            except Exception:
                artifact = None

        if artifact is None:
            continue

        with tempfile.TemporaryDirectory() as tmp:
            artifact.download(root=tmp)
            for fname in os.listdir(tmp):
                if fname.endswith(".npz"):
                    data = np.load(os.path.join(tmp, fname), allow_pickle=True)
                    result[run_id] = dict(data)
                    break

    return result


def pivot_history(history_df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Pivot long-format history to wide format: rows=step, cols=run_id.

    Useful for quickly comparing a single metric across runs.
    """
    subset = history_df[history_df["key"] == key]
    return subset.pivot(index="step", columns="run_id", values="value")


def summarize_runs(df: pd.DataFrame, group_by: str, metric: str) -> pd.DataFrame:
    """Group runs by a config field and compute mean ± std of a summary metric.

    Parameters
    ----------
    df:
        Output of ``fetch_runs()``.
    group_by:
        Column name, e.g. ``"cfg.cfg.backbone"``.
    metric:
        Column name, e.g. ``"sum.test/mae"``.

    Returns
    -------
    DataFrame with columns: group_by, mean, std, count.
    """
    grouped = (
        df[[group_by, metric]]
        .dropna()
        .groupby(group_by)[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    return grouped
