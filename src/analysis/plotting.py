"""Side-by-side comparison plotting helpers.

Design rules
------------
- Stable color map: every function that takes a ``group_by`` uses the same
  color per group value across all panels.
- Seed aggregation: lines show mean ± spread band, never a single-seed raw line.
- Composable: every function accepts an optional ``ax`` so panels can be
  embedded in multi-panel figures.

Example
-------
from analysis.runs import fetch_runs, fetch_history
from analysis.plotting import grid_compare, plot_loss_vs_ic, acceptance_curves

df = fetch_runs()
history = fetch_history(df["id"].tolist(), ["train/loss", "test/loss",
                                            "diagnostics/gate_magnitude"])

fig = grid_compare(history, keys=["train/loss", "test/loss",
                                  "diagnostics/gate_magnitude"],
                   group_by="group")
fig.savefig("comparison.pdf", bbox_inches="tight")
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd
from typing import Sequence


# ---------------------------------------------------------------------------
# Color palette — call build_palette() once and pass the result to every plot
# so colors stay consistent across figures.
# ---------------------------------------------------------------------------

def build_palette(groups: Sequence[str]) -> dict[str, tuple]:
    """Return a stable {group_name: rgba_color} mapping."""
    cmap = cm.get_cmap("tab10", max(len(groups), 1))
    return {g: cmap(i) for i, g in enumerate(sorted(set(groups)))}


# ---------------------------------------------------------------------------
# Core: single-metric overlay
# ---------------------------------------------------------------------------

def plot_metric_curves(
    history_df: pd.DataFrame,
    key: str,
    group_by: str = "group",
    palette: dict | None = None,
    ax: plt.Axes | None = None,
    ci: bool = True,
    label_suffix: str = "",
) -> plt.Axes:
    """Overlay ``key`` vs step for each value of ``group_by``.

    Shows mean ± seed-spread band when ``ci=True``.

    Parameters
    ----------
    history_df:
        Long-format DataFrame from ``fetch_history()`` with columns
        [run_id, run_name, group, step, key, value].
    key:
        Metric name, e.g. ``"train/loss"``.
    group_by:
        Column used to split runs into groups.
    palette:
        Stable color map from ``build_palette()``.  Built on-the-fly if None.
    ax:
        Matplotlib axes.  Created if None.
    ci:
        Whether to show ± 1 std band across runs in the same group.
    label_suffix:
        Appended to legend labels (e.g. " (n=3)").
    """
    subset = history_df[history_df["key"] == key].copy()
    if subset.empty:
        return ax or plt.gca()

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    groups = subset[group_by].dropna().unique().tolist()
    if palette is None:
        palette = build_palette(groups)

    for group in sorted(groups):
        grp = subset[subset[group_by] == group]
        pivot = grp.pivot_table(index="step", columns="run_id", values="value")
        mean = pivot.mean(axis=1)
        std = pivot.std(axis=1).fillna(0)

        color = palette.get(group, "gray")
        label = f"{group}{label_suffix}"
        ax.plot(mean.index, mean.values, color=color, label=label, linewidth=2)
        if ci and pivot.shape[1] > 1:
            ax.fill_between(mean.index, mean - std, mean + std,
                            color=color, alpha=0.15)

    ax.set_xlabel("Epoch")
    ax.set_ylabel(key)
    ax.set_title(key)
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    return ax


# ---------------------------------------------------------------------------
# Multi-panel grid
# ---------------------------------------------------------------------------

def grid_compare(
    history_df: pd.DataFrame,
    keys: list[str],
    group_by: str = "group",
    ncols: int = 2,
    figsize_per_panel: tuple = (6, 4),
    ci: bool = True,
) -> plt.Figure:
    """Faceted grid: one subplot per key, shared legend and stable colors.

    Parameters
    ----------
    history_df:
        Long-format history DataFrame from ``fetch_history()``.
    keys:
        List of metric keys to plot, one per panel.
    group_by:
        Column used to color-code runs.
    ncols:
        Number of columns in the grid.
    figsize_per_panel:
        (width, height) per subplot panel.
    ci:
        Show ±1 std band.

    Returns
    -------
    plt.Figure — call ``.savefig()`` or ``plt.show()`` on the result.
    """
    groups = history_df[group_by].dropna().unique().tolist()
    palette = build_palette(groups)

    nrows = (len(keys) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows),
        squeeze=False,
    )

    for i, key in enumerate(keys):
        row, col = divmod(i, ncols)
        plot_metric_curves(history_df, key, group_by=group_by,
                           palette=palette, ax=axes[row][col], ci=ci)

    # Hide unused panels
    for j in range(len(keys), nrows * ncols):
        row, col = divmod(j, ncols)
        axes[row][col].set_visible(False)

    # Shared legend under the figure
    handles, labels = axes[0][0].get_legend_handles_labels()
    for row in axes:
        for ax in row:
            ax.get_legend().remove() if ax.get_legend() else None
    fig.legend(handles, labels, loc="lower center",
               ncol=min(len(groups), 4), frameon=False,
               bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Specialised plots matching the paper's figures
# ---------------------------------------------------------------------------

def plot_loss_vs_ic(
    arrays_by_run: dict[str, dict],
    labels: dict[str, str] | None = None,
    ax: plt.Axes | None = None,
    palette: dict | None = None,
) -> plt.Axes:
    """Overlay loss-vs-IC-distance scatter for multiple runs.

    Re-implements the generalisation scatter from the slides but overlays
    runs on shared axes with fitted trend lines.

    Parameters
    ----------
    arrays_by_run:
        Output of ``fetch_artifact_arrays()``.  Each value must have keys
        ``distances`` and ``losses``.
    labels:
        Optional {run_id: display_label} mapping.  run_id used if absent.
    palette:
        Stable color map.  Built on-the-fly if None.
    ax:
        Matplotlib axes.  Created if None.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    run_ids = list(arrays_by_run.keys())
    if palette is None:
        label_values = [labels.get(r, r) for r in run_ids] if labels else run_ids
        palette = build_palette(label_values)

    for run_id, data in arrays_by_run.items():
        distances = np.asarray(data["distances"])
        losses = np.asarray(data["losses"])
        label = (labels or {}).get(run_id, run_id)
        color = palette.get(label, "gray")

        ax.scatter(distances, losses, alpha=0.4, s=20, color=color)

        if len(distances) > 10:
            z = np.polyfit(distances, losses, 1)
            p = np.poly1d(z)
            corr = np.corrcoef(distances, losses)[0, 1]
            ax.plot(np.sort(distances), p(np.sort(distances)),
                    color=color, linewidth=2,
                    label=f"{label} (r={corr:.2f})")

    ax.set_xlabel("Distance to nearest train IC")
    ax.set_ylabel("Loss")
    ax.set_title("Loss vs. Initial Condition Distance")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    return ax


def acceptance_curves(
    arrays_by_run: dict[str, dict],
    labels: dict[str, str] | None = None,
    ax: plt.Axes | None = None,
    palette: dict | None = None,
    n_thresholds: int = 50,
) -> plt.Axes:
    """Overlay loss-acceptance-vs-tolerance curves for multiple runs.

    For each tolerance τ, plots the fraction of test samples with loss ≤ τ.

    Parameters
    ----------
    arrays_by_run:
        Output of ``fetch_artifact_arrays()``.  Each value must have key
        ``losses``.
    n_thresholds:
        Number of τ points on the x-axis.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    run_ids = list(arrays_by_run.keys())
    if palette is None:
        label_values = [labels.get(r, r) for r in run_ids] if labels else run_ids
        palette = build_palette(label_values)

    for run_id, data in arrays_by_run.items():
        losses = np.asarray(data["losses"])
        label = (labels or {}).get(run_id, run_id)
        color = palette.get(label, "gray")

        thresholds = np.linspace(losses.min(), losses.max(), n_thresholds)
        acceptance = [(losses <= t).mean() for t in thresholds]

        ax.plot(thresholds, acceptance, color=color, linewidth=2, label=label)

    ax.set_xlabel("Loss tolerance τ")
    ax.set_ylabel("Fraction of samples accepted (loss ≤ τ)")
    ax.set_title("Acceptance Curves")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    return ax


def plot_gate_over_time(
    history_df: pd.DataFrame,
    group_by: str = "group",
    palette: dict | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot gate magnitude vs epoch — the primary gated-fusion diagnostic.

    A gate near 0 → model ignores graph; gate growing → graph is contributing.
    """
    return plot_metric_curves(
        history_df,
        key="diagnostics/gate_magnitude",
        group_by=group_by,
        palette=palette,
        ax=ax,
        ci=True,
    )
