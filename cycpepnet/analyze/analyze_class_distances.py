import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import spearmanr
from cycpepnet.analyze._common import CANONICAL_BUTINA_SPLIT, TASK_ORDER_CLS
from cycpepnet.analyze._results_data import main_pool
from cycpepnet.analyze._result_helpers import OUT_ROOT, PROPERTY_COLOR, TASK_BY_NAME, TASK_LABEL, add_panel_label, add_panel_title, task_property
from cycpepnet.analyze._results_config import ANNOTATION_SMALL_SIZE, FIG_FACE, FIG_WIDTH_SUPP, SAVE_DPI
from cycpepnet.analyze._results_style import _apply_results_plot_style, _export_bbox, _format_path, _polish_axis, _style_legend
from cycpepnet.benchmark import load_task_table
from cycpepnet.paths import DATA_ROOT, INPUT_RESULTS_ROOT
from cycpepnet.utils import get_processed_dataset_dir, load_morgan_binary_fingerprints, print_completion_message, print_section_header, print_subsection_header, tee_stdout_to_log


DEFAULT_RESULTS_ROOT = Path("outputs/class_distances")

CSV_NAME       = "tanimoto_class_distances.csv"
PERFORMANCE_CSV_NAME = "separation_vs_performance.csv"
FIGURE_STEM    = "sfig_tanimoto_class_distances"
FIGURE_FOLDER  = "supplementary"
EXPORT_FORMATS = (".png", ".svg")

PAIR_GROUPS = ("positive-positive", "negative-negative", "positive-negative")

GROUP_COLOR = {
    "positive-positive": "#AB6E16",
    "negative-negative": "#E2C69E",
    "positive-negative": "#2F5A78",
}

GROUP_LABEL = {
    "positive-positive": "Positive-positive",
    "negative-negative": "Negative-negative",
    "positive-negative": "Positive-negative",
}

SUMMARY_FIELDS = ("n_pairs", "mean", "median", "q1", "q3", "min", "max")

HIST_BINS       = 120
ROW_BLOCK       = 1024
PANEL_COLUMNS   = 3
PANEL_LETTERS   = "abcdefghijkl"
FIG_HEIGHT      = 3.95
MEDIAN_LINEDASH = (0, (2.4, 1.6))


# Morgan binary fingerprints of a task's unique compounds
def task_fingerprints(task, data_root: Path) -> tuple[pd.DataFrame, np.ndarray]:

    df, orig_idx = load_task_table(task, data_root)
    dataset_dir  = get_processed_dataset_dir(task.dataset, data_root=data_root)
    n_full       = len(pd.read_csv(dataset_dir / f"{task.dataset}.csv", usecols=["SMILES"]))
    fps          = load_morgan_binary_fingerprints(dataset_dir / "morgan_fp.npy")

    if len(fps) != n_full:
        raise ValueError(f"[{task.dataset}] Morgan FP length ({len(fps)}) != CSV rows ({n_full})")

    if not df["SMILES"].is_unique:
        raise ValueError(f"[{task.name}] task table holds duplicate SMILES after deduplication")

    return df, fps[orig_idx]


# Pairwise Tanimoto distances split by the class labels of each pair
def pairwise_distances_by_class(fps: np.ndarray, positive: np.ndarray, block: int = ROW_BLOCK) -> dict[str, np.ndarray]:

    matrix  = fps.astype(np.float32)
    on_bits = matrix.sum(axis=1)
    n       = len(matrix)
    columns = np.arange(n)
    chunks  = {group: [] for group in PAIR_GROUPS}

    for start in range(0, n, block):

        stop  = min(start + block, n)
        inter = matrix[start:stop] @ matrix.T
        union = on_bits[start:stop, None] + on_bits[None, :] - inter
        dist  = np.clip(1.0 - inter / np.maximum(union, 1.0), 0.0, 1.0)

        upper    = columns[None, :] > np.arange(start, stop)[:, None]
        rows_pos = positive[start:stop, None]
        both_pos = rows_pos & positive[None, :]
        both_neg = ~rows_pos & ~positive[None, :]

        chunks["positive-positive"].append(dist[upper & both_pos])
        chunks["negative-negative"].append(dist[upper & both_neg])
        chunks["positive-negative"].append(dist[upper & ~(both_pos | both_neg)])

    return {group: np.concatenate(parts) if parts else np.empty(0, np.float32) for group, parts in chunks.items()}


# Probability a random cross-class pair outranks a random within-class pair
def separation_auc(cross: np.ndarray, within: np.ndarray) -> float:

    if cross.size == 0 or within.size == 0:
        return float("nan")

    ordered = np.sort(within)
    below   = np.searchsorted(ordered, cross, side="left")
    equal   = np.searchsorted(ordered, cross, side="right") - below

    return float((below + 0.5 * equal).sum() / (cross.size * ordered.size))


# Location and spread of one group of pair distances
def distance_summary(values: np.ndarray) -> dict[str, float]:

    if values.size == 0:
        return {"n_pairs": 0, **{field: float("nan") for field in SUMMARY_FIELDS[1:]}}

    q1, median, q3 = np.percentile(values, [25, 50, 75])

    return {
        "n_pairs": int(values.size),
        "mean":    float(values.mean()),
        "median":  float(median),
        "q1":      float(q1),
        "q3":      float(q3),
        "min":     float(values.min()),
        "max":     float(values.max()),
    }


# Distances and per-group summaries for one classification task
def analyze_task(task, data_root: Path) -> tuple[dict[str, np.ndarray], list[dict], dict]:

    df, fps  = task_fingerprints(task, data_root)
    positive = df[task.target_column].to_numpy().astype(bool)
    empty    = int((fps.sum(axis=1) == 0).sum())

    if empty:
        print(f"  WARNING: {empty} all-zero fingerprints in {task.name}; their pairs score distance 1.0")

    distances = pairwise_distances_by_class(fps, positive)

    context = {
        "task":              task.name,
        "property":          task_property(task.name),
        "positive_label":    task.class_labels[1],
        "negative_label":    task.class_labels[0],
        "n_compounds":       int(len(df)),
        "n_positive":        int(positive.sum()),
        "n_negative":        int((~positive).sum()),
        "positive_fraction": float(positive.mean()),
    }

    within = np.concatenate([distances["positive-positive"], distances["negative-negative"]])

    task_level = {
        "separation_auc":                  separation_auc(distances["positive-negative"], within),
        "identical_fp_cross_class_pairs":   int((distances["positive-negative"] == 0.0).sum()),
    }

    context.update(task_level)

    rows = [
        {**{k: v for k, v in context.items() if k not in task_level},
         "pair_group": group,
         **distance_summary(distances[group]),
         **task_level}
        for group in PAIR_GROUPS
    ]

    return distances, rows, context


# Histogram density of one group over the unit interval
def _density(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.zeros(len(edges) - 1)
    return np.histogram(values, bins=edges, density=True)[0]


# One panel holding the three pair-group distributions of a task
def _draw_panel(ax: plt.Axes, distances: dict[str, np.ndarray], context: dict, edges: np.ndarray, centers: np.ndarray) -> None:

    for group in PAIR_GROUPS:

        values  = distances[group]
        density = _density(values, edges)
        color   = GROUP_COLOR[group]

        ax.fill_between(centers, density, color=color, alpha=0.34, linewidth=0.0, step="mid")
        ax.step(centers, density, where="mid", color=color, linewidth=0.85)

        if values.size:
            ax.axvline(np.median(values), color=color, linewidth=0.7, linestyle=MEDIAN_LINEDASH, alpha=0.9)

    _polish_axis(ax, grid_axis="y")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=0.0)
    ax.margins(y=0.08)
    add_panel_title(ax, TASK_LABEL[context["task"]])

    ax.annotate(
        f"n = {context['n_compounds']:,}\n{context['positive_fraction']:.0%} positive",
        xy=(0.03, 0.97),
        xycoords="axes fraction",
        ha="left",
        va="top",
        fontsize=ANNOTATION_SMALL_SIZE,
        color=PROPERTY_COLOR.get(context["property"], "#6F6A62"),
    )


# Supplementary figure of class-pair distance distributions
def plot_class_distances(per_task: dict[str, dict], contexts: dict[str, dict], tasks: list[str], out_root: Path) -> None:

    edges   = np.linspace(0.0, 1.0, HIST_BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    rows    = int(np.ceil(len(tasks) / PANEL_COLUMNS))

    fig, axes = plt.subplots(rows, PANEL_COLUMNS, figsize=(FIG_WIDTH_SUPP, FIG_HEIGHT), sharex=True)
    axes      = np.atleast_1d(axes).ravel()

    for index, task in enumerate(tasks):
        ax = axes[index]
        _draw_panel(ax, per_task[task], contexts[task], edges, centers)
        add_panel_label(ax, PANEL_LETTERS[index])

        if index % PANEL_COLUMNS == 0:
            ax.set_ylabel("Density")

        if index >= len(tasks) - PANEL_COLUMNS:
            ax.set_xlabel("Tanimoto distance (1 \N{MINUS SIGN} T)")

    for ax in axes[len(tasks):]:
        ax.set_visible(False)

    handles = [Patch(facecolor=GROUP_COLOR[g], edgecolor=GROUP_COLOR[g], alpha=0.55, label=GROUP_LABEL[g]) for g in PAIR_GROUPS]
    fig.tight_layout(rect=(0.0, 0.065, 1.0, 1.0))

    legend = fig.legend(handles=handles, loc="lower center", ncol=len(PAIR_GROUPS), bbox_to_anchor=(0.5, 0.004))
    _style_legend(legend)
    _save_figure(fig, out_root / FIGURE_FOLDER / FIGURE_STEM)


# Write the figure to every export format
def _save_figure(fig: plt.Figure, stem: Path) -> None:

    bbox = _export_bbox(fig, 0.07)

    for suffix in EXPORT_FORMATS:
        path = _format_path(stem.with_suffix(suffix), suffix)
        fig.savefig(path, dpi=SAVE_DPI, bbox_inches=bbox, facecolor=FIG_FACE)
        print(f"  Saved: {path}")

    plt.close(fig)


# Print the per-group summary of one task
def _print_task_summary(rows: list[dict], context: dict) -> None:

    print_subsection_header(f"{context['task']}  (n={context['n_compounds']}, {context['n_positive']} positive / {context['n_negative']} negative)")
    print(f"  {'Pair group':<20}{'n pairs':>12}{'mean':>9}{'median':>9}{'q1':>9}{'q3':>9}{'min':>9}{'max':>9}")

    for row in rows:
        print(
            f"  {row['pair_group']:<20}{row['n_pairs']:>12,}"
            f"{row['mean']:>9.3f}{row['median']:>9.3f}{row['q1']:>9.3f}"
            f"{row['q3']:>9.3f}{row['min']:>9.3f}{row['max']:>9.3f}"
        )


# Cross-class versus pooled within-class distance per task
def _print_separation_table(per_task: dict[str, dict]) -> None:

    print_subsection_header("Cross-class separation")
    print(f"  {'Task':<36}{'within':>9}{'cross':>9}{'delta':>9}{'AUC':>9}")

    for task, distances in per_task.items():

        cross  = distances["positive-negative"]
        within = np.concatenate([distances["positive-positive"], distances["negative-negative"]])

        delta = np.median(cross) - np.median(within)
        auc   = separation_auc(cross, within)

        print(f"  {task:<36}{np.median(within):>9.3f}{np.median(cross):>9.3f}{delta:>+9.3f}{auc:>9.3f}")


# Classification runs of one task on the canonical Butina split, no-skill model dropped
def _task_pool(summary: pd.DataFrame, task: str) -> pd.DataFrame:
    return summary.loc[
        (summary["task"] == task)
        & (summary["split_method"] == CANONICAL_BUTINA_SPLIT)
        & (summary["task_type"] == "classification")
        & (summary["model"] != "mean")
    ]


# Balanced accuracy of the validation-selected configuration and of the pool
def separation_vs_performance(contexts: dict[str, dict], summary_csv: Path) -> pd.DataFrame:

    summary = pd.read_csv(summary_csv)
    records = []

    for task, context in contexts.items():

        pool       = _task_pool(summary, task)
        selectable = pool.dropna(subset=["val_balanced_acc_mean"]).sort_values(
            ["val_balanced_acc_mean", "model"], ascending=[False, True])

        if pool.empty or selectable.empty:
            print(f"  WARNING: no eligible runs for {task}; performance columns left empty")
            continue

        best = selectable.iloc[0]

        records.append({
            "task":                            task,
            "property":                        context["property"],
            "separation_auc":                  context["separation_auc"],
            "identical_fp_cross_class_pairs":  context["identical_fp_cross_class_pairs"],
            "selected_model":                  best["model"],
            "selected_balanced_acc":           float(best["balanced_acc_mean"]),
            "pool_median_balanced_acc":        float(pool["balanced_acc_mean"].median()),
            "pool_median_balanced_acc_main":   float(main_pool(pool)["balanced_acc_mean"].median()),
            "n_pool":                          int(len(pool)),
            "n_pool_main":                     int(len(main_pool(pool))),
            "n_selectable":                    int(len(selectable)),
        })

    return pd.DataFrame.from_records(records)


# Spearman correlation of separation against each balanced-accuracy column
def _print_rank_correlations(table: pd.DataFrame) -> None:

    print_subsection_header("Separation against performance (Spearman)")

    for column in ("selected_balanced_acc", "pool_median_balanced_acc", "pool_median_balanced_acc_main"):

        rho, p_value = spearmanr(table["separation_auc"], table[column])
        print(f"  separation_auc vs {column:<32} rho={rho:+.3f}  p={p_value:.3f}  n={len(table)}")

    print(f"\n  With n={len(table)} tasks neither direction can be resolved; these rho values")
    print("  constrain nothing and must not be read as evidence of absence.")


# Compute, report and export the class-pair distance distributions
def main(tasks: list[str], data_root: Path, results_root: Path, out_root: Path, summary_csv: Path) -> pd.DataFrame:

    print_section_header("Tanimoto Distances by Class Pair")

    per_task: dict[str, dict] = {}
    contexts: dict[str, dict] = {}
    records: list[dict]       = []

    for name in tasks:

        task = TASK_BY_NAME[name]
        print(f"\n  Computing {name} ...")

        distances, rows, context = analyze_task(task, data_root)

        per_task[name] = distances
        contexts[name] = context
        records.extend(rows)

        _print_task_summary(rows, context)

    table = pd.DataFrame.from_records(records).round({field: 6 for field in ("positive_fraction", "separation_auc", *SUMMARY_FIELDS[1:])})

    print("")
    _print_separation_table(per_task)

    results_root.mkdir(parents=True, exist_ok=True)

    out_csv = results_root / CSV_NAME
    table.to_csv(out_csv, index=False)
    print(f"\n  Saved: {out_csv}")

    performance = separation_vs_performance(contexts, summary_csv)

    if not performance.empty:
        print("")
        _print_rank_correlations(performance)
        perf_csv = results_root / PERFORMANCE_CSV_NAME
        performance.round(6).to_csv(perf_csv, index=False)
        print(f"\n  Saved: {perf_csv}")

    _apply_results_plot_style()
    plot_class_distances(per_task, contexts, tasks, out_root)

    return table


# Parse the command line
def _parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Pairwise Tanimoto distances within and across the class labels of each classification task.",
    )
    parser.add_argument("--tasks", nargs="+", default=list(TASK_ORDER_CLS), help="Classification tasks to analyze.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT, help="Root of the processed datasets.")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT, help="Directory receiving the summary CSVs.")
    parser.add_argument("--summary-csv", type=Path, default=INPUT_RESULTS_ROOT / "summary.csv", help="Released summary.csv supplying balanced accuracy.")
    parser.add_argument("--plots-root", type=Path, default=OUT_ROOT, help="Directory receiving the figure.")

    return parser.parse_args()


if __name__ == "__main__":

    with tee_stdout_to_log("analyze_class_distances.log"):
        args = _parse_args()
        main(args.tasks, args.data_root, args.results_root, args.plots_root, args.summary_csv)
        print_completion_message()
