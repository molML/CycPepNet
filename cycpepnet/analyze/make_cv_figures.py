"""Supporting-information figures for the repeated-CV robustness check.

Produces nine figures, each written as SVG and PNG:

  sfig_cv_endpoint  Figure 2 of the preprint redrawn from the repeated-CV folds, one panel
                    per task and one box per panel. Reuses the house code path of
                    plot_task_learnability, so boxes, jitter, property colours and the
                    selected-model marker are identical to the published figure. Seed
                    spread and fold spread are not the same quantity, so the single-split
                    box is not drawn beside the CV one. An asterisk marks a task whose
                    validation-selected configuration beats the no-skill reference after the
                    Holm correction over the six tasks of that formulation, and a
                    parenthesised asterisk one where the worst member of a validation tie
                    fails it. Regression and classification carry the mark on the same terms,
                    since q2 corrects the two formulations as separate families of six.

  sfig_cv_slope     The relative per-task score of every model family and molecular
                    representation under the two protocols, centred on the mean of its own
                    column. A crossing is a change of order, a line that stays flat keeps its
                    distance from the field, and the width of a column is how far apart the
                    protocol holds the groups. Both columns are min-max scaled on one
                    reference per task, wide enough to hold the configuration means of both
                    protocols, so the centring removes the offset alone and every distance
                    within a column survives it. Zero is the average group of that protocol
                    and the two protocols have different averages, so the figure carries no
                    claim about whether a formulation held up better under CV. That question
                    belongs to sfig_cv_endpoint, which measures each protocol against its
                    own no-skill reference.

  sfig_cv_rank_stability
                    The companion to sfig_cv_slope at the level of one fold. The ring of a
                    row is the rank sfig_cv_slope orders by, taken with every fold pooled,
                    and it is checked against q8_orderings.csv before the figure is drawn.
                    The bar is the middle half of the per-fold ranks and the line their full
                    range, so the distance between the ring and the ends of the line is how
                    far a single test fold can move a group away from the position the whole
                    cross-validation gives it. Ranks are taken within a task, over the same
                    validation-selected configurations the ordering uses, and then pooled
                    over the six tasks of the formulation. The tau under each panel is the
                    mean Kendall agreement between the ordering of one fold and the ordering
                    of all the folds of that task, so it reads as the share of the published
                    ordering a single fold recovers.

  sfig_cv_rank_bump The same ranks as a trajectory, one line per group and one column per fold,
                    closing on the pooled ordering in the column marked all. A column holds the
                    rank averaged over the six tasks, which needs one fold of every task, so only
                    the ten folds every task has are drawn and the fifteen extra folds of
                    CycPeptMPDB and NPMMPD are left out. The folds of two tasks are independent
                    partitions that share nothing but a number, so a column is one draw of the
                    whole benchmark and not a shared split, and the pairing within a column is
                    arbitrary. Averaging six tasks divides the fold-to-fold spread by about the
                    square root of six, so the lines sit well inside the ladder and every crossing
                    that survives is an ordering the benchmark would have reported from one fold.

  sfig_cv_score_bump  The trajectory of sfig_cv_rank_bump in the units of sfig_cv_slope. Each
                    fold is scored on the one reference of the whole study instead of ranked, so
                    the gap between two groups is visible as well as their order.

  sfig_cv_contrasts The fourteen pre-registered confirmatory contrasts under the two
                    protocols, as paired estimates with their 95% intervals, on balanced
                    accuracy, which is the confirmatory metric of the released
                    results/statistical_tests.csv. The AUROC companion panel was dropped:
                    that table holds no AUROC contrast, so the panel was a recomputation the
                    preprint does not report. No estimate on either protocol survives the
                    Benjamini-Hochberg correction over the fourteen rows, so significance is
                    not encoded and every marker is drawn open.

  sfig_cv_resolution  The share of the 231 configuration pairs of a task separated at
                    p_adj < 0.05 under CV, which is how much of the pool the protocol can
                    actually tell apart. One dashed least-squares line per formulation runs over
                    the span of its own six tasks, fitted on log10 of the test-fold size; the upper
                    line tracks the filled regression circles and the lower one the open
                    classification triangles, so the marker legend identifies both and the figure
                    carries no fit statistics of its own. They belong in the caption: regression
                    +44.7 % per decade, Pearson r +0.86 on log10 x, and classification
                    +25.7 % per decade, r +0.92, each on six tasks. Neither line is extrapolated
                    past its data and no interval is drawn, because six tasks do not support one:
                    both fits rest on CycPeptMPDB, which sits almost a decade from the other five,
                    and dropping it takes the correlation to +0.48 on classification and +0.39 on
                    regression. The line is a reading aid for the size axis, not an estimate of
                    how much resolving power a seventh task of a given size would have.

  sfig_cv_pretraining  The paired fold-level balanced-accuracy difference between the
                    pretrained and the scratch string models, per task, with its 95%
                    t-interval. Positive is an advantage for pretraining, the sign the
                    manuscript reports. Rows run from the smallest to the largest effect,
                    bottom to top, so the figure needs no size column to be read in order.

  sfig_cv_variability  The across-fold against the across-seed standard deviation of every
                    task, configuration and metric, which is the size of the test-sampling
                    term the single split leaves unmeasured.

Run from the repository root:

    pixi run python -m cycpepnet.analyze.make_cv_figures

Reads the tables of cv-analyze from results_cv/, or from the directory CYCPEPNET_CV_TABLES
names, and writes only to outputs/repeated_cv/analysis/figures/. sfig_cv_contrasts,
sfig_cv_resolution and sfig_cv_variability need nothing else. The other six also read the
run records under outputs/repeated_cv/runs/ and the released single-split results, and are
skipped when no run record is present. Never writes into results/ or results_cv/.

Roboto is not installed on every machine. Without it matplotlib falls back to Nimbus Sans
and the typography will not match the published figures.
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from scipy import stats

from cycpepnet.analyze._figure_learnability import (
    LEARNABILITY_MARKER_EDGEWIDTH,
    LEARNABILITY_SELECTED_MARKER,
    LEARNABILITY_SELECTED_SIZE,
    LEARNABILITY_SELECTED_SOFTEN,
    POOL_JITTER_SEED,
    add_figure_legend,
    draw_training_mean,
    metric_tick_locator,
    soften,
    training_mean_legend_handle,
)
from cycpepnet.analyze._figure_methods import method_performance_cells
from cycpepnet.analyze._result_helpers import (
    FAMILY_LABEL,
    MAIN_CLS_TASKS,
    MAIN_REG_TASKS,
    PROPERTY_COLOR,
    SPLIT_BOX_COLOR,
    SPLIT_BOX_LINEWIDTH,
    SPLIT_MEDIAN_LINEWIDTH,
    SPLIT_OBSERVATION_ALPHA,
    SPLIT_OBSERVATION_SIZE,
    SPLIT_UNIT_INTERVAL_METRICS,
    TASK_LABEL,
    add_panel_label,
    add_panel_title,
    compute_validation_selected_family_ranks,
    compute_validation_selected_representation_ranks,
    fit_xtick_labels,
    load_seed_results,
    task_property,
)
from cycpepnet.analyze._results_config import (
    ANNOTATION_SIZE,
    ANNOTATION_SMALL_SIZE,
    AXIS_LABEL_SIZE,
    AX_FACE,
    BASE_REPRESENTATION_COLORS,
    BASE_REPRESENTATION_LABEL,
    FIG_WIDTH_FULL,
    FIG_WIDTH_SUPP,
    MODEL_COLORS,
    MODEL_ORDER_LIST,
    NEUTRAL_LABEL,
    NEUTRAL_MID,
    PANEL_LABEL_DY,
    PANEL_TITLE_DY,
    RANK_SUMMARY_COLOR,
    SPINE_COLOR,
    TEXT_COLOR,
    TICK_LABEL_SIZE,
)
from cycpepnet.analyze._results_style import _apply_results_plot_style, _polish_axis, _save_plot, _two_decimal_ticks
from cycpepnet.analyze.analyze_repeated_cv import FULL_POOL, LOWER_BETTER, as_seed_frame, load_cv, shared_references
from cycpepnet.cv import CV_ROOT

TABLES = Path(os.environ.get("CYCPEPNET_CV_TABLES", "results_cv"))
FIGURES = CV_ROOT / "analysis" / "figures"

BOX_WIDTH = 0.72
JITTER_SPREAD = 0.25
LABEL_GAP = 0.0255
SLOPE_YLIM = (-0.30, 0.30)
SLOPE_LABEL_INSET = 0.011
SLOPE_LABEL_X = 1.08

BLOCKS = [("regression", "rmse", "Test RMSE ↓"), ("classification", "balanced_acc", "Test balanced accuracy ↑")]
TASK_ORDER = ["macrocycledb_oprm1_ki", "macrocycledb_mc4r_ki", "macrocycledb_sstr2_ic50",
              "npmmpd", "cycpeptmpdb", "peplife2_pepmsnd_peptherdia"]

CONTRASTS = TABLES / "q8_contrasts.csv"
CV_NOSKILL = TABLES / "q8_noskill.csv"
PAIRS = TABLES / "q8_pairs.csv"
FOLDS = TABLES / "q7_folds.csv"
NOSKILL_MARK_Y = 0.935
LIMIT_PAD_LOW = 0.05
LIMIT_PAD_HIGH = 0.16
RESOLUTION_MARKERS = {"regression": "o", "classification": "^"}
RESOLUTION_LABEL_GAP = 10.0
RESOLUTION_FIT_DASH = (0.0, (3.4, 2.6))
RESOLUTION_FIT_WIDTH = 0.9
RESOLUTION_FIT_ALPHA = 0.7
RESOLUTION_LABEL_HALO = [patheffects.withStroke(linewidth=2.0, foreground=AX_FACE)]
CONTRAST_GROUPS = ["split_effect", "scratch_vs_pretrained", "model_families", "physchem_ablation",
                   "radius_effect", "count_effect", "fragsmiles"]
CONTRAST_METRIC = "balanced_acc"
CONTRAST_PROTOCOLS = [("single", "Single split", NEUTRAL_MID), ("cv", "Repeated CV", RANK_SUMMARY_COLOR)]
CONTRAST_OFFSET = 0.20
CONTRAST_GROUP_GAP = 0.62

ORDERINGS = TABLES / "q8_orderings.csv"
RANK_BLOCKS = [("regression", "rmse", "val_rmse", MAIN_REG_TASKS),
               ("classification", "balanced_acc", "val_balanced_acc", MAIN_CLS_TASKS)]
RANK_GROUPINGS = [("family", compute_validation_selected_family_ranks),
                  ("representation", compute_validation_selected_representation_ranks)]
RANK_ROW_PITCH = 0.1840
RANK_RANGE_COLOR = "#B5AFA6"
RANK_RANGE_CAP = 0.175
BUMP_PITCH = 0.205
BUMP_LABEL_GAP = 0.40
BUMP_POOLED_GAP = 1.55
BUMP_SEPARATOR = 0.72


# Every configuration and test fold of the published pool, on the Butina CV partitions
def cv_observations(cv: pd.DataFrame) -> pd.DataFrame:

    frames = []

    for task_type, metric, _ in BLOCKS:

        tasks = MAIN_REG_TASKS if task_type == "regression" else MAIN_CLS_TASKS
        pool = cv[(cv["split_method"] == "butina_cv") & cv["task"].isin(tasks) & cv["model_key"].isin(FULL_POOL)]

        frames.append(pool[["task", metric]].rename(columns={metric: "value"})
                      .assign(task_type=task_type, metric=metric))

    return pd.concat(frames, ignore_index=True)


# No-skill reference and the fold-wise score of the validation-selected configuration
def cv_marks(cv: pd.DataFrame) -> pd.DataFrame:

    rows = []

    for task_type, metric, _ in BLOCKS:

        for task in (MAIN_REG_TASKS if task_type == "regression" else MAIN_CLS_TASKS):

            folds = cv[(cv["split_method"] == "butina_cv") & (cv["task"] == task)]
            picked, baseline = [], []

            for _, grp in folds.groupby("partition"):

                candidates = grp[grp["model_key"].isin(FULL_POOL)]
                base = grp[grp["model_key"] == "mean"]

                if candidates["model_key"].nunique() < len(FULL_POOL) or base.empty:
                    continue

                val = candidates[f"val_{metric}"]
                tied = candidates[np.isclose(val, val.min() if metric in LOWER_BETTER else val.max(),
                                             rtol=0.0, atol=1e-12)]
                picked.append(tied[metric].mean())
                baseline.append(base[metric].iloc[0])

            rows.append({"task": task, "task_type": task_type, "metric": metric,
                         "selected": float(np.mean(picked)), "noskill": float(np.mean(baseline))})

    return pd.DataFrame(rows)


# Whether the selected model beat the no-skill reference, parenthesised when the worst tie fails.
# q2 corrects regression and classification as separate families of six, so both carry the mark
def noskill_marks() -> dict[str, str]:

    marks = {}

    for row in pd.read_csv(CV_NOSKILL).itertuples():
        marks[row.task] = ("*" if row.passes_worst_tie else "(*)") if row.passes else ""

    return marks


# Deterministic horizontal jitter inside one box position
def jitter(count: int, centre: float, rng: np.random.Generator) -> np.ndarray:
    return centre + rng.uniform(-JITTER_SPREAD, JITTER_SPREAD, size=count)


# Shared y limits per property, over every task of that property
def property_limits(observations: pd.DataFrame, marks: pd.DataFrame, task_type: str, tasks: list[str]) -> dict:

    limits = {}

    for task in tasks:

        prop = task_property(task)
        values = observations.loc[(observations["task_type"] == task_type)
                                  & (observations["task"] == task), "value"].to_numpy(dtype=float)
        extra = marks.loc[(marks["task_type"] == task_type) & (marks["task"] == task),
                          ["selected", "noskill"]].to_numpy(dtype=float).ravel()
        pool = np.concatenate([values, extra])
        low, high = np.nanmin(pool), np.nanmax(pool)
        previous = limits.get(prop, (low, high))
        limits[prop] = (min(previous[0], low), max(previous[1], high))

    return {prop: (low - LIMIT_PAD_LOW * (high - low), high + LIMIT_PAD_HIGH * (high - low))
            for prop, (low, high) in limits.items()}


# Figure 2 of the preprint recomputed on the repeated-CV pool, in the layout of fig_task_learnability
def plot_endpoint_comparison(cv: pd.DataFrame) -> plt.Figure:

    observations = cv_observations(cv)
    marks = cv_marks(cv)
    significance = noskill_marks()
    folds_per_task = cv.groupby("task")["n_folds"].first()

    box_line = dict(color=SPLIT_BOX_COLOR, linewidth=SPLIT_BOX_LINEWIDTH)
    rng = np.random.default_rng(POOL_JITTER_SEED)

    fig, axes = plt.subplots(2, len(MAIN_REG_TASKS), figsize=(FIG_WIDTH_FULL, 4.95))

    for row, (task_type, metric, axis_label) in enumerate(BLOCKS):

        tasks = MAIN_REG_TASKS if task_type == "regression" else MAIN_CLS_TASKS
        limits = property_limits(observations, marks, task_type, tasks)

        for column, task in enumerate(tasks):

            ax = axes[row][column]
            colour = PROPERTY_COLOR.get(task_property(task), NEUTRAL_LABEL)
            task_marks = marks[(marks["task"] == task) & (marks["metric"] == metric)].iloc[0]

            values = observations.loc[(observations["task_type"] == task_type)
                                      & (observations["task"] == task), "value"].to_numpy(dtype=float)
            values = values[np.isfinite(values)]

            ax.scatter(jitter(len(values), 0.0, rng), values, s=SPLIT_OBSERVATION_SIZE, color=colour,
                       edgecolor="none", alpha=SPLIT_OBSERVATION_ALPHA, zorder=2)

            ax.boxplot([values], positions=[0], widths=BOX_WIDTH, vert=True, showfliers=False,
                       whis=(0, 100),
                       medianprops=dict(color=TEXT_COLOR, linewidth=SPLIT_MEDIAN_LINEWIDTH, solid_capstyle="butt"),
                       boxprops=dict(facecolor="none", edgecolor=SPLIT_BOX_COLOR, linewidth=SPLIT_BOX_LINEWIDTH),
                       whiskerprops=box_line, capprops=box_line, patch_artist=True, zorder=4)

            draw_training_mean(ax, metric, {0: float(task_marks["noskill"])},
                               line=metric in SPLIT_UNIT_INTERVAL_METRICS)

            ax.scatter(0, float(task_marks["selected"]),
                       s=LEARNABILITY_SELECTED_SIZE, marker=LEARNABILITY_SELECTED_MARKER,
                       color=soften(colour, LEARNABILITY_SELECTED_SOFTEN), edgecolor=AX_FACE,
                       linewidth=LEARNABILITY_MARKER_EDGEWIDTH, zorder=7)

            if significance.get(task):
                ax.text(0.5, NOSKILL_MARK_Y, significance[task], transform=ax.transAxes,
                        ha="center", va="center", fontsize=ANNOTATION_SIZE, color=TEXT_COLOR, zorder=8)

            ax.set_xlim(-0.62, 0.62)
            ax.set_xticks([0])
            ax.set_xticklabels([f"5×{int(folds_per_task[task])} CV"], fontsize=ANNOTATION_SMALL_SIZE)

            if metric in SPLIT_UNIT_INTERVAL_METRICS:
                ax.set_ylim(0.0, 1.0)
                ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
            else:
                ax.set_ylim(*limits[task_property(task)])
                ax.yaxis.set_major_locator(metric_tick_locator(metric))
            _two_decimal_ticks(ax.yaxis)

            _polish_axis(ax, "none")
            ax.tick_params(axis="x", length=0, pad=2.6)
            fit_xtick_labels(ax, min_size=4.6, fill=0.98)

            if row == 0:
                add_panel_title(ax, TASK_LABEL[task], dy=PANEL_TITLE_DY + 1.0, weight="bold")
            if column == 0:
                ax.set_ylabel(axis_label, fontsize=AXIS_LABEL_SIZE - 0.6)
                add_panel_label(ax, "ab"[row], dy=PANEL_LABEL_DY + (14.0 if row == 0 else 4.0))

    handles = [plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=colour, markeredgecolor="none",
                          alpha=SPLIT_OBSERVATION_ALPHA + 0.25, markersize=4.6, label=prop)
               for prop, colour in PROPERTY_COLOR.items()]
    handles.append(tuple(
        plt.Line2D([0], [0], marker=LEARNABILITY_SELECTED_MARKER, color="none",
                   markerfacecolor=soften(colour, LEARNABILITY_SELECTED_SOFTEN), markeredgecolor=AX_FACE,
                   markeredgewidth=LEARNABILITY_MARKER_EDGEWIDTH, markersize=4.7, label="Selected model")
        for colour in PROPERTY_COLOR.values()))
    handles.append(training_mean_legend_handle())

    add_figure_legend(fig, handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False,
                      fontsize=ANNOTATION_SIZE, handletextpad=1.0, columnspacing=2.0)
    fig.subplots_adjust(left=0.098, right=0.995, top=0.860, bottom=0.150, wspace=0.46, hspace=0.38)

    return fig


# Mean min-max relative score of every family and representation, on one pool of runs and on the
# per-task scale shared by both protocols, then centred on the panel mean so that the protocol-wide
# offset drops out and only the movement relative to the field is left
def performance_cells(frame: pd.DataFrame, references: tuple[pd.DataFrame, pd.DataFrame]) -> dict[str, pd.DataFrame]:

    cells = {}

    for grouping, compute in (("family", compute_validation_selected_family_ranks),
                              ("representation", compute_validation_selected_representation_ranks)):
        scores          = (method_performance_cells(frame, grouping, compute, *references)[1]
                           .pivot(index=grouping, columns="formulation", values="value"))
        cells[grouping] = scores - scores.mean(axis=0)

    return cells


# Push labels apart so that none overlaps its neighbour, splitting every overlap evenly between the
# two labels that cause it, so that a crowded run does not drag the uncrowded labels off their marks,
# and, when limits are given, sliding the settled block inside them, since it can run past the axis
def spread(values: np.ndarray, gap: float, limits: tuple[float, float] | None = None) -> np.ndarray:

    out    = np.asarray(values, dtype=float).copy()
    order  = np.argsort(out)
    sorted_values = out[order].copy()

    for _ in range(400):
        worst = 0.0
        for index in range(len(sorted_values) - 1):
            overlap = gap - (sorted_values[index + 1] - sorted_values[index])
            if overlap > 1e-12:
                sorted_values[index]     -= overlap / 2.0
                sorted_values[index + 1] += overlap / 2.0
                worst                     = max(worst, overlap)
        if worst < 1e-9:
            break

    if limits is not None:
        sorted_values = (sorted_values
                         + max(0.0, limits[0] - sorted_values.min())
                         - max(0.0, sorted_values.max() - limits[1]))

    out[order] = sorted_values
    return out


# The same scores as a slope chart, where a crossing is a change of order
def plot_slope(single: dict[str, pd.DataFrame], folds: dict[str, pd.DataFrame]) -> plt.Figure:

    width = FIG_WIDTH_SUPP
    panel_w, panel_h = 1.42, 2.25
    top_row = 0.66
    bottom_row = top_row + panel_h + 0.96
    height = bottom_row + panel_h + 0.46

    fig = plt.figure(figsize=(width, height))

    left_column, right_column = 0.885, 3.945

    panels = [("family", "regression", "Regression", "a", left_column, top_row),
              ("family", "classification", "Classification", "b", right_column, top_row),
              ("representation", "regression", "Regression", "c", left_column, bottom_row),
              ("representation", "classification", "Classification", "d", right_column, bottom_row)]

    for grouping, formulation, title, letter, left, top in panels:

        ax = fig.add_axes((left / width, 1.0 - (top + panel_h) / height, panel_w / width, panel_h / height))

        order = [name for name in MODEL_ORDER_LIST if name in single[grouping].index] \
            if grouping == "family" else list(single[grouping].index)
        colours = MODEL_COLORS if grouping == "family" else BASE_REPRESENTATION_COLORS
        labels = FAMILY_LABEL if grouping == "family" else BASE_REPRESENTATION_LABEL

        left_values = np.array([single[grouping].loc[name, formulation] for name in order])
        right_values = np.array([folds[grouping].loc[name, formulation] for name in order])
        right_text = spread(right_values, LABEL_GAP,
                            (SLOPE_YLIM[0] + SLOPE_LABEL_INSET, SLOPE_YLIM[1] - SLOPE_LABEL_INSET))

        ax.axhline(0.0, color=NEUTRAL_MID, linewidth=0.6, linestyle=(0, (3, 3)), alpha=0.7, zorder=1)

        for index, name in enumerate(order):

            colour = colours.get(name, NEUTRAL_MID)

            ax.plot([0, 1], [left_values[index], right_values[index]], color=colour, linewidth=1.15,
                    alpha=0.85, zorder=2, solid_capstyle="round")
            ax.scatter([0, 1], [left_values[index], right_values[index]], s=13, facecolor=colour,
                       edgecolor="none", zorder=3)
            ax.text(SLOPE_LABEL_X, right_text[index], labels.get(name, name), ha="left", va="center",
                    fontsize=6.0, color=colour)

        ax.set_xlim(-0.06, 1.06)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Single\nsplit", "Repeated\nCV"], fontsize=ANNOTATION_SMALL_SIZE)
        ax.set_ylim(*SLOPE_YLIM)
        ax.set_title(title, fontsize=ANNOTATION_SIZE, color=TEXT_COLOR, pad=5.0)
        ax.set_ylabel("Relative score, centred ↑", fontsize=ANNOTATION_SIZE)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, colors=TEXT_COLOR, length=0)

        _polish_axis(ax, grid_axis="y")
        for spine in ("top", "right", "bottom"):
            ax.spines[spine].set_visible(False)

        add_panel_label(ax, letter, dy=PANEL_LABEL_DY + 14.0)

    centre = (left_column + right_column + panel_w) / 2.0

    for title, top in (("Model families", top_row), ("Molecular representations", bottom_row)):
        fig.text(centre / width, 1.0 - (top - 0.44) / height, title, ha="center", va="bottom",
                 fontsize=ANNOTATION_SIZE, fontweight="medium", color=TEXT_COLOR)

    return fig


# Rank of every family and representation in every task, once per fold and once with the folds pooled
def rank_tables(folds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:

    per_fold, pooled = [], []

    for grouping, compute in RANK_GROUPINGS:
        for formulation, metric, val_metric, tasks in RANK_BLOCKS:

            block = pd.concat([compute(grp, tasks, formulation, metric, val_metric).assign(partition=part)
                               for part, grp in folds.groupby("seed")], ignore_index=True)

            per_fold.append(block[["task", grouping, "rank", "partition"]]
                            .rename(columns={grouping: "group"})
                            .assign(grouping=grouping, formulation=formulation))

            whole = compute(folds, tasks, formulation, metric, val_metric)
            pooled.append(whole.groupby(grouping)["rank"].mean().rename("pooled_rank")
                          .rename_axis("group").reset_index()
                          .assign(grouping=grouping, formulation=formulation))

    return pd.concat(per_fold, ignore_index=True), pd.concat(pooled, ignore_index=True)


# The pooled ranks are the released ordering, so refuse to draw a figure that disagrees with it
def check_pooled_ranks(pooled: pd.DataFrame) -> None:

    released = pd.read_csv(ORDERINGS).rename(columns={"task_type": "formulation", "mean_rank_cv": "released"})
    merged = pooled.merge(released[["formulation", "grouping", "group", "released"]],
                          on=["formulation", "grouping", "group"], how="left")

    if merged["released"].isna().any():
        raise SystemExit(f"groups missing from {ORDERINGS.name}: "
                         f"{sorted(merged.loc[merged['released'].isna(), 'group'])}")

    if not np.allclose(merged["pooled_rank"], merged["released"], rtol=1e-6):
        raise SystemExit(f"pooled ranks disagree with {ORDERINGS.name}")


# Kendall tau between the ordering of one fold and the ordering of the whole cross-validation
def fold_agreement(block: pd.DataFrame) -> float:

    taus = []

    for _, task_rows in block.groupby("task"):

        reference = task_rows.groupby("group")["rank"].mean()

        for _, fold_rows in task_rows.groupby("partition"):
            one = fold_rows.set_index("group")["rank"].reindex(reference.index)
            taus.append(stats.kendalltau(reference.values, one.values).statistic)

    return float(np.mean(taus))


# Where a single fold would have placed each group, against where the pooled folds place it
def plot_rank_stability(per_fold: pd.DataFrame, pooled: pd.DataFrame) -> plt.Figure:

    width = FIG_WIDTH_SUPP
    panel_w = 2.12
    family_h, representation_h = 10 * RANK_ROW_PITCH, 9 * RANK_ROW_PITCH
    top_row, gap = 0.58, 1.14
    bottom_row = top_row + family_h + gap
    height = bottom_row + representation_h + 0.98

    fig = plt.figure(figsize=(width, height))

    left_column, right_column = 0.92, 4.22

    panels = [("family", "regression", "Regression", "a", left_column, top_row, family_h),
              ("family", "classification", "Classification", "b", right_column, top_row, family_h),
              ("representation", "regression", "Regression", "c", left_column, bottom_row, representation_h),
              ("representation", "classification", "Classification", "d", right_column, bottom_row, representation_h)]

    for grouping, formulation, title, letter, left, top, panel_h in panels:

        ax = fig.add_axes((left / width, 1.0 - (top + panel_h) / height, panel_w / width, panel_h / height))

        block = per_fold[(per_fold["grouping"] == grouping) & (per_fold["formulation"] == formulation)]
        anchor = pooled[(pooled["grouping"] == grouping) & (pooled["formulation"] == formulation)]
        colours = MODEL_COLORS if grouping == "family" else BASE_REPRESENTATION_COLORS
        labels = FAMILY_LABEL if grouping == "family" else BASE_REPRESENTATION_LABEL

        summary = block.groupby("group")["rank"].agg(low="min", high="max",
                                                     q1=lambda s: s.quantile(0.25),
                                                     q3=lambda s: s.quantile(0.75))
        summary = summary.join(anchor.set_index("group")["pooled_rank"]).sort_values("pooled_rank")

        n_groups = len(summary)
        ladder = int(block.groupby(["task", "partition"])["group"].size().max())

        for index, (name, row) in enumerate(summary.iterrows()):

            colour = colours.get(name, NEUTRAL_MID)
            y = n_groups - 1 - index

            ax.plot([row["low"], row["high"]], [y, y], color=RANK_RANGE_COLOR, linewidth=0.7, zorder=2)

            for edge in (row["low"], row["high"]):
                ax.plot([edge, edge], [y - RANK_RANGE_CAP, y + RANK_RANGE_CAP], color=RANK_RANGE_COLOR,
                        linewidth=0.7, zorder=2)

            ax.plot([row["q1"], row["q3"]], [y, y], color=colour, linewidth=4.3,
                    solid_capstyle="round", alpha=0.92, zorder=3)
            ax.scatter([row["pooled_rank"]], [y], s=16.5, facecolor="white",
                       edgecolor=RANK_SUMMARY_COLOR, linewidth=1.0, zorder=5)

            ax.text(-0.055, y, labels.get(name, name), transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=ANNOTATION_SMALL_SIZE, color=colour)

        ax.set_xlim(0.42, ladder + 0.58)
        ax.set_xticks(range(1, ladder + 1))
        ax.set_ylim(-0.74, n_groups - 0.26)
        ax.set_yticks([])
        ax.set_xlabel("Rank within task (1 = best)")
        ax.set_title(title, fontsize=ANNOTATION_SIZE, color=TEXT_COLOR, pad=5.0)

        _polish_axis(ax, grid_axis="x")
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)

        fig.text((left + panel_w / 2.0) / width, 1.0 - (top + panel_h + 0.36) / height,
                 f"a single fold reproduces this ordering at $\\tau$ = {fold_agreement(block):.2f}",
                 ha="center", va="top", fontsize=ANNOTATION_SMALL_SIZE, color=NEUTRAL_LABEL)

        add_panel_label(ax, letter, dx=-58.0, dy=PANEL_LABEL_DY + 11.0)

    centre = (left_column + right_column + panel_w) / 2.0

    for title, top in (("Model families", top_row), ("Molecular representations", bottom_row)):
        fig.text(centre / width, 1.0 - (top - 0.40) / height, title, ha="center", va="bottom",
                 fontsize=ANNOTATION_SIZE, fontweight="medium", color=TEXT_COLOR)

    fig.text(centre / width, 1.0 - (bottom_row + representation_h + 0.76) / height,
             "bar: middle half of the folds      line: full range over the folds      "
             "ring: rank with every fold pooled",
             ha="center", va="top", fontsize=ANNOTATION_SMALL_SIZE, color=NEUTRAL_LABEL)

    return fig


# One column per fold that all six tasks share, holding the rank of each group averaged over the tasks
def bump_matrix(per_fold: pd.DataFrame, grouping: str, formulation: str) -> pd.DataFrame:

    block = per_fold[(per_fold["grouping"] == grouping) & (per_fold["formulation"] == formulation)]
    shared = sorted(set.intersection(*(set(rows["partition"]) for _, rows in block.groupby("task"))))

    return (block[block["partition"].isin(shared)]
            .groupby(["group", "partition"])["rank"].mean().unstack()[shared])


# The same ranks as a trajectory, where every crossing is an ordering a single fold would have reported
def plot_rank_bump(per_fold: pd.DataFrame, pooled: pd.DataFrame) -> plt.Figure:

    width = FIG_WIDTH_SUPP
    panel_w = 1.92
    family_h, representation_h = 10 * BUMP_PITCH, 9 * BUMP_PITCH
    top_row, gap = 0.60, 1.02
    bottom_row = top_row + family_h + gap
    height = bottom_row + representation_h + 0.80

    fig = plt.figure(figsize=(width, height))

    left_column, right_column = 0.56, 3.76

    panels = [("family", "regression", "Regression", "a", left_column, top_row, family_h),
              ("family", "classification", "Classification", "b", right_column, top_row, family_h),
              ("representation", "regression", "Regression", "c", left_column, bottom_row, representation_h),
              ("representation", "classification", "Classification", "d", right_column, bottom_row, representation_h)]

    for grouping, formulation, title, letter, left, top, panel_h in panels:

        ax = fig.add_axes((left / width, 1.0 - (top + panel_h) / height, panel_w / width, panel_h / height))

        matrix = bump_matrix(per_fold, grouping, formulation)
        anchor = (pooled[(pooled["grouping"] == grouping) & (pooled["formulation"] == formulation)]
                  .set_index("group")["pooled_rank"])
        colours = MODEL_COLORS if grouping == "family" else BASE_REPRESENTATION_COLORS
        labels = FAMILY_LABEL if grouping == "family" else BASE_REPRESENTATION_LABEL

        order = anchor.sort_values().index
        ladder = len(order)
        x = np.arange(1, matrix.shape[1] + 1, dtype=float)
        pooled_x = x[-1] + BUMP_POOLED_GAP

        text_y = spread(np.array([anchor[name] for name in order]), BUMP_LABEL_GAP, (1.0, float(ladder)))

        ax.axvline(x[-1] + BUMP_SEPARATOR, color=NEUTRAL_MID, linewidth=0.55,
                   linestyle=(0, (3, 3)), alpha=0.7, zorder=1)

        for index, name in enumerate(order):

            colour = colours.get(name, NEUTRAL_MID)
            values = matrix.loc[name].to_numpy(dtype=float)

            ax.plot(x, values, color=colour, linewidth=1.05, alpha=0.85, zorder=2,
                    solid_capstyle="round")
            ax.scatter(x, values, s=7.5, facecolor=colour, edgecolor="none", zorder=3)
            ax.plot([x[-1], pooled_x], [values[-1], anchor[name]], color=colour, linewidth=0.7,
                    alpha=0.35, linestyle=(0, (2, 2)), zorder=2)
            ax.scatter([pooled_x], [anchor[name]], s=15.0, facecolor="white",
                       edgecolor=colour, linewidth=1.0, zorder=4)

            ax.text(pooled_x + 0.42, text_y[index], labels.get(name, name), ha="left", va="center",
                    fontsize=ANNOTATION_SMALL_SIZE, color=colour)

        ax.set_xlim(0.45, pooled_x + 0.30)
        ax.set_xticks(list(x) + [pooled_x])
        ax.set_xticklabels([str(int(value)) for value in x] + ["all"])
        ax.set_ylim(ladder + 0.45, 0.55)
        ax.set_yticks(range(1, ladder + 1))
        ax.set_xlabel("Cross-validation fold")
        ax.set_ylabel("Mean rank over the six tasks")
        ax.set_title(title, fontsize=ANNOTATION_SIZE, color=TEXT_COLOR, pad=5.0)

        _polish_axis(ax, grid_axis="y")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        add_panel_label(ax, letter, dy=PANEL_LABEL_DY + 11.0)

    centre = (left_column + right_column + panel_w) / 2.0

    for title, top in (("Model families", top_row), ("Molecular representations", bottom_row)):
        fig.text(centre / width, 1.0 - (top - 0.40) / height, title, ha="center", va="bottom",
                 fontsize=ANNOTATION_SIZE, fontweight="medium", color=TEXT_COLOR)

    fig.text(centre / width, 1.0 - (bottom_row + representation_h + 0.56) / height,
             "the folds of different tasks are independent, so a column is one draw of the whole "
             "benchmark rather than a shared partition",
             ha="center", va="top", fontsize=ANNOTATION_SMALL_SIZE, color=NEUTRAL_LABEL)

    return fig


# The same folds as plot_rank_bump, scored on the one reference of the whole study rather than ranked
def score_bump_matrix(folds: pd.DataFrame, references: tuple[pd.DataFrame, pd.DataFrame],
                      per_fold: pd.DataFrame, grouping: str, compute, formulation: str) -> pd.DataFrame:

    shared = list(bump_matrix(per_fold, grouping, formulation).columns)

    columns = {}

    for partition in shared:
        cells = method_performance_cells(folds[folds["seed"] == partition], grouping, compute, *references)[1]
        columns[partition] = cells.set_index([grouping, "formulation"])["value"].xs(formulation, level="formulation")

    return pd.DataFrame(columns)[shared]


# Spread between the groups against the part of the fold spread that moves them past each other
def bump_signal_to_noise(matrix: pd.DataFrame) -> float:

    values = matrix.to_numpy(dtype=float)
    residual = values - values.mean(axis=1, keepdims=True) - values.mean(axis=0, keepdims=True) + values.mean()
    degrees = (values.shape[0] - 1) * (values.shape[1] - 1)

    return float(matrix.mean(axis=1).std(ddof=1) / np.sqrt((residual ** 2).sum() / degrees))


# The trajectory of plot_rank_bump in the units of the slope chart, where the gap itself is visible
def plot_score_bump(folds: pd.DataFrame, references: tuple[pd.DataFrame, pd.DataFrame],
                    per_fold: pd.DataFrame) -> plt.Figure:

    width = FIG_WIDTH_SUPP
    panel_w, panel_h = 1.92, 1.92
    top_row, gap = 0.60, 1.16
    bottom_row = top_row + panel_h + gap
    height = bottom_row + panel_h + 0.80

    fig = plt.figure(figsize=(width, height))

    left_column, right_column = 0.62, 3.82

    panels = [("family", "regression", "Regression", "a", left_column, top_row),
              ("family", "classification", "Classification", "b", right_column, top_row),
              ("representation", "regression", "Regression", "c", left_column, bottom_row),
              ("representation", "classification", "Classification", "d", right_column, bottom_row)]

    computes = dict(RANK_GROUPINGS)

    for grouping, formulation, title, letter, left, top in panels:

        ax = fig.add_axes((left / width, 1.0 - (top + panel_h) / height, panel_w / width, panel_h / height))

        matrix = score_bump_matrix(folds, references, per_fold, grouping, computes[grouping], formulation)
        anchor = (method_performance_cells(folds, grouping, computes[grouping], *references)[1]
                  .set_index([grouping, "formulation"])["value"].xs(formulation, level="formulation"))
        colours = MODEL_COLORS if grouping == "family" else BASE_REPRESENTATION_COLORS
        labels = FAMILY_LABEL if grouping == "family" else BASE_REPRESENTATION_LABEL

        order = anchor.sort_values(ascending=False).index
        x = np.arange(1, matrix.shape[1] + 1, dtype=float)
        pooled_x = x[-1] + BUMP_POOLED_GAP

        low = min(matrix.to_numpy().min(), anchor.min())
        high = max(matrix.to_numpy().max(), anchor.max())
        pad = 0.07 * (high - low)
        limits = (low - pad, high + pad)

        text_y = spread(np.array([anchor[name] for name in order]),
                        0.052 * (limits[1] - limits[0]), limits)

        ax.axvline(x[-1] + BUMP_SEPARATOR, color=NEUTRAL_MID, linewidth=0.55,
                   linestyle=(0, (3, 3)), alpha=0.7, zorder=1)

        for index, name in enumerate(order):

            colour = colours.get(name, NEUTRAL_MID)
            values = matrix.loc[name].to_numpy(dtype=float)

            ax.plot(x, values, color=colour, linewidth=1.05, alpha=0.85, zorder=2,
                    solid_capstyle="round")
            ax.scatter(x, values, s=7.5, facecolor=colour, edgecolor="none", zorder=3)
            ax.plot([x[-1], pooled_x], [values[-1], anchor[name]], color=colour, linewidth=0.7,
                    alpha=0.35, linestyle=(0, (2, 2)), zorder=2)
            ax.scatter([pooled_x], [anchor[name]], s=15.0, facecolor="white",
                       edgecolor=colour, linewidth=1.0, zorder=4)
            ax.plot([pooled_x + 0.13, pooled_x + 0.36], [anchor[name], text_y[index]],
                    color=colour, linewidth=0.5, alpha=0.65, zorder=2)

            ax.text(pooled_x + 0.42, text_y[index], labels.get(name, name), ha="left", va="center",
                    fontsize=ANNOTATION_SMALL_SIZE, color=colour)

        ax.set_xlim(0.45, pooled_x + 0.30)
        ax.set_xticks(list(x) + [pooled_x])
        ax.set_xticklabels([str(int(value)) for value in x] + ["all"])
        ax.set_ylim(*limits)
        ax.set_xlabel("Cross-validation fold")
        ax.set_ylabel("Relative score over the six tasks")
        ax.set_title(title, fontsize=ANNOTATION_SIZE, color=TEXT_COLOR, pad=5.0)
        _two_decimal_ticks(ax.yaxis)

        _polish_axis(ax, grid_axis="y")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        fig.text((left + panel_w / 2.0) / width, 1.0 - (top + panel_h + 0.50) / height,
                 f"spread between groups is {bump_signal_to_noise(matrix):.2f} of the spread that reorders them",
                 ha="center", va="top", fontsize=ANNOTATION_SMALL_SIZE, color=NEUTRAL_LABEL)

        add_panel_label(ax, letter, dy=PANEL_LABEL_DY + 11.0)

    centre = (left_column + right_column + panel_w) / 2.0

    for title, top in (("Model families", top_row), ("Molecular representations", bottom_row)):
        fig.text(centre / width, 1.0 - (top - 0.40) / height, title, ha="center", va="bottom",
                 fontsize=ANNOTATION_SIZE, fontweight="medium", color=TEXT_COLOR)

    fig.text(centre / width, 1.0 - (bottom_row + panel_h + 0.70) / height,
             "every fold is scored on the one reference of the whole study, never on a reference of its own",
             ha="center", va="top", fontsize=ANNOTATION_SMALL_SIZE, color=NEUTRAL_LABEL)

    return fig


# Row position of every contrast, with a gap opened between the pre-registered groups
def contrast_rows(contrasts: pd.DataFrame) -> pd.DataFrame:

    rows, offset = [], 0.0

    for index, group in enumerate(CONTRAST_GROUPS):

        block = contrasts[(contrasts["analysis"] == group) & (contrasts["metric"] == CONTRAST_METRIC)]

        if block.empty:
            raise SystemExit(f"no confirmatory rows for {group}")

        offset += CONTRAST_GROUP_GAP if index else 0.0

        for comparison in block["comparison"]:
            rows.append({"comparison": comparison, "y": -offset})
            offset += 1.0

    return pd.DataFrame(rows)


# The fourteen confirmatory contrasts under both protocols, as paired estimates with their intervals
def plot_contrasts(contrasts: pd.DataFrame) -> plt.Figure:

    rows = contrast_rows(contrasts)
    span = max(contrasts[[f"ci_{side}_{protocol}" for side in ("lo", "hi")
                          for protocol, _, _ in CONTRAST_PROTOCOLS]].abs().max()) * 1.10

    label_w, panel_w, panel_h = 1.92, 2.40, 0.30 * len(rows) + 0.52
    top_pad, bottom_pad, right_pad = 0.40, 0.74, 0.16
    width = label_w + panel_w + right_pad
    height = top_pad + panel_h + bottom_pad

    fig = plt.figure(figsize=(width, height))

    ax = fig.add_axes((label_w / width, bottom_pad / height, panel_w / width, panel_h / height))
    panel = contrasts[contrasts["metric"] == CONTRAST_METRIC].set_index("comparison")

    ax.axvline(0.0, color=SPINE_COLOR, linewidth=0.75, linestyle=(0, (3, 2)), zorder=1)

    for protocol, _, colour in CONTRAST_PROTOCOLS:

        shift = -CONTRAST_OFFSET if protocol == "single" else CONTRAST_OFFSET

        for _, row in rows.iterrows():

            record = panel.loc[row["comparison"]]
            y = row["y"] + shift

            ax.plot([record[f"ci_lo_{protocol}"], record[f"ci_hi_{protocol}"]], [y, y],
                    color=colour, linewidth=0.95, solid_capstyle="round", zorder=3)
            ax.scatter(record[f"estimate_{protocol}"], y, s=15.0, zorder=5, linewidth=0.9,
                       facecolor=AX_FACE, edgecolor=colour)

    ax.set_xlim(-span, span)
    ax.set_ylim(rows["y"].min() - 0.82, 0.82)
    ax.set_yticks(rows["y"].to_numpy())
    ax.set_yticklabels(list(rows["comparison"]), fontsize=ANNOTATION_SMALL_SIZE)
    ax.set_xlabel("Effect (balanced accuracy) →", fontsize=ANNOTATION_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, colors=TEXT_COLOR, length=0)
    _two_decimal_ticks(ax.xaxis)

    _polish_axis(ax, grid_axis="x")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    handles = [plt.Line2D([0], [0], marker="o", color=colour, markerfacecolor=AX_FACE, markeredgecolor=colour,
                          markeredgewidth=0.9, markersize=3.9, linewidth=0.95, label=label)
               for _, label, colour in CONTRAST_PROTOCOLS]

    add_figure_legend(fig, handles, loc="lower center", ncol=2, frameon=False,
                      bbox_to_anchor=((label_w + 0.5 * panel_w) / width, 0.0),
                      fontsize=ANNOTATION_SIZE, handletextpad=0.8, columnspacing=1.6)

    return fig


# Share of the 231 within-task pairs that the folds separate, against the size of the test fold
def resolution_cells() -> pd.DataFrame:

    pairs = pd.read_csv(PAIRS)
    folds = pd.read_csv(FOLDS)
    sizes = folds[folds["split_method"] == "butina_cv"].groupby("task")["n_test"].mean()

    rows = []

    for (task, metric), group in pairs.groupby(["task", "metric"]):

        stem = task.rsplit("_", 1)[0]

        rows.append({"task": task, "stem": stem,
                     "formulation": "classification" if task.endswith("_cls") else "regression",
                     "n_test": float(sizes[stem]),
                     "resolved": float((group["p_adj"] < 0.05).mean()),
                     "n_pairs": len(group)})

    return pd.DataFrame(rows)


# Least squares of the separated share on log10 of the test-fold size, one fit per formulation
# over its own six tasks. The two fits share the compounds and the partitions and differ only in
# the metric the pairs are tested on, so they are two readings of one design and not two samples.
def resolution_fits(cells: pd.DataFrame) -> dict:

    fits = {}

    for formulation, group in cells.groupby("formulation"):

        log_n = np.log10(group["n_test"].to_numpy(dtype=float))
        share = 100.0 * group["resolved"].to_numpy(dtype=float)
        fit = stats.linregress(log_n, share)

        fits[formulation] = {"slope": float(fit.slope), "intercept": float(fit.intercept),
                             "r": float(fit.rvalue), "p": float(fit.pvalue), "n": int(len(group)),
                             "lo": float(log_n.min()), "hi": float(log_n.max())}

    return fits


# Why nothing separates on the small tasks: resolving power against test-fold size
def plot_resolution(cells: pd.DataFrame) -> plt.Figure:

    fig = plt.figure(figsize=(4.45, 3.05))
    ax = fig.add_axes((0.145, 0.165, 0.825, 0.785))

    for _, row in cells.iterrows():

        colour = PROPERTY_COLOR.get(task_property(row["task"]), NEUTRAL_LABEL)

        ax.scatter(row["n_test"], 100.0 * row["resolved"], s=26.0, zorder=4, linewidth=0.9,
                   marker=RESOLUTION_MARKERS[row["formulation"]],
                   facecolor=colour if row["formulation"] == "regression" else AX_FACE, edgecolor=colour)

    for fit in resolution_fits(cells).values():

        span = np.array([fit["lo"], fit["hi"]])

        ax.plot(10.0 ** span, fit["intercept"] + fit["slope"] * span, zorder=2,
                color=NEUTRAL_MID, linewidth=RESOLUTION_FIT_WIDTH, alpha=RESOLUTION_FIT_ALPHA,
                linestyle=RESOLUTION_FIT_DASH, dash_capstyle="round")

    for stem, group in cells.groupby("stem"):

        anchor = group.loc[group["resolved"].idxmax()]

        ax.annotate(TASK_LABEL.get(f"{stem}_reg", stem),
                    xy=(float(anchor["n_test"]), 100.0 * float(anchor["resolved"])),
                    xytext=(0.0, RESOLUTION_LABEL_GAP), textcoords="offset points",
                    ha="center", va="bottom", fontsize=ANNOTATION_SMALL_SIZE, color=NEUTRAL_LABEL,
                    path_effects=RESOLUTION_LABEL_HALO)

    ax.set_xscale("log")
    ax.set_xlim(70.0, 3400.0)
    ax.set_ylim(-4.0, 76.0)
    ax.set_xlabel("Compounds in the test fold", fontsize=ANNOTATION_SIZE)
    ax.set_ylabel("Pairs the folds separate (%)", fontsize=ANNOTATION_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, colors=TEXT_COLOR, length=0)

    _polish_axis(ax, grid_axis="y")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    handles = [plt.Line2D([0], [0], marker=RESOLUTION_MARKERS[formulation], color="none", markersize=4.4,
                          markerfacecolor=NEUTRAL_LABEL if formulation == "regression" else AX_FACE,
                          markeredgecolor=NEUTRAL_LABEL, markeredgewidth=0.9, label=formulation.capitalize())
               for formulation in ("regression", "classification")]
    handles += [plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=colour, markeredgecolor="none",
                           markersize=4.4, label=prop) for prop, colour in PROPERTY_COLOR.items()]

    ax.legend(handles=handles, loc="lower right", ncol=1, frameon=False, fontsize=ANNOTATION_SMALL_SIZE,
              handletextpad=0.6, labelspacing=0.55, borderpad=0.2)

    return fig


PRETRAINED_STRINGS = ["chemberta2", "peptide_clm2"]
SCRATCH_STRINGS = ["lstm", "transformer"]
METRIC_COLORS = {"rmse": "#5C7F94", "qf3": "#867E01", "balanced_acc": "#66408A", "auroc": "#C48A61"}
METRIC_TEXT = {"rmse": "RMSE", "qf3": "Q²F3", "balanced_acc": "Balanced accuracy", "auroc": "AUROC"}


# Pretrained minus scratch on SMILES, as a paired difference over the test folds of each task
def pretraining_cells(cv: pd.DataFrame) -> pd.DataFrame:

    rows = []

    for task in MAIN_CLS_TASKS:

        folds = cv[(cv["split_method"] == "butina_cv") & (cv["task"] == task)]
        wide = folds.pivot_table(index="partition", columns="model_key", values="balanced_acc")
        delta = (wide[PRETRAINED_STRINGS].mean(axis=1) - wide[SCRATCH_STRINGS].mean(axis=1)).dropna()
        values = delta.to_numpy(dtype=float)
        low, high = stats.t.interval(0.95, len(values) - 1, loc=values.mean(), scale=stats.sem(values))

        rows.append({"task": task,
                     "n_test": float(folds.groupby("partition")["n_test"].first().mean()),
                     "n_folds": len(values),
                     "effect": float(values.mean()),
                     "ci_lo": float(low),
                     "ci_hi": float(high)})

    return pd.DataFrame(rows).sort_values("effect").reset_index(drop=True)


# Where the pretraining advantage survives, as a paired fold-level effect with its 95% interval
def plot_pretraining(cells: pd.DataFrame) -> plt.Figure:

    fig = plt.figure(figsize=(4.6, 2.55))
    ax = fig.add_axes((0.176, 0.175, 0.804, 0.805))

    ax.axvline(0.0, color=SPINE_COLOR, linewidth=0.75, linestyle=(0, (3, 2)), zorder=1)

    for index, row in cells.iterrows():

        colour = PROPERTY_COLOR.get(task_property(row["task"]), NEUTRAL_LABEL)

        ax.errorbar(row["effect"], index, xerr=[[row["effect"] - row["ci_lo"]], [row["ci_hi"] - row["effect"]]],
                    fmt="none", ecolor=colour, elinewidth=1.0, capsize=1.9, capthick=1.0, zorder=4)
        ax.scatter(row["effect"], index, s=24.0, zorder=5, linewidth=1.0,
                   facecolor=colour, edgecolor=colour)

    ax.set_yticks(range(len(cells)))
    ax.set_yticklabels([TASK_LABEL[task] for task in cells["task"]], fontsize=ANNOTATION_SMALL_SIZE)
    ax.set_ylim(-0.72, len(cells) - 0.02)
    ax.set_xlim(-0.058, 0.104)
    ax.set_xlabel("Pretrained − scratch (balanced accuracy)", fontsize=ANNOTATION_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, colors=TEXT_COLOR, length=0)
    _two_decimal_ticks(ax.xaxis)

    _polish_axis(ax, grid_axis="x")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    return fig


# Across-fold against across-seed variability of every task, configuration and metric
def plot_variability(frame: pd.DataFrame) -> plt.Figure:

    work = frame.dropna(subset=["sd_folds", "sd_seeds"])
    work = work[(work["sd_folds"] > 0) & (work["sd_seeds"] > 0)]

    fig = plt.figure(figsize=(4.5, 3.5))
    ax = fig.add_axes((0.138, 0.135, 0.845, 0.83))

    edge = [min(work["sd_seeds"].min(), work["sd_folds"].min()) * 0.85,
            max(work["sd_seeds"].max(), work["sd_folds"].max()) * 1.2]

    ax.plot(edge, edge, color=NEUTRAL_LABEL, linewidth=0.8, linestyle=(0, (3, 2)), zorder=4)

    for metric, colour in METRIC_COLORS.items():
        part = work[work["metric"] == metric]
        ax.scatter(part["sd_seeds"], part["sd_folds"], s=5.0, color=colour, edgecolor="none",
                   alpha=0.45, zorder=3, label=f"{METRIC_TEXT[metric]}  ×{part['ratio'].median():.1f}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*edge)
    ax.set_ylim(*edge)
    ax.set_xlabel("SD across the five seeds", fontsize=ANNOTATION_SIZE)
    ax.set_ylabel("SD across the CV folds", fontsize=ANNOTATION_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, colors=TEXT_COLOR, length=0)

    _polish_axis(ax, grid_axis="both")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    above = 100.0 * float((work["sd_folds"] > work["sd_seeds"]).mean())
    ax.text(0.155, 0.025, f"{above:.0f}% of {len(work)} above the diagonal\nmedian ×{work['ratio'].median():.2f}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=ANNOTATION_SIZE, color=TEXT_COLOR)
    ax.legend(loc="lower right", frameon=False, fontsize=ANNOTATION_SMALL_SIZE, handletextpad=0.5,
              labelspacing=0.45, borderpad=0.2)

    return fig


# One render per export format, because _save_plot closes the figure it writes
def save_figure(build, stem: str) -> None:
    for suffix in (".svg", ".png"):
        _save_plot(build(), FIGURES / f"{stem}{suffix}", align_labels=False)


def main() -> None:

    _apply_results_plot_style()
    FIGURES.mkdir(parents=True, exist_ok=True)

    print(f"Reading tables from {TABLES} ...")
    contrasts = pd.read_csv(CONTRASTS)

    print("Figure: confirmatory contrasts ...")
    save_figure(lambda: plot_contrasts(contrasts), "sfig_cv_contrasts")

    print("Figure: resolving power ...")
    cells = resolution_cells()
    save_figure(lambda: plot_resolution(cells), "sfig_cv_resolution")

    print("Figure: fold against seed variability ...")
    variability = pd.read_csv(TABLES / "q1_split_vs_seed.csv")
    save_figure(lambda: plot_variability(variability), "sfig_cv_variability")

    if not any((CV_ROOT / "runs").rglob("*.json")):
        print(f"No run records under {CV_ROOT / 'runs'}; skipping the six figures that need them.")
        return

    print("Loading runs ...")
    seeds, cv = load_seed_results(), load_cv()

    print("Figure: endpoint learnability under CV ...")
    save_figure(lambda: plot_endpoint_comparison(cv), "sfig_cv_endpoint")

    print("Figure: slope chart ...")
    folds      = as_seed_frame(cv)
    references = shared_references(folds, seeds)
    save_figure(lambda: plot_slope(performance_cells(seeds, references), performance_cells(folds, references)),
                "sfig_cv_slope")

    print("Figure: rank stability across folds ...")
    per_fold_ranks, pooled_ranks = rank_tables(folds)
    check_pooled_ranks(pooled_ranks)
    save_figure(lambda: plot_rank_stability(per_fold_ranks, pooled_ranks), "sfig_cv_rank_stability")

    print("Figure: rank trajectory across folds ...")
    save_figure(lambda: plot_rank_bump(per_fold_ranks, pooled_ranks), "sfig_cv_rank_bump")

    print("Figure: score trajectory across folds ...")
    save_figure(lambda: plot_score_bump(folds, references, per_fold_ranks), "sfig_cv_score_bump")

    print("Figure: pretraining by task ...")
    pretraining = pretraining_cells(cv)
    save_figure(lambda: plot_pretraining(pretraining), "sfig_cv_pretraining")


if __name__ == "__main__":
    main()
