import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cycpepnet.analyze._result_helpers import add_panel_label, add_panel_title
from cycpepnet.analyze._results_config import ANNOTATION_SMALL_SIZE, FIG_FACE, FIG_WIDTH_SUPP, SAVE_DPI, TEXT_COLOR
from cycpepnet.analyze._results_style import _apply_results_plot_style, _export_bbox, _format_path, _polish_axis
from cycpepnet.paths import DATA_ROOT
from cycpepnet.utils import get_processed_csv_path, print_completion_message, print_section_header, print_subsection_header, tee_stdout_to_log


DEFAULT_OUT_ROOT = Path("outputs/half_life_sources")

DATASET      = "peplife2_pepmsnd_peptherdia"
TARGET       = "Half_Life_Hours"
SOURCE_COL   = "Source_Dataset"
FIGURE_STEM  = "sfig_half_life_sources"
EXPORT_FORMATS = (".png", ".svg")

IN_VITRO_SOURCES = ("peplife2", "pepmsnd")
IN_VIVO_SOURCES  = ("peptherdia",)

GROUP_ORDER = ("in vitro", "in vivo", "cross-group")

SOURCE_ORDER = ("peplife2", "pepmsnd", "peptherdia", "peplife2+pepmsnd", "pepmsnd+peptherdia")

SOURCE_COLOR = {
    "peplife2":           "#AB6E16",
    "pepmsnd":            "#E2C69E",
    "peptherdia":         "#2F5A78",
    "peplife2+pepmsnd":   "#6F6A62",
    "pepmsnd+peptherdia": "#9B948A",
}

GROUP_COLOR = {
    "in vitro":    "#AB6E16",
    "in vivo":     "#2F5A78",
    "cross-group": "#6F6A62",
}

ASSAY_MODE_COLUMN = {
    "peplife2": "Vivo/Vitro",
    "pepmsnd":  "In_Vivo_Vitro",
}

STAT_FIELDS = ("n", "mean", "median", "sd", "min", "max")

FIG_HEIGHT        = 3.05
TITLE_DY          = 13.0
BOX_EDGE          = "#5F5A53"
BOX_LINEWIDTH     = 0.75
MEDIAN_LINEWIDTH  = 1.35
POINT_SIZE        = 5.0
POINT_ALPHA       = 0.55


# Assign a Source_Dataset label to its assay group
def source_group(label: str) -> str:

    parts = set(str(label).split("+"))

    in_vitro = bool(parts & set(IN_VITRO_SOURCES))
    in_vivo  = bool(parts & set(IN_VIVO_SOURCES))

    if in_vitro and in_vivo:
        return "cross-group"

    return "in vitro" if in_vitro else "in vivo"


# Combined half-life table with its log target and assay group
def load_half_life(data_root: Path) -> pd.DataFrame:

    df = pd.read_csv(get_processed_csv_path(DATASET, data_root=data_root))

    if not df["SMILES"].is_unique:
        raise ValueError(f"[{DATASET}] combined table holds duplicate SMILES")

    if (df[TARGET] <= 0).any():
        raise ValueError(f"[{DATASET}] non-positive {TARGET} values cannot be log-transformed")

    df["log_half_life"] = np.log10(df[TARGET])
    df["assay_group"]   = df[SOURCE_COL].map(source_group)

    return df


# Counts and percentages of one categorical column
def category_counts(df: pd.DataFrame, column: str, order: tuple) -> pd.DataFrame:

    counts  = df[column].value_counts()
    present = [value for value in order if value in counts.index]
    extra   = [value for value in counts.index if value not in order]

    records = [
        {column: value, "n_compounds": int(counts[value]), "percent": round(100.0 * counts[value] / len(df), 2)}
        for value in present + extra
    ]

    return pd.DataFrame.from_records(records)


# Location and spread of the log half-life within one slice
def _stats(values: np.ndarray) -> dict:
    return {
        "n":      int(values.size),
        "mean":   float(np.mean(values)),
        "median": float(np.median(values)),
        "sd":     float(np.std(values, ddof=1)) if values.size > 1 else float("nan"),
        "min":    float(np.min(values)),
        "max":    float(np.max(values)),
    }


# Log half-life distribution for every source label and every assay group
def distribution_table(df: pd.DataFrame) -> pd.DataFrame:

    records = []

    for level, column, order in (("source", SOURCE_COL, SOURCE_ORDER), ("group", "assay_group", GROUP_ORDER)):

        present = [v for v in order if v in set(df[column])] + [v for v in df[column].unique() if v not in order]

        for value in present:
            values = df.loc[df[column] == value, "log_half_life"].to_numpy()
            records.append({"level": level, "category": value, **_stats(values)})

    records.append({"level": "all", "category": "all compounds", **_stats(df["log_half_life"].to_numpy())})

    return pd.DataFrame.from_records(records).round({f: 4 for f in STAT_FIELDS[1:]})


# Normalise an upstream vivo/vitro value
def _normalise_mode(value) -> str:
    text = str(value).strip().lower()
    return text if text in ("in vivo", "in vitro") else "unknown"


# Assay mode actually recorded upstream for each combined compound
def vivo_vitro_audit(df: pd.DataFrame, data_root: Path) -> pd.DataFrame:

    kept   = set(df["SMILES"])
    frames = []

    for source, column in ASSAY_MODE_COLUMN.items():

        upstream = pd.read_csv(get_processed_csv_path(source, data_root=data_root))

        if column not in upstream.columns:
            print(f"  WARNING: {source} has no {column} column; skipped from the audit")
            continue

        slice_ = upstream.loc[upstream["SMILES"].isin(kept), ["SMILES", column]].copy()
        slice_["mode"]   = slice_[column].map(_normalise_mode)
        slice_["source"] = source
        frames.append(slice_[["SMILES", "source", "mode"]])

    if not frames:
        return pd.DataFrame()

    upstream = pd.concat(frames, ignore_index=True)
    records  = []

    for source, group in list(upstream.groupby("source")) + [("peplife2+pepmsnd pooled", upstream)]:

        modes = group.groupby("SMILES")["mode"].apply(lambda s: frozenset(s) - {"unknown"} or frozenset({"unknown"}))
        label = modes.map(lambda s: "both (averaged)" if len(s) > 1 else next(iter(s)))
        total = int(label.size)

        for value in ("in vivo", "in vitro", "both (averaged)", "unknown"):
            records.append({
                "source":      source,
                "assay_mode":  value,
                "n_compounds": int((label == value).sum()),
                "percent":     round(100.0 * float((label == value).mean()), 2),
                "source_total": total,
            })

    return pd.DataFrame.from_records(records)


# Columns of the stored combined CSV that could carry assay context
def context_columns(data_root: Path) -> list[str]:

    wanted  = ("assay", "matrix", "species", "protease", "sample", "vivo", "vitro", "route", "tissue", "organism")
    stored  = pd.read_csv(get_processed_csv_path(DATASET, data_root=data_root), nrows=0).columns

    return [column for column in stored if any(token in column.lower() for token in wanted)]


# One box-and-point panel of log half-life by category
def _draw_panel(ax: plt.Axes, df: pd.DataFrame, column: str, order: tuple, colors: dict, title: str) -> None:

    present = [value for value in order if value in set(df[column])]
    data    = [df.loc[df[column] == value, "log_half_life"].to_numpy() for value in present]
    rng     = np.random.default_rng(42)

    ax.boxplot(data, positions=range(len(present)), widths=0.56, showfliers=False,
               boxprops=dict(facecolor="none", edgecolor=BOX_EDGE, linewidth=BOX_LINEWIDTH),
               whiskerprops=dict(color=BOX_EDGE, linewidth=BOX_LINEWIDTH),
               capprops=dict(color=BOX_EDGE, linewidth=BOX_LINEWIDTH),
               medianprops=dict(color=BOX_EDGE, linewidth=MEDIAN_LINEWIDTH),
               patch_artist=True)

    for index, (value, values) in enumerate(zip(present, data)):
        jitter = rng.uniform(-0.17, 0.17, size=values.size)
        ax.scatter(index + jitter, values, s=POINT_SIZE, color=colors[value],
                   alpha=POINT_ALPHA, linewidths=0.0, zorder=3)
        ax.annotate(f"n={values.size}", xy=(index, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0.0, 2.0), textcoords="offset points", ha="center", va="bottom",
                    fontsize=ANNOTATION_SMALL_SIZE, color=TEXT_COLOR)

    _polish_axis(ax, grid_axis="y")
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([value.replace("+", "+\n") for value in present], rotation=0)
    ax.tick_params(axis="x", labelsize=ANNOTATION_SMALL_SIZE)
    add_panel_title(ax, title, dy=TITLE_DY)


# Supplementary figure of half-life distributions by source and by assay group
def plot_half_life_sources(df: pd.DataFrame, out_root: Path) -> None:

    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH_SUPP, FIG_HEIGHT),
                             gridspec_kw={"width_ratios": [1.75, 1.0]})

    _draw_panel(axes[0], df, SOURCE_COL, SOURCE_ORDER, SOURCE_COLOR, "By source dataset")
    _draw_panel(axes[1], df, "assay_group", GROUP_ORDER, GROUP_COLOR, "By assay group")

    for index, ax in enumerate(axes):
        add_panel_label(ax, "ab"[index])

    axes[0].set_ylabel(r"log$_{10}$(half-life / h)")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 1.0))
    _save_figure(fig, out_root / FIGURE_STEM)


# Write the figure to every export format
def _save_figure(fig: plt.Figure, stem: Path) -> None:

    bbox = _export_bbox(fig, 0.07)

    for suffix in EXPORT_FORMATS:
        path = _format_path(stem.with_suffix(suffix), suffix)
        fig.savefig(path, dpi=SAVE_DPI, bbox_inches=bbox, facecolor=FIG_FACE)
        print(f"  Saved: {path}")

    plt.close(fig)


# Print a table of counts
def _print_counts(table: pd.DataFrame, column: str, title: str) -> None:

    print_subsection_header(title)
    print(f"  {column:<24}{'n':>6}{'percent':>10}")

    for _, row in table.iterrows():
        print(f"  {str(row[column]):<24}{row['n_compounds']:>6}{row['percent']:>9.2f}%")


# Print the log half-life distribution table
def _print_distribution(table: pd.DataFrame) -> None:

    print_subsection_header("log10(Half_Life_Hours) by source and by group")
    print(f"  {'level':<7}{'category':<24}{'n':>5}{'mean':>9}{'median':>9}{'sd':>9}{'min':>9}{'max':>9}")

    for _, row in table.iterrows():
        sd = f"{row['sd']:>9.3f}" if pd.notna(row["sd"]) else f"{'n/a':>9}"
        print(f"  {row['level']:<7}{str(row['category']):<24}{row['n']:>5}"
              f"{row['mean']:>9.3f}{row['median']:>9.3f}{sd}{row['min']:>9.3f}{row['max']:>9.3f}")


# Print the upstream assay-mode audit
def _print_audit(table: pd.DataFrame) -> None:

    print_subsection_header("Assay mode recorded upstream (compounds reaching the combined set)")

    for source, group in table.groupby("source", sort=False):
        total = int(group["source_total"].iloc[0])
        print(f"\n  {source}  ({total} compounds)")
        for _, row in group.iterrows():
            if row["n_compounds"]:
                print(f"    {row['assay_mode']:<18}{row['n_compounds']:>5}  ({row['percent']:.1f}%)")


# Describe the half-life sources and export the tables and figure
def main(data_root: Path, out_root: Path) -> None:

    print_section_header("Half-life Sources")

    df = load_half_life(data_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"\n  {len(df)} compounds, {df['SMILES'].nunique()} unique SMILES")

    context = context_columns(data_root)
    print(f"  Assay-context columns in the combined CSV: {context if context else 'NONE'}")

    sources = category_counts(df, SOURCE_COL, SOURCE_ORDER)
    groups  = category_counts(df, "assay_group", GROUP_ORDER)
    dist    = distribution_table(df)
    audit   = vivo_vitro_audit(df, data_root)

    _print_counts(sources, SOURCE_COL, "Compounds by source label")
    _print_counts(groups, "assay_group", "Compounds by assay group")
    print("")
    _print_distribution(dist)

    if not audit.empty:
        print("")
        _print_audit(audit)

    for table, name in ((sources, "source_counts.csv"), (groups, "group_counts.csv"),
                        (dist, "half_life_distribution.csv"), (audit, "vivo_vitro_audit.csv")):
        if table.empty:
            continue
        table.to_csv(out_root / name, index=False)
        print(f"\n  Saved: {out_root / name}")

    _apply_results_plot_style()
    plot_half_life_sources(df, out_root)


# Parse the command line
def _parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Composition and half-life distribution of the combined half-life dataset by source.",
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT, help="Root of the processed datasets.")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT, help="Directory receiving the tables and figure.")

    return parser.parse_args()


if __name__ == "__main__":

    with tee_stdout_to_log("analyze_half_life_sources.log"):
        args = _parse_args()
        main(args.data_root, args.out_root)
        print_completion_message()
