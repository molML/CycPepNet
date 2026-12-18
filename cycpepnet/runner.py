import argparse
import json
import os
import socket
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import pandas as pd
import wandb
import torch
from cycpepnet.benchmark import BENCHMARK_TASKS, BenchmarkTask, DATA_ROOT, load_task_data
from cycpepnet.cv import CV_METHODS, CV_OF_SPLIT, CV_ROOT, CV_TASKS, cv_jobs, generate_partitions, is_done, read_job_chunk, result_path as cv_result_path, write_job_list
from cycpepnet.models.baseline import MeanPredictor
from cycpepnet.models.fps import RandomForestModel, XGBoostModel
from cycpepnet.models.graphs import GCNModel, MPNNModel
from cycpepnet.models.pretrained import ChemBERTa2Model, MolCLRModel, PretrainedGINModel, PeptideCLM2Model
from cycpepnet.models.strings import LSTMModel, TransformerModel, FragSMILESTokenizer
from cycpepnet.evaluation import RepType, evaluate_model
from cycpepnet.utils.provenance import atomic_json, atomic_predictions, file_sha256, resumable, run_provenance
from cycpepnet.utils import print_completion_message, print_section_header, print_subsection_header
from cycpepnet.utils import get_processed_dataset_dir
from cycpepnet.utils.splitting import assert_valid_split, load_split


# Configuration constants
RESULTS_ROOT              = Path("outputs/runs")
SEEDS                     = [0, 1, 2, 3, 4]
CANONICAL_SPLIT           = "butina_morgan"
SPLIT_METHODS             = ["butina_morgan", "random"]
NEURAL_KEYS: set[str]     = {"lstm", "lstm_fragsmiles", "transformer", "transformer_fragsmiles", "gcn", "mpnn", "chemberta2", "peptide_clm2", "pretrained_gin", "molclr"}

# Weights & Biases configuration
WANDB_ENTITY     = os.environ.get("WANDB_ENTITY")
WANDB_PROJECT    = os.environ.get("WANDB_PROJECT", "CycPepNet")
WANDB_PROJECT_CV = "CycPepNet-repeated-cv"
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


# Framework matrix
@dataclass
class BenchmarkEntry:
    key      : str
    model_cls: type
    rep      : RepType
    kwargs   : dict
    tasks    : list[str] | None = None

BENCHMARK_MATRIX: list[BenchmarkEntry] = [

    # Baselines
    BenchmarkEntry("mean",          MeanPredictor,     RepType.MORGAN_BINARY_PHYSCHEM, {}),
    BenchmarkEntry("rf_physchem",   RandomForestModel, RepType.PHYSCHEM_ONLY,          {"n_trials": 50}),
    BenchmarkEntry("xgb_physchem",  XGBoostModel,      RepType.PHYSCHEM_ONLY,          {"n_trials": 50}),

    # ECFP4b
    BenchmarkEntry("rf_binary_r2",     RandomForestModel, RepType.MORGAN_BINARY_R2_PHYSCHEM, {"n_trials": 50}),
    BenchmarkEntry("xgb_binary_r2",    XGBoostModel,      RepType.MORGAN_BINARY_R2_PHYSCHEM, {"n_trials": 50}),
    BenchmarkEntry("rf_binary_r2_fp",  RandomForestModel, RepType.MORGAN_BINARY_R2,          {"n_trials": 50}),
    BenchmarkEntry("xgb_binary_r2_fp", XGBoostModel,      RepType.MORGAN_BINARY_R2,          {"n_trials": 50}),

    # ECFP4c
    BenchmarkEntry("rf_count_r2",    RandomForestModel, RepType.MORGAN_COUNT_R2_PHYSCHEM, {"n_trials": 50}),
    BenchmarkEntry("xgb_count_r2",   XGBoostModel,      RepType.MORGAN_COUNT_R2_PHYSCHEM, {"n_trials": 50}),
    BenchmarkEntry("rf_count_r2_fp", RandomForestModel, RepType.MORGAN_COUNT_R2,          {"n_trials": 50}),
    BenchmarkEntry("xgb_count_r2_fp",XGBoostModel,      RepType.MORGAN_COUNT_R2,          {"n_trials": 50}),

    # ECFP6b
    BenchmarkEntry("rf_binary",    RandomForestModel, RepType.MORGAN_BINARY_PHYSCHEM, {"n_trials": 50}),
    BenchmarkEntry("xgb_binary",   XGBoostModel,      RepType.MORGAN_BINARY_PHYSCHEM, {"n_trials": 50}),
    BenchmarkEntry("rf_binary_fp", RandomForestModel, RepType.MORGAN_BINARY,          {"n_trials": 50}),
    BenchmarkEntry("xgb_binary_fp",XGBoostModel,      RepType.MORGAN_BINARY,          {"n_trials": 50}),

    # ECFP6c
    BenchmarkEntry("rf_count",     RandomForestModel, RepType.MORGAN_COUNT_PHYSCHEM,  {"n_trials": 50}),
    BenchmarkEntry("xgb_count",    XGBoostModel,      RepType.MORGAN_COUNT_PHYSCHEM,  {"n_trials": 50}),
    BenchmarkEntry("rf_count_fp",  RandomForestModel, RepType.MORGAN_COUNT,           {"n_trials": 50}),
    BenchmarkEntry("xgb_count_fp", XGBoostModel,      RepType.MORGAN_COUNT,           {"n_trials": 50}),

    # MAP4C
    BenchmarkEntry("rf_map4c",    RandomForestModel, RepType.MAP4C_PHYSCHEM, {"n_trials": 50}),
    BenchmarkEntry("xgb_map4c",   XGBoostModel,      RepType.MAP4C_PHYSCHEM, {"n_trials": 50}),
    BenchmarkEntry("rf_map4c_fp", RandomForestModel, RepType.MAP4C,          {"n_trials": 50}),
    BenchmarkEntry("xgb_map4c_fp",XGBoostModel,      RepType.MAP4C,          {"n_trials": 50}),

    # MAP6C
    BenchmarkEntry("rf_map6c",    RandomForestModel, RepType.MAP6C_PHYSCHEM, {"n_trials": 50}),
    BenchmarkEntry("xgb_map6c",   XGBoostModel,      RepType.MAP6C_PHYSCHEM, {"n_trials": 50}),
    BenchmarkEntry("rf_map6c_fp", RandomForestModel, RepType.MAP6C,          {"n_trials": 50}),
    BenchmarkEntry("xgb_map6c_fp",XGBoostModel,      RepType.MAP6C,          {"n_trials": 50}),

    # MXFP
    BenchmarkEntry("rf_mxfp",    RandomForestModel, RepType.MXFP_PHYSCHEM, {"n_trials": 50}),
    BenchmarkEntry("xgb_mxfp",   XGBoostModel,      RepType.MXFP_PHYSCHEM, {"n_trials": 50}),
    BenchmarkEntry("rf_mxfp_fp", RandomForestModel, RepType.MXFP,          {"n_trials": 50}),
    BenchmarkEntry("xgb_mxfp_fp",XGBoostModel,      RepType.MXFP,          {"n_trials": 50}),

    # HDF
    BenchmarkEntry("rf_hdf",     RandomForestModel, RepType.HDF_PHYSCHEM,  {"n_trials": 50}),
    BenchmarkEntry("xgb_hdf",    XGBoostModel,      RepType.HDF_PHYSCHEM,  {"n_trials": 50}),
    BenchmarkEntry("rf_hdf_fp",  RandomForestModel, RepType.HDF,           {"n_trials": 50}),
    BenchmarkEntry("xgb_hdf_fp", XGBoostModel,      RepType.HDF,           {"n_trials": 50}),

    # Graph neural networks
    BenchmarkEntry("gcn",  GCNModel,  RepType.GRAPHS, {"n_trials": 50, "device": "cuda", "hpo_timeout": 14400}),
    BenchmarkEntry("mpnn", MPNNModel, RepType.GRAPHS, {"n_trials": 50, "device": "cuda", "hpo_timeout": 14400}),

    # Sequence neural models
    BenchmarkEntry("lstm",        LSTMModel,        RepType.SMILES, {"n_trials": 50, "device": "cuda", "hpo_timeout": 14400}),
    BenchmarkEntry("transformer", TransformerModel, RepType.SMILES, {"n_trials": 50, "device": "cuda", "hpo_timeout": 14400}),

    # Pretrained chemical language models
    BenchmarkEntry("chemberta2",       ChemBERTa2Model,     RepType.SMILES, {"n_trials": 50, "device": "cuda", "hpo_timeout": 14400}),
    BenchmarkEntry("peptide_clm2",     PeptideCLM2Model,    RepType.SMILES, {"n_trials": 50, "device": "cuda", "hpo_timeout": 14400}),

    # Pretrained graph neural networks
    BenchmarkEntry("pretrained_gin",   PretrainedGINModel,  RepType.SMILES, {"n_trials": 50, "device": "cuda", "hpo_timeout": 14400}),
    BenchmarkEntry("molclr",           MolCLRModel,         RepType.SMILES, {"n_trials": 50, "device": "cuda", "hpo_timeout": 14400}),

    # fragSMILES sequence variants
    BenchmarkEntry("lstm_fragsmiles",        LSTMModel,        RepType.FRAGSMILES, {"n_trials": 50, "device": "cuda", "hpo_timeout": 14400, "tokenizer_cls": FragSMILESTokenizer}),
    BenchmarkEntry("transformer_fragsmiles", TransformerModel, RepType.FRAGSMILES, {"n_trials": 50, "device": "cuda", "hpo_timeout": 14400, "tokenizer_cls": FragSMILESTokenizer}),
]

# Apply a shared timeout
def _with_hpo_timeout(entries: list[BenchmarkEntry], timeout_s: int) -> list[BenchmarkEntry]:

    overridden = []

    for entry in entries:

        kwargs = dict(entry.kwargs)

        if kwargs.get("n_trials", 0) > 0:
            kwargs["hpo_timeout"] = timeout_s

        overridden.append(BenchmarkEntry(entry.key, entry.model_cls, entry.rep, kwargs, tasks=entry.tasks))

    return overridden

# Preferred neural device for the current runtime
def _runtime_neural_device() -> str:

    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"

# Adapt neural entry devices to the current runtime without changing framework logic
def _normalize_entry_devices(entries: list[BenchmarkEntry]) -> tuple[list[BenchmarkEntry], str | None]:

    runtime_device = _runtime_neural_device()
    normalized     = []
    downgraded     = False

    for entry in entries:

        kwargs = dict(entry.kwargs)

        if entry.key in NEURAL_KEYS and kwargs.get("device") == "cuda" and runtime_device != "cuda":
            kwargs["device"] = runtime_device
            downgraded = True

        normalized.append(BenchmarkEntry(entry.key, entry.model_cls, entry.rep, kwargs, tasks=entry.tasks))

    return normalized, runtime_device if downgraded else None

# Split file path for a given task and split method (e.g. "butina_morgan")
def split_path(task: BenchmarkTask, data_root: Path, method: str = CANONICAL_SPLIT) -> Path:
    return get_processed_dataset_dir(task.dataset, data_root=data_root) / "splits" / f"{task.name}_{method}.json"

# Result file path for a given (task, model entry, seed, split_method) tuple
def result_path(results_root: Path, task: BenchmarkTask, entry: BenchmarkEntry, seed: int, split_method: str = CANONICAL_SPLIT) -> Path:

    suffix    = "" if split_method == CANONICAL_SPLIT else f"__{split_method}"
    task_type = "classification" if task.task_type == "classification" else "regression"
    subfolder = "supplementary" if task.supplementary else "main"

    return results_root / task_type / subfolder / task.name / f"{entry.key}__seed{seed:02d}{suffix}.json"

# Helper to save a single result JSON
def _save_result(path: Path, payload: dict) -> None:
    atomic_json(path, payload)

# Save per-molecule predictions (y_true + y_pred/y_score) next to the result JSON
def _save_predictions(json_path: Path, preds: dict | None) -> None:
    if preds:
        atomic_predictions(json_path.with_suffix(".npz"), preds)

# Run the full framework matrix and save results to disk
def run_benchmark(

    data_root:    Path                        = DATA_ROOT,
    results_root: Path                        = RESULTS_ROOT,
    seeds:        list[int]          | None   = None,
    tasks:        list[BenchmarkTask] | None  = None,
    entries:      list[BenchmarkEntry] | None = None,
    resume:       bool                        = True,
    verbose:      bool                        = True,
    split_method: str                         = CANONICAL_SPLIT,
    wandb_mode:   str                | None   = "disabled",

) -> None:

    if seeds   is None: seeds   = SEEDS
    if tasks   is None: tasks   = BENCHMARK_TASKS
    if entries is None: entries = BENCHMARK_MATRIX

    entries, fallback_device = _normalize_entry_devices(entries)

    print_section_header("CycPepNet FRAMEWORK RUNNER")

    n_total = sum(
        1
        for task in tasks
        for entry in entries
        if entry.tasks is None or task.name in entry.tasks
    ) * len(seeds)

    print(f"\n  Tasks:      {len(tasks)}")
    print(f"  Model rep:    {len(entries)}")
    print(f"  Seeds:        {seeds}")
    print(f"  Split method: {split_method}")
    print(f"  Total runs:   {n_total}")
    print(f"  Results root: {results_root}\n")

    if fallback_device is not None:
        print(f"  CUDA not available; neural models will run on {fallback_device}.\n")

    completed = skipped = errors = 0

    for task in tasks:

        print_subsection_header(f"Task: {task.name}")

        sp = split_path(task, data_root, method=split_method)

        if not sp.exists():

            print(f"  Split not found: {sp}")
            print("  → Run generate_all_splits() / generate_random_splits() first. Skipping task.")

            errors += sum(1 for entry in entries if entry.tasks is None or task.name in entry.tasks) * len(seeds)

            continue

        eligible_entries = [
            entry for entry in entries
            if entry.tasks is None or task.name in entry.tasks
        ]

        try:
            split, _  = load_split(sp)
            task_data = load_task_data(task, data_root)
            assert_valid_split(split, len(task_data[0]), sp)
        except Exception as exc:
            print(f"  Invalid or incompatible split: {exc}")
            print("  Skipping task to avoid training on stale or malformed split indices.")
            errors += len(eligible_entries) * len(seeds)
            continue

        for entry in eligible_entries:

            for seed in seeds:

                rp = result_path(results_root, task, entry, seed, split_method)

                serializable_kwargs = {k: (v.__name__ if isinstance(v, type) else v) for k, v in entry.kwargs.items()}

                provenance = run_provenance(
                    task,
                    task_data[0],
                    get_processed_dataset_dir(task.dataset, data_root=data_root) / f"{task.dataset}.csv",
                    sp,
                    serializable_kwargs,
                )

                expected = dict(
                    task         = task.name,
                    task_type    = task.task_type,
                    model_key    = entry.key,
                    rep          = entry.rep.value,
                    seed         = seed,
                    split_method = split_method,
                    **provenance,
                )

                if resume and rp.exists():

                    if not resumable(rp, expected):
                        raise RuntimeError(
                            f"Cannot safely resume {rp}: incomplete or incompatible record. "
                            "Use a fresh results root or --no-resume."
                        )

                    if verbose:
                        print(f"  [skip]  {entry.key}  seed={seed}")

                    skipped += 1
                    continue

                wandb_run = None

                try:

                    serializable_kwargs = {
                        k: (v.__name__ if isinstance(v, type) else v)
                        for k, v in entry.kwargs.items()
                    }
                    model          = entry.model_cls(seed=seed, task_type=task.task_type, **entry.kwargs)
                    model_metadata = {
                        k: v for k, v in model.benchmark_metadata().items()
                        if v is not None
                    }

                    wandb_run = wandb.init(
                        entity  = WANDB_ENTITY,
                        project = WANDB_PROJECT,
                        mode    = wandb_mode,
                        name    = f"{entry.key}__seed{seed:02d}",
                        group   = f"{task.name}__{entry.key}__{split_method}",
                        config  = {
                            "task"          : task.name,
                            "task_type"     : task.task_type,
                            "model"         : entry.key,
                            "rep"           : entry.rep.value,
                            "seed"          : seed,
                            "split_method"  : split_method,
                            "log_transform" : task.log_transform,
                            **serializable_kwargs,
                            **model_metadata,
                        },
                        reinit  = True,
                    )

                    wandb_run.define_metric("hpo/trial")
                    wandb_run.define_metric("hpo/*",   step_metric="hpo/trial")
                    wandb_run.define_metric("train_epoch")
                    wandb_run.define_metric("train/*", step_metric="train_epoch")
                    wandb_run.define_metric("val/*",   step_metric="train_epoch")

                    log_fn = wandb_run.log

                    if verbose:
                        print(f"\n  [run]   {entry.key}  seed={seed}")

                    metrics, preds = evaluate_model(
                        task         = task,
                        model        = model,
                        rep_type     = entry.rep,
                        split_file   = sp,
                        data_root    = data_root,
                        verbose      = verbose,
                        log_fn       = log_fn,
                        return_preds = True,
                        task_data    = task_data,
                    )

                    if task.task_type == "classification":
                        wandb_run.summary["final/test_auroc"]         = metrics["auroc"]
                        wandb_run.summary["final/test_tpr"]           = metrics["tpr"]
                        wandb_run.summary["final/test_tnr"]           = metrics["tnr"]
                        wandb_run.summary["final/test_precision"]     = metrics["precision"]
                        wandb_run.summary["final/test_balanced_acc"]  = metrics["balanced_acc"]
                        y_true  = preds["y_true"]
                        y_score = preds["y_score"]
                        y_probas = np.column_stack([1 - y_score, y_score])
                        wandb_run.log({
                            "plots/roc_curve": wandb.plot.roc_curve(
                                y_true, y_probas, labels=list(task.class_labels),
                            ),
                            "plots/confusion_matrix": wandb.plot.confusion_matrix(
                                y_true=y_true,
                                preds=(y_score >= 0.5).astype(int),
                                class_names=list(task.class_labels),
                            ),
                        })

                    else:
                        wandb_run.summary["final/test_rmse"] = metrics["rmse"]
                        wandb_run.summary["final/test_qf3"]  = metrics["qf3"]


                    payload = {
                        "task"          : task.name,
                        "task_type"     : task.task_type,
                        "model_key"     : entry.key,
                        "rep"           : entry.rep.value,
                        "seed"          : seed,
                        "split_method"  : split_method,
                        "log_transform" : task.log_transform,
                        "timestamp"     : datetime.now().isoformat(timespec="seconds"),
                        **model_metadata,
                        **provenance,
                        "hpo": getattr(model, "hpo_metadata", None),
                        **metrics,
                    }
                    _save_predictions(rp, preds)
                    payload["predictions_sha256"] = file_sha256(rp.with_suffix(".npz"))
                    _save_result(rp, payload)

                    completed += 1

                except Exception:
                    print(f"  [ERROR] {entry.key} seed={seed}")
                    traceback.print_exc()
                    errors += 1

                finally:
                    if wandb_run is not None:
                        wandb_run.finish()

    print()
    print_section_header("RUN SUMMARY")
    print(f"\n  Completed: {completed}")
    print(f"  Skipped:   {skipped}")
    print(f"  Errors:    {errors}\n")

    aggregate_results(results_root, verbose=True)

    if errors:
        raise RuntimeError(f"Framework run incomplete: {errors} runs failed or lacked compatible input data.")

    print_completion_message()

# Aggregate individual result JSON files into a summary CSV and print to console
def aggregate_results(

    results_root:     Path = RESULTS_ROOT,
    verbose:          bool = True,
    include_inactive: bool = False,

) -> pd.DataFrame:

    result_files = [
        f
        for f in sorted(results_root.glob("**/*.json"))
        if not any(part.startswith("_archive") for part in f.relative_to(results_root).parts)
    ]

    if not result_files:
        print("  No result files found.")
        return pd.DataFrame()

    records = [json.loads(f.read_text()) for f in result_files]
    df_all  = pd.DataFrame(records)

    if not include_inactive and "model_key" in df_all.columns:
        active_model_keys = {entry.key for entry in BENCHMARK_MATRIX}
        inactive_mask     = ~df_all["model_key"].isin(active_model_keys)

        if inactive_mask.any() and verbose:
            inactive = sorted(df_all.loc[inactive_mask, "model_key"].dropna().unique())
            print(f"  Ignoring inactive result models during aggregation: {inactive}")

        df_all = df_all.loc[~inactive_mask].copy()

        if df_all.empty:
            print("  No active result files found.")
            return pd.DataFrame()

    if not include_inactive and "task" in df_all.columns:

        active_task_names = {task.name for task in BENCHMARK_TASKS}
        inactive_mask     = ~df_all["task"].isin(active_task_names)

        if inactive_mask.any() and verbose:
            inactive = sorted(df_all.loc[inactive_mask, "task"].dropna().unique())
            print(f"  Ignoring inactive result tasks during aggregation: {inactive}")

        df_all = df_all.loc[~inactive_mask].copy()

        if df_all.empty:
            print("  No active result files found.")
            return pd.DataFrame()

    rows = []

    for (task_name, model_key, rep, split_method), grp in df_all.groupby(["task", "model_key", "rep", "split_method"]):

        n      = len(grp)
        is_cls = grp["task_type"].iloc[0] == "classification" if "task_type" in grp.columns else ("auroc" in grp.columns and grp["auroc"].notna().any())

        row: dict = {
            "task"        : task_name,
            "model"       : model_key,
            "rep"         : rep,
            "split_method": split_method,
            "task_type"   : "classification" if is_cls else "regression",
            "n_seeds"     : n,
            "n_train"     : int(grp["n_train"].iloc[0]),
            "n_test"      : int(grp["n_test"].iloc[0]),
        }

        if is_cls:

            for col in ["auroc", "tpr", "tnr", "precision", "balanced_acc"]:
                if col in grp:
                    row[f"{col}_mean"] = grp[col].mean()
                    row[f"{col}_std"]  = grp[col].std(ddof=1) if n > 1 else 0.0

            for col in ["val_auroc", "val_tpr", "val_tnr", "val_precision", "val_balanced_acc"]:
                if col in grp:
                    row[f"{col}_mean"] = grp[col].mean()
                    row[f"{col}_std"]  = grp[col].std(ddof=1) if n > 1 else 0.0

        else:
            for col in ["val_rmse", "val_qf3", "rmse", "qf3"]:
                if col in grp:
                    row[f"{col}_mean"] = grp[col].mean()
                    row[f"{col}_std"]  = grp[col].std(ddof=1) if n > 1 else 0.0

        rows.append(row)

    summary = pd.DataFrame(rows).sort_values(["split_method", "task", "model"], na_position="last")

    out = results_root / "summary.csv"

    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)

    if verbose:
        _print_summary_table(summary)
        print(f"\n  Summary saved → {out}\n")

    _save_best_models(summary, results_root)
    _save_validation_selected_models(summary, results_root)

    return summary

# Extract best model per task (by test metric: auroc for classification, qf3 for regression)
def _save_best_models(summary: pd.DataFrame, results_root: Path) -> None:

    best_rows = []

    for (split_method, task_name), task_df in summary.groupby(["split_method", "task"]):

        is_cls = task_df["task_type"].iloc[0] == "classification"
        metric = "auroc_mean" if is_cls else "qf3_mean"
        valid  = task_df.dropna(subset=[metric])

        if valid.empty:
            print(f"  Skipping best-model selection for {task_name} [{split_method}]: no valid {metric} values.")
            continue

        best_idx = valid[metric].idxmax()
        best_rows.append(valid.loc[best_idx])

    if not best_rows:
        print("  Best models summary skipped: no valid rows found.")
        return

    best_models = pd.DataFrame(best_rows).sort_values(["split_method", "task"])

    out = results_root / "best_models_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    best_models.to_csv(out, index=False)

    print(f"  Best models summary saved → {out}")


# Best configuration per task chosen on validation, the counterpart of the test-ranked diagnostic above
def _save_validation_selected_models(summary: pd.DataFrame, results_root: Path) -> None:

    rows = []

    for _, group in summary.groupby(["split_method", "task"]):

        classification = group["task_type"].iloc[0] == "classification"
        metric         = "val_balanced_acc_mean" if classification else "val_rmse_mean"

        if metric not in group:
            continue

        valid = group.dropna(subset=[metric])

        if valid.empty:
            continue

        index              = valid[metric].idxmax() if classification else valid[metric].idxmin()
        row                = valid.loc[index].copy()
        row["selected_by"] = metric
        rows.append(row)

    if rows:
        pd.DataFrame(rows).to_csv(results_root / "validation_selected_models.csv", index=False)

# Print summary table to console with aligned columns
def _print_summary_table(summary: pd.DataFrame) -> None:

    print()
    print_section_header("RESULTS SUMMARY")

    col_w = {"model": 18, "rep": 16, "metric": 20}

    for (split_method, task_name), task_df in summary.groupby(["split_method", "task"]):

        is_cls = task_df["task_type"].iloc[0] == "classification"

        print(f"\n  Task: {task_name}  [{split_method}]  [{'classification' if is_cls else 'regression'}]")

        if is_cls:

            hdr = (
                f"  {'Model':<{col_w['model']}} "
                f"{'Rep':<{col_w['rep']}} "
                f"{'Val AUROC (μ±σ)':<{col_w['metric']}} "
                f"{'Test AUROC (μ±σ)':<{col_w['metric']}} "
                f"{'Test BalAcc (μ±σ)':<{col_w['metric']}} "
                f"{'Test TPR (μ±σ)':<{col_w['metric']}} "
                f"{'Test TNR (μ±σ)':<{col_w['metric']}} "
                f"{'Test Prec (μ±σ)':<{col_w['metric']}} "
                f"{'N'}"
            )

            print(hdr)
            print("  " + "-" * (len(hdr) - 2))

            for _, row in task_df.iterrows():
                def _fmt(m: str) -> str:
                    mn = row.get(f"{m}_mean", float("nan"))
                    sd = row.get(f"{m}_std",  0.0)
                    return f"{mn:.4f} ± {sd:.4f}"
                print(
                    f"  {row['model']:<{col_w['model']}} "
                    f"{row['rep']:<{col_w['rep']}} "
                    f"{_fmt('val_auroc'):<{col_w['metric']}} "
                    f"{_fmt('auroc'):<{col_w['metric']}} "
                    f"{_fmt('balanced_acc'):<{col_w['metric']}} "
                    f"{_fmt('tpr'):<{col_w['metric']}} "
                    f"{_fmt('tnr'):<{col_w['metric']}} "
                    f"{_fmt('precision'):<{col_w['metric']}} "
                    f"{row['n_seeds']:.0f}"
                )
        else:
            hdr = (
                f"  {'Model':<{col_w['model']}} "
                f"{'Rep':<{col_w['rep']}} "
                f"{'Val RMSE (μ±σ)':<{col_w['metric']}} "
                f"{'Val QF3² (μ±σ)':<{col_w['metric']}} "
                f"{'Test RMSE (μ±σ)':<{col_w['metric']}} "
                f"{'Test QF3² (μ±σ)':<{col_w['metric']}} "
                f"{'N'}"
            )
            print(hdr)
            print("  " + "-" * (len(hdr) - 2))
            for _, row in task_df.iterrows():
                def _fmt(m: str) -> str:
                    mn = row.get(f"{m}_mean", float("nan"))
                    sd = row.get(f"{m}_std",  0.0)
                    return f"{mn:.4f} ± {sd:.4f}"
                print(
                    f"  {row['model']:<{col_w['model']}} "
                    f"{row['rep']:<{col_w['rep']}} "
                    f"{_fmt('val_rmse'):<{col_w['metric']}} "
                    f"{_fmt('val_qf3'):<{col_w['metric']}} "
                    f"{_fmt('rmse'):<{col_w['metric']}} "
                    f"{_fmt('qf3'):<{col_w['metric']}} "
                    f"{row['n_seeds']:.0f}"
                )


_TASK_MAP  = {t.name: t for t in BENCHMARK_TASKS}
_ENTRY_MAP = {e.key: e for e in BENCHMARK_MATRIX}

# Task data cached per worker
@lru_cache(maxsize=None)
def _cv_task_data(task_name: str, data_root: Path) -> tuple:
    return load_task_data(_TASK_MAP[task_name], data_root)

# Train and score one entry on one cross-validation partition
def _run_cv_job(

    task_name   : str,
    entry_key   : str,
    split_file  : Path,
    data_root   : Path,
    results_root: Path,
    n_jobs      : int,
    wandb_mode  : str | None,
    hpo_timeout : int | None,

) -> str:

    task         = _TASK_MAP[task_name]
    entry        = _with_hpo_timeout([_ENTRY_MAP[entry_key]], hpo_timeout)[0] if hpo_timeout else _ENTRY_MAP[entry_key]
    _, metadata  = load_split(split_file)
    method       = metadata["method"]
    repeat, fold = metadata["repeat"], metadata["fold"]

    if entry.kwargs.get("device") == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"{entry.key} needs CUDA, which is unavailable on {socket.gethostname()}")

    kwargs = {**entry.kwargs, "n_jobs": n_jobs} if entry.key.startswith(("rf_", "xgb_")) else entry.kwargs
    model  = entry.model_cls(seed=repeat, task_type=task.task_type, **kwargs)
    start  = time.perf_counter()

    run = wandb.init(
        entity  = WANDB_ENTITY,
        project = WANDB_PROJECT_CV,
        mode    = wandb_mode,
        dir     = results_root.parent,
        name    = f"{task.name}__{method}__{entry.key}__r{repeat}_k{fold}",
        group   = f"{task.name}__{method}__{entry.key}",
        config  = {
            "task"        : task.name,
            "task_type"   : task.task_type,
            "model"       : entry.key,
            "rep"         : entry.rep.value,
            "split_method": method,
            "repeat"      : repeat,
            "fold"        : fold,
            "n_folds"     : metadata["n_folds"],
            "seed"        : repeat,
            "n_jobs"      : n_jobs,
            **{key: (value.__name__ if isinstance(value, type) else value) for key, value in entry.kwargs.items()},
        },
    )

    run.define_metric("hpo/trial")
    run.define_metric("hpo/*", step_metric="hpo/trial")
    run.define_metric("train_epoch")
    run.define_metric("train/*", step_metric="train_epoch")
    run.define_metric("val/*",   step_metric="train_epoch")

    try:
        metrics, preds = evaluate_model(
            task         = task,
            model        = model,
            rep_type     = entry.rep,
            split_file   = split_file,
            data_root    = data_root,
            verbose      = False,
            log_fn       = run.log,
            return_preds = True,
            task_data    = _cv_task_data(task_name, data_root),
        )

    except Exception:
        run.finish(exit_code=1)
        raise

    elapsed = time.perf_counter() - start
    rp      = cv_result_path(results_root, task, entry.key, method, repeat, fold)

    run.summary.update({(f"val/{key[4:]}" if key.startswith("val_") else f"test/{key}"): value for key, value in metrics.items()})
    run.summary["elapsed_s"] = elapsed
    run.finish()

    _save_predictions(rp, preds)
    _save_result(rp, {
        "task"        : task.name,
        "task_type"   : task.task_type,
        "model_key"   : entry.key,
        "rep"         : entry.rep.value,
        "split_method": method,
        "repeat"      : repeat,
        "fold"        : fold,
        "n_folds"     : metadata["n_folds"],
        "seed"        : repeat,
        "n_jobs"      : n_jobs,
        "host"        : socket.gethostname(),
        "job_id"      : os.environ.get("CYCPEPNET_JOB_ID"),
        "device_name" : torch.cuda.get_device_name(0) if entry.key in NEURAL_KEYS and torch.cuda.is_available() else None,
        "split_sha256": file_sha256(split_file),
        "elapsed_s"   : round(elapsed, 2),
        "timestamp"   : datetime.now().isoformat(timespec="seconds"),
        "hpo"         : getattr(model, "hpo_metadata", None),
        **metrics,
    })

    return f"{task.name}  {method}  r{repeat} k{fold}  {entry.key}  {elapsed:.0f} s"

# CPU cores this process may use
def _available_cpus() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1

# Print a failed job with its traceback
def _report_cv_error(job: tuple, exc: Exception) -> None:
    print(f"  [ERROR] {'  '.join(map(str, job))}", flush=True)
    traceback.print_exception(exc)

# Run cross-validation jobs in this process, or side by side on spawned workers
def _execute_cv(

    jobs        : list[tuple[str, str, Path]],
    data_root   : Path,
    results_root: Path,
    workers     : int,
    wandb_mode  : str | None,
    hpo_timeout : int | None,

) -> None:

    n_jobs = -1 if workers == 1 else max(1, _available_cpus() // workers)
    errors = 0

    if workers > 1:
        for name in THREAD_VARIABLES:
            os.environ[name] = str(n_jobs)

    os.environ["WANDB_SILENT"] = "true"

    print(f"  {len(jobs)} runs on {workers} workers, {n_jobs} threads each", flush=True)

    if workers == 1:

        for job in jobs:

            try:
                print(f"  [done]  {_run_cv_job(*job, data_root, results_root, n_jobs, wandb_mode, hpo_timeout)}", flush=True)

            except Exception as exc:
                errors += 1
                _report_cv_error(job, exc)

    else:

        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:

            futures = {pool.submit(_run_cv_job, *job, data_root, results_root, n_jobs, wandb_mode, hpo_timeout): job for job in jobs}

            for future in as_completed(futures):

                try:
                    print(f"  [done]  {future.result()}", flush=True)

                except Exception as exc:
                    errors += 1
                    _report_cv_error(futures[future], exc)

    print(f"\n  Completed: {len(jobs) - errors}  Errors: {errors}")

    if errors:
        raise RuntimeError(f"Cross-validation incomplete: {errors} runs failed.")

# Write or check the partitions of the selected tasks and schemes
def prepare_cv_partitions(data_root: Path, tasks: list[BenchmarkTask], methods: list[str]) -> None:

    for task in tasks:
        for method in methods:
            checked, new = generate_partitions(task, method, data_root)
            print(f"  {task.name}  {method}: {checked} partitions checked, {new} new without a stored copy", flush=True)

# Run every missing entry-partition pair of a selection, or write the selection as a job list
def run_cv(

    data_root   : Path,
    results_root: Path,
    tasks       : list[BenchmarkTask],
    entries     : list[BenchmarkEntry],
    methods     : list[str],
    repeats     : list[int] | None = None,
    folds       : list[int] | None = None,
    workers     : int              = 1,
    wandb_mode  : str | None       = "disabled",
    hpo_timeout : int | None       = None,
    job_list    : Path | None      = None,

) -> None:

    prepare_cv_partitions(data_root, tasks, methods)

    jobs = cv_jobs(tasks, methods, {entry.key: entry.tasks for entry in entries}, repeats, folds, data_root)

    if job_list is not None:
        write_job_list(job_list, jobs)
        return

    _execute_cv([job for job in jobs if not is_done(job, results_root)], data_root, results_root, workers, wandb_mode, hpo_timeout)

# Run the missing jobs of one chunk of a job list on up to `workers` processes
def run_cv_chunk(

    job_list    : Path,
    chunk       : int,
    chunk_size  : int,
    data_root   : Path,
    results_root: Path,
    workers     : int,
    wandb_mode  : str | None,
    hpo_timeout : int | None,

) -> None:

    jobs = [job for job in read_job_chunk(job_list, chunk, chunk_size) if not is_done(job, results_root)]

    _execute_cv(jobs, data_root, results_root, max(1, min(workers, len(jobs))), wandb_mode, hpo_timeout)

# Build argument parser for CLI
def _build_parser() -> argparse.ArgumentParser:

    p = argparse.ArgumentParser(description="CycPepNet framework runner.")

    p.add_argument(
        "--tasks", nargs="+", choices=list(_TASK_MAP), default=None,
        help="Subset of tasks to run (default: all).",
    )

    p.add_argument(
        "--models", nargs="+", choices=list(_ENTRY_MAP), default=None,
        help="Subset of model keys to run (default: all).",
    )

    p.add_argument(
        "--seeds", nargs="+", type=int, default=None,
        help="Random seeds (default: 0 1 2 3 4).",
    )

    p.add_argument(
        "--no-resume", action="store_true",
        help="Re-run even if result file already exists.",
    )

    p.add_argument(
        "--aggregate-only", action="store_true",
        help="Only aggregate existing results; skip training.",
    )

    p.add_argument(
        "--include-inactive-results", action="store_true",
        help="Include result files from models that are no longer in the active framework matrix.",
    )

    p.add_argument(
        "--hpo-timeout", type=int, default=None,
        help="Max seconds for Optuna tuning per model fit (applies when n_trials > 0).",
    )

    p.add_argument(
        "--model-type", choices=["all", "neural", "non-neural"], default="all",
        help="Run only neural (GPU) models, only non-neural (CPU) models, or all (default).",
    )

    p.add_argument("--data-root", default=DATA_ROOT, type=Path)

    p.add_argument(
        "--results-root", default=None, type=Path,
        help="Result folder (default: outputs/runs, or outputs/repeated_cv/runs with --cv).",
    )

    p.add_argument(
        "--split-method", choices=SPLIT_METHODS, default=None,
        help="Split strategy to use. If omitted, runs all split methods sequentially.",
    )

    p.add_argument(
        "--wandb", nargs="?", const="online", default=None, choices=["online", "offline"],
        help="Opt in to Weights & Biases logging, online unless 'offline' is given; disabled by default.",
    )

    p.add_argument(
        "--cv", action="store_true",
        help="Run the repeated K-fold partitions of each split method instead of its single split and seeds. Tasks default to the main ones.",
    )

    p.add_argument("--repeats", nargs="+", type=int, default=None, help="With --cv: repetitions to run (default: all).")

    p.add_argument("--folds", nargs="+", type=int, default=None, help="With --cv: folds to run (default: all).")

    p.add_argument(
        "--workers", type=int, default=None,
        help="With --cv: parallel worker processes, each with an equal share of the CPU threads (default: 1, or --chunk-size with --job-list).",
    )

    p.add_argument(
        "--partitions-only", action="store_true",
        help="With --cv: write the partitions, or check them against the stored ones, without training.",
    )

    p.add_argument(
        "--write-job-list", type=Path, default=None,
        help="With --cv: write the selected runs to this tab-separated file instead of running them.",
    )

    p.add_argument(
        "--job-list", type=Path, default=None,
        help="With --cv: run one chunk of a file written by --write-job-list, so that each task of a job array takes its own slice.",
    )

    p.add_argument("--chunk",      type=int, default=None, help="With --job-list: index of the chunk to run.")

    p.add_argument("--chunk-size", type=int, default=None, help="With --job-list: runs per chunk (default: 1).")

    return p

if __name__ == "__main__":

    parser = _build_parser()
    args   = parser.parse_args()

    cv_only = {"--repeats": args.repeats, "--folds": args.folds, "--workers": args.workers, "--partitions-only": args.partitions_only, "--write-job-list": args.write_job_list, "--job-list": args.job_list, "--chunk": args.chunk}

    if not args.cv and any(value not in (None, False) for value in cv_only.values()):
        parser.error(f"{', '.join(name for name, value in cv_only.items() if value not in (None, False))} need --cv")

    if args.cv and args.seeds is not None:
        parser.error("--cv takes its seeds from the repetitions; do not combine it with --seeds")

    if args.job_list is not None and args.chunk is None:
        parser.error("--job-list needs --chunk")

    if args.job_list is None and (args.chunk is not None or args.chunk_size is not None):
        parser.error("--chunk and --chunk-size need --job-list")

    fixed_by_list = {"--tasks": args.tasks, "--models": args.models, "--model-type": args.model_type != "all", "--split-method": args.split_method, "--repeats": args.repeats, "--folds": args.folds, "--partitions-only": args.partitions_only, "--write-job-list": args.write_job_list}

    if args.job_list is not None and any(value not in (None, False) for value in fixed_by_list.values()):
        parser.error(f"--job-list fixes the runs; do not combine it with {', '.join(name for name, value in fixed_by_list.items() if value not in (None, False))}")

    if args.partitions_only and args.write_job_list is not None:
        parser.error("--partitions-only writes no job list; do not combine it with --write-job-list")

    if args.chunk_size is None:
        args.chunk_size = 1

    if args.results_root is None:
        args.results_root = CV_ROOT / "runs" if args.cv else RESULTS_ROOT

    if args.aggregate_only:
        aggregate_results(
            args.results_root,
            verbose=True,
            include_inactive=args.include_inactive_results,
        )
        sys.exit(0)

    selected_tasks    = [_TASK_MAP[t]  for t in args.tasks]  if args.tasks  else None
    selected_entries  = [_ENTRY_MAP[m] for m in args.models] if args.models else None

    base_pool = selected_entries if selected_entries is not None else BENCHMARK_MATRIX

    if args.model_type == "neural":
        base_pool = [e for e in base_pool if e.key in NEURAL_KEYS]

    elif args.model_type == "non-neural":
        base_pool = [e for e in base_pool if e.key not in NEURAL_KEYS]

    selected_entries = base_pool

    entries_to_run    = selected_entries

    if args.hpo_timeout is not None:
        base_entries   = selected_entries if selected_entries is not None else BENCHMARK_MATRIX
        entries_to_run = _with_hpo_timeout(base_entries, args.hpo_timeout)

    wandb_mode = "disabled" if args.wandb is None else (None if args.wandb == "online" else args.wandb)

    if args.cv:

        cv_tasks   = selected_tasks if selected_tasks is not None else CV_TASKS
        cv_methods = [CV_OF_SPLIT[args.split_method]] if args.split_method else CV_METHODS

        if args.job_list is not None:
            run_cv_chunk(args.job_list, args.chunk, args.chunk_size, args.data_root, args.results_root, args.workers or args.chunk_size, wandb_mode, args.hpo_timeout)

        elif args.partitions_only:
            prepare_cv_partitions(args.data_root, cv_tasks, cv_methods)

        else:
            run_cv(args.data_root, args.results_root, cv_tasks, entries_to_run, cv_methods, args.repeats, args.folds, args.workers or 1, wandb_mode, args.hpo_timeout, args.write_job_list)

        sys.exit(0)

    methods = [args.split_method] if args.split_method else SPLIT_METHODS

    for method in methods:
        run_benchmark(
            data_root    = args.data_root,
            results_root = args.results_root,
            seeds        = args.seeds,
            tasks        = selected_tasks,
            entries      = entries_to_run,
            resume       = not args.no_resume,
            verbose      = True,
            split_method = method,
            wandb_mode   = wandb_mode,
        )
