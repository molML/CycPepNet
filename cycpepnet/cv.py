import os
import shutil
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from cycpepnet.benchmark import BENCHMARK_TASKS, BenchmarkTask, load_task_data
from cycpepnet.paths import DATA_ROOT
from cycpepnet.utils.data_paths import get_processed_dataset_dir
from cycpepnet.utils.provenance import table_identity
from cycpepnet.utils.splitting import assign_clusters_to_splits, butina_cluster, load_split, save_split, validate_split


CV_ROOT          = Path(os.environ.get("CYCPEPNET_CV_ROOT", "outputs/repeated_cv"))
RELEASED_ROOT    = Path("data/processed")
CV_METHODS       = ["butina_cv", "random_cv"]
CV_OF_SPLIT      = {"butina_morgan": "butina_cv", "random": "random_cv"}
CV_TASKS         = [task for task in BENCHMARK_TASKS if not task.supplementary]
N_REPEATS        = 5
SMALL_TASK_LIMIT = 500
BUTINA_CUTOFF    = 0.45
VAL_FRACTION     = 1 / 9


# Butina clusters as task rows
def _row_clusters(fps: np.ndarray, smiles: pd.Series, cutoff: float) -> list[list[int]]:

    rows_by_smiles: dict[str, list[int]] = {}

    for row, smi in enumerate(smiles):
        rows_by_smiles.setdefault(smi, []).append(row)

    unique_smiles = list(rows_by_smiles)
    clusters      = butina_cluster(fps[[rows_by_smiles[smi][0] for smi in unique_smiles]], cutoff=cutoff)

    return [[row for uid in cluster for row in rows_by_smiles[unique_smiles[uid]]] for cluster in clusters]

# Shuffled clusters into balanced folds
def _assign_folds(clusters: list[list[int]], n_folds: int, seed: int) -> list[np.ndarray]:

    rng   = np.random.default_rng(seed)
    folds = [[] for _ in range(n_folds)]

    for i in rng.permutation(len(clusters)):
        folds[min(range(n_folds), key=lambda k: len(folds[k]))].extend(clusters[i])

    return [np.sort(np.array(fold, dtype=int)) for fold in folds]

# Training pool into train and validation
def _inner_split(pool: list[list[int]], seed: int) -> dict[str, np.ndarray]:

    n_pool = sum(len(cluster) for cluster in pool)
    inner  = assign_clusters_to_splits(pool, n_pool, 1 - VAL_FRACTION, VAL_FRACTION, 0.0, seed)

    return {"train": inner["train"], "val": inner["val"]}

# Split file of one partition
def partition_path(task: BenchmarkTask, method: str, repeat: int, fold: int, data_root: Path = DATA_ROOT) -> Path:
    return get_processed_dataset_dir(task.dataset, data_root=data_root) / "cv_splits" / f"{task.name}_{method}_r{repeat}_k{fold}.json"

# Split files of one task and CV scheme
def partition_files(task: BenchmarkTask, method: str, data_root: Path = DATA_ROOT) -> list[Path]:
    return sorted((get_processed_dataset_dir(task.dataset, data_root=data_root) / "cv_splits").glob(f"{task.name}_{method}_r*_k*.json"))

# Result file of one run
def result_path(results_root: Path, task: BenchmarkTask, entry_key: str, method: str, repeat: int, fold: int) -> Path:
    return results_root / task.name / method / f"{entry_key}__r{repeat}_k{fold}.json"

# Write the repeated K-fold partitions, checking them against the stored or released ones
def generate_partitions(task: BenchmarkTask, method: str, data_root: Path = DATA_ROOT) -> tuple[int, int]:

    df, fps_morgan, _, _, _ = load_task_data(task, data_root)
    n_rows   = len(df)
    n_folds  = 2 if n_rows < SMALL_TASK_LIMIT else 5
    clusters = _row_clusters(fps_morgan, df["SMILES"], BUTINA_CUTOFF) if method == "butina_cv" else [[row] for row in range(n_rows)]
    pinned   = [cluster for cluster in clusters if len(cluster) > n_rows / n_folds]
    rotating = [cluster for cluster in clusters if len(cluster) <= n_rows / n_folds]
    checked  = 0
    new      = 0

    for repeat in range(N_REPEATS):

        for fold, test_rows in enumerate(_assign_folds(rotating, n_folds, repeat)):

            in_test   = set(test_rows.tolist())
            inner     = _inner_split(pinned + [cluster for cluster in rotating if cluster[0] not in in_test], repeat)
            split     = {"train": inner["train"], "val": inner["val"], "test": test_rows}
            path      = partition_path(task, method, repeat, fold, data_root)
            reference = path if path.exists() else partition_path(task, method, repeat, fold, RELEASED_ROOT)
            problems  = validate_split(split, n_rows)

            if problems:
                raise ValueError(f"Invalid partition {path}: {'; '.join(problems)}")

            if reference.exists():

                stored, _ = load_split(reference)

                if any(not np.array_equal(stored[name], split[name]) for name in split):
                    raise ValueError(f"Partition differs from {reference}")

                checked += 1

            if path.exists():
                continue

            if reference.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(reference, path)
                continue

            new += 1

            save_split(split, path, {
                "method"            : method,
                "repeat"            : repeat,
                "fold"              : fold,
                "n_folds"           : n_folds,
                "n_repeats"         : N_REPEATS,
                "seed"              : repeat,
                "cutoff"            : BUTINA_CUTOFF if method == "butina_cv" else None,
                "n_clusters"        : len(clusters),
                "n_pinned_rows"     : sum(len(cluster) for cluster in pinned),
                "val_fraction"      : VAL_FRACTION,
                "n_train"           : len(split["train"]),
                "n_val"             : len(split["val"]),
                "n_test"            : len(split["test"]),
                "task"              : task.name,
                "task_smiles_sha256": table_identity(df),
                "created_at"        : datetime.now().isoformat(timespec="seconds"),
            })

    return checked, new

# Every entry-partition pair of a selection, in a fixed order
def cv_jobs(

    tasks     : list[BenchmarkTask],
    methods   : list[str],
    entry_keys: dict[str, list[str] | None],
    repeats   : list[int] | None = None,
    folds     : list[int] | None = None,
    data_root : Path             = DATA_ROOT,

) -> list[tuple[str, str, Path]]:

    jobs = []

    for task in tasks:

        for method in methods:

            for split_file in partition_files(task, method, data_root):

                _, metadata  = load_split(split_file)
                repeat, fold = metadata["repeat"], metadata["fold"]

                if (repeats is not None and repeat not in repeats) or (folds is not None and fold not in folds):
                    continue

                jobs += [(task.name, key, split_file) for key, only in entry_keys.items() if only is None or task.name in only]

    return jobs

# Whether a job already has a result
def is_done(job: tuple[str, str, Path], results_root: Path) -> bool:

    task_name, entry_key, split_file = job
    _, metadata = load_split(split_file)
    task        = next(task for task in BENCHMARK_TASKS if task.name == task_name)

    return result_path(results_root, task, entry_key, metadata["method"], metadata["repeat"], metadata["fold"]).exists()

# Write a job list as tab-separated lines of task, entry and split file
def write_job_list(path: Path, jobs: list[tuple[str, str, Path]]) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{task}\t{entry}\t{split}\n" for task, entry, split in jobs))

    print(f"  {len(jobs)} jobs written to {path}")

# One chunk of a job list, so that each task of a job array can take its own slice
def read_job_chunk(path: Path, chunk: int, chunk_size: int) -> list[tuple[str, str, Path]]:

    lines = path.read_text().splitlines()[chunk * chunk_size:(chunk + 1) * chunk_size]

    return [(task, entry, Path(split)) for task, entry, split in (line.split("\t") for line in lines)]
