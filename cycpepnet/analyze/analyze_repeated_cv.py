import json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from cycpepnet.analyze._common import CANONICAL_BUTINA_SPLIT
from cycpepnet.analyze._figure_ablation import count_binary_pairs, ecfp_radius_pairs, map_radius_pairs, pair_model_delta, physchem_pairs
from cycpepnet.analyze._figure_methods import method_performance_cells, minmax_reference, relative_rmse_reference
from cycpepnet.analyze._result_helpers import MAIN_CLS_TASKS, RANDOM_SPLIT, compute_validation_selected_family_ranks, compute_validation_selected_representation_ranks, load_seed_results
from cycpepnet.analyze._results_config import MODEL_GROUP_MAP
from cycpepnet.analyze._results_data import main_pool
from cycpepnet.benchmark import BENCHMARK_TASKS, load_task_table
from cycpepnet.cv import CV_ROOT, partition_files
from cycpepnet.paths import INPUT_RESULTS_ROOT
from cycpepnet.utils.metrics import qf3_squared
from cycpepnet.utils.results import read_run_records


OUT_DIR          = CV_ROOT / "analysis"
MAIN_TASKS       = ["macrocycledb_oprm1_ki", "macrocycledb_mc4r_ki", "macrocycledb_sstr2_ic50", "npmmpd", "cycpeptmpdb", "peplife2_pepmsnd_peptherdia"]
MAIN_POOL        = [f"{model}_{rep}" for model in ("rf", "xgb") for rep in ("physchem", "binary_r2_fp", "count_r2_fp", "map4c_fp", "mxfp_fp", "hdf_fp")]
FINGERPRINT_POOL = [key for key in MAIN_POOL if not key.endswith("physchem")]
NEURAL_POOL      = ["lstm", "lstm_fragsmiles", "transformer", "transformer_fragsmiles", "chemberta2", "peptide_clm2", "gcn", "mpnn", "pretrained_gin", "molclr"]
FULL_POOL        = MAIN_POOL + NEURAL_POOL
TREE_SUFFIXES    = ["binary", "count", "binary_r2", "count_r2", "map4c", "map6c", "mxfp", "hdf"]
FAMILY_PAIRS     = {
    ("RF", "XGBoost")          : [(f"rf_{s}", f"xgb_{s}") for s in TREE_SUFFIXES + ["physchem"]] + [(f"rf_{s}_fp", f"xgb_{s}_fp") for s in TREE_SUFFIXES],
    ("LSTM", "Transformer")    : [("lstm", "transformer"), ("lstm_fragsmiles", "transformer_fragsmiles")],
    ("GCN", "MPNN")            : [("gcn", "mpnn")],
    ("ChemBERTa", "PeptideCLM"): [("chemberta2", "peptide_clm2")],
    ("GIN", "MolCLR")          : [("pretrained_gin", "molclr")],
}
CONTRASTS        = [
    ("split_effect", "Random vs Butina", None),
    ("physchem_ablation", "FP+PhysChem vs FP-only", physchem_pairs()),
    ("radius_effect", "ECFP6 vs ECFP4", ecfp_radius_pairs()),
    ("radius_effect", "MAP6C vs MAP4C", map_radius_pairs()),
    ("count_effect", "ECFP4c vs ECFP4b", count_binary_pairs()),
    ("fragsmiles", "fragSMILES vs SMILES (LSTM)", [("lstm_fragsmiles", "lstm")]),
    ("fragsmiles", "fragSMILES vs SMILES (Transformer)", [("transformer_fragsmiles", "transformer")]),
    *[("model_families", f"{a} vs {b}", pairs) for (a, b), pairs in FAMILY_PAIRS.items()],
    ("scratch_vs_pretrained", "String: scratch vs pretrained", (["lstm", "transformer"], ["chemberta2", "peptide_clm2"])),
    ("scratch_vs_pretrained", "Graph: scratch vs pretrained", (["gcn", "mpnn"], ["pretrained_gin", "molclr"])),
]
METRICS          = {"regression": ("rmse", "qf3"), "classification": ("balanced_acc", "auroc")}
LOWER_BETTER     = {"rmse"}
ABLATIONS        = {"physchem": physchem_pairs(), "count": count_binary_pairs(), "ecfp_radius": ecfp_radius_pairs(), "map_radius": map_radius_pairs()}
ALPHA            = 0.05
NEURAL_SD_LIMIT  = 0.05


# Task type from the task name
def _task_type(task: str) -> str:
    return "classification" if task.endswith("_cls") else "regression"

# Repeated-CV run records
def load_cv() -> pd.DataFrame:

    rows = [json.loads(path.read_text()) for path in (CV_ROOT / "runs").rglob("*.json")]

    if not rows:
        raise SystemExit(f"No repeated cross-validation runs under {CV_ROOT / 'runs'}; cv-analyze needs the complete set of runs.")

    cv = pd.DataFrame(rows).drop(columns=["hpo"], errors="ignore")

    cv["partition"] = "r" + cv["repeat"].astype(str) + "_k" + cv["fold"].astype(str)

    return cv

# Single-split seed records of the main tasks
def load_single() -> pd.DataFrame:

    names  = {f"{base}_{suffix}" for base in MAIN_TASKS for suffix in ("reg", "cls")}
    single = pd.DataFrame(read_run_records(INPUT_RESULTS_ROOT))

    return single[single["task"].isin(names)]

# Folds by configurations, keeping folds where every configuration finished
def _matrix(cv: pd.DataFrame, task: str, method: str, metric: str, keys: list[str]) -> pd.DataFrame:

    sub  = cv[(cv["task"] == task) & (cv["split_method"] == method) & cv["model_key"].isin(keys)]
    wide = sub.pivot(index="partition", columns="model_key", values=metric)

    return wide.reindex(columns=[key for key in keys if key in wide.columns]).dropna()

# Runs and complete partitions per task and scheme
def coverage(cv: pd.DataFrame) -> pd.DataFrame:

    rows = []

    for (task, method), grp in cv.groupby(["task", "split_method"]):
        per_part = grp.groupby("partition")["model_key"].nunique()
        rows.append({"task": task, "split_method": method, "runs": len(grp), "partitions": per_part.size, "configs_max": per_part.max(), "partitions_complete": int((per_part == per_part.max()).sum())})

    return pd.DataFrame(rows)

# Q1: spread across folds against spread across seeds
def q1(cv: pd.DataFrame, single: pd.DataFrame) -> pd.DataFrame:

    rows = []

    for task in sorted(cv["task"].unique()):

        for metric in METRICS[_task_type(task)]:

            folds  = cv[(cv["task"] == task) & (cv["split_method"] == "butina_cv") & (cv["model_key"] != "mean")].groupby("model_key")[metric].agg(["mean", "std", "count"])
            seeds  = single[(single["task"] == task) & (single["split_method"] == "butina_morgan")].groupby("model_key")[metric].agg(["mean", "std"])
            joined = folds.join(seeds, lsuffix="_folds", rsuffix="_seeds", how="inner")

            for key, r in joined.iterrows():
                rows.append({
                    "task"      : task,
                    "metric"    : metric,
                    "model_key" : key,
                    "main_pool" : key in MAIN_POOL,
                    "n_folds"   : int(r["count"]),
                    "mean_folds": r["mean_folds"],
                    "sd_folds"  : r["std_folds"],
                    "mean_seeds": r["mean_seeds"],
                    "sd_seeds"  : r["std_seeds"],
                    "ratio"     : r["std_folds"] / r["std_seeds"] if r["std_seeds"] > 0 else np.nan,
                })

    return pd.DataFrame(rows)

# One-sided t test of selected scores against no skill
def _noskill_p(values: pd.Series, noskill: pd.Series, task_type: str) -> float:

    if task_type == "regression":
        return float(stats.ttest_1samp(noskill - values, 0.0, alternative="greater").pvalue)

    return float(stats.ttest_1samp(values, 0.5, alternative="greater").pvalue)

# Q2: validation-selected configuration against the no-skill reference
def q2(cv: pd.DataFrame, keys: list[str] = MAIN_POOL) -> pd.DataFrame:

    learn = pd.read_csv(INPUT_RESULTS_ROOT / "learnability.csv")
    rows  = []

    for task in sorted(cv["task"].unique()):

        task_type = _task_type(task)
        primary   = METRICS[task_type][0]
        picked    = []

        for _, grp in cv[(cv["task"] == task) & (cv["split_method"] == "butina_cv")].groupby("partition"):

            pool = grp[grp["model_key"].isin(keys)]
            base = grp[grp["model_key"] == "mean"]

            if pool["model_key"].nunique() < len(keys) or base.empty:
                continue

            val          = pool[f"val_{primary}"]
            tied         = pool[np.isclose(val, val.min() if primary in LOWER_BETTER else val.max(), rtol=0.0, atol=1e-12)]
            low, high    = tied[primary].min(), tied[primary].max()
            worst, best  = (high, low) if primary in LOWER_BETTER else (low, high)
            picked.append({"tied": sorted(tied["model_key"]), "value": tied[primary].mean(), "value_best_tie": best, "value_worst_tie": worst, "noskill": base[primary].iloc[0], "qf3": tied["qf3"].mean() if "qf3" in tied else np.nan})

        if len(picked) < 2:
            continue

        picked = pd.DataFrame(picked)
        ref    = learn[(learn["task"] == task) & (learn["metric"] == primary)].iloc[0]
        gain   = picked["noskill"] - picked["value"] if task_type == "regression" else picked["value"] - 0.5
        shares = pd.Series([1 / len(tied) for tied in picked["tied"] for _ in tied], index=[key for tied in picked["tied"] for key in tied]).groupby(level=0).sum()

        row = {
            "task"            : task,
            "task_type"       : task_type,
            "n_folds"         : len(picked),
            "n_tied_folds"    : int((picked["tied"].str.len() > 1).sum()),
            "selected_mean"   : picked["value"].mean(),
            "noskill_mean"    : picked["noskill"].mean() if task_type == "regression" else 0.5,
            "gain_mean"       : gain.mean(),
            "p_raw"           : _noskill_p(picked["value"], picked["noskill"], task_type),
            "p_raw_best_tie"  : _noskill_p(picked["value_best_tie"], picked["noskill"], task_type),
            "p_raw_worst_tie" : _noskill_p(picked["value_worst_tie"], picked["noskill"], task_type),
            "most_selected"   : shares.idxmax(),
            "single_selected" : ref["mean"],
            "single_noskill"  : ref["baseline"],
        }

        if task_type == "regression":
            qf3   = picked["qf3"].to_numpy(dtype=float)
            half  = stats.t.ppf(0.975, len(qf3) - 1) * qf3.std(ddof=1) / np.sqrt(len(qf3))
            lo, hi = qf3.mean() - half, qf3.mean() + half
            row.update({
                "qf3_share_above_0": float((qf3 > 0).mean()),
                "qf3_mean"         : qf3.mean(),
                "qf3_ci_lo"        : lo,
                "qf3_ci_hi"        : hi,
                "qf3_reading"      : "borderline" if lo <= 0 <= hi else ("above" if lo > 0 else "below"),
                "single_qf3"       : learn[(learn["task"] == task) & (learn["metric"] == "qf3")]["mean"].iloc[0],
            })

        rows.append(row)

    out = pd.DataFrame(rows)

    for task_type, idx in out.groupby("task_type").groups.items():
        for suffix in ("", "_best_tie", "_worst_tie"):
            out.loc[idx, f"p_holm{suffix}"] = multipletests(out.loc[idx, f"p_raw{suffix}"], method="holm")[1]
        out.loc[idx, "n_tasks_in_holm"] = len(idx)

    for suffix in ("", "_best_tie", "_worst_tie"):
        out[f"passes{suffix}"] = out[f"p_holm{suffix}"] < ALPHA

    return out

# Q3: where the single split falls within the fold distribution
def q3(cv: pd.DataFrame, single: pd.DataFrame) -> pd.DataFrame:

    rows = []

    for task in sorted(cv[cv["n_folds"] == 5]["task"].unique()):

        primary = METRICS[_task_type(task)][0]
        seeds   = single[(single["task"] == task) & (single["split_method"] == "butina_morgan")].groupby("model_key")[primary].mean()
        folds   = cv[(cv["task"] == task) & (cv["split_method"] == "butina_cv")]

        for key, values in folds.groupby("model_key")[primary]:
            if key in seeds.index and key != "mean":
                rows.append({"task": task, "metric": primary, "model_key": key, "single_mean": seeds[key], "fold_median": values.median(), "percentile": stats.percentileofscore(values, seeds[key], kind="mean")})

    out = pd.DataFrame(rows)

    if not out.empty:
        med = out.groupby("task")["percentile"].transform("median")
        low = out["metric"].isin(LOWER_BETTER)
        out["task_reading"] = np.select([(med > 90) & low, (med < 10) & low, (med < 10) & ~low, (med > 90) & ~low], ["pessimistic", "optimistic", "pessimistic", "optimistic"], "typical")

    return out

# Q4: fingerprint ranking and ablation directions
def q4(cv: pd.DataFrame, single: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:

    ranks, ablations = [], []

    for task in sorted(cv["task"].unique()):

        primary  = METRICS[_task_type(task)][0]
        ascend   = primary in LOWER_BETTER
        folds    = cv[(cv["task"] == task) & (cv["split_method"] == "butina_cv")]
        seeds    = single[(single["task"] == task) & (single["split_method"] == "butina_morgan")]
        cv_mean  = folds.groupby("model_key")[primary].mean().reindex(FINGERPRINT_POOL)
        one_mean = seeds.groupby("model_key")[primary].mean().reindex(FINGERPRINT_POOL)

        if cv_mean.notna().all() and one_mean.notna().all():
            tau = stats.kendalltau(cv_mean.rank(ascending=ascend), one_mean.rank(ascending=ascend))
            ranks.append({"task": task, "metric": primary, "kendall_tau": tau.statistic, "p": tau.pvalue, "best_cv": cv_mean.sort_values(ascending=ascend).index[0], "best_single": one_mean.sort_values(ascending=ascend).index[0]})

        for name, pairs in ABLATIONS.items():

            cv_delta, one_delta = [], []

            for variant, baseline in pairs:
                a = folds[folds["model_key"] == variant].set_index("partition")[primary]
                b = folds[folds["model_key"] == baseline].set_index("partition")[primary]
                c = seeds[seeds["model_key"] == variant].set_index("seed")[primary]
                d = seeds[seeds["model_key"] == baseline].set_index("seed")[primary]
                cv_delta.extend((a - b).dropna())
                one_delta.extend((c - d).dropna())

            if cv_delta and one_delta:
                cv_med, one_med = np.median(cv_delta), np.median(one_delta)
                ablations.append({"task": task, "metric": primary, "ablation": name, "n_cv": len(cv_delta), "median_cv": cv_med, "median_single": one_med, "reversed": bool(np.sign(cv_med) * np.sign(one_med) < 0)})

    return pd.DataFrame(ranks), pd.DataFrame(ablations)

# Q5: random minus Butina per main-pool configuration
def q5(cv: pd.DataFrame, single: pd.DataFrame) -> pd.DataFrame:

    rows = []

    for task in sorted(cv["task"].unique()):

        primary = METRICS[_task_type(task)][0]
        cv_mean = cv[cv["task"] == task].groupby(["split_method", "model_key"])[primary].mean()
        one     = single[single["task"] == task].groupby(["split_method", "model_key"])[primary].mean()

        for key in MAIN_POOL:
            if ("random_cv", key) in cv_mean.index and ("butina_cv", key) in cv_mean.index:
                rows.append({"task": task, "metric": primary, "model_key": key, "delta_cv": cv_mean["random_cv", key] - cv_mean["butina_cv", key], "delta_single": one.get(("random", key), np.nan) - one.get(("butina_morgan", key), np.nan)})

    out = pd.DataFrame(rows)

    if not out.empty:
        out["reversed"] = np.sign(out["delta_cv"]) * np.sign(out["delta_single"]) < 0

    return out

# Repeated-measures ANOVA with Tukey HSD on its error term
def _tukey_rm(mat: pd.DataFrame) -> tuple[dict, pd.DataFrame]:

    y         = mat.to_numpy(dtype=float)
    n, k      = y.shape
    grand     = y.mean()
    col_means = y.mean(axis=0)
    resid     = y - y.mean(axis=1)[:, None] - col_means[None, :] + grand
    df_err    = (n - 1) * (k - 1)
    mse       = (resid ** 2).sum() / df_err
    f_stat    = (n * ((col_means - grand) ** 2).sum() / (k - 1)) / mse
    se        = np.sqrt(mse / n)
    q_crit    = stats.studentized_range.ppf(1 - ALPHA, k, df_err)
    pairs     = []

    for i, j in combinations(range(k), 2):
        diff = col_means[i] - col_means[j]
        pairs.append({"a": mat.columns[i], "b": mat.columns[j], "diff": diff, "ci_lo": diff - q_crit * se, "ci_hi": diff + q_crit * se, "p_adj": float(stats.studentized_range.sf(abs(diff) / se, k, df_err))})

    summary = {"test": "rm_anova_tukey", "stat": f_stat, "p": float(stats.f.sf(f_stat, k - 1, df_err)), "normality_p": float(stats.shapiro(resid.ravel()).pvalue)}

    return summary, pd.DataFrame(pairs)

# Friedman test with Conover post hoc tests and Holm correction
def _conover_friedman(mat: pd.DataFrame) -> tuple[dict, pd.DataFrame]:

    y      = mat.to_numpy(dtype=float)
    n, k   = y.shape
    ranks  = np.apply_along_axis(stats.rankdata, 1, y)
    r_sum  = ranks.sum(axis=0)
    df_err = (n - 1) * (k - 1)
    scale  = np.sqrt(2 * (n * (ranks ** 2).sum() - (r_sum ** 2).sum()) / df_err)
    means  = y.mean(axis=0)
    pairs  = [{"a": mat.columns[i], "b": mat.columns[j], "diff": means[i] - means[j], "ci_lo": np.nan, "ci_hi": np.nan, "p_raw": float(2 * stats.t.sf(abs(r_sum[i] - r_sum[j]) / scale, df_err))} for i, j in combinations(range(k), 2)]
    pairs  = pd.DataFrame(pairs)

    pairs["p_adj"] = multipletests(pairs["p_raw"], method="holm")[1]

    friedman = stats.friedmanchisquare(*y.T)

    return {"test": "friedman_conover_holm", "stat": float(friedman.statistic), "p": float(friedman.pvalue)}, pairs.drop(columns="p_raw")

# Q6: within-task comparison of the main-pool configurations
def q6(cv: pd.DataFrame, keys: list[str] = MAIN_POOL) -> tuple[pd.DataFrame, pd.DataFrame]:

    summaries, all_pairs = [], []

    for task in sorted(cv["task"].unique()):

        primary = METRICS[_task_type(task)][0]
        mat     = _matrix(cv, task, "butina_cv", primary, keys)

        if mat.shape[1] < len(keys) or len(mat) < 3:
            continue

        summary, pairs = _tukey_rm(mat)

        if summary["normality_p"] < ALPHA:
            normality_p    = summary["normality_p"]
            summary, pairs = _conover_friedman(mat)
            summary["normality_p"] = normality_p

        means  = mat.mean()
        best   = means.idxmin() if primary in LOWER_BETTER else means.idxmax()
        vs     = pairs[(pairs["a"] == best) | (pairs["b"] == best)]
        tied   = sorted({best} | {other for _, r in vs.iterrows() if r["p_adj"] >= ALPHA for other in (r["a"], r["b"])})

        summaries.append({"task": task, "metric": primary, "n_folds": len(mat), **summary, "best": best, "tied_with_best": ", ".join(tied), "n_tied": len(tied)})
        all_pairs.append(pairs.assign(task=task, metric=primary))

    return pd.DataFrame(summaries), (pd.concat(all_pairs) if all_pairs else pd.DataFrame())

# Q7: fold sizes, target shift, training-mean Q2F3 and test overlap across repeats
def q7() -> pd.DataFrame:

    rows = []

    for base in MAIN_TASKS:

        task = next(t for t in BENCHMARK_TASKS if t.name == f"{base}_reg")

        if not partition_files(task, "butina_cv"):
            continue

        y = load_task_table(task)[0][task.target_column].to_numpy(dtype=float)

        for method in ("butina_cv", "random_cv"):

            tests = {}

            for path in partition_files(task, method):

                split    = json.loads(path.read_text())
                meta     = split["metadata"]
                train    = y[split["train"]]
                test     = y[split["test"]]
                tests[(meta["repeat"], meta["fold"])] = set(split["test"])

                rows.append({
                    "task"          : base,
                    "split_method"  : method,
                    "repeat"        : meta["repeat"],
                    "fold"          : meta["fold"],
                    "n_train"       : len(split["train"]),
                    "n_val"         : len(split["val"]),
                    "n_test"        : len(split["test"]),
                    "ks_p"          : float(stats.ks_2samp(test, train).pvalue),
                    "mean_shift"    : test.mean() - train.mean(),
                    "noskill_qf3"   : qf3_squared(test, np.full(len(test), train.mean()), train),
                })

            for row in rows:
                if row["task"] == base and row["split_method"] == method:
                    own   = tests[(row["repeat"], row["fold"])]
                    other = [max(len(own & tests[(r, k)]) for (r, k) in tests if r == r2) / len(own) for r2 in {r for r, _ in tests} if r2 != row["repeat"]]
                    row["max_overlap_other_repeats"] = float(np.mean(other)) if other else np.nan

    return pd.DataFrame(rows)

# Median across-fold SD of paired balanced-accuracy differences
def neural_criterion(cv: pd.DataFrame) -> dict:

    sds = []

    for task in sorted(t for t in cv["task"].unique() if _task_type(t) == "classification"):

        mat = _matrix(cv, task, "butina_cv", "balanced_acc", MAIN_POOL)

        if mat.shape[1] == len(MAIN_POOL) and len(mat) >= 3:
            sds.extend(float((mat[a] - mat[b]).std(ddof=1)) for a, b in combinations(mat.columns, 2))

    median = float(np.median(sds)) if sds else np.nan

    return {"n_pair_task_values": len(sds), "median_sd": median, "limit": NEURAL_SD_LIMIT, "run_neural": bool(median >= NEURAL_SD_LIMIT)}

# CV folds in the shape of the seed frame
def as_seed_frame(cv: pd.DataFrame) -> pd.DataFrame:

    frame = cv.drop(columns=["seed"]).rename(columns={"model_key": "model", "partition": "seed"})

    frame["split_method"] = frame["split_method"].map({"butina_cv": CANONICAL_BUTINA_SPLIT, "random_cv": RANDOM_SPLIT})
    frame["family"]       = frame["model"].map(MODEL_GROUP_MAP).fillna("Other")

    return frame

# Paired deltas of one confirmatory contrast
def _contrast_deltas(frame: pd.DataFrame, analysis: str, spec, metric: str) -> pd.DataFrame:

    work   = frame[frame["task"].isin(MAIN_CLS_TASKS) & (frame["task_type"] == "classification")]
    butina = work[work["split_method"] == CANONICAL_BUTINA_SPLIT]

    if analysis == "split_effect":
        both = main_pool(work[work["split_method"].isin([CANONICAL_BUTINA_SPLIT, RANDOM_SPLIT]) & ~work["family"].isin(["Baseline", "Other"])])
        wide = both.pivot_table(index=["task", "model", "rep", "seed"], columns="split_method", values=metric, aggfunc="mean").dropna(subset=[CANONICAL_BUTINA_SPLIT, RANDOM_SPLIT]).reset_index()
        return pd.DataFrame({"task": wide["task"], "cluster": wide["model"] + "|" + wide["rep"].astype(str), "delta": wide[RANDOM_SPLIT] - wide[CANONICAL_BUTINA_SPLIT]})

    if analysis == "scratch_vs_pretrained":
        means  = [butina[butina["model"].isin(models)].groupby(["task", "seed"])[metric].mean() for models in spec]
        joined = pd.concat(means, axis=1, keys=["a", "b"]).dropna().reset_index()
        return pd.DataFrame({"task": joined["task"], "cluster": "group", "delta": joined["a"] - joined["b"]})

    deltas = pair_model_delta(butina, metric, "pair", spec, "pair")

    return pd.DataFrame({"task": deltas["task"], "cluster": deltas["model_a"] + "|" + deltas["model_b"], "delta": deltas["delta"]}).dropna()

# Task-level t test on per-task mean deltas
def _task_test(deltas: pd.DataFrame) -> dict:

    per_task = deltas.groupby("task")["delta"].mean()
    n        = len(per_task)
    half     = stats.t.ppf(1 - ALPHA / 2, n - 1) * per_task.std(ddof=1) / np.sqrt(n)

    return {"estimate": per_task.mean(), "ci_lo": per_task.mean() - half, "ci_hi": per_task.mean() + half, "p_value": float(stats.ttest_1samp(per_task, 0.0).pvalue), "n_tasks": n, "n_clusters": deltas["cluster"].nunique(), "n_obs": len(deltas)}

# The fourteen confirmatory contrasts on one frame
def confirmatory_contrasts(frame: pd.DataFrame, metric: str) -> pd.DataFrame:

    out = pd.DataFrame([{"analysis": analysis, "comparison": comparison, **_task_test(_contrast_deltas(frame, analysis, spec, metric))} for analysis, comparison, spec in CONTRASTS])

    out["p_fdr"] = multipletests(out["p_value"], method="fdr_bh")[1]

    return out

# Seed rows of the task, model and split cells the CV ran
def _matched(seeds: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:

    cells = set(zip(folds["task"], folds["model"], folds["split_method"]))

    return seeds[[cell in cells for cell in zip(seeds["task"], seeds["model"], seeds["split_method"])]]

# Q8: confirmatory contrasts on folds against the single split
def q8_contrasts(folds: pd.DataFrame, seeds: pd.DataFrame) -> pd.DataFrame:

    released = pd.read_csv(INPUT_RESULTS_ROOT / "statistical_tests.csv").query("task_type == 'classification'")
    tables   = []

    for metric, role in (("balanced_acc", "confirmatory"), ("auroc", "companion")):

        single = confirmatory_contrasts(seeds, metric)

        if metric == "balanced_acc":
            check = single.merge(released, on="comparison", suffixes=("", "_released"))
            same  = len(check) == len(CONTRASTS) and (check["n_obs"] == check["n_obs_released"]).all() and np.allclose(check[["estimate", "p_value", "p_fdr"]].to_numpy(dtype=float), check[["estimate_released", "p_value_released", "p_fdr_released"]].to_numpy(dtype=float), rtol=1e-6, atol=0)
            if not same:
                raise SystemExit(f"The recomputed single-split contrasts differ from {INPUT_RESULTS_ROOT / 'statistical_tests.csv'}")

        matched = confirmatory_contrasts(_matched(seeds, folds), metric).drop(columns="analysis").set_index("comparison").add_suffix("_single_matched")
        joined  = single.merge(confirmatory_contrasts(folds, metric), on=["analysis", "comparison"], suffixes=("_single", "_cv")).join(matched, on="comparison")
        tables.append(joined.assign(metric=metric, role=role))

    out          = pd.concat(tables, ignore_index=True)
    confirmatory = out["role"] == "confirmatory"

    for reference in ("single", "single_matched"):
        out[f"significance_changed_vs_{reference}"] = ((out[f"p_fdr_{reference}"] < ALPHA) != (out["p_fdr_cv"] < ALPHA)).where(confirmatory)
        out[f"direction_reversed_vs_{reference}"]   = (np.sign(out[f"estimate_{reference}"]) * np.sign(out["estimate_cv"]) < 0).where(confirmatory)

    return out

# One min-max scale per task, wide enough to hold both protocols, so that a relative score
# means the same thing on either side of the split
def shared_references(folds: pd.DataFrame, seeds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:

    def widen(left: pd.DataFrame, right: pd.DataFrame, low: str, high: str) -> pd.DataFrame:
        out               = left.copy()
        out[low]          = np.minimum(left[low], right.loc[left.index, low])
        out[high]         = np.maximum(left[high], right.loc[left.index, high])
        out["degenerate"] = np.isclose(out[low], out[high])
        return out

    return (
        widen(relative_rmse_reference(seeds), relative_rmse_reference(folds), "min_rmse", "max_rmse"),
        widen(minmax_reference(seeds, MAIN_CLS_TASKS, "classification", "balanced_acc"),
              minmax_reference(folds, MAIN_CLS_TASKS, "classification", "balanced_acc"),
              "min_observed", "max_observed"),
    )

# Q8: Figure 3 scores and mean ranks from fold means
def q8_orderings(folds: pd.DataFrame, seeds: pd.DataFrame) -> pd.DataFrame:

    parts, keys = [], ["task_type", "grouping"]
    references  = shared_references(folds, seeds)

    for source, frame in (("single", seeds), ("cv", folds)):

        for grouping, compute in (("family", compute_validation_selected_family_ranks), ("representation", compute_validation_selected_representation_ranks)):

            long, cells = method_performance_cells(frame, grouping, compute, *references)
            scores      = cells.set_index(["formulation", grouping])["value"]
            ranks       = long.groupby(["formulation", grouping])["rank"].mean()
            parts.append(pd.DataFrame({"score": scores, "mean_rank": ranks}).rename_axis(["task_type", "group"]).reset_index().assign(grouping=grouping, source=source))

    out         = pd.concat(parts, ignore_index=True).pivot_table(index=["task_type", "grouping", "group"], columns="source", values=["score", "mean_rank"]).reset_index()
    out.columns = ["_".join(column).strip("_") for column in out.columns]
    taus        = []

    for source in ("single", "cv"):
        out[f"position_score_{source}"] = out.groupby(keys)[f"score_{source}"].rank(ascending=False, method="min")
        out[f"position_rank_{source}"]  = out.groupby(keys)[f"mean_rank_{source}"].rank(method="min")

    for (task_type, grouping), grp in out.groupby(keys):
        row = {"task_type": task_type, "grouping": grouping}
        for quantity in ("score", "mean_rank"):
            tau = stats.kendalltau(grp[f"{quantity}_single"], grp[f"{quantity}_cv"])
            row.update({f"kendall_{quantity}": tau.statistic, f"kendall_{quantity}_p": tau.pvalue})
        taus.append(row)

    return out.merge(pd.DataFrame(taus), on=keys)

# Q8: Optuna trials of every neural run
def q8_trials() -> pd.DataFrame:

    rows = []

    for path in (CV_ROOT / "runs").rglob("*.json"):

        record = json.loads(path.read_text())

        if record["model_key"] in NEURAL_POOL:
            states = record["hpo"]["trial_states"]
            rows.append({"task": record["task"], "model_key": record["model_key"], "repeat": record["repeat"], "fold": record["fold"], "n_trials": record["hpo"]["n_trials"], "n_complete": states.count("COMPLETE"), "n_pruned": states.count("PRUNED"), "elapsed_s": record["elapsed_s"]})

    return pd.DataFrame(rows)

# Command-line entry point
def main() -> None:

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cv     = load_cv()
    cv     = cv[cv["task"].isin({f"{base}_{suffix}" for base in MAIN_TASKS for suffix in ("reg", "cls")})]
    trees  = cv[~cv["model_key"].isin(NEURAL_POOL)]
    single = load_single()
    folds  = as_seed_frame(cv)
    seeds  = load_seed_results()
    tables = {"coverage": coverage(cv), "q1_split_vs_seed": q1(trees, single), "q2_noskill": q2(trees), "q3_single_split_position": q3(trees, single), "q5_random_vs_butina": q5(trees, single), "q7_folds": q7()}

    tables["q4_fingerprint_rank"], tables["q4_ablations"] = q4(trees, single)
    tables["q6_within_task"], tables["q6_pairs"]          = q6(trees)
    tables["neural_criterion"]                             = pd.DataFrame([neural_criterion(trees)])
    tables["q8_noskill"]                                   = q2(cv, FULL_POOL)
    tables["q8_within_task"], tables["q8_pairs"]          = q6(cv, FULL_POOL)
    tables["q8_contrasts"]                                 = q8_contrasts(folds, seeds)
    tables["q8_orderings"]                                 = q8_orderings(folds, seeds)
    tables["q8_trials"]                                    = q8_trials()

    for name, table in tables.items():
        table.to_csv(OUT_DIR / f"{name}.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.precision", 3)

    q1_main = tables["q1_split_vs_seed"].query("main_pool")
    q7_sum  = tables["q7_folds"].groupby(["task", "split_method"]).agg(n_test_min=("n_test", "min"), n_test_max=("n_test", "max"), ks_below_005=("ks_p", lambda p: float((p < ALPHA).mean())), noskill_qf3_min=("noskill_qf3", "min"), noskill_qf3_max=("noskill_qf3", "max"), overlap=("max_overlap_other_repeats", "mean"))

    print("\nCoverage\n", tables["coverage"].to_string(index=False))
    print("\nQ1  SD across folds / SD across seeds (main pool, median)\n", q1_main.groupby(["task", "metric"])["ratio"].median().to_string())
    print("\nQ2  no-skill\n", tables["q2_noskill"].to_string(index=False))
    print("\nQ3  single split within the folds\n", tables["q3_single_split_position"].groupby("task").agg(median_percentile=("percentile", "median"), reading=("task_reading", "first")).to_string() if not tables["q3_single_split_position"].empty else "  none")
    print("\nQ4  fingerprint ranking\n", tables["q4_fingerprint_rank"].to_string(index=False))
    print("\nQ4  ablations\n", tables["q4_ablations"].to_string(index=False))
    print("\nQ5  random minus Butina\n", tables["q5_random_vs_butina"].groupby("task").agg(median_cv=("delta_cv", "median"), median_single=("delta_single", "median"), reversed=("reversed", "sum")).to_string() if not tables["q5_random_vs_butina"].empty else "  none")
    print("\nQ6  within-task comparison\n", tables["q6_within_task"].to_string(index=False))
    print("\nQ7  folds\n", q7_sum.to_string())
    print("\nNeural criterion\n", tables["neural_criterion"].to_string(index=False))

    trials = tables["q8_trials"].groupby("model_key").agg(runs=("n_trials", "size"), below_50=("n_trials", lambda n: int((n < 50).sum())), median_trials=("n_trials", "median"), min_trials=("n_trials", "min"), median_complete=("n_complete", "median"))

    print("\nQ8  no-skill, 22 configurations\n", tables["q8_noskill"].to_string(index=False))
    print("\nQ8  within-task comparison, 22 configurations\n", tables["q8_within_task"].to_string(index=False))
    print("\nQ8  confirmatory contrasts, single split against folds\n", tables["q8_contrasts"][["metric", "comparison", "estimate_single", "p_fdr_single", "estimate_single_matched", "p_fdr_single_matched", "estimate_cv", "ci_lo_cv", "ci_hi_cv", "p_fdr_cv", "n_tasks_cv", "significance_changed_vs_single", "direction_reversed_vs_single", "direction_reversed_vs_single_matched"]].to_string(index=False))
    print("\nQ8  Figure 3 scores and mean ranks\n", tables["q8_orderings"].sort_values(["task_type", "grouping", "position_score_single"]).to_string(index=False))
    print("\nQ8  Optuna trials of the neural runs\n", trials.to_string())
    print(f"\nTables written to {OUT_DIR}")


if __name__ == "__main__":
    main()
