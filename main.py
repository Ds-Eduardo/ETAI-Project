"""
Entry point: `python main.py` (classification) or `python main.py --task regression`.

load config -> load and clean data -> drop empty rows (training only) -> row-wise features
-> features/target -> temporal folds (90-day embargo) -> cross-validate the pipeline
(preprocessing, anomaly score and feature selection if enabled, model) on every metric, and the
no-model floor on the same folds
-> [if tuning is enabled: nested CV of the tuning procedure, then tuning on all training rows]
-> out-of-fold reports [+ spend intervals for regression] -> refit on all training rows
-> the refit pipeline saved to disk, for `predict.py` -> scoreboard
-> [if explain is enabled: global explanations + chosen rows explained] -> full report
"""
import argparse
import json
import os
import platform
import shutil
import tempfile
import warnings
from datetime import datetime

import joblib
import numpy as np
import optuna
import pandas as pd
import sklearn
import yaml

from src.evaluate import (build_scorers, cross_validate_pipeline, cv_report, interval_report,
                          oof_classification_report, oof_regression_report, readable)
from src.model import build_pipeline, quantile_model_config
from src.preprocessing import (add_features, clean_dataset, describe_features, drop_empty_rows,
                               split_features_target, with_engineered_columns)
from src.results import save_run, save_scores
from src.tuning import nested_cross_validate, tune_pipeline, tuning_report
from src.validation import build_cv, inner_temporal_folds

# joblib warning printed on every parallel tree fit (random forest in the selector).
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")

MODEL_PATHS = {"classification": ("classifier_path", "models/classifier.joblib"),
               "regression": ("regressor_path", "models/regressor.joblib")}


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def search_space_for(config: dict, task: str, model_name: str, log_target: bool, selection_config: dict) -> dict:
    """Search space of the chosen model for this task (+ select__min_votes if feature selection is on).
    With a log target the parameters need the `model__regressor__` prefix."""
    tuning_config = config.get("tuning") or {}
    key = "search_spaces" if task == "classification" else "regression_search_spaces"
    spaces = tuning_config.get(key) or {}
    if model_name not in spaces:
        raise ValueError(f"tuning is enabled but config.yaml has no tuning.{key} for "
                         f"'{model_name}'. Add one, or set tuning.enabled: false.")
    space = dict(spaces[model_name])
    if log_target:
        space = {name.replace("model__", "model__regressor__", 1): spec for name, spec in space.items()}
    if selection_config.get("enabled", False):
        space.update(selection_config.get("search_space") or {})
    return space


def main(config_path: str = "config.yaml", task: str = "classification"):
    config = load_config(config_path)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    data_config, cv_config = config["data"], config["cv"]
    task_config = config[task]
    models = config[f"{task}_models"]
    model_name = task_config["model"]
    model_config = models[model_name]
    log_target = task == "regression" and bool(task_config.get("log_target", False))
    classification = task == "classification"

    # Cleaning works row by row, so the same function runs on test.csv later.
    df_raw = pd.read_csv(data_config["train_path"])
    df_raw, n_dropped = drop_empty_rows(df_raw, data_config)          # training only
    df_clean, cleaning_log = clean_dataset(df_raw, config["cleaning"])
    features_config = config.get("features") or {}
    customers = pd.read_csv(data_config["customers_path"]) if features_config.get("customers") else None
    df_clean = add_features(df_clean, features_config, customers, data_config["customer_column"],                            
                        None, data_config["date_column"], data_config["classification_target"])    
    prep_config = with_engineered_columns(config["preprocessing"], features_config)
    X, y, meta = split_features_target(df_clean, data_config, task)
    X, y, meta = X.reset_index(drop=True), y.reset_index(drop=True), meta.reset_index(drop=True)

    # Regression can set its own metrics in its section; otherwise the ones in `cv` are used.
    cv = build_cv(cv_config, y, meta, data_config)
    metrics = task_config.get("metrics", cv_config["metrics"])
    selection_metric = task_config.get("selection_metric", cv_config["selection_metric"])
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)
    print(f"Config: {config_path}   |   task: {task} ({data_config[f'{task}_target']})")
    print(f"Model: {model_name}{' (log target)' if log_target else ''}   |   selection metric: {selection_metric}   |   "
          f"{len(cv)} {cv_config['scheme']} folds (embargo {cv_config.get('embargo_days')} days)")
    print(f"Data:  {len(X)} training rows   |   {n_dropped} empty rows dropped   |   "
          f"features: {describe_features(features_config)}")

    selection_config = config.get("feature_selection") or {}
    selection_enabled = selection_config.get("enabled", False)
    print(f"Feature selection: {'on (min_votes=' + str(selection_config.get('min_votes', 2)) + ')' if selection_enabled else 'off'}")
    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")       # removed at the end of main()
    anomaly_config = config.get("anomaly") or {}
    anomaly_method = anomaly_config.get("method", "none")
    print(f"Anomaly score: {anomaly_method}")
    pipeline = build_pipeline(prep_config, model_config, selection_config, memory=cache_dir,
                              task=task, log_target=log_target, anomaly_config=anomaly_config)

    floor_config = models.get("dummy", {"type": "dummy"})
    floor_pipeline = build_pipeline(prep_config, floor_config, task=task)
    floor_scores, _ = cross_validate_pipeline(floor_pipeline, X, y, cv, scorers, selection_metric, n_jobs)
    fold_scores, oof_values = cross_validate_pipeline(pipeline, X, y, cv, scorers, selection_metric, n_jobs)
    floor, score = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print(f"\nDefault hyperparameters (config.yaml)\n  {selection_metric}: {score:.3f} ± "
          f"{fold_scores['validation'].std(ddof=1):.3f}   train-validation gap: {fold_scores['gap'].mean():+.3f}"
          f"   no-model floor: {floor:.3f}")
    report = (f"Hyperparameters from config.yaml: {model_config.get('params')}\n\n"
              + cv_report(fold_scores, metrics, selection_metric, "Cross-validation (default hyperparameters)")
              + "\n\n" + cv_report(floor_scores, metrics, selection_metric, "No-model floor (dummy, same folds)"))
    final_scores = fold_scores

    # Tuning: nested CV first (score of the tuned model), then the same tuning once on all rows.
    tuning_config = config.get("tuning") or {}
    tuning_enabled = tuning_config.get("enabled", False)
    if tuning_enabled:
        search_space = search_space_for(config, task, model_name, log_target, selection_config)
        n_trials, tuning_seed = tuning_config["n_trials"], tuning_config["random_state"]
        inner_splits, min_rows = tuning_config["inner_splits"], tuning_config.get("min_train_rows", 200)
        dates = meta[data_config["date_column"]]
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        print(f"\nTuning ({n_trials} trials x {inner_splits} inner temporal folds, nested CV) ... this takes a while",
              flush=True)
        final_scores, oof_values = nested_cross_validate(
            pipeline, X, y, dates, cv, scorers, selection_metric, search_space, n_trials, tuning_seed,
            inner_splits, cv_config["embargo_days"], min_rows, n_jobs)
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)")

        # Hyperparameters for the final model: inner temporal folds over all training rows.
        inner_cv = inner_temporal_folds(dates, inner_splits, cv_config["embargo_days"], min_rows)
        pipeline, study = tune_pipeline(pipeline, X, y, inner_cv, scorers[selection_metric],
                                        search_space, n_trials, tuning_seed, n_jobs)
        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            label = name.replace("model__regressor__", "").replace("model__", "")
            print(f"    {label:<22s} {value:.4g}" if isinstance(value, float) else f"    {label:<22s} {value}")
        report += "\n\n" + tuning_report(study, final_scores, selection_metric)

    # MAE and RMSE printed as positive numbers (sklearn stores them negative).
    print(f"\nAll metrics ({'tuned model, nested CV' if tuning_enabled else 'default hyperparameters'}, "
          f"mean ± std)      no-model floor")
    for name in metrics:
        label, mean = readable(name, final_scores[name].mean())
        _, floor_mean = readable(name, floor_scores[name].mean())
        print(f"  {label:<26s} {mean:.3f} ± {final_scores[name].std(ddof=1):.3f}          {floor_mean:.3f}")

    if classification:
        # Threshold for F1, chosen in notebooks/07_threshold.ipynb from the out-of-fold probabilities.
        threshold = float(task_config.get("threshold", 0.5))
        report += "\n\n" + oof_classification_report(y, oof_values, threshold)
        if threshold != 0.5:
            report += "\n" + oof_classification_report(y, oof_values, 0.5)
    else:
        threshold = None
        regression_report = oof_regression_report(y, oof_values)
        print("\n" + regression_report)
        report += "\n\n" + regression_report

    # Spend interval (regression only): lower and upper quantile models on the same folds + conformal margin.
    interval_config = {} if classification else (task_config.get("interval") or {})
    interval_pipelines, bounds = {}, {}
    if interval_config.get("enabled"):
        quantiles = interval_config["quantiles"]
        interval_model = models[interval_config.get("model", "hist_gradient_boosting")]
        for name, quantile in zip(("lower", "upper"), quantiles):
            interval_pipelines[name] = build_pipeline(prep_config, quantile_model_config(interval_model, quantile),
                                                      task=task, log_target=log_target)
            _, bounds[name] = cross_validate_pipeline(interval_pipelines[name], X, y, cv, scorers,
                                                      selection_metric, n_jobs)
        coverage_report, margin = interval_report(y, bounds["lower"], bounds["upper"], quantiles, cv)
        print(coverage_report)
        report += "\n" + coverage_report

    # Out-of-fold predictions, one row per validated row (the first block is never validated).
    fold_of = np.zeros(len(X), dtype=int)
    for k, (_, val_idx) in enumerate(cv, start=1):
        fold_of[val_idx] = k
    validated = ~np.isnan(oof_values)
    oof = pd.DataFrame({"ID": meta[data_config["id_column"]].values, "date": meta[data_config["date_column"]].values,
                        "fold": fold_of, "y_true": y.values,
                        ("proba" if classification else "pred"): oof_values, **bounds})[validated]
    results_dir = config.get("output", {}).get("results_dir", "results")
    os.makedirs(results_dir, exist_ok=True)
    oof_path = os.path.join(results_dir, f"oof_{run}.csv")
    oof.to_csv(oof_path, index=False)

    # The final fitted pipeline: what predict.py loads to predict new data.
    pipeline.fit(X, y)
    path_key, default_path = MODEL_PATHS[task]
    model_path = config.get("output", {}).get(path_key, default_path)
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    pipeline.set_params(memory=None)                # the cache folder gets deleted, the saved model doesn't need it
    joblib.dump(pipeline, model_path)
    # Run info next to the model: predict.py compares the library versions.
    info = {"run": run, "task": task, "model": model_name, "tuned": tuning_enabled, "log_target": log_target,
            "anomaly": anomaly_method,
            "best_params": study.best_params if tuning_enabled else model_config.get("params"),
            "features": describe_features(features_config), "threshold": threshold,
            "n_training_rows": len(X), "feature_columns": list(X.columns),
            "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                         "numpy": np.__version__, "pandas": pd.__version__}}
    with open(os.path.splitext(model_path)[0] + "_info.json", "w") as f:
        json.dump(info, f, indent=2, default=str)
    refit = f"Final model: {model_name} refit on all {len(X)} training rows, saved to {model_path}."
    if interval_pipelines:
        interval_path = config.get("output", {}).get("interval_path", "models/regressor_interval.joblib")
        for interval_pipeline in interval_pipelines.values():
            interval_pipeline.fit(X, y)
        joblib.dump({"quantiles": interval_config["quantiles"], "margin": margin, **interval_pipelines}, interval_path)
        refit += f"\nSpend intervals ({interval_config['quantiles']} quantiles) refit and saved to {interval_path}."
    report += "\n" + refit + "\n"

    kept = list(pipeline[:-1].get_feature_names_out())
    # Features before selection: preprocessed columns (+ anomaly score if on).
    before_select = pipeline[:-2] if "select" in pipeline.named_steps else pipeline[:-1]
    all_features = list(before_select.get_feature_names_out())
    features_kept = f"Features kept: {len(kept)} of {len(all_features)}: {', '.join(kept)}"
    report += features_kept + "\n"

    row = {"run": run, "task": task, "model": model_name, "type": model_config["type"],
           "params": str(model_config.get("params")), "cv": cv_config["scheme"],
           "encoder": config["preprocessing"].get("encoder"), "scaler": config["preprocessing"].get("scaler"),
           "log_transform": config["preprocessing"].get("log_transform"), "log_target": log_target,
           "features": describe_features(features_config), "anomaly": anomaly_method,
           "feature_selection": "on" if selection_enabled else "off",
           "tuned": tuning_enabled, "tuned_params": str(study.best_params) if tuning_enabled else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1), "untuned": score, "floor": floor,
           **{f"fold_{i}": s for i, s in enumerate(final_scores["validation"], start=1)}}
    runs = save_scores(config.get("output", {}).get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["task"] == task) & (runs["metric"] == selection_metric) & (runs["cv"] == cv_config["scheme"])]
    same = same.fillna({"anomaly": "none"})          # older runs have no anomaly column
    columns = (["run", "model", "tuned", "features", "anomaly", "feature_selection"]
               + ([] if classification else ["log_target"]))
    board = (same.sort_values("mean", ascending=False)
             [columns + ["mean", "std", "untuned", "floor"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (same task, metric and validation scheme; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    explain_config = config.get("explain") or {}
    if explain_config.get("enabled"):
        from src.explain import explain_global, explain_rows, pick_rows
        print("\nExplaining the final model (permutation importance, SHAP, LIME) ...", flush=True)
        explain_dir = os.path.join(results_dir, f"explain_{run}")
        explanations = explain_global(pipeline, X, y, cv, config, prep_config, explain_dir, task)
        id_col = data_config["id_column"]
        ids = pick_rows(oof, id_col, explain_config.get("ids"))
        ids_of_rows = meta[id_col].reset_index(drop=True)
        rows = X[ids_of_rows.isin(ids).to_numpy()]
        rows.index = ids_of_rows[rows.index].values
        explanations += explain_rows(pipeline, X, rows, config, prep_config, explain_dir, task)
        print(explanations)
        report += explanations

    path = save_run(results_dir, run, config, report, task)
    shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"\n{refit}\nFull report (per-fold tables, floor, {'confusion matrix' if classification else 'errors in euros'}): {path}")
    print(f"Out-of-fold {'probabilities' if classification else 'predictions'} ({len(oof)} rows"
          f"{', for the F1 threshold' if classification else ''}): {oof_path}")
    print(features_kept)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train, evaluate and save the model of one task.")
    parser.add_argument("config", nargs="?", default="config.yaml", help="config file (default: config.yaml)")
    parser.add_argument("--task", choices=["classification", "regression"], default="classification",
                        help="classification: repeat_purchase_90d; regression: spend_next_90d")
    args = parser.parse_args()
    main(args.config, args.task)