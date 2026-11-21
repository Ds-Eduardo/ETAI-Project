"""
Entry point of the project pipeline (classification: repeat_purchase_90d).

Run with:
    python main.py                  # config.yaml
    python main.py other.yaml       # any other config file

    load config -> load train.csv -> rule-based cleaning -> drop empty rows (training data only)
    -> features/target -> temporal folds with a 90-day embargo (src/validation.py)
    -> no-model floor + CV of the whole pipeline on every metric
    -> reports (all metrics, confusion matrix) -> refit the final model on all training rows
    -> save the model, save the run (results/run_<id>.txt) and add it to the scoreboard
"""
import os
import shutil
import sys
import tempfile
from datetime import datetime

import joblib
import pandas as pd
import yaml

from src.evaluate import build_scorers, cross_validate_pipeline, cv_report, oof_classification_report
from src.model import build_pipeline
from src.preprocessing import clean_dataset, drop_empty_rows, split_features_target
from src.results import save_run, save_scores
from src.validation import build_cv


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main(config_path: str = "config.yaml"):
    config = load_config(config_path)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    data_config, cv_config = config["data"], config["cv"]
    model_name = config["classification"]["model"]
    model_config = config["classification_models"][model_name]

    # Data: cleaning is row-wise (same function for test.csv later); empty rows dropped in train only.
    df_raw = pd.read_csv(data_config["train_path"])
    df_clean, cleaning_log = clean_dataset(df_raw, config["cleaning"])
    df_clean, n_dropped = drop_empty_rows(df_clean, data_config)
    X, y, meta = split_features_target(df_clean, data_config, "classification")
    X, y, meta = X.reset_index(drop=True), y.reset_index(drop=True), meta.reset_index(drop=True)

    cv = build_cv(cv_config, y, meta, data_config)
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)
    print(f"Config: {config_path}")
    print(f"Model: {model_name}   |   selection metric: {selection_metric}   |   "
          f"{len(cv)} {cv_config['scheme']} folds (embargo {cv_config.get('embargo_days')} days)")
    print(f"Data:  {len(X)} training rows   |   {n_dropped} empty rows dropped")

    selection_config = config.get("feature_selection") or {}
    selection_enabled = selection_config.get("enabled", False)
    print(f"Feature selection: {'on (min_votes=' + str(selection_config.get('min_votes', 2)) + ')' if selection_enabled else 'off'}")
    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")
    pipeline = build_pipeline(config["preprocessing"], model_config, selection_config, memory=cache_dir)

    floor_config = config["classification_models"].get("dummy", {"type": "dummy"})
    floor_pipeline = build_pipeline(config["preprocessing"], floor_config)
    floor_scores, _ = cross_validate_pipeline(floor_pipeline, X, y, cv, scorers, selection_metric, n_jobs)
    fold_scores, oof_proba = cross_validate_pipeline(pipeline, X, y, cv, scorers, selection_metric, n_jobs)
    floor, score = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print(f"\n{selection_metric}: {score:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
    print("\nAll metrics (mean ± std)            no-model floor")
    for name in metrics:
        print(f"  {name:<18s} {fold_scores[name].mean():.3f} ± {fold_scores[name].std(ddof=1):.3f}"
              f"          {floor_scores[name].mean():.3f}")

    report = (f"Hyperparameters from config.yaml: {model_config.get('params')}\n\n"
              + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
              + "\n\n" + cv_report(floor_scores, metrics, selection_metric, "No-model floor (dummy, same folds)")
              + "\n\n" + oof_classification_report(y, oof_proba))

    # Final model: refit on every training row and saved, so predicting never retrains.
    pipeline.fit(X, y)
    model_path = config.get("output", {}).get("classifier_path", "models/classifier.joblib")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    pipeline.set_params(memory=None)
    joblib.dump(pipeline, model_path)
    refit = f"Final model: {model_name} refit on all {len(X)} training rows, saved to {model_path}."
    report += "\n" + refit + "\n"

    kept = list(pipeline[:-1].get_feature_names_out())
    all_features = list(pipeline.named_steps["prep"].get_feature_names_out())
    features_kept = f"Features kept: {len(kept)} of {len(all_features)}: {', '.join(kept)}"
    report += features_kept + "\n"

    row = {"run": run, "task": "classification", "model": model_name, "type": model_config["type"],
           "params": str(model_config.get("params")), "cv": cv_config["scheme"],
           "encoder": config["preprocessing"].get("encoder"), "scaler": config["preprocessing"].get("scaler"),
           "log_transform": config["preprocessing"].get("log_transform"),
           "feature_selection": "on" if selection_enabled else "off",
           "metric": selection_metric, "mean": score, "std": fold_scores["validation"].std(ddof=1), "floor": floor,
           **{f"fold_{i}": s for i, s in enumerate(fold_scores["validation"], start=1)}}
    runs = save_scores(config.get("output", {}).get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["task"] == "classification") & (runs["metric"] == selection_metric) & (runs["cv"] == cv_config["scheme"])]
    board = (same.sort_values("mean", ascending=False)
             [["run", "model", "feature_selection", "encoder", "scaler", "mean", "std", "floor"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (same task, metric and validation scheme; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    path = save_run(config.get("output", {}).get("results_dir", "results"), run, config, report)
    shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"\n{refit}\nFull report (per-fold tables, floor, confusion matrix): {path}")
    print(features_kept)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")