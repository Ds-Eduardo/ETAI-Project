"""
Saving each run: its scores to the runs table, and its full report to disk

"""

import os

import pandas as pd


def save_run(results_dir: str, run: str, config: dict, report_text: str, task: str = "classification") -> str:

    """
    Writes one run's full report to `results_dir/run_<run>.txt` (the folder is created if
    needed) and returns the path that was written.
    """

    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"run_{run}.txt")

    cv = config["cv"]
    task_config = config[task]
    prep = config["preprocessing"]
    model_name = task_config["model"]
    model_cfg = config[f"{task}_models"][model_name]
    selection = config.get("feature_selection") or {}
    target = config["data"][f"{task}_target"]
    metrics = task_config.get("metrics", cv["metrics"])
    selection_metric = task_config.get("selection_metric", cv["selection_metric"])
    extra = f"Target: log(1 + spend) inside the model={task_config.get('log_target', False)}\n" if task == "regression" else ""
    header = (
        f"Run: {run}\n"
        f"Task: {task} ({target})\n"
        f"Model: {model_name}  type={model_cfg['type']}  params={model_cfg.get('params')}\n"
        + extra +
        f"Data: {config['data']['train_path']}\n"
        f"CV: {cv['n_splits']} {cv['scheme']} folds  embargo_days={cv.get('embargo_days')}\n"
        f"Metrics: {metrics}\n"
        f"Selection metric: {selection_metric}\n"
        f"Preprocessing: encoder={prep.get('encoder')}  scaler={prep.get('scaler')}  "
        f"log_transform={prep.get('log_transform')}\n"
        f"Tuning: {config.get('tuning', {}).get('enabled', False)}  n_trials={config.get('tuning', {}).get('n_trials')}  inner_splits={config.get('tuning', {}).get('inner_splits')}\n"
        f"Feature selection: enabled={selection.get('enabled', False)}  min_votes={selection.get('min_votes')}\n"
        f"Engineered features: {config.get('features')}\n"
        + "=" * 60 + "\n\n"
    )

    with open(path, "w") as f:
        f.write(header + report_text)

    return path


def save_scores(path: str, row: dict) -> pd.DataFrame:
    """Appends one run to the CSV at `path` (created if needed) and returns all runs."""
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)
    return runs