"""
Saving each run's results to disk: the full report as a text file in `results/`, and one row
per run in the scoreboard CSV (`results/runs.csv`), so runs can be compared later.
"""
import os

import pandas as pd


def save_run(results_dir: str, run: str, config: dict, report_text: str) -> str:
    """
    Writes one run's full report to `results_dir/run_<run>.txt` (the folder is created if
    needed) and returns the path that was written. `run` is the run id built in main.py.
    """
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"run_{run}.txt")

    cv = config["cv"]
    prep = config["preprocessing"]
    model_name = config["classification"]["model"]
    model_cfg = config["classification_models"][model_name]
    selection = config.get("feature_selection") or {}
    header = (
        f"Run: {run}\n"
        f"Task: classification ({config['data']['classification_target']})\n"
        f"Model: {model_name}  type={model_cfg['type']}  params={model_cfg.get('params')}\n"
        f"Data: {config['data']['train_path']}\n"
        f"CV: {cv['n_splits']} {cv['scheme']} folds  embargo_days={cv.get('embargo_days')}\n"
        f"Metrics: {cv['metrics']}\n"
        f"Selection metric: {cv['selection_metric']}\n"
        f"Preprocessing: encoder={prep.get('encoder')}  scaler={prep.get('scaler')}  "
        f"log_transform={prep.get('log_transform')}\n"
        f"Feature selection: enabled={selection.get('enabled', False)}  min_votes={selection.get('min_votes')}\n"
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