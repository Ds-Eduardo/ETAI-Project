"""
Entry point: `python predict.py [input.csv] [output.csv] [config.yaml]` (all optional).

load config + saved classifier -> same cleaning and features as in training (no row dropped)
-> probability of returning -> class with classification.threshold -> Kaggle submission
-> spend for the purchases predicted to return (saved regressor) -> spend_predictions.csv
-> [if the interval models exist: spend intervals -> spend_intervals.csv]
Nothing is learned from the new rows.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

from src.evaluate import widen
from src.preprocessing import add_features, clean_dataset, drop_empty_rows, split_features_target


def prepare(df: pd.DataFrame, config: dict):
    """Same cleaning and features as in training. Returns (X, meta)."""
    data_config = config["data"]
    features_config = config.get("features") or {}
    df_clean, _ = clean_dataset(df, config["cleaning"])
    customers = pd.read_csv(data_config["customers_path"]) if features_config.get("customers") else None
    history = None    
    if features_config.get("return_history"):        # the customer's earlier labels come from train.csv        
        history, _ = drop_empty_rows(pd.read_csv(data_config["train_path"]), data_config)        
        history, _ = clean_dataset(history, config["cleaning"])    
    df_clean = add_features(df_clean, features_config, customers, data_config["customer_column"],                            
                            history, data_config["date_column"], data_config["classification_target"])    
    X, _, meta = split_features_target(df_clean, data_config, "classification")
    return X, meta


def model_columns(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Columns the model was trained on; stops if one is missing."""
    needed = list(pipeline.feature_names_in_)
    missing = [c for c in needed if c not in X.columns]
    if missing:
        raise SystemExit(f"The input lacks {len(missing)} column(s) the model needs: {missing}")
    return X[needed]


def predict(df: pd.DataFrame, pipeline, config: dict) -> pd.DataFrame:
    """ID, predicted class and probability, one row per input row."""
    data_config = config["data"]
    target = data_config["classification_target"]
    X, meta = prepare(df, config)
    proba = pipeline.predict_proba(model_columns(pipeline, X))[:, 1]

    threshold = float(config["classification"].get("threshold", 0.5))
    return pd.DataFrame({data_config["id_column"]: meta[data_config["id_column"]].values,
                         target: (proba >= threshold).astype(int), "proba": proba})


def predict_spend(df: pd.DataFrame, classification: pd.DataFrame, regressor, config: dict) -> pd.DataFrame:
    """Spend for the purchases predicted to return (negative predictions set to 0)."""
    data_config = config["data"]
    id_col, target = data_config["id_column"], data_config["classification_target"]
    X, _ = prepare(df, config)
    returning = (classification[target] == 1).to_numpy()
    out = classification.loc[returning, [id_col, target]].reset_index(drop=True)
    spend = regressor.predict(model_columns(regressor, X[returning])) if returning.any() else []
    out[data_config["regression_target"]] = np.clip(np.asarray(spend, dtype=float), 0, None).round(2)
    return out


def spend_interval(interval: dict, X: pd.DataFrame, spend) -> tuple:
    """Spend interval from the two quantile models + conformal margin.
    Widened to contain the predicted spend when needed; never negative."""
    lower = interval["lower"].predict(model_columns(interval["lower"], X))
    upper = interval["upper"].predict(model_columns(interval["upper"], X))
    lower, upper = widen(lower, upper, interval.get("margin", 0.0))
    spend = np.asarray(spend, dtype=float)
    return np.clip(np.minimum(lower, spend), 0, None), np.clip(np.maximum(upper, spend), 0, None)


def check_versions(model_path: str):
    """Warns if scikit-learn differs from the version the model was saved with."""
    info_path = os.path.splitext(model_path)[0] + "_info.json"
    if not os.path.exists(info_path):
        print(f"Note: {info_path} not found; library versions not checked.")
        return None
    with open(info_path) as f:
        info = json.load(f)
    saved = info.get("versions", {}).get("scikit-learn")
    if saved and saved != sklearn.__version__:
        print(f"WARNING: model saved with scikit-learn {saved}, running {sklearn.__version__}.")
    return info


def main(input_path=None, output_path=None, config_path="config.yaml"):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    data_config = config["data"]
    input_path = input_path or data_config["test_path"]
    output_path = output_path or os.path.join("submissions", "submission.csv")
    model_path = config["output"]["classifier_path"]

    info = check_versions(model_path)
    pipeline = joblib.load(model_path)          # our own model files only
    df = pd.read_csv(input_path)
    predictions = predict(df, pipeline, config)

    # Same rows, IDs and order as the input.
    id_col, target = data_config["id_column"], data_config["classification_target"]
    if len(predictions) != len(df) or not predictions[id_col].equals(df[id_col]):
        raise SystemExit(f"Row check failed: {len(df)} rows in, {len(predictions)} out.")

    # test.csv: same IDs, order and columns as Kaggle's sample submission.
    submission = predictions[[id_col, target]]
    sample_path = data_config.get("sample_submission_path")
    if sample_path and os.path.exists(sample_path) and os.path.abspath(input_path) == os.path.abspath(data_config["test_path"]):
        sample = pd.read_csv(sample_path)
        if set(sample[id_col]) != set(submission[id_col]):
            raise SystemExit("The IDs differ from sample_submission.csv.")
        submission = sample[[id_col]].merge(submission, on=id_col, how="left")[list(sample.columns)]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    submission.to_csv(output_path, index=False)
    proba_path = os.path.splitext(output_path)[0] + "_proba.csv"
    predictions.to_csv(proba_path, index=False)

    threshold = float(config["classification"].get("threshold", 0.5))
    run = info.get("run") if info else "unknown"
    print(f"Model: {model_path} (run {run})   |   threshold: {threshold}")
    print(f"{len(submission)} rows predicted -> {output_path}   (probabilities: {proba_path})")
    print(f"Predicted 1: {submission[target].mean():.1%} of rows   |   "
          f"mean probability: {predictions['proba'].mean():.3f}")

    # Spend, only for the purchases predicted to return.
    regressor_path = config["output"].get("regressor_path", "models/regressor.joblib")
    if not os.path.exists(regressor_path):
        print(f"No regressor at {regressor_path}: run `python main.py --task regression` to add the spend predictions.")
        return
    reg_info = check_versions(regressor_path)
    regressor = joblib.load(regressor_path)
    spend = predict_spend(df, predictions, regressor, config)
    spend_path = os.path.join(os.path.dirname(output_path) or ".", "spend_predictions.csv")
    spend.to_csv(spend_path, index=False)
    reg_target = data_config["regression_target"]
    print(f"Regressor: {regressor_path} (run {reg_info.get('run') if reg_info else 'unknown'})")
    print(f"{len(spend)} purchases predicted to return -> {spend_path}   |   "
          f"predicted spend: median {spend[reg_target].median():,.2f}, mean {spend[reg_target].mean():,.2f}")

    # Spend intervals, in a separate file.
    interval_path = config["output"].get("interval_path", "models/regressor_interval.joblib")
    if not os.path.exists(interval_path) or spend.empty:
        return
    interval = joblib.load(interval_path)
    X, _ = prepare(df, config)
    returning = (predictions[target] == 1).to_numpy()     # same rows as spend_predictions.csv
    lower, upper = spend_interval(interval, X[returning], spend[reg_target])
    low_q, high_q = interval["quantiles"]
    intervals = spend[[id_col, reg_target]].assign(spend_lower=lower.round(2), spend_upper=upper.round(2))
    intervals_path = os.path.join(os.path.dirname(output_path) or ".", "spend_intervals.csv")
    intervals.to_csv(intervals_path, index=False)
    print(f"Spend intervals ({high_q - low_q:.0%}: quantiles {low_q:g}-{high_q:g}) -> {intervals_path}   |   "
          f"median width {np.median(upper - lower):,.2f} euros")


if __name__ == "__main__":
    main(*sys.argv[1:4])            # input, output, config (optional)