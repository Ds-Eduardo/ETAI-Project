"""
Entry point: `python app.py --input purchase.json` or `python app.py key=value ...`
(`--template` prints an empty purchase, `--check-history` checks the rebuilt history).

one purchase (customer, date, current purchase) -> history filled in where blank
(returning customer: rolled forward from their last purchase in train.csv; new customer: a
typical first purchase) -> same cleaning and features as predict.py -> saved models
-> probability of returning within 90 days, decision, expected spend [+ interval]
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import yaml

from predict import check_versions, model_columns, prepare, spend_interval
from src.preprocessing import clean_dataset, drop_empty_rows

# History columns filled in by the app (the user can still give them).
HISTORY = ["prior_purchase_count", "customer_tenure_days", "prior_total_spend", "prior_mean_purchase_value",
           "prior_min_purchase_value", "prior_max_purchase_value", "prior_std_purchase_value",
           "days_since_previous_purchase", "prior_mean_gap_days", "prior_std_gap_days",
           "purchase_count_30d", "purchase_count_90d", "purchase_count_180d", "purchase_count_365d",
           "spend_30d", "spend_90d", "spend_180d", "spend_365d"]
WINDOWS = (30, 90, 180, 365)


def _parse_value(text: str):
    """Number if possible, NaN if empty, otherwise text."""
    if text.strip().lower() in ("", "nan", "none", "null"):
        return np.nan
    try:
        return float(text)
    except ValueError:
        return text


def read_json(path: str) -> dict:
    """Reads a JSON file in UTF-8 or UTF-16 (PowerShell writes UTF-16)."""
    with open(path, "rb") as f:
        raw = f.read()
    encoding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return json.loads(raw.decode(encoding))


def read_purchase(input_path, assignments: list, rename: dict) -> dict:
    """Purchase from the JSON file and/or key=value pairs (pairs win)."""
    purchase = {}
    if input_path:
        purchase.update({k: (np.nan if v is None else v) for k, v in read_json(input_path).items()})
    for item in assignments:
        if "=" not in item:
            raise SystemExit(f"Expected key=value, got '{item}'")
        key, value = item.split("=", 1)
        purchase[key.strip()] = _parse_value(value)
    return {rename.get(k, k): v for k, v in purchase.items()}


def training_history(config: dict) -> pd.DataFrame:
    """Cleaned training data (same cleaning as main.py)."""
    data_config = config["data"]
    train, _ = drop_empty_rows(pd.read_csv(data_config["train_path"]), data_config)
    train, _ = clean_dataset(train, config["cleaning"])
    return train


def first_purchase_history(train: pd.DataFrame) -> dict:
    """History of a first purchase: most frequent value of each column among first purchases."""
    first = train[train["prior_purchase_count"] == 0]
    history = {}
    for col in HISTORY:
        values = first[col]
        history[col] = values.mode().iloc[0] if values.notna().mean() >= 0.5 and values.notna().any() else np.nan
    history["prior_purchase_count"] = 0
    return history


def returning_history(past: pd.DataFrame, date: pd.Timestamp) -> dict:
    """History at `date`, rolled forward from the customer's last training purchase.
    The standard deviations can't be rebuilt, so they stay NaN (imputed by the pipeline)."""
    last = past.sort_values("purchase_date").iloc[-1]
    days = float((date - last["purchase_date"]).days)
    n = int(last["prior_purchase_count"]) + 1
    total = float(np.nansum([last["prior_total_spend"], last["total_payable"]]))
    tenure = float(np.nansum([last["customer_tenure_days"], 0])) + days
    history = {
        "prior_purchase_count": n,
        "customer_tenure_days": tenure,
        "prior_total_spend": round(total, 2),
        "prior_mean_purchase_value": total / n,
        "prior_min_purchase_value": float(np.nanmin([last["prior_min_purchase_value"], last["total_payable"]])),
        "prior_max_purchase_value": float(np.nanmax([last["prior_max_purchase_value"], last["total_payable"]])),
        "prior_std_purchase_value": np.nan,
        "days_since_previous_purchase": days,
        "prior_mean_gap_days": (tenure - days) / (n - 1) if n >= 2 else np.nan,
        "prior_std_gap_days": np.nan,
    }
    for w in WINDOWS:
        inside = past[past["purchase_date"] >= date - pd.Timedelta(days=w)]
        history[f"purchase_count_{w}d"] = min(len(inside), n)
        history[f"spend_{w}d"] = round(float(inside["total_payable"].sum()), 2)
    return history


def check_history(train: pd.DataFrame, data_config: dict, n_rows: int = 500, seed: int = 42) -> pd.DataFrame:
    """Compares the rebuilt history with the stored one on up to n_rows training purchases."""
    customer_col, date_col = data_config["customer_column"], data_config["date_column"]
    first_date = train.groupby(customer_col)[date_col].transform("min")
    candidates = train[train[date_col] > first_date]
    sample = candidates.sample(min(n_rows, len(candidates)), random_state=seed)
    rebuilt = []
    for _, row in sample.iterrows():
        past = train[(train[customer_col] == row[customer_col]) & (train[date_col] < row[date_col])]
        rebuilt.append(returning_history(past, row[date_col]))
    rebuilt = pd.DataFrame(rebuilt, index=sample.index)
    rows = []
    for col in HISTORY:
        both = rebuilt[col].notna() & sample[col].notna()
        diff = (rebuilt.loc[both, col].astype(float) - sample.loc[both, col].astype(float)).abs()
        rows.append({"column": col, "rows compared": int(both.sum()),
                     "share matching": float((diff <= 0.5).mean()) if both.any() else np.nan,
                     "median abs diff": float(diff.median()) if both.any() else np.nan})
    return pd.DataFrame(rows).set_index("column")


def build_row(purchase: dict, train: pd.DataFrame, data_config: dict):
    """One row with all training columns: user values, history where blank, NaN elsewhere.
    Returns (row, "returning" or "new", the customer's earlier purchases)."""
    customer_col, date_col = data_config["customer_column"], data_config["date_column"]
    if customer_col not in purchase or date_col not in purchase:
        raise SystemExit(f"The purchase needs at least {customer_col} and {date_col}.")
    date = pd.to_datetime(purchase[date_col])
    customer = purchase[customer_col]
    customer = int(customer) if isinstance(customer, float) and float(customer).is_integer() else customer

    same = train[customer_col].astype(str) == str(customer)
    past = train[same & (train[date_col] < date)]
    if len(past):
        kind, history = "returning", returning_history(past, date)
    else:
        kind, history = "new", first_purchase_history(train)

    targets = {data_config["classification_target"], data_config["regression_target"]}
    row = {c: np.nan for c in train.columns if c not in targets}
    row.update({k: v for k, v in history.items()})
    row.update({k: v for k, v in purchase.items() if not (isinstance(v, float) and np.isnan(v))})
    row[customer_col], row[date_col] = customer, date.strftime("%Y-%m-%d")
    if pd.isna(row.get(data_config["id_column"], np.nan)):
        row[data_config["id_column"]] = "new"
    df = pd.DataFrame([row])
    # Keep text columns as text, even when the user left them blank.
    for col in train.columns:
        text = not (pd.api.types.is_numeric_dtype(train[col]) or pd.api.types.is_datetime64_any_dtype(train[col]))
        if text and col in df.columns:
            df[col] = df[col].astype(object)
    return df, kind, past


def main(argv=None):
    parser = argparse.ArgumentParser(description="Predict one new purchase: will the customer return within "
                                                 "90 days, and how much will they spend?")
    parser.add_argument("assignments", nargs="*", help="key=value pairs, e.g. customer_id=1234 total_payable=850")
    parser.add_argument("--input", help="a JSON file with the purchase (key=value pairs override it)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--template", action="store_true", help="print an empty purchase as JSON and stop")
    parser.add_argument("--check-history", action="store_true",
                        help="compare the rebuilt history with the stored one on training purchases and stop")
    args = parser.parse_args(argv)

    with open(args.config) as f:
        config = yaml.safe_load(f)
    data_config = config["data"]
    train = training_history(config)

    if args.template:
        targets = {data_config["classification_target"], data_config["regression_target"]}
        fields = [c for c in train.columns if c not in targets | set(HISTORY) | {data_config["id_column"]}]
        print(json.dumps({c: None for c in fields}, indent=2))
        return

    if args.check_history:
        print("History rebuilt from earlier training purchases vs the stored history (500 training purchases):")
        print(check_history(train, data_config).to_string(float_format=lambda v: f"{v:.3f}"))
        print("Columns that rarely match are rebuilt only approximately: some purchases are not in train.csv "
              "(before 2015-07, or blank rows), and the standard deviations are left to the imputer.")
        return

    purchase = read_purchase(args.input, args.assignments, config["cleaning"].get("rename", {}))
    row, kind, past = build_row(purchase, train, data_config)

    classifier_path = config["output"]["classifier_path"]
    check_versions(classifier_path)
    classifier = joblib.load(classifier_path)          # our own model files only
    X, _ = prepare(row, config)                          # same as predict.py
    probability = float(classifier.predict_proba(model_columns(classifier, X))[:, 1][0])
    threshold = float(config["classification"].get("threshold", 0.5))
    returns = probability >= threshold

    spend = None
    regressor_path = config["output"].get("regressor_path", "models/regressor.joblib")
    if os.path.exists(regressor_path):
        check_versions(regressor_path)
        regressor = joblib.load(regressor_path)
        spend = max(float(regressor.predict(model_columns(regressor, X))[0]), 0.0)
    interval = None
    interval_path = config["output"].get("interval_path", "models/regressor_interval.joblib")
    if spend is not None and os.path.exists(interval_path):
        interval_models = joblib.load(interval_path)
        lower, upper = spend_interval(interval_models, X, [spend])
        low_q, high_q = interval_models["quantiles"]
        interval = (f"{high_q - low_q:.0%} interval for the spend if they return: "
                    f"{lower[0]:,.2f} to {upper[0]:,.2f} euros (quantiles {low_q:g}-{high_q:g})")

    customer = row[data_config["customer_column"]].iloc[0]
    date = row[data_config["date_column"]].iloc[0]
    history = (f"returning customer: history rolled forward from their last purchase in the training data "
               f"({past[data_config['date_column']].max().date()}; {len(past)} of their purchases are there)"
               if kind == "returning" else "new customer: no purchase in the training data before this date "
                                           "(history of a first purchase)")
    print(f"\nCustomer {customer} · purchase on {date}")
    print(f"  {history}")
    print(f"  past purchases: {int(row['prior_purchase_count'].iloc[0])}   |   "
          f"days since the previous one: {row['days_since_previous_purchase'].iloc[0]}")
    print(f"\nProbability of buying again within 90 days: {probability:.1%}")
    print(f"Decision (threshold {threshold}): {'WILL RETURN' if returns else 'will not return'}")
    if spend is None:
        print(f"Expected spend: no regressor at {regressor_path} (run `python main.py --task regression`).")
    elif returns:
        print(f"Expected spend in the next 90 days: {spend:,.2f} euros")
    else:
        print("Expected spend in the next 90 days: 0 (not predicted to return; "
              f"if they do return, the model expects {spend:,.2f} euros)")
    if interval:
        print(f"  {interval}")
    if spend is not None:
        print(f"Expected value (probability x spend if they return): {probability * spend:,.2f} euros")


if __name__ == "__main__":
    main(sys.argv[1:])