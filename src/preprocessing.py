"""
Preprocessing.

For now this file holds the rule-based cleaning only. Every rule uses only the row itself, so
`clean_dataset` runs unchanged on train.csv, on test.csv and on a single new purchase in the
client interface; nothing is learned from the data. The rules come from the EDA notebook
(notebooks/01_data_exploration_cleaning.ipynb, Sections 3-5) and were tested in
notebooks/02_cleaning.ipynb.

The learned preprocessing (imputation, rare-level grouping, encoding, scaling) will be added
here once the validation scheme and the models are fixed; it lives inside the model Pipeline.

Column names: every rule uses the snake_case names produced by `cleaning.rename` in config.yaml.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, RobustScaler,
                                   StandardScaler, TargetEncoder)


def _more_than_2_decimals(s: pd.Series) -> pd.Series:
    """
    True where a money amount has more than 2 decimals. The ERP stores money to the cent, so
    extra decimals are the fingerprint of a manipulated (multiplied) value.
    """
    return s.notna() & ((s * 100 - np.round(s * 100)).abs() > 1e-3)


def _true_prior_mean(df: pd.DataFrame) -> pd.Series:
    """prior_total_spend / prior_purchase_count; NaN for a first purchase (no history)."""
    n = df["prior_purchase_count"]
    return df["prior_total_spend"] / n.where(n > 0)


def rule_violations(df: pd.DataFrame, cleaning_config: dict) -> pd.DataFrame:
    """
    One boolean column per business rule (True = the row breaks it). Missing values never break
    a rule. Used to diagnose the raw data and to check that the cleaned data breaks none.
    """
    tol = cleaning_config["money_tolerance"]
    sentinel = cleaning_config["sentinel_threshold"]
    n = df["prior_purchase_count"]
    true_mean = _true_prior_mean(df)
    money = ["total_payable", "total_gross", "total_net", "total_tax", "total_shipping",
             "discount_global", "discount_line", "cost"]
    counts = ["purchase_count_30d", "purchase_count_90d", "purchase_count_180d", "purchase_count_365d"]
    spends = ["spend_30d", "spend_90d", "spend_180d"]
    v = {}
    # current purchase: accounting identities
    v["payable != net + tax"] = (df["total_payable"] - (df["total_net"] + df["total_tax"])).abs() > tol
    v["net != gross - discounts"] = (df["total_net"] - (df["total_gross"] - df["discount_line"]
                                                        - df["discount_global"])).abs() > tol
    v["negative current money"] = (df[money] < 0).any(axis=1)
    v["n_lines < n_invoices"] = df["n_lines"] < df["n_invoices"]
    # rolling windows must be nested
    v["rolling counts not nested"] = (df[counts].diff(axis=1).iloc[:, 1:] < 0).any(axis=1)
    v["rolling spend not nested (30-180d)"] = (df[spends].diff(axis=1).iloc[:, 1:] < -tol).any(axis=1)
    v["count_365d > prior count"] = df["purchase_count_365d"] > n
    # recency, tenure and gaps
    v["days_since < 0"] = df["days_since_previous_purchase"] < 0
    v["days_since > tenure"] = df["days_since_previous_purchase"] > df["customer_tenure_days"]
    v["mean_gap < 0"] = df["prior_mean_gap_days"] < 0
    gap_identity = (df["prior_mean_gap_days"] * (n - 1)
                    - (df["customer_tenure_days"] - df["days_since_previous_purchase"])).abs() > 0.5
    v["gap/recency/tenure identity"] = gap_identity & (n >= 2)
    v["recency vs rolling counts"] = pd.concat(
        [((df["days_since_previous_purchase"] <= w) & (df[f"purchase_count_{w}d"] == 0))
         | ((df["days_since_previous_purchase"] > w) & (df[f"purchase_count_{w}d"] > 0))
         for w in (30, 90, 180, 365)], axis=1).any(axis=1)
    # historical value
    v["prior_mean != total / count"] = ((df["prior_mean_purchase_value"] - true_mean).abs()
                                        > cleaning_config["mean_tolerance"])
    v["prior_max > prior_total"] = df["prior_max_purchase_value"] > df["prior_total_spend"] + tol
    v["prior_max < prior_mean"] = df["prior_max_purchase_value"] < true_mean - tol
    v["prior_max > 2 decimals"] = _more_than_2_decimals(df["prior_max_purchase_value"])
    v["prior_min > prior_max"] = df["prior_min_purchase_value"] > df["prior_max_purchase_value"] + tol
    # spend_365d
    v["spend_365d < 0"] = df["spend_365d"] < 0
    v["spend_365d sentinel"] = df["spend_365d"] >= sentinel
    v["spend_365d > prior_total"] = df["spend_365d"] > df["prior_total_spend"] + tol
    v["spend_365d < spend_180d"] = df["spend_365d"] < df["spend_180d"] - tol
    v["spend_365d > 2 decimals"] = _more_than_2_decimals(df["spend_365d"])
    return pd.DataFrame(v)


def _repair_recency_and_gap(d: pd.DataFrame, log: dict) -> None:
    """
    The constant -4 in days_since_previous_purchase / prior_mean_gap_days becomes NaN, then both
    are recovered, also where they were blank, from the identity
        prior_mean_gap_days * (n - 1) = customer_tenure_days - days_since_previous_purchase
    (n = prior_purchase_count; with a single prior purchase, days_since = tenure).
    """
    n, tenure = d["prior_purchase_count"], d["customer_tenure_days"]
    days, gap = "days_since_previous_purchase", "prior_mean_gap_days"
    for col in (days, gap):
        bad = d[col] < 0
        log[f"{col}: invalidated"] = int(bad.sum())
        d.loc[bad, col] = np.nan
    missing_before = {col: int(d[col].isna().sum()) for col in (days, gap)}

    r = d[days].isna() & (n == 1)
    d.loc[r, days] = tenure[r]
    r = d[days].isna() & (n >= 2) & d[gap].notna()
    d.loc[r, days] = tenure[r] - d.loc[r, gap] * (n[r] - 1)
    r = d[gap].isna() & (n >= 2) & d[days].notna()
    d.loc[r, gap] = (tenure[r] - d.loc[r, days]) / (n[r] - 1)
    for col in (days, gap):
        log[f"{col}: recovered"] = missing_before[col] - int(d[col].isna().sum())


def _repair_prior_mean(d: pd.DataFrame, cleaning_config: dict, log: dict) -> None:
    """
    prior_mean_purchase_value is always recomputed as prior_total_spend / prior_purchase_count:
    the identity reproduces every valid value, and fixes the sentinel, sign-flipped, inflated
    and blank values at once (NaN for a first purchase, where it is undefined).
    """
    true_mean = _true_prior_mean(d)
    before = d["prior_mean_purchase_value"]
    changed = ((before - true_mean).abs() > cleaning_config["mean_tolerance"]) | (before.isna() & true_mean.notna())
    log["prior_mean_purchase_value: recomputed"] = int(changed.sum())
    d["prior_mean_purchase_value"] = true_mean


def _repair_prior_max(d: pd.DataFrame, cleaning_config: dict, log: dict) -> None:
    """
    prior_max_purchase_value is invalid when it exceeds the total ever spent, is below the mean
    or has more than 2 decimals: it becomes NaN, and is recovered when it is determined
    (1 prior purchase: max = min; 2 prior purchases: max = total - min).
    """
    tol = cleaning_config["money_tolerance"]
    col, n = "prior_max_purchase_value", d["prior_purchase_count"]
    bad = ((d[col] > d["prior_total_spend"] + tol) | (d[col] < _true_prior_mean(d) - tol)
           | _more_than_2_decimals(d[col]))
    log[f"{col}: invalidated"] = int(bad.sum())
    d.loc[bad, col] = np.nan

    one = d[col].isna() & (n == 1) & d["prior_min_purchase_value"].notna()
    d.loc[one, col] = d.loc[one, "prior_min_purchase_value"]
    two = d[col].isna() & (n == 2) & d["prior_min_purchase_value"].notna()
    d.loc[two, col] = d.loc[two, "prior_total_spend"] - d.loc[two, "prior_min_purchase_value"]
    log[f"{col}: recovered"] = int(one.sum() + two.sum())


def _repair_spend_365d(d: pd.DataFrame, cleaning_config: dict, log: dict) -> None:
    """
    spend_365d: a negative value whose absolute value is valid is a sign flip and is reversed;
    any other invalid value (negative, sentinel, above prior_total_spend, below spend_180d,
    more than 2 decimals) becomes NaN. Missing values are then recovered when the counts
    determine them (no purchase in 365d: 0; whole history in 365d: prior_total_spend; same
    count as 180d: spend_180d).
    """
    tol, sentinel = cleaning_config["money_tolerance"], cleaning_config["sentinel_threshold"]
    col, n = "spend_365d", d["prior_purchase_count"]
    s = d[col]
    flip = ((s < 0) & (s.abs() >= d["spend_180d"] - tol) & (s.abs() <= d["prior_total_spend"] + tol)
            & ~_more_than_2_decimals(s.abs()))
    log[f"{col}: sign reversed"] = int(flip.sum())
    d.loc[flip, col] = s[flip].abs()

    s = d[col]
    bad = ((s < 0) | (s >= sentinel) | (s > d["prior_total_spend"] + tol)
           | (s < d["spend_180d"] - tol) | _more_than_2_decimals(s))
    log[f"{col}: invalidated"] = int(bad.sum())
    d.loc[bad, col] = np.nan

    missing_before = int(d[col].isna().sum())
    r = d[col].isna() & (d["purchase_count_365d"] == 0)
    d.loc[r, col] = 0.0
    r = d[col].isna() & (d["purchase_count_365d"] == n) & (n > 0)
    d.loc[r, col] = d.loc[r, "prior_total_spend"]
    r = d[col].isna() & (d["purchase_count_365d"] == d["purchase_count_180d"])
    d.loc[r, col] = d.loc[r, "spend_180d"]
    log[f"{col}: recovered"] = missing_before - int(d[col].isna().sum())


def clean_dataset(df: pd.DataFrame, cleaning_config: dict):
    """
    Applies every cleaning rule from config.yaml's `cleaning` section and the EDA notebook:
    snake_case names, a parsed purchase_date, impossible values repaired through exact
    identities or set to NaN, stripped category labels and integer counts.

    Row-preserving and row-wise (no statistic from other rows), so it runs unchanged on train,
    test and a single new purchase. Returns (clean_df, log): log counts what each rule changed.
    """
    d = df.rename(columns=cleaning_config.get("rename", {})).copy()
    log = {"rows": len(d)}
    d["purchase_date"] = pd.to_datetime(d["purchase_date"], errors="coerce")

    # Order matters: invalid values are removed before the identities that use them are applied.
    _repair_recency_and_gap(d, log)
    _repair_prior_mean(d, cleaning_config, log)
    _repair_prior_max(d, cleaning_config, log)
    _repair_spend_365d(d, cleaning_config, log)

    for col in cleaning_config.get("categorical_columns", []):
        if col in d.columns:
            filled = d[col].notna()                         # works even if the column is all NaN
            d.loc[filled, col] = d.loc[filled, col].astype(str).str.strip()
    for col in cleaning_config.get("integer_columns", []):
        if col in d.columns and d[col].notna().all():      # a new purchase may lack a count
            d[col] = d[col].astype("int64")
    return d, pd.Series(log)


def drop_empty_rows(df: pd.DataFrame, data_config: dict):
    """
    Training data only: drops rows where every predictor is missing (only the identifiers and
    the targets are filled). Nothing can be learned from them. Never call it on data to predict:
    every row of test.csv needs a prediction. Returns (df, number of rows dropped).
    """
    keep = {data_config["id_column"], data_config["customer_column"],
            data_config["classification_target"], data_config["regression_target"]}
    predictors = [c for c in df.columns if c not in keep]
    empty = df[predictors].isna().all(axis=1)
    return df.loc[~empty].reset_index(drop=True), int(empty.sum())


def split_features_target(df: pd.DataFrame, data_config: dict, task: str):
    """
    Returns (X, y, meta) for `task` ("classification" or "regression").

    - X: every column except the targets and `non_feature_columns` (identifiers, the date and
      document_series). Both targets are always excluded, so spend_next_90d can never become a
      classification feature.
    - y: the task's target; None on label-free data (test.csv, a new purchase).
    - meta: identifiers and date, row-aligned with X (time-based splits, submission IDs).

    For regression on labelled data, only customers who returned and have an observed spend are
    kept: the 196 returning customers with a blank spend are not imputed (EDA 6.2).
    """
    cls_target, reg_target = data_config["classification_target"], data_config["regression_target"]
    if task not in ("classification", "regression"):
        raise ValueError(f"Unknown task: {task}. Options: classification, regression")
    if task == "regression" and reg_target in df.columns:
        df = df[(df[cls_target] == 1) & df[reg_target].notna()]

    target = cls_target if task == "classification" else reg_target
    y = df[target] if target in df.columns else None
    meta_cols = [data_config["id_column"], data_config["customer_column"], data_config["date_column"]]
    meta = df[[c for c in meta_cols if c in df.columns]].copy()
    never = set(data_config.get("non_feature_columns", [])) | {cls_target, reg_target}
    X = df[[c for c in df.columns if c not in never]]
    return X, y, meta



# ---------------------------------------------------------------------------------------------
# Learned preprocessing (fitted inside the model Pipeline, so only on each training fold)
# Decisions from the EDA notebook, Section 11.1 (rows 3, 4, 9 and Section 7.1).
# ---------------------------------------------------------------------------------------------
_SCALERS = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "none": lambda: "passthrough",
}


def _encoder(name: str, min_frequency, random_state: int):
    """
    onehot: rare levels (< min_frequency) are grouped into one "infrequent" column, and levels
            never seen in training (new zones, new transport methods) go to that same column.
    target: each level becomes its (cross-fitted) repeat rate; unseen levels get the global rate.
    """
    if name == "onehot":
        return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                             sparse_output=False)
    if name == "target":
        return TargetEncoder(random_state=random_state)
    raise ValueError(f"Unknown encoder: {name}. Options: onehot, target")


def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:
    """
    Numeric columns:     [log1p for the heavy-tailed ones] -> median imputation + missing
                         indicators -> scaling.
    Categorical columns: "missing" as its own level -> one-hot with rare-level grouping, or
                         target encoding. Both handle levels that only appear in test.
    Every statistic (medians, scales, frequent levels, level rates) is learned in fit(), so on the
    training part of each fold only.
    """
    cfg = preprocessing_config
    numeric = cfg["numeric_columns"]
    log_cols = [c for c in cfg.get("log_columns", []) if c in numeric] if cfg.get("log_transform", False) else []
    plain_cols = [c for c in numeric if c not in log_cols]
    scaler = cfg.get("scaler", "standard")

    def numeric_pipe(log: bool) -> Pipeline:
        steps = [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))] if log else []
        steps += [("impute", SimpleImputer(strategy="median", add_indicator=True)),
                  ("scale", _SCALERS[scaler]())]
        return Pipeline(steps)

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", _encoder(cfg.get("encoder", "onehot"), cfg.get("min_frequency", 0.01),
                            cfg.get("random_state", 42))),
    ])

    transformers = []
    if plain_cols:
        transformers.append(("num", numeric_pipe(log=False), plain_cols))
    if log_cols:
        transformers.append(("num_log", numeric_pipe(log=True), log_cols))
    if cfg.get("categorical_columns"):
        transformers.append(("cat", categorical, cfg["categorical_columns"]))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)