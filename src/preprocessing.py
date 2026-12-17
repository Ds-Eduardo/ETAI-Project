"""
Preprocessing.

Rule-based cleaning, row-wise feature engineering and the learned preprocessor. Every rule uses only the row itself, so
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
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, RobustScaler,
                                   StandardScaler, TargetEncoder)
from sklearn.model_selection import KFold

def _more_than_2_decimals(s: pd.Series) -> pd.Series:

    """
    True where a money amount has more than 2 decimals.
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

    v = pd.DataFrame(index=df.index)
    v["payable"] = (df["total_payable"] - (df["total_net"] + df["total_tax"])).abs() > tol
    v["net"] = (df["total_net"] - (df["total_gross"] - df["discount_line"] - df["discount_global"])).abs() > tol
    v["neg_money"] = (df[money] < 0).any(axis=1)
    v["lines_invoices"] = df["n_lines"] < df["n_invoices"]

    # Windows that could be fit inside the 365d window
    v["counts_nested"] = (df[counts].diff(axis=1).iloc[:, 1:] < 0).any(axis=1)
    v["spend_nested"] = (df[spends].diff(axis=1).iloc[:, 1:] < -tol).any(axis=1)
    v["count365"] = df["purchase_count_365d"] > n

    days = df["days_since_previous_purchase"]
    v["days_neg"] = days < 0
    v["days_tenure"] = days > df["customer_tenure_days"]
    v["gap_neg"] = df["prior_mean_gap_days"] < 0
    gap_err = (df["prior_mean_gap_days"] * (n - 1) - (df["customer_tenure_days"] - days)).abs()
    v["gap_identity"] = (gap_err > 0.5) & (n >= 2)

    rec = pd.Series(False, index=df.index)
    for w in [30, 90, 180, 365]:
        c = df[f"purchase_count_{w}d"]
        rec = rec | ((days <= w) & (c == 0)) | ((days > w) & (c > 0))
    v["recency"] = rec

    #Median and max in history
    v["mean"] = (df["prior_mean_purchase_value"] - true_mean).abs() > cleaning_config["mean_tolerance"]
    v["max_total"] = df["prior_max_purchase_value"] > df["prior_total_spend"] + tol
    v["max_mean"] = df["prior_max_purchase_value"] < true_mean - tol
    v["max_dec"] = _more_than_2_decimals(df["prior_max_purchase_value"])
    v["min_max"] = df["prior_min_purchase_value"] > df["prior_max_purchase_value"] + tol

    s = df["spend_365d"]
    v["s365_neg"] = s < 0
    v["s365_sentinel"] = s >= sentinel
    v["s365_total"] = s > df["prior_total_spend"] + tol
    v["s365_180"] = s < df["spend_180d"] - tol
    v["s365_dec"] = _more_than_2_decimals(s)
    return v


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
    """Recompute prior mean as total / count. Fixes the bad and missing values, NaN if no previous purchases."""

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

    # Order matters: clean first, then recompute
    _repair_recency_and_gap(d, log)
    _repair_prior_mean(d, cleaning_config, log)
    _repair_prior_max(d, cleaning_config, log)
    _repair_spend_365d(d, cleaning_config, log)

    for col in cleaning_config.get("categorical_columns", []):
        if col in d.columns:
            filled = d[col].notna()                         # works even if the column is all NaN
            d.loc[filled, col] = d.loc[filled, col].astype(str).str.strip()
    for col in cleaning_config.get("integer_columns", []):
        if col in d.columns and d[col].notna().all():     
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



## Feature engineering (row by row, groups turned on/off in config.yaml)


RATE_FEATURES = ["purchases_per_year", "pace_90_vs_365", "spend_share_90_365", "margin",
                 "overdue_ratio", "current_vs_usual"]
FLAG_FEATURES = ["is_first_purchase", "cost_is_zero"]
HISTORY_FEATURES = ["prior_return_rate"]

def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """numerator / denominator, NaN where the denominator is 0 or missing."""
    return numerator / denominator.where(denominator > 0)

def prior_return_rate(df: pd.DataFrame, history: pd.DataFrame, customer_key: str = "customer_id",
                      date_column: str = "purchase_date", target: str = "repeat_purchase_90d") -> pd.Series:
     """    For each purchase of `df`: the share of the customer's EARLIER purchases in `history` (the    
     training data) after which they bought again within 90 days, i.e. the mean of their earlier    
     labels. Only purchases dated strictly before the current one count. Every such label is    
     already known on the current date: either its 90-day window has closed, or the current    
     purchase itself falls inside it (and then the label is 1). So no future information is used,    
     in cross-validation or on test.csv. NaN when the customer has no earlier purchase in `history`    
     (the pipeline's imputer fills it and its missing-value indicator flags it).    
     """
     past = history[[customer_key, date_column, target]].dropna(subset=[target])    
     past = past.assign(**{date_column: pd.to_datetime(past[date_column])})    
     rows = pd.DataFrame({customer_key: df[customer_key].values,                         
                          date_column: pd.to_datetime(df[date_column]).values, "_row": np.arange(len(df))})    
     pairs = rows.merge(past, on=customer_key, how="inner", suffixes=("", "_past"))    
     pairs = pairs[pairs[f"{date_column}_past"] < pairs[date_column]]    
     rate = pairs.groupby("_row")[target].mean()    
     return pd.Series(rate.reindex(np.arange(len(df))).to_numpy(dtype=float), index=df.index)

def add_features(df: pd.DataFrame, features_config: dict, customers: pd.DataFrame = None,                 
                 customer_key: str = "customer_id", history: pd.DataFrame = None,                 
                 date_column: str = "purchase_date", target: str = "repeat_purchase_90d") -> pd.DataFrame:
    """
    Add the engineered features (rates, flags, customer info, return history) that are on in the config.
    Rates instead of totals because totals grow with time and test is later (EDA 9.3).
    """
    cfg = features_config or {}
    d = df.copy()
    if cfg.get("rates"):
        d["purchases_per_year"] = _ratio(d["prior_purchase_count"], d["customer_tenure_days"] / 365.25)
        d["pace_90_vs_365"] = _ratio(d["purchase_count_90d"], d["purchase_count_365d"] / 4)
        d["spend_share_90_365"] = _ratio(d["spend_90d"], d["spend_365d"])
        d["margin"] = _ratio(d["total_net"] - d["cost"], d["total_net"])
        d["overdue_ratio"] = _ratio(d["days_since_previous_purchase"], d["prior_mean_gap_days"])
        d["current_vs_usual"] = _ratio(d["total_payable"], d["prior_mean_purchase_value"])
    if cfg.get("flags"):
        d["is_first_purchase"] = (d["prior_purchase_count"] == 0).astype(int)
        d["cost_is_zero"] = (d["cost"] == 0).astype(int)
    if cfg.get("customers"):
        if customers is None:
            raise ValueError("features.customers is on: pass the clientes.csv table as `customers`")
        columns = list(cfg.get("customer_columns", []))
        extra = ["island"] if cfg.get("island_missing") else []
        table = customers[[customer_key] + columns + extra].drop_duplicates(customer_key).set_index(customer_key)
        d = d.join(table, on=customer_key)                   
        if cfg.get("island_missing"):
            d["island_missing"] = d.pop("island").isna().astype(int)
        if cfg.get("return_history"):        
            d["prior_return_rate"] = prior_return_rate(d, df if history is None else history,
                                                       customer_key, date_column, target)    
    return d


def engineered_columns(features_config: dict):
    """(numeric, categorical) columns that add_features creates with this configuration."""
    cfg = features_config or {}
    numeric = (RATE_FEATURES if cfg.get("rates") else []) + (FLAG_FEATURES if cfg.get("flags") else [])
    numeric += HISTORY_FEATURES if cfg.get("return_history") else []
    categorical = []
    if cfg.get("customers"):
        categorical += list(cfg.get("customer_columns", []))
        numeric += ["island_missing"] if cfg.get("island_missing") else []
    return numeric, categorical


def with_engineered_columns(preprocessing_config: dict, features_config: dict) -> dict:

    """Add the engineered columns to the column lists (otherwise the ColumnTransformer drops them)."""


    numeric, categorical = engineered_columns(features_config)
    cfg = dict(preprocessing_config)
    cfg["numeric_columns"] = list(cfg["numeric_columns"]) + [c for c in numeric if c not in cfg["numeric_columns"]]
    cfg["categorical_columns"] = (list(cfg.get("categorical_columns", []))
                                  + [c for c in categorical if c not in cfg.get("categorical_columns", [])])
    return cfg


def describe_features(features_config: dict) -> str:
    """Short label of the feature groups that are on, for the scoreboard."""
    cfg = features_config or {}
    groups = [g for g in ("rates", "flags", "customers") if cfg.get(g)]
    if cfg.get("customers") and cfg.get("island_missing"):
        groups.append("island_missing")
    if cfg.get("return_history"):
        groups.append("return_history")
    return "+".join(groups) if groups else "base"



# Preprocessing inside the pipeline (fit on the train fold only)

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
        return TargetEncoder(cv=KFold(5, shuffle=True, random_state=random_state))
    raise ValueError(f"Unknown encoder: {name}. Options: onehot, target")


def build_preprocessor(preprocessing_config: dict) -> ColumnTransformer:


    """Numeric: optional log1p, median imputation with indicators, scaling.
    Categorical: 'missing' as a level, then onehot or target encoding.
    Everything is fit on the train fold only."""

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


class AnomalyScore(TransformerMixin, BaseEstimator):
    """
    Appends one column, `anomaly_score`, to the preprocessed features: how unusual each row is
    compared with the training rows (higher = more unusual). `method` is "isolation_forest"
    (the score is the theory's s(x), about 0.5 for ordinary rows and close to 1 for anomalies)
    or "lof" (the Local Outlier Factor, about 1 for ordinary rows; `n_neighbors` should be
    larger than the largest group of identical rows). The detector is fitted on the training
    rows only and then scores any rows, so it runs unchanged in CV and on data to predict.
    """

    def __init__(self, method: str = "isolation_forest", n_neighbors: int = 20, random_state=None):
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(random_state=self.random_state)
        elif self.method == "lof":
            self.detector_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        else:
            raise ValueError(f"Unknown anomaly method: {self.method}. Options: isolation_forest, lof")
        self.detector_.fit(X)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fit_transform(self, X, y=None):
        """Fits on X and scores it. LOF scores its own training rows without counting each row as its own neighbour."""
        self.fit(X)
        if self.method == "lof":
            return np.column_stack([X, -self.detector_.negative_outlier_factor_])
        return self.transform(X)

    def transform(self, X):
        return np.column_stack([X, -self.detector_.score_samples(X)])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(input_features, dtype=object), "anomaly_score")
