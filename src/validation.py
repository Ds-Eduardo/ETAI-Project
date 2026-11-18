"""
Validation schemes.

temporal_folds: forward-chaining (expanding-window) folds with an embargo, as decided in the
EDA notebook (Section 9.1). Each training label looks 90 days ahead, so training rows less than
`embargo_days` before a validation block are dropped from that fold's training set.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold


def temporal_folds(dates, n_splits: int = 5, embargo_days: int = 90):
    """
    Sorts the rows by date and cuts them into n_splits + 1 blocks of equal size. The oldest
    block is only used for training; each of the other blocks is the validation set of one
    fold. Training = every row dated more than `embargo_days` before the block's first date.

    Returns a list of (train_idx, val_idx) with positional indices, usable as `cv=` in sklearn
    and with X.iloc[...].
    """
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    if dates.isna().any():
        raise ValueError("temporal_folds: the date column has missing values")

    order = np.argsort(dates.to_numpy(), kind="stable")
    n = len(dates)
    val_size = n // (n_splits + 1)

    folds = []
    for k in range(n_splits):
        start = n - (n_splits - k) * val_size
        val_idx = order[start:start + val_size]
        val_start = dates.iloc[val_idx].min()
        train_idx = np.where(dates < val_start - pd.Timedelta(days=embargo_days))[0]
        folds.append((train_idx, val_idx))
    return folds


def describe_folds(dates, folds) -> pd.DataFrame:
    """One row per fold: sizes, date ranges and the gap in days between training and validation."""
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    rows = []
    for i, (tr, va) in enumerate(folds, start=1):
        rows.append({
            "fold": i,
            "train n": len(tr),
            "train from": dates.iloc[tr].min().date(),
            "train to": dates.iloc[tr].max().date(),
            "val n": len(va),
            "val from": dates.iloc[va].min().date(),
            "val to": dates.iloc[va].max().date(),
            "gap (days)": (dates.iloc[va].min() - dates.iloc[tr].max()).days,
        })
    return pd.DataFrame(rows).set_index("fold")


def build_cv(cv_config: dict, y, meta: pd.DataFrame, data_config: dict):
    """
    Returns the folds for the scheme in config.yaml's `cv` section:
    - temporal:   forward-chaining folds with an embargo (temporal_folds)
    - grouped:    GroupKFold by customer, so a customer is never in train and validation at once
    - stratified: StratifiedKFold, as in the course notebooks (mixes periods; for comparison only)
    """
    scheme = cv_config["scheme"]
    if scheme == "temporal":
        return temporal_folds(meta[data_config["date_column"]].reset_index(drop=True),
                              cv_config["n_splits"], cv_config["embargo_days"])
    if scheme == "grouped":
        return list(GroupKFold(n_splits=cv_config["n_splits"])
                    .split(meta, y, groups=meta[data_config["customer_column"]]))
    if scheme == "stratified":
        return StratifiedKFold(n_splits=cv_config["n_splits"], shuffle=True,
                               random_state=cv_config["random_state"])
    raise ValueError(f"Unknown cv scheme: {scheme}. Options: temporal, grouped, stratified")


