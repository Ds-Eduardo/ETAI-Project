"""
Choosing the decision threshold for F1 (the Kaggle metric) from out-of-fold probabilities.

The model is selected by ROC-AUC, which scores the ranking and ignores the threshold (course
notebook 07: "keep probabilities, the threshold stays a separate decision"). Kaggle scores F1, so
the threshold becomes part of what we submit. It is chosen on the out-of-fold probabilities
saved by main.py (results/oof_<run>.csv), never on the leaderboard.

Two safeguards, because the share of returning customers changes over time:
  - each temporal fold counts the same (mean of the per-fold F1), so no single period decides;
  - the middle of the plateau (every threshold within `tolerance` of the best) is taken, not the
    exact peak, which moves with noise.
walk_forward_check() measures what the rule is worth honestly: the threshold is chosen on the
earlier folds only and scored on the next one, as it will be on test.csv.
"""
import numpy as np
import pandas as pd

DEFAULT_GRID = np.round(np.arange(0.20, 0.71, 0.01), 2)


def f1_at(y_true, proba, threshold: float) -> float:
    """F1 of the positive class when predicting 1 for proba >= threshold."""
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def threshold_table(oof: pd.DataFrame, grid=DEFAULT_GRID) -> pd.DataFrame:
    """
    One row per threshold: F1 in each fold, their mean (`f1_mean_folds`, the one we choose on),
    F1 on all rows pooled, and the share of rows predicted 1.
    `oof` needs the columns fold, y_true and proba (as saved by main.py).
    """
    folds = sorted(oof["fold"].unique())
    rows = []
    for t in grid:
        row = {"threshold": float(t)}
        for k in folds:
            part = oof[oof["fold"] == k]
            row[f"f1_fold_{k}"] = f1_at(part["y_true"], part["proba"], t)
        row["f1_mean_folds"] = float(np.mean([row[f"f1_fold_{k}"] for k in folds]))
        row["f1_pooled"] = f1_at(oof["y_true"], oof["proba"], t)
        row["share_predicted_1"] = float((oof["proba"] >= t).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def plateau_threshold(table: pd.DataFrame, column: str = "f1_mean_folds", tolerance: float = 0.002) -> float:
    """
    The middle of the plateau: every threshold whose score is within `tolerance` of the best,
    then the median of them (rounded to the grid). More stable than the single best threshold.
    """
    best = table[column].max()
    near = table.loc[table[column] >= best - tolerance, "threshold"]
    middle = float(np.median(near))
    return float(table["threshold"].iloc[(table["threshold"] - middle).abs().argmin()])


def walk_forward_check(oof: pd.DataFrame, grid=DEFAULT_GRID, tolerance: float = 0.002) -> pd.DataFrame:
    """
    Honest value of the rule: for each fold k >= 2, choose the threshold on folds 1..k-1 only and
    score F1 on fold k, next to F1 at 0.5 on the same fold. Mirrors test.csv: the threshold is
    always chosen on the past.
    """
    folds = sorted(oof["fold"].unique())
    rows = []
    for k in folds[1:]:
        past = oof[oof["fold"] < k]
        chosen = plateau_threshold(threshold_table(past, grid), tolerance=tolerance)
        now = oof[oof["fold"] == k]
        f1_chosen, f1_half = f1_at(now["y_true"], now["proba"], chosen), f1_at(now["y_true"], now["proba"], 0.5)
        rows.append({"fold": int(k), "threshold_from_past": chosen, "f1_at_chosen": f1_chosen,
                     "f1_at_0.5": f1_half, "gain": f1_chosen - f1_half,
                     "positives_share": float(now["y_true"].mean())})
    return pd.DataFrame(rows)