"""
Evaluation of a pipeline on the validation folds (built in src/validation.py).

Temporal folds: they are a list of (train, val)index pairs, and the oldest block is never validated, 
so its rows have no out-of-fold prediction.
Classification and regression share them: a classifier's out-of-fold value is the probability
of the positive class, a regressor's is the predicted spend (in euros).

Regression metrics are scikit-learn scorers, where higher is always better, so the error
metrics are negative (`neg_mean_absolute_error` = -MAE). The reports print them as positive
errors (MAE, RMSE) via `readable`.
"""


import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (classification_report, confusion_matrix, fbeta_score, get_scorer, make_scorer,
                             mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error)
from sklearn.model_selection import cross_validate


def build_scorers(metrics: list) -> dict:
    """
    {name: scorer} for scikit-learn metric names (`accuracy`, `roc_auc`, `r2`,
    `neg_mean_absolute_error`, ...), plus `fbeta_<beta>` (e.g. `fbeta_2`: recall weighted twice
    as much as precision).
    """
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers


def readable(name: str, value: float):
    """A metric as people read it: `neg_mean_absolute_error` -2.3 -> ("mean_absolute_error", 2.3)."""
    return (name[4:], -value) if name.startswith("neg_") else (name, value)


def predict_scores(model, X) -> np.ndarray:
    """Probability of the positive class for a classifier, the prediction for a regressor."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return np.asarray(model.predict(X), dtype=float)


def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, selection_metric: str, n_jobs: int = 1):
    """
    Fits a fresh copy of `pipeline` (preprocessing included) on each fold's training part and
    scores it on that fold's validation part, on every metric in `scorers`.

    Returns (fold_scores, oof):
      - fold_scores: one row per fold with the validation score of every metric, plus the
        train score and train-validation gap of `selection_metric`;
      - oof: out-of-fold probability of the positive class (classification) or prediction
        (regression), from the fold model that did not train on that row. Rows that are never
        validated (the oldest block of the temporal folds) stay NaN.
    """
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scorers, return_train_score=True,
                            return_estimator=True, return_indices=True, n_jobs=n_jobs)
    n_folds = len(scores["fit_time"])
    fold_scores = pd.DataFrame({"fold": range(1, n_folds + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    oof = np.full(len(X), np.nan)
    for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        oof[val_idx] = predict_scores(model, X.iloc[val_idx])
    return fold_scores, oof


def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    lines = [
        f"{title} ({len(fold_scores)} folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    return "\n".join(lines)


def oof_classification_report(y_true, oof_proba, threshold: float = 0.5) -> str:
    """
    Confusion matrix and classification report of the out-of-fold predictions, as text.
    """
    validated = ~np.isnan(oof_proba)
    y_true = np.asarray(y_true)[validated]
    y_pred = (oof_proba[validated] >= threshold).astype(int)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred), index=["true 0", "true 1"],
                      columns=["predicted 0", "predicted 1"])
    return (f"Out-of-fold predictions, {validated.sum()} validated rows (threshold {threshold}):\n\n"
            f"{cm.to_string()}\n\n{classification_report(y_true, y_pred, zero_division=0)}")


def oof_regression_report(y_true, oof_pred) -> str:
    """
    Errors of the out-of-fold predictions in euros, as text: RMSE, MAE, median absolute error
    and R² over every validated row, then the MAE by quartile of the true spend (where the
    errors are: small or big spenders). 
    """
    validated = ~np.isnan(oof_pred)
    y, pred = np.asarray(y_true, dtype=float)[validated], oof_pred[validated]
    quartile = pd.qcut(y, 4, labels=["Q1 (smallest)", "Q2", "Q3", "Q4 (largest)"])
    by_quartile = (pd.DataFrame({"quartile": quartile, "true": y, "error": np.abs(y - pred)})
                   .groupby("quartile", observed=True)
                   .agg(rows=("true", "size"), true_median=("true", "median"), MAE=("error", "mean")))
    return (f"Out-of-fold predictions, {validated.sum()} validated rows (euros):\n"
            f"  RMSE {root_mean_squared_error(y, pred):,.1f}   MAE {mean_absolute_error(y, pred):,.1f}   "
            f"median absolute error {median_absolute_error(y, pred):,.1f}   R² {r2_score(y, pred):.3f}\n"
            f"  true spend: median {np.median(y):,.1f}, mean {y.mean():,.1f}   |   "
            f"predicted: median {np.median(pred):,.1f}, mean {pred.mean():,.1f}\n\n"
            f"MAE by quartile of the true spend:\n{by_quartile.to_string(float_format=lambda v: f'{v:,.1f}')}\n")




def conformal_margin(y_true, lower, upper, nominal: float) -> float:
    """
    Conformalized quantile regression (Romano, Patterson & Candès, 2019): how much the interval
    must be widened (or narrowed, if negative) so that it holds the real spend in `nominal` of
    the rows given. Computed on log(1 + spend), so the correction is proportional: big spends get
    a wider margin in euros. Score of each row = how far the real spend falls outside its
    interval (negative when inside); the margin is the `nominal` quantile of the scores.
    Only rows with a value in `lower` count.
    """
    rows = ~np.isnan(lower)
    y = np.log1p(np.asarray(y_true, dtype=float)[rows])
    scores = np.maximum(np.log1p(lower[rows]) - y, y - np.log1p(upper[rows]))
    level = min(1.0, np.ceil((len(scores) + 1) * nominal) / len(scores))
    return float(np.quantile(scores, level, method="higher"))


def widen(lower, upper, margin: float):
    """The interval [lower, upper] widened by a conformal `margin` (on log(1 + spend)); never negative."""
    return (np.clip(np.expm1(np.log1p(np.clip(lower, 0, None)) - margin), 0, None),
            np.expm1(np.log1p(np.clip(upper, 0, None)) + margin))


def interval_report(y_true, lower, upper, quantiles, cv) -> tuple:
    """
    How honest the out-of-fold spend intervals are. Coverage = share of the real spends inside
    [lower, upper]; it should be close to the nominal level (upper - lower quantile, e.g. 80%).
    Quantile regressors usually cover less than nominal, so the interval is conformalized
    (`conformal_margin`). To measure that correction honestly it is walk-forward: the margin
    used on fold k is learned from folds 1..k-1 only (fold 1 has no earlier fold).

    Returns (text, margin): the report and the margin learned from every validated row, which
    is stored with the final interval regressors.
    """
    y = np.asarray(y_true, dtype=float)
    nominal = quantiles[1] - quantiles[0]
    fold = np.zeros(len(y), dtype=int)
    for k, (_, val_idx) in enumerate(cv, start=1):
        fold[val_idx] = k
    rows = []
    for k in range(1, len(cv) + 1):
        here, before = fold == k, (fold >= 1) & (fold < k)
        inside = (y[here] >= lower[here]) & (y[here] <= upper[here])
        row = {"fold": k, "rows": int(here.sum()), "coverage": inside.mean(),
               "median_width": np.median(upper[here] - lower[here])}
        if before.any():
            m = conformal_margin(y[before], lower[before], upper[before], nominal)
            low, high = widen(lower[here], upper[here], m)
            row.update({"margin (earlier folds)": m,
                        "coverage conformal": ((y[here] >= low) & (y[here] <= high)).mean(),
                        "median_width conformal": np.median(high - low)})
        rows.append(row)
    by_fold = pd.DataFrame(rows).set_index("fold")
    validated = fold >= 1
    inside = (y[validated] >= lower[validated]) & (y[validated] <= upper[validated])
    later = by_fold.dropna()
    margin = conformal_margin(y[validated], lower[validated], upper[validated], nominal)
    text = (f"Spend intervals [{quantiles[0]:g}, {quantiles[1]:g}] quantiles (nominal coverage {nominal:.0%}), "
            f"out-of-fold, {validated.sum()} validated rows:\n"
            f"  quantile regressors: coverage {inside.mean():.1%}   below the interval "
            f"{(y[validated] < lower[validated]).mean():.1%} (target {quantiles[0]:.0%})   above "
            f"{(y[validated] > upper[validated]).mean():.1%} (target {1 - quantiles[1]:.0%})   "
            f"median width {np.median(upper[validated] - lower[validated]):,.1f} euros\n"
            f"  conformalized, walk-forward (folds {int(later.index.min())}-{int(later.index.max())}): coverage "
            f"{later['coverage conformal'].mean():.1%} (quantile regressors alone: {later['coverage'].mean():.1%})\n"
            f"  margin stored with the final model (all validated rows): {margin:+.3f} on log(1 + spend) "
            f"(about x{np.exp(margin):.2f} on the upper bound, /{np.exp(margin):.2f} on the lower)\n\n"
            f"By fold:\n{by_fold.to_string(float_format=lambda v: f'{v:,.3f}')}\n")
    return text, margin


def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """
    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same CV folds.
    Folds share most of their training rows, so their scores are correlated and the plain
    t-test is overconfident; the variance of the differences is inflated by `test_train_ratio`
    (validation rows / training rows per fold; with temporal folds, use the mean over folds).

    Returns the mean difference (a - b), the folds where a scores higher, t and the two-sided
    p-value.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}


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