"""
Hyperparameter tuning with Optuna, and nested cross-validation, on temporal folds.

Same procedure as the course pipeline, with one change: the folds are temporal. Every candidate is scored 
on temporal folds built from the rows it is allowed to see, with the same embargo, so tuning never looks
at the future either. The best trial's score is the maximum of many noisy scores, so it is optimistic; the
honest estimate of tune, then refit" comes from nested_cross_validate.
"""
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from src.evaluate import predict_scores
from src.validation import inner_temporal_folds



def _suggest(trial, search_space: dict) -> dict:
    """One value per entry of `search_space` (`type`: int / float / categorical)."""
    params = {}
    for name, spec in search_space.items():
        if spec["type"] == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unknown search-space type for {name}: {spec['type']}. "
                             "Options: int, float, categorical")
    return params


def tune_pipeline(pipeline, X, y, cv, scorer, search_space: dict, n_trials: int,
                  random_state: int, n_jobs: int = 1):
    
    """
    Runs an Optuna study (seeded TPE sampler) on (X, y). Each trial draws one value per entry
    of `search_space` (keys are Pipeline parameter names, e.g. `model__max_depth`,
    `select__min_votes`), sets them on a fresh copy of `pipeline` and returns its mean score
    over the folds `cv` (a list of positional (train, val) pairs) with `scorer`.

    Returns (best_pipeline, study): an unfitted copy of `pipeline` with the best trial's
    hyperparameters, and the study with every trial (mean score and fold std).
    """



    def objective(trial):
        candidate = clone(pipeline).set_params(**_suggest(trial, search_space))
        scores = cross_val_score(candidate, X, y, cv=cv, scoring=scorer, n_jobs=n_jobs)
        trial.set_user_attr("std", float(scores.std(ddof=1)) if len(scores) > 1 else 0.0)
        return scores.mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials)
    best_pipeline = clone(pipeline).set_params(**study.best_params)
    return best_pipeline, study


def nested_cross_validate(pipeline, X, y, dates, outer_cv, scorers: dict, selection_metric: str,
                          search_space: dict, n_trials: int, random_state: int, inner_splits: int,
                          embargo_days: int, min_train_rows: int = 200, n_jobs: int = 1):
    """
    Honest estimate of the tuning procedure. For every outer temporal fold: build inner temporal
    folds from the outer-training rows only (same embargo), tune on them, refit the best
    pipeline on all outer-training rows and score it on the outer-validation block, which took
    no part in the tuning.

    Returns (fold_scores, oof), as `cross_validate_pipeline` does (probabilities for a
    classifier, predictions for a regressor; rows never validated stay NaN), with two extra kinds
    of columns: `inner_best` (the tuning score inside that fold) and the hyperparameters chosen.
    """
    dates = pd.Series(dates).reset_index(drop=True)
    rows = []
    oof = np.full(len(X), np.nan)
    for fold, (train_idx, val_idx) in enumerate(outer_cv, start=1):
        X_train, y_train = X.iloc[train_idx].reset_index(drop=True), y.iloc[train_idx].reset_index(drop=True)
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        inner_cv = inner_temporal_folds(dates.iloc[train_idx], inner_splits, embargo_days, min_train_rows)

        best_pipeline, study = tune_pipeline(pipeline, X_train, y_train, inner_cv, scorers[selection_metric],
                                             search_space, n_trials, random_state, n_jobs)
        best_pipeline.fit(X_train, y_train)

        train_score = scorers[selection_metric](best_pipeline, X_train, y_train)
        val_scores = {name: scorer(best_pipeline, X_val, y_val) for name, scorer in scorers.items()}
        oof[val_idx] = predict_scores(best_pipeline, X_val)
        rows.append({"fold": fold, "train": train_score, "validation": val_scores[selection_metric],
                     "gap": train_score - val_scores[selection_metric], **val_scores,
                     "inner_best": study.best_value, "inner_folds": len(inner_cv), **study.best_params})
        print(f"  outer fold {fold}: {selection_metric} = {val_scores[selection_metric]:.3f}  "
              f"(inner best {study.best_value:.3f}, {len(inner_cv)} inner folds)", flush=True)
    return pd.DataFrame(rows), oof


def tuning_report(study, nested_scores: pd.DataFrame, selection_metric: str, top: int = 5) -> str:
    """
    Best hyperparameters and top trials of the final study, plus the optimism check (mean
    tuning score vs mean honest score over the outer folds), as text.
    """
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    trials = trials.rename(columns=lambda c: c.replace("params_", "").replace("user_attrs_", ""))
    trials = trials.rename(columns={"number": "trial", "value": f"mean {selection_metric}"})
    inner, outer = nested_scores["inner_best"].mean(), nested_scores["validation"].mean()
    lines = [
        f"Tuning on all training rows ({len(study.trials)} Optuna trials, metric: {selection_metric})",
        f"Best hyperparameters: {study.best_params}",
        f"Best mean CV score:   {study.best_value:.3f}  (the maximum over all trials -- optimistic)",
        "",
        f"Top {top} trials:",
        trials.sort_values(f"mean {selection_metric}", ascending=False).head(top)
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "Optimism check (nested CV):",
        f"  tuning score inside the outer folds (inner_best) mean = {inner:.3f}",
        f"  honest score on the outer folds (validation)     mean = {outer:.3f}",
        f"  optimism = {inner - outer:+.3f}   -> report the honest one",
    ]
    return "\n".join(lines)