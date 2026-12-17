'''
Model construction: load and clean data, add features, temporal CV with a 90-day embargo,
optional tuning with nested CV, reports, save the out-of-fold predictions and the
final model, and optionally the explanations (SHAP, LIME).

'''
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              GradientBoostingRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.preprocessing import AnomalyScore, build_preprocessor

def adaboost(max_depth: int = 1, **params):
    """
    AdaBoost over decision trees of depth `max_depth` (1 = stumps); `params` go to
    AdaBoostClassifier. The trees' depth is tuned as `model__estimator__max_depth`.
    """
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)


def oblique_random_forest(n_estimators: int = 100, n_components: int = 10, density="auto",
                          random_state=None, n_jobs=None, **tree_params):
    """
    A forest of oblique trees: each tree is fit on a bootstrap sample, on `n_components`
    random sparse linear combinations of the features (a new set per tree), so its splits are
    hyperplanes. `tree_params` go to every tree (`max_features` defaults to "sqrt"). Tuned as
    `model__estimator__tree__<param>` and `model__estimator__project__<param>`.
    """
    tree_params.setdefault("max_features", "sqrt")
    oblique_tree = Pipeline([
        ("project", SparseRandomProjection(n_components=n_components, density=density)),
        ("tree", DecisionTreeClassifier(**tree_params)),
    ])
    return BaggingClassifier(estimator=oblique_tree, n_estimators=n_estimators,
                             random_state=random_state, n_jobs=n_jobs)


_MODELS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "oblique_random_forest": oblique_random_forest,
    "adaboost": adaboost,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "naive_bayes": GaussianNB,
    "xgboost": XGBClassifier,
}

# Regression (spend_next_90d): the same families, as regressors; `ridge` is the linear baseline.
_REGRESSORS = {
    "dummy": DummyRegressor,
    "ridge": Ridge,
    "decision_tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "xgboost": XGBRegressor,
}


def build_model(model_config: dict, task: str = "classification", log_target: bool = False):
    """
    Builds the model named by `model_config["type"]` with `model_config["params"]`, from the
    classifiers or the regressors depending on `task`. If `log_target` is True, the model is wrapped in a TransformedTargetRegressor that learns
    """
    model_options = _MODELS if task == "classification" else _REGRESSORS
    model_type = model_config["type"]
    params = model_config.get("params") or {}

    if model_type not in model_options:
        raise ValueError(f"Unknown {task} model type: {model_type}. Options: {list(model_options)}")

    model = model_options[model_type](**params)
    if task == "regression" and log_target:
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1,
                                           check_inverse=False)
    return model


def quantile_model_config(model_config: dict, quantile: float) -> dict:

    """Same regressor but with quantile loss, so it predicts the given quantile of the spend instead of the mean.
    Works with the log target too (the quantile stays the same after converting back to euros)."""

    params = dict(model_config.get("params") or {})
    if model_config["type"] == "hist_gradient_boosting":
        params.update(loss="quantile", quantile=quantile)
    elif model_config["type"] == "gradient_boosting":
        params.update(loss="quantile", alpha=quantile)
    else:
        raise ValueError(f"No quantile loss for '{model_config['type']}': use hist_gradient_boosting "
                         f"or gradient_boosting for regression.interval.model.")
    return {"type": model_config["type"], "params": params}


class VoteSelector(SelectorMixin, BaseEstimator):
    """
    Keeps the features chosen by at least `min_votes` of three models, fitted on the training
    rows only: a random forest and gradient boosting vote for features with above-average
    importance, an L1-penalised linear model for features it doesn't shrink to zero.
    Classification: L1 logistic regression. Regression: Lasso on the standardised target (so
    its penalty does not depend on the scale of the spend, in euros).
    """

    def __init__(self, min_votes: int = 2, random_state=None, task: str = "classification"):
        self.min_votes = min_votes
        self.random_state = random_state
        self.task = task

    def fit(self, X, y):
        if self.task == "regression":
            y = np.asarray(y, dtype=float)
            forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1).fit(X, y)
            booster = GradientBoostingRegressor(random_state=self.random_state).fit(X, y)
            z = (y - y.mean()) / (y.std() or 1.0)
            coef = Lasso(alpha=0.01, max_iter=5000).fit(X, z).coef_
        else:
            forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1).fit(X, y)
            booster = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
            coef = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear").fit(X, y).coef_[0]
        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                       + (booster.feature_importances_ > booster.feature_importances_.mean())
                       + (np.abs(coef) > 1e-8))
        self.support_ = self.votes_ >= self.min_votes
        # Never return zero features: in small training sets (e.g. inner folds of the first
        # outer fold) the three voters may not agree on any feature. Then keep the features
        # with the most votes, so min_votes=3 degrades gracefully instead of failing.
        self.fallback_ = not self.support_.any()
        if self.fallback_:
            self.support_ = self.votes_ == self.votes_.max()
        return self

    def _get_support_mask(self):
        return self.support_


def build_pipeline(preprocessing_config: dict, model_config: dict, selection_config: dict = None,
                   memory=None, task: str = "classification", log_target: bool = False, anomaly_config: dict = None) -> Pipeline:
    """
    The estimator that is cross-validated, tuned and refit: preprocessing, feature selection
    (if `selection_config["enabled"]`) and model as one Pipeline, so every learned step is
    re-fit on the training part of each fold. Step names address hyperparameters from outside
    (`model__max_depth`, `select__min_votes`; with a log target `model__regressor__max_depth`).
    `memory` (a folder) caches the fitted preprocessing and selection steps: a fit on the same
    rows with the same settings is reused instead of repeated, so tuning the model doesn't refit
    them in every trial. `task` picks classifiers or regressors (and the selector's voters).
    """
    steps = [("prep", build_preprocessor(preprocessing_config))]
    if anomaly_config and anomaly_config.get("method", "none") != "none":
        steps.append(("anomaly", AnomalyScore(method=anomaly_config["method"],
                                              n_neighbors=anomaly_config.get("n_neighbors", 20),
                                              random_state=anomaly_config.get("random_state"))))
    if selection_config and selection_config.get("enabled", False):
        steps.append(("select", VoteSelector(min_votes=selection_config.get("min_votes", 2),
                                             random_state=selection_config.get("random_state"),
                                             task=task)))
    steps.append(("model", build_model(model_config, task, log_target)))
    return Pipeline(steps, memory=memory)