"""

Explanations of the final model: which features matter overall (permutation importance and
SHAP, explain_global) and why one purchase got its prediction (SHAP and LIME, explain_rows).

Permutation importance and LIME use the original columns, SHAP uses the features the model
actually gets (after preprocessing and feature selection). With a log target the SHAP values
are in log(1 + spend), not euros.
"""
import os
import matplotlib
matplotlib.use("Agg")          #saves figures without opening windows                         
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.base import clone
from sklearn.inspection import permutation_importance


def input_columns(preprocessing_config: dict) -> list:
    """The original columns the pipeline uses: numeric (engineered included) and categorical."""
    return list(preprocessing_config["numeric_columns"]) + list(preprocessing_config["categorical_columns"])

def model_input(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """The rows as the model receives them (every step before the model applied), with readable names."""
    names = [name.split("__", 1)[-1] for name in pipeline[:-1].get_feature_names_out()]
    return pd.DataFrame(pipeline[:-1].transform(X), columns=names, index=X.index)


def permutation_importances(pipeline, X, y, cv, scoring: str, columns: list, n_repeats: int = 5,
                            random_state=None) -> pd.DataFrame:
    """
    How much `scoring` drops when one original column is shuffled, measured on the validation
    rows of each temporal fold by a copy of the pipeline fitted on that fold's training rows
    (on rows it trained on, it would measure what the model memorised). Mean and std over folds.
    The hyperparameters are the final ones (no tuning inside each fold).
    """
    drops = []
    for train_idx, val_idx in cv:
        fitted = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
        result = permutation_importance(fitted, X.iloc[val_idx], y.iloc[val_idx], scoring=scoring,
                                        n_repeats=n_repeats, random_state=random_state)
        drops.append(pd.Series(result.importances_mean, index=X.columns)[columns])
    drops = pd.DataFrame(drops)
    return (pd.DataFrame({"importance": drops.mean(), "std": drops.std(ddof=1)})
            .sort_values("importance", ascending=False))



def output_name(pipeline, task: str) -> str:
    """What SHAP's values add up to: the probability, the spend in euros, or log(1 + spend)."""
    if task == "classification":
        return "probability"
    return "log(1 + spend)" if hasattr(pipeline[-1], "regressor") else "spend (euros)"


def shap_explanation(pipeline, X, X_background, n_background: int = 100, random_state=None,
                     task: str = "classification") -> shap.Explanation:
    """
    SHAP values for the rows of `X`: per row, the base value (the average output over the
    background rows) plus the contributions equals the model's output. Classification: the
    probability of the positive class. Regression: the predicted spend, or log(1 + spend) when the
    regressor learns a log target (see output_name). Tree models use TreeExplainer (exact and
    fast); other models use SHAP's model-agnostic explainer (slower).
    """
    Z = model_input(pipeline, X)
    background = model_input(pipeline, X_background.sample(min(n_background, len(X_background)),
                                                            random_state=random_state))
    model = pipeline[-1]
    if task == "classification":
        tree_kwargs, predict = {"model_output": "probability"}, lambda z: model.predict_proba(z)[:, 1]
    else:
        model = getattr(model, "regressor_", model)     # log target: explain the inner regressor
        tree_kwargs, predict = {}, model.predict
    try:
        explanation = shap.TreeExplainer(model, data=background, **tree_kwargs)(Z)
    except Exception:                                   # a model TreeExplainer doesn't support
        explainer = shap.Explainer(predict, background.to_numpy(), feature_names=list(Z.columns), seed=random_state)
        explanation = explainer(Z.to_numpy())
    if explanation.values.ndim == 3:                    # one set of values per class: keep the positive class
        explanation = explanation[:, :, 1]
    return explanation


def lime_explanations(pipeline, X_background, X_rows, preprocessing_config: dict, num_features: int = 5,
                      random_state=None, task: str = "classification") -> list:
    """
    One LIME explanation per row of `X_rows`, in the original columns: LIME samples purchases
    around the row (spread taken from `X_background`), asks the whole pipeline for their
    probabilities (classification) or predicted spends in euros (regression) and fits a small
    weighted linear model with `num_features` features. LIME can't sample gaps, so gaps are
    filled first (median, or the most frequent category).
    """
    columns = input_columns(preprocessing_config)
    categorical = list(preprocessing_config["categorical_columns"])
    categories = {c: list(pd.Categorical(X_background[c].dropna()).categories) for c in categorical}
    medians = X_background[columns].median(numeric_only=True)

    def encode(X):                                      # LIME needs numbers: categories become codes
        out = X[columns].copy()
        for c in categorical:
            out[c] = out[c].fillna(X_background[c].mode()[0]).map({v: i for i, v in enumerate(categories[c])})
            out[c] = out[c].fillna(0)                   # a category never seen in the background
        return out.fillna(medians).to_numpy(dtype=float)

    def predict(rows):                                  # codes back to categories, then the whole pipeline
        X = pd.DataFrame(rows, columns=columns)
        for c in categorical:
            X[c] = [categories[c][int(round(code))] for code in X[c]]
        for c in X_background.columns.difference(columns):   # columns the pipeline doesn't use
            X[c] = np.nan
        X = X[X_background.columns]
        return pipeline.predict_proba(X) if task == "classification" else pipeline.predict(X)

    explainer = LimeTabularExplainer(
        encode(X_background), feature_names=columns, class_names=["no", "yes"],
        mode="classification" if task == "classification" else "regression",
        categorical_features=[columns.index(c) for c in categorical],
        categorical_names={columns.index(c): categories[c] for c in categorical}, random_state=random_state)
    return [explainer.explain_instance(row, predict, num_features=num_features) for row in encode(X_rows)]


def plot_rankings(table: pd.DataFrame, metric: str, path: str, top: int = 20, output: str = "probability") -> None:
    """
    Saves the two global rankings side by side, in the same feature order: permutation importance
    (mean ± std over folds) and mean |SHAP|. Only the `top` columns by permutation importance.
    """
    table = table.head(top).iloc[::-1]
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(12, 0.4 * len(table) + 1.6))
    left.barh(table.index, table["importance"].fillna(0), xerr=table["std"].fillna(0), color="#2a78d6")
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel(f"drop in {metric} when the column is shuffled")
    left.set_title("Permutation importance: helps the model be right")
    right.barh(table.index, table["mean_abs_shap"].fillna(0), color="#eb6834")
    right.set_xlabel(f"mean |SHAP| (change in the {output}; none = not given to the model)")
    right.set_title("SHAP: moves the predictions")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_person(row_id, probability: float, base_value: float, contributions: pd.Series, values: pd.Series,
                lime, path: str, max_features: int = 8, output: str = "probability", prediction: str = None) -> None:
    """
    Saves one purchase's SHAP contributions (red up, blue down) and LIME weights (green up, red
    down) side by side. `values` are the purchase's values, by feature, shown next to the SHAP names.
    """
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:max_features][::-1]
    top.index = [f"{name} = {_short(values[name])}" for name in top.index]
    rules = pd.Series(dict(lime.as_list()))[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 0.45 * max(len(top), len(rules)) + 1.8))
    bars = left.barh(top.index, top.values, color=np.where(top.values > 0, "#d6336c", "#2a78d6"))
    left.bar_label(bars, fmt="%+.3f", padding=3)
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel(f"contribution to the {output}")
    left.set_title(f"SHAP ({output}): average purchase {base_value:.2f} -> this one {base_value + contributions.sum():.2f}")
    bars = right.barh(rules.index, rules.values, color=np.where(rules.values > 0, "#2f9e44", "#e03131"))
    right.bar_label(bars, fmt="%+.3f", padding=3)
    right.axvline(0, color="grey", linewidth=0.8)
    right.set_xlabel("weight in LIME's local linear model")
    right.set_title(f"LIME: local model {lime.local_pred[0]:.2f}, fidelity R2 {lime.score:.2f}")
    for ax in (left, right):
        ax.margins(x=0.25)
    fig.suptitle(f"Purchase {row_id}: {prediction or f'probability of returning {probability:.2f}'}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _short(value):
    """A value as a short label (rounded numbers, missing values as 'NA')."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "NA"
    return f"{value:.3g}" if isinstance(value, (float, np.floating)) else value


def explain_global(pipeline, X, y, cv, config: dict, preprocessing_config: dict, out_dir: str,
                   task: str = "classification") -> str:
    """
    Saves the global explanations of the fitted pipeline to `out_dir` (permutation importance,
    SHAP bar and beeswarm plots, and both rankings side by side) and returns a report comparing
    the two rankings.
    """
    explain_config = config["explain"]
    seed = explain_config.get("random_state")
    metric = config[task].get("selection_metric", config["cv"]["selection_metric"])
    output = output_name(pipeline, task)
    os.makedirs(out_dir, exist_ok=True)

    importances = permutation_importances(pipeline, X, y, cv, metric, input_columns(preprocessing_config),
                                          explain_config.get("n_repeats", 5), seed)
    sample = X.sample(min(explain_config.get("n_rows", 1000), len(X)), random_state=seed)
    explanation = shap_explanation(pipeline, sample, X, explain_config.get("n_background", 100), seed, task)
    mean_abs_shap = pd.Series(np.abs(explanation.values).mean(axis=0), index=explanation.feature_names)

    shown = importances.head(20)[::-1]
    ax = shown["importance"].plot.barh(xerr=shown["std"], color="#2a78d6", figsize=(8, 6))
    ax.set_xlabel(f"drop in {metric} when the column is shuffled")
    ax.set_title("Permutation importance (validation rows of each temporal fold), top 20")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "permutation_importance.png"), dpi=150)
    plt.close("all")
    for name, plot in [("shap_bar", shap.plots.bar), ("shap_beeswarm", shap.plots.beeswarm)]:
        plot(explanation, max_display=15, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150)
        plt.close("all")

    table = importances.join(mean_abs_shap.rename("mean_abs_shap"), how="outer")
    table = table.sort_values("importance", ascending=False)
    plot_rankings(table, metric, os.path.join(out_dir, "rankings.png"), output=output)
    return ("\nGlobal explanations of the final model\n"
            f"Permutation importance: drop in {metric} on the validation rows of each temporal fold "
            f"(original columns, mean and std over the folds).\nmean |SHAP|: average change in the {output}, on "
            f"{len(sample)} training rows (only the {len(mean_abs_shap)} features the model receives; "
            "empty = dropped by the selector, or a missingness indicator that is not an input column).\n"
            + table.to_string(float_format=lambda v: f"{v:.4f}", na_rep="")
            + f"\nPlots: {out_dir} (rankings.png: both rankings side by side)\n")


def pick_rows(oof: pd.DataFrame, id_column: str, ids=None, quantiles=(0.90, 0.10)) -> list:
    """
    The IDs to explain: `ids` if given, else one purchase with a high and one with a low
    out-of-fold probability, or predicted spend for regression (the purchases closest to those
    quantiles).
    """
    if ids:
        return list(ids)
    column = "proba" if "proba" in oof.columns else "pred"
    picked = []
    for q in quantiles:
        target = oof[column].quantile(q)
        picked.append(oof.loc[(oof[column] - target).abs().idxmin(), id_column])
    return picked


def explain_rows(pipeline, X, rows: pd.DataFrame, config: dict, preprocessing_config: dict, out_dir: str,
                 task: str = "classification") -> str:
    """
    Explains each row of `rows` (its index names the files) with a SHAP waterfall, a LIME plot and
    both side by side, saved to `out_dir`, and returns a report with both explanations. `X` gives
    the background: what "an average purchase" looks like.
    """
    if rows.empty:
        return ""
    explain_config = config["explain"]
    seed = explain_config.get("random_state")
    os.makedirs(out_dir, exist_ok=True)

    classification = task == "classification"
    output = output_name(pipeline, task)
    explanation = shap_explanation(pipeline, rows, X, explain_config.get("n_background", 100), seed, task)
    limes = lime_explanations(pipeline, X, rows, preprocessing_config,
                              explain_config.get("lime_num_features", 5), seed, task)
    predictions = pipeline.predict_proba(rows)[:, 1] if classification else pipeline.predict(rows)

    report = ("\nLocal explanations (probability of returning within 90 days)\n" if classification
              else f"\nLocal explanations (spend in the next 90 days; SHAP in {output}, LIME in euros)\n")
    for i, (row_id, lime) in enumerate(zip(rows.index, limes)):
        person = explanation[i]                         # shown with the original values, not the scaled ones
        person.data = np.array([_short(rows.iloc[i].get(name, value))
                                for name, value in zip(person.feature_names, person.data)], dtype=object)
        shap.plots.waterfall(person, max_display=10, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"shap_waterfall_{row_id}.png"), dpi=150)
        plt.close("all")
        lime.as_pyplot_figure()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"lime_{row_id}.png"), dpi=150)
        plt.close("all")

        contributions = pd.Series(explanation.values[i], index=explanation.feature_names)
        label = (f"probability of returning {predictions[i]:.2f}" if classification
                 else f"predicted spend {predictions[i]:,.0f} euros")
        plot_person(row_id, predictions[i], explanation.base_values[i], contributions,
                    pd.Series(person.data, index=person.feature_names), lime,
                    os.path.join(out_dir, f"person_{row_id}.png"), output=output, prediction=label)
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:5]
        report += (f"\nPurchase {row_id}: {label}\n"
                   f"  SHAP (base {explanation.base_values[i]:.3f} + contributions = {output}):\n"
                   + "".join(f"    {name:<34s} {value:+.3f}\n" for name, value in top.items())
                   + f"  LIME (local linear model, fidelity R2 {lime.score:.2f}):\n"
                   + "".join(f"    {rule:<45s} {weight:+.3f}\n" for rule, weight in lime.as_list()))
    return report + f"\nPlots: {out_dir} (person_<id>.png: SHAP and LIME side by side)\n"