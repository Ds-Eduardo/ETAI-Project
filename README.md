# Everything & Then Some: Will They Return, and How Much Will They Spend?

ETAI 2026/27 · Group Project · Group 18
Members: (20260493) Eduardo Cavalcante, (20261121) Dinis Pinto, (20260494) Martim Apolinário, (20260653) Lucas Laurentino 

For every new purchase, this project predicts:

1. **Classification:** whether the customer buys again within 90 days (`repeat_purchase_90d`).
2. **Regression:** for the customers predicted to return, how much they spend in those 90 days (`spend_next_90d`), with an 80% interval for that spend.

Everything runs from the terminal without changing any code. Every choice that can change (paths, seed, models, hyperparameters, threshold) is in `config.yaml`.

---

## Repository structure

```
├── main.py                 # training: one task per run, from raw data to a saved model
├── predict.py              # batch prediction: test.csv -> Kaggle submission + spend predictions
├── app.py                  # client interface: one new purchase -> probability, decision, spend
├── config.yaml             # every configurable choice
├── requirements.txt        # dependencies (pip)
├── pyproject.toml, uv.lock # dependencies (uv)
├── src/
│   ├── preprocessing.py    # rule-based cleaning, feature engineering, learned preprocessor
│   ├── validation.py       # temporal folds with a 90-day embargo
│   ├── model.py            # classifiers, regressors, feature selector, pipeline
│   ├── threshold.py        # decision threshold
│   ├── evaluate.py         # cross-validation, reports, corrected paired t-test, spend intervals
│   ├── tuning.py           # Optuna tuning and nested cross-validation
│   ├── explain.py          # permutation importance, SHAP, LIME
│   └── results.py          # run reports and scoreboard
├── notebooks/              # analysis and decisions (01-10)
├── data/raw/               # train.csv, test.csv, clientes.csv, sample_submission.csv
├── models/                 # saved models (created by main.py)
├── results/                # run reports, scoreboard, out-of-fold predictions, explanations
└── submissions/            # prediction files (created by predict.py)
```

---

## Setup

The commands are the same on Mac and Windows unless stated otherwise. The data files must be in `data/raw/`.

### Option A: uv (recommended)

Install uv:

```bash
# Mac
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then, in the repository folder:

```bash
uv sync
```

This creates `.venv` with the right Python version and every dependency. Run every command below with `uv run` in front, e.g. `uv run python main.py`.

### Option B: pip

```bash
# Mac
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```powershell
# Windows (PowerShell)
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

With the environment active, run the commands below without `uv run`.

---

## How to run

Run the steps in this order. Training saves the models, so prediction never retrains.

### 1. Train the classifier

```bash
uv run python main.py
```

Cleans `train.csv`, builds the features, evaluates the pipeline on temporal folds against a no-model baseline, refits it on all training rows and saves `models/classifier.joblib` (with `classifier_info.json`: run, hyperparameters, threshold and library versions).

### 2. Train the regressor

```bash
uv run python main.py --task regression
```

The same steps for `spend_next_90d`, on the customers who returned. It saves `models/regressor.joblib`. With `regression.interval.enabled: true` it also trains the two quantile regressors of the spend interval, checks their coverage out-of-fold and saves `models/regressor_interval.joblib`.

Each run writes to `results/`:
- a full report (`run_<id>.txt`);
- a row in the scoreboard (`runs.csv`);
- the out-of-fold predictions (`oof_<id>.csv`);
- if `explain.enabled: true`, the explanation plots (`explain_<id>/`).

### 3. Predict the test set

```bash
uv run python predict.py
```

| File | Content |
|---|---|
| `submissions/submission.csv` | Kaggle submission: `ID, repeat_purchase_90d` |
| `submissions/spend_predictions.csv` | `ID, repeat_purchase_90d, spend_next_90d` for the purchases predicted to return |
| `submissions/spend_intervals.csv` | the same purchases with the 80% interval: `spend_lower, spend_upper` |
| `submissions/submission_proba.csv` | the probability behind each decision |

Another file or output path can be given: `uv run python predict.py <input.csv> <output.csv> [config.yaml]`.

### 4. Client interface (one new purchase)

Write an empty purchase to a file, fill it in, and predict:

```bash
uv run python app.py --template > purchase.json
uv run python app.py --input purchase.json
```

Or give the values directly (any field from the template):

```bash
uv run python app.py customer_id=1234 purchase_date=2026-01-15 total_payable=850
```

The output is the probability of buying again within 90 days, the decision, the expected spend with its 80% interval, and the expected value (probability × spend).

The customer's history is filled in automatically:
- **Returning customer** (has purchases in `train.csv` before that date): the history is rolled forward from their last training purchase.
- **New customer**: the typical history of a first purchase.

`uv run python app.py --check-history` shows how closely the rebuilt history matches the stored one on training purchases.

---

## Configuration (`config.yaml`)

| Section | What it controls |
|---|---|
| `data` | file paths, ID, target and date columns |
| `cleaning` | column renaming and the rules of the cleaning step |
| `cv` | validation scheme (temporal, 5 folds, 90-day embargo), metrics |
| `preprocessing` | numeric and categorical columns, log transform, scaler, encoder |
| `features` | feature-engineering groups and the `clientes.csv` join |
| `feature_selection` | voting feature selector (on/off, minimum votes) |
| `classification_models`, `regression_models` | algorithms and their hyperparameters |
| `tuning` | Optuna tuning with nested CV (on/off, trials, search spaces) |
| `anomaly` | anomaly score added after the preprocessing (none, isolation forest or LOF) |
| `classification` | final classifier and decision threshold |
| `regression` | final regressor, log target, metrics and the spend interval |
| `explain` | permutation importance, SHAP and LIME |
| `output` | where models and results are saved |

To try another model, change `classification.model` or `regression.model` to any key of the corresponding models section.

---

## Approach (summary)

- **Cleaning:** rule-based and row-wise (the rules found in notebook 01), so the same function runs on train, test and a single purchase (notebooks 01–02).
- **Validation:** forward-chaining temporal folds with a 90-day embargo, because each label looks 90 days ahead. Every learned step is inside the pipeline and refit on each fold. Models are compared on the same folds with the corrected paired t-test (notebook 03).
- **Classification:** preprocessing and feature engineering (04–05), at least 5 algorithms compared against a no-model floor, feature selection by voting, tuning with nested CV (06, 08), and the F1 decision threshold chosen out-of-fold (07).
- **Regression:** target exploration and modelling with at least 4 algorithms, log target, feature selection and tuning (09). The regressor learns from the customers who returned and is applied to the purchases the classifier predicts to return, so the two predictions are coherent.
- **Explainability:** permutation importance and SHAP (global), SHAP and LIME (individual customers), for both models (08, 09).
- **Open-ended section (Notebook 10):** calibration of the probabilities, ranking customers by expected value, revenue forecast per period, and conformalized intervals for the predicted spend.

## Notebooks

| Notebook | Content |
|---|---|
| 01_data_exploration_cleaning | exploration, data errors and cleaning decisions |
| 02_cleaning | cleaning functions and their tests |
| 03_validation | temporal validation scheme |
| 04_preprocessing | learned preprocessing |
| 05_features | feature engineering |
| 06_tuning | tuning on temporal folds |
| 07_threshold | F1 decision threshold |
| 08_classification_results | model comparison, feature selection, tuning, final classifier, explanations |
| 09_regression | target exploration, regression models, final regressor, explanations |
| 10_open_ended | calibration, expected value, revenue forecast, spend intervals |

The notebooks read the files written by `main.py` in `results/` and `models/`: run the pipeline first.

## Results

| Task | Final model | Metric (cross-validation) |
|---|---|---|
| Classification | random forest (anomaly:lof, feature selection:off) | F1 0.753 ± 0.017 · ROC-AUC 0.792 ± 0.012 |
| Regression (returning customers) | hist gradient boosting (log target,anomaly:isolation forest, tuned) | MAE 1,302.7 ± 102.0 · RMSE 2,379.8 ± 99.0 · R² 0.174 ± 0.212 |

Kaggle (public leaderboard): 0.81173

## Reproducibility

- All seeds are set in `config.yaml` (`random_state: 42`).
- Each saved model has an `_info.json` with its run, hyperparameters and library versions. `predict.py` warns if the installed scikit-learn differs.
- The final Kaggle submission is the `submissions/submission.csv` written by `predict.py` with the final models.

## References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2623–2631.
- Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*, 191, 192–213.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
- Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica*, 46(1), 33–50.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239–281.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1135–1144.
- Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression. *Advances in Neural Information Processing Systems*, 32.