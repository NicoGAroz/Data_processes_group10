"""
Benchmark of the common ML models on the ICU-prediction task.

Same preprocessing as the main notebook (train_several_models):
  - same columns dropped, same 20% hold-out of PATIENTS (random_state=42)
  - one-hot encoding of the text columns (fitted on the development set)
  - procedure ICU-rate in 10% bins, computed on the TRAINING part of each fold only
  - same 5 grouped folds (StratifiedGroupKFold, random_state=0)

Output: CV table (development set, mean +- std) and TEST table (held-out patients),
printed and saved as benchmark_cv.csv / benchmark_test.csv / benchmark_table.csv.

Run (database must be up):   python benchmark_models.py
"""
import os, re, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             f1_score, recall_score, precision_score)

warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------------------------------------------------------- settings
TARGET = "icu"
DROP = ["log_id", "mrn", "surgery_date", TARGET, "n_dx_acute_postop"]   # as in the notebook
DROP_SURGERY_YEAR = False      # the notebook's no-history variant also drops surgery_year
MIN_N = 20                     # procedures with < MIN_N training surgeries -> overall ICU rate
METRICS = ["auc", "pr_auc", "acc", "f1", "recall", "precision"]

try:
    HERE = Path(__file__).resolve().parent
except NameError:              # running inside a notebook
    HERE = Path.cwd()


# ----------------------------------------------------------------------------- data
def load_data() -> pd.DataFrame:
    for env in (HERE / "Preprocessing" / ".env", HERE / ".env", HERE.parent / "Preprocessing" / ".env"):
        if env.exists():
            load_dotenv(env)
            print("using .env:", env)
            break
    url = (f"postgresql+psycopg://{os.environ['PGUSER']}:{os.environ['PGPASSWORD']}"
           f"@{os.environ.get('PGHOST', 'localhost')}:{os.environ.get('PGPORT', '5432')}/{os.environ['PGDATABASE']}")
    df = pd.read_sql("SELECT * FROM mart.model_dataset", create_engine(url))
    return df.sort_values("surgery_date").reset_index(drop=True)


# ----------------------------------------------------------------------------- preprocessing
def prepare(df):
    drop = DROP + (["surgery_year"] if DROP_SURGERY_YEAR else [])
    X, y, groups = df.drop(columns=drop, errors="ignore"), df[TARGET].astype(int), df["mrn"]
    # text columns = everything that is not numeric (works with object / string / category dtypes)
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num_cols = [c for c in X.columns if c not in cat_cols]

    # hold out 20% of the patients as an independent test set
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    dev_idx, test_idx = next(splitter.split(X, y, groups))
    X_test_raw = X.iloc[test_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    groups_test = groups.iloc[test_idx]
    X = X.iloc[dev_idx].reset_index(drop=True)
    y = y.iloc[dev_idx].reset_index(drop=True)
    groups = groups.iloc[dev_idx].reset_index(drop=True)
    assert set(groups).isdisjoint(set(groups_test)), "a patient appears in both development and test"
    print(f"development: {len(X):,} surgeries, {groups.nunique():,} patients, ICU rate {y.mean():.1%}")
    print(f"test:        {len(X_test_raw):,} surgeries, {groups_test.nunique():,} patients, ICU rate {y_test.mean():.1%}")

    # one-hot encoding of the text columns except the procedure (encoder fitted on development only)
    other_cat = [c for c in cat_cols if c != "procedure_nm"]
    ohe = OneHotEncoder(sparse_output=False, dtype=np.uint8, handle_unknown="ignore")
    dummies = pd.DataFrame(
        ohe.fit_transform(X[other_cat].fillna("missing")),
        columns=[re.sub(r"[\[\]<>]", "_", c) for c in ohe.get_feature_names_out(other_cat)],
        index=X.index)
    X_base = pd.concat([X[num_cols], dummies], axis=1)
    proc = X["procedure_nm"].fillna("missing").astype(str)

    d_test = pd.DataFrame(ohe.transform(X_test_raw[other_cat].fillna("missing")),
                          columns=dummies.columns, index=X_test_raw.index)
    X_base_test = pd.concat([X_test_raw[num_cols], d_test], axis=1)
    proc_test = X_test_raw["procedure_nm"].fillna("missing").astype(str)
    print(f"{X_base.shape[1]} base columns (+1 procedure rate column added per fold)")
    return X_base, y, groups, proc, X_base_test, y_test, proc_test


def proc_rate_bin_fn(proc_train, y_train):
    """ICU rate per procedure from the training rows -> function that maps procedures to a 0-9 bin."""
    overall = y_train.mean()
    stats = y_train.groupby(proc_train).agg(["mean", "count"])
    rate = stats["mean"].where(stats["count"] >= MIN_N, overall)
    return lambda p: np.clip(np.floor(p.map(rate).fillna(overall) * 10), 0, 9).values


def build_folds(X_base, y, groups, proc):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    folds = []
    for tr, te in cv.split(X_base, y, groups):
        rb = proc_rate_bin_fn(proc.iloc[tr], y.iloc[tr])
        folds.append((X_base.iloc[tr].assign(proc_rate_bin=rb(proc.iloc[tr])), y.iloc[tr],
                      X_base.iloc[te].assign(proc_rate_bin=rb(proc.iloc[te])), y.iloc[te]))
    return folds


# ----------------------------------------------------------------------------- models
def scaled(clf):   # imputation + scaling for the models that need them (fitted per training set)
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", clf)])

def imputed(clf):  # imputation only
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", clf)])

MODELS = {
    "LR":  scaled(LogisticRegression(max_iter=2000)),
    "DT":  DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=0),
    "NB":  imputed(GaussianNB()),
    "KNN": scaled(KNeighborsClassifier(n_neighbors=25, n_jobs=-1)),
    "SVM": scaled(LinearSVC(C=0.1, dual=False, max_iter=5000)),      # linear kernel (RBF takes hours here)
    "RF":  RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=0),
    "XGB": XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                         colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1, random_state=0),
    "ANN": scaled(MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                max_iter=300, random_state=0)),
}


# ----------------------------------------------------------------------------- scoring
def score_model(model, X_te, y_te):
    """Metrics at the model's natural threshold: p >= 0.5, or margin >= 0 for the SVM (no probabilities)."""
    if hasattr(model, "predict_proba"):
        s = model.predict_proba(X_te)[:, 1]
        pred = (s >= 0.5).astype(int)
    else:
        s = model.decision_function(X_te)
        pred = (s >= 0).astype(int)
    return metrics_from(y_te, s, pred)

def metrics_from(y_te, s, pred):
    return {"auc": roc_auc_score(y_te, s), "pr_auc": average_precision_score(y_te, s),
            "acc": accuracy_score(y_te, pred), "f1": f1_score(y_te, pred, zero_division=0),
            "recall": recall_score(y_te, pred, zero_division=0),
            "precision": precision_score(y_te, pred, zero_division=0)}

def baseline_scores(X_te, y_te):
    """Simple rule: predict ICU if the procedure's training ICU rate is >= 50% (bin >= 5)."""
    s = X_te["proc_rate_bin"].values.astype(float)
    return metrics_from(y_te, s, (s >= 5).astype(int))


# ----------------------------------------------------------------------------- main
def main():
    df = load_data()
    print(f"{len(df):,} surgeries | {df['mrn'].nunique():,} patients | ICU rate {df[TARGET].mean():.1%}")
    X_base, y, groups, proc, X_base_test, y_test, proc_test = prepare(df)
    folds = build_folds(X_base, y, groups, proc)

    # final matrices: procedure rate from the WHOLE development set, applied to dev and test
    rb = proc_rate_bin_fn(proc, y)
    X_dev_f = X_base.assign(proc_rate_bin=rb(proc))
    X_test_f = X_base_test.assign(proc_rate_bin=rb(proc_test))
    assert list(X_dev_f.columns) == list(X_test_f.columns)

    cv_rows, test_rows = [], []

    # --- baseline rule
    per_fold = [baseline_scores(X_te, y_te) for _, _, X_te, y_te in folds]
    cv_rows.append({"model": "Baseline rule", **{m: [d[m] for d in per_fold] for m in METRICS}, "minutes": 0.0})
    test_rows.append({"model": "Baseline rule", **baseline_scores(X_test_f, y_test)})

    # --- models
    for name, clf in MODELS.items():
        t0 = time.time()
        per_fold = [score_model(clone(clf).fit(X_tr, y_tr), X_te, y_te) for X_tr, y_tr, X_te, y_te in folds]
        cv_rows.append({"model": name, **{m: [d[m] for d in per_fold] for m in METRICS}})
        final = clone(clf).fit(X_dev_f, y)                                  # refit on all development data
        test_rows.append({"model": name, **score_model(final, X_test_f, y_test)})
        cv_rows[-1]["minutes"] = round((time.time() - t0) / 60, 1)
        print(f"{name:4s} done | CV AUC {np.mean(cv_rows[-1]['auc']):.3f} | "
              f"TEST AUC {test_rows[-1]['auc']:.3f} | {cv_rows[-1]['minutes']} min")

    # --- tables
    cv_num = pd.DataFrame([{"model": r["model"], **{m: np.mean(r[m]) for m in METRICS},
                            **{f"{m}_std": np.std(r[m]) for m in METRICS}, "minutes": r["minutes"]} for r in cv_rows]).set_index("model")
    test_num = pd.DataFrame(test_rows).set_index("model")
    order = cv_num.sort_values("auc", ascending=False).index

    cv_txt = pd.DataFrame({m: [f"{cv_num.loc[k, m]:.3f} ± {cv_num.loc[k, m + '_std']:.3f}" for k in order]
                           for m in METRICS}, index=order)
    cv_txt["minutes"] = cv_num.loc[order, "minutes"]
    test_txt = test_num.loc[order].map(lambda v: f"{v:.3f}")

    table = pd.concat({"CV (development, 5 folds)": cv_txt[["auc", "pr_auc", "recall", "precision"]],
                       "TEST (held-out patients)": test_txt[["auc", "pr_auc", "recall", "precision", "acc"]]}, axis=1)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\n=== CV on the development set (mean ± std over 5 folds) ===");  print(cv_txt)
    print("\n=== Benchmark table ===");                                       print(table)

    cv_txt.to_csv(HERE / "benchmark_cv.csv")
    test_txt.to_csv(HERE / "benchmark_test.csv")
    table.to_csv(HERE / "benchmark_table.csv")
    print(f"\nsaved benchmark_cv.csv, benchmark_test.csv, benchmark_table.csv in {HERE}")
    return table


if __name__ == "__main__":
    main()
