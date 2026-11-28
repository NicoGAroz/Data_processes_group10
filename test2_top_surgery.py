import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

PROCEDURE = "CATHETERIZATION, HEART, LEFT, WITH INTERVENTION IF INDICATED"

from pathlib import Path
load_dotenv(Path(__file__).resolve().parent / "Preprocessing" / ".env")
url = (f"postgresql+psycopg://{os.environ['PGUSER']}:{os.environ['PGPASSWORD']}"
       f"@{os.environ.get('PGHOST','localhost')}:{os.environ.get('PGPORT','5432')}/{os.environ['PGDATABASE']}")
df = pd.read_sql("SELECT * FROM mart.model_dataset", create_engine(url))

# --- keep only the chosen procedure (case/whitespace-insensitive match)
norm = df["procedure_nm"].astype(str).str.upper().str.strip()
df = df[norm == PROCEDURE.upper()].reset_index(drop=True)
if df.empty:
    similar = (pd.read_sql("SELECT procedure_nm FROM mart.model_dataset", create_engine(url))
                 ["procedure_nm"].dropna().loc[lambda s: s.str.contains("CATHETER", case=False)]
                 .value_counts().head(10))
    raise SystemExit(f"No rows for '{PROCEDURE}'. Similar names in the data:\n{similar}")
print(f"{len(df):,} surgeries | {df['mrn'].nunique():,} patients | ICU rate {df['icu'].mean():.1%}")

# --- features / target (n_dx_acute_postop = leakage probe; procedure_nm is constant here)
TARGET = "icu"
DROP = ["log_id", "mrn", "surgery_date", TARGET, "n_dx_acute_postop", "procedure_nm"]
X, y, groups = df.drop(columns=DROP), df[TARGET].astype(int), df["mrn"]
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

# --- preprocessing (fitted inside each fold on the training part only)
def prep(scale):
    num = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                               min_frequency=10, sparse_output=False))]), cat_cols),
    ])

models = {
    "logreg": Pipeline([("prep", prep(True)), ("clf", LogisticRegression(max_iter=2000))]),
    "hist_gb": Pipeline([("prep", prep(False)), ("clf", HistGradientBoostingClassifier(random_state=0))]),
}

# --- 5-fold CV: stratified on ICU, a patient never appears in two folds
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
splits = list(cv.split(X, y, groups))

oof = {name: np.zeros(len(df)) for name in models}   # out-of-fold predictions
for name, model in models.items():
    aucs, prs = [], []
    for k, (tr, te) in enumerate(splits, 1):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        oof[name][te] = p
        aucs.append(roc_auc_score(y.iloc[te], p))
        prs.append(average_precision_score(y.iloc[te], p))
        print(f"{name:8s} fold {k}: AUC {aucs[-1]:.3f}  PR-AUC {prs[-1]:.3f}  (n={len(te):,})")
    print(f"{name:8s} MEAN : AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f} | "
          f"PR-AUC {np.mean(prs):.3f} ± {np.std(prs):.3f}\n")

# --- thresholds on the pooled out-of-fold predictions of the best model
best_name = "hist_gb"   # change after looking at the CV results
p = oof[best_name]
print(f"Pooled OOF ({best_name}): AUC {roc_auc_score(y, p):.3f}  PR-AUC {average_precision_score(y, p):.3f}")
for thr in (0.3, 0.4, 0.5, 0.6):
    tn, fp, fn, tp = confusion_matrix(y, p >= thr).ravel()
    print(f"thr {thr}: TP {tp} FP {fp} FN {fn} TN {tn}")