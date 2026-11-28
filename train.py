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
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from pathlib import Path

load_dotenv(Path(__file__).resolve().parent / "Preprocessing" / ".env")
url = (f"postgresql+psycopg://{os.environ['PGUSER']}:{os.environ['PGPASSWORD']}"
       f"@{os.environ.get('PGHOST','localhost')}:{os.environ.get('PGPORT','5432')}/{os.environ['PGDATABASE']}")
df = pd.read_sql("SELECT * FROM mart.model_dataset", create_engine(url))
df = df.sort_values("surgery_date").reset_index(drop=True)

# --- features / target (n_dx_acute_postop is a leakage probe, NOT a feature)
TARGET = "icu"
DROP = ["log_id", "mrn", "surgery_date", TARGET, "n_dx_acute_postop"]
X, y = df.drop(columns=DROP), df[TARGET].astype(int)
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

# --- time-based split: 70% train / 15% validation / 15% test
n = len(df)
i_tr, i_va = int(n * 0.70), int(n * 0.85)
X_tr, y_tr = X.iloc[:i_tr], y.iloc[:i_tr]
X_va, y_va = X.iloc[i_tr:i_va], y.iloc[i_tr:i_va]
X_te, y_te = X.iloc[i_va:], y.iloc[i_va:]

# patients in the later sets must not appear in train (same patient, several surgeries)
later = set(df.loc[i_tr:, "mrn"])
mask = ~df.loc[:i_tr - 1, "mrn"].isin(later).values
X_tr, y_tr = X_tr[mask], y_tr[mask]
print(f"train {len(X_tr):,} | val {len(X_va):,} | test {len(X_te):,} | ICU rate train {y_tr.mean():.1%}")

# --- preprocessing (fitted on train only, inside the pipeline)
def prep(scale):
    num = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                               min_frequency=50, sparse_output=False))]), cat_cols),
    ])

models = {
    "logreg": Pipeline([("prep", prep(True)), ("clf", LogisticRegression(max_iter=2000))]),
    "hist_gb": Pipeline([("prep", prep(False)), ("clf", HistGradientBoostingClassifier(random_state=0))]),
}

# --- compare on validation
for name, m in models.items():
    m.fit(X_tr, y_tr)
    p = m.predict_proba(X_va)[:, 1]
    print(f"{name:8s} VAL  AUC {roc_auc_score(y_va, p):.3f}  PR-AUC {average_precision_score(y_va, p):.3f}")

# --- evaluate the chosen model ONCE on test
best = models["hist_gb"]   # change after looking at validation
p = best.predict_proba(X_te)[:, 1]
print(f"TEST AUC {roc_auc_score(y_te, p):.3f}  PR-AUC {average_precision_score(y_te, p):.3f}")
for thr in (0.3, 0.4, 0.5, 0.6):
    tn, fp, fn, tp = confusion_matrix(y_te, p >= thr).ravel()
    print(f"thr {thr}: TP {tp} FP {fp} FN {fn} TN {tn}")