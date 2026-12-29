"""Trains the final ICU model once and saves it in icu_model.json. Run it again only every three months (Chapter 4, Monitoring).

    python train_model.py          (from the repository folder, with the mart loaded)

Same model as final_model_pipeline.ipynb: L2 logistic regression, C = 0.001, 21 features. Two steps:
1. Check: trains on the development patients and tests on the 20% test patients, split like the notebook.
   The notebook gives AUC 0.904, recall 0.836, precision 0.782. Values change by about 0.01 with the order of the rows.
2. Save: trains on all patients except the 44 shown in the dashboard example, so that the example stays fair.
Needs scikit-learn. The file contains only coefficients and ICU rates per procedure, no patient data."""
import argparse, datetime, json, warnings
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import MODEL_FILE, example_day, load_mart, model_input
warnings.filterwarnings("ignore", category=FutureWarning)

a = argparse.ArgumentParser(); a.add_argument("--url"); a = a.parse_args()
df = load_mart(a.url)
y = df.icu.astype(int)

def fit(rows):
    """Procedure rates (fewer than 20 surgeries -> general rate) and model, using only these rows."""
    overall = float(y[rows].mean())
    g = y[rows].groupby(df.procedure_nm[rows]).agg(["mean", "count"])
    rate = g["mean"][g["count"] >= 20].to_dict()
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.001, max_iter=1000))
    return model.fit(model_input(df[rows], rate, overall), y[rows]), rate, overall

dev, test = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, df.mrn))
is_dev = df.index.isin(dev)
model, rate, overall = fit(is_dev)
p = model.predict_proba(model_input(df[~is_dev], rate, overall))[:, 1]
print(f"Test patients: AUC {roc_auc_score(y[~is_dev], p):.3f} | recall {recall_score(y[~is_dev], p >= .5):.3f} | "
      f"precision {precision_score(y[~is_dev], p >= .5):.3f}")

example = df.mrn.isin(df.mrn[example_day(df)])
model, rate, overall = fit(~example)
imp, sc, lr = (s for _, s in model.steps)
MODEL_FILE.write_text(json.dumps({
    "trained_on": datetime.date.today().isoformat(), "surgeries": int((~example).sum()), "cutoff": 0.5,
    "features": list(model.feature_names_in_), "median": imp.statistics_.tolist(), "mean": sc.mean_.tolist(),
    "scale": sc.scale_.tolist(), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
    "overall_rate": overall, "procedure_rate": rate}, indent=1), encoding="utf8")
print(f"Saved {MODEL_FILE.name}, trained with {(~example).sum():,} surgeries")
