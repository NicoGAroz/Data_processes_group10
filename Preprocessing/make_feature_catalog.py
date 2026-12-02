#!/usr/bin/env python3
"""
Builds the feature catalog from mart.model_dataset: one row per feature with source, derivation,
type, missing share, availability before surgery and the feature sets it belongs to.
Standalone: it only reads mart.model_dataset (connection settings from .env) and does not import any training code.
The column "feature_sets" comes from FEATURE_SETS below: EDIT it to match the sets used in your training code.

  python tools/make_feature_catalog.py                 -> results/feature_catalog.csv (open in Excel)
"""
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import URL, create_engine

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# Experiment sets -> feature GROUPS (the "group" column of the catalog) they contain.
FEATURE_SETS = {
    "CORE": ["Demographics", "Procedure", "Calendar", "Missing flag"],
    "NOHIST": ["Demographics", "Procedure", "Calendar", "Missing flag", "ASA / anaesthesia", "Patient class"],
    "HIST_SAFE": ["Demographics", "Procedure", "Calendar", "Missing flag", "ASA / anaesthesia", "Patient class",
                  "History"],
    "HIST_PROBE": ["Demographics", "Procedure", "Calendar", "Missing flag", "ASA / anaesthesia", "Patient class",
                   "History", "Leakage probe"],
}
# Columns of the mart that are identifiers or used for scope / splitting, not as features.
NOT_FEATURES = {
    "log_id": "surgery identifier", "mrn": "patient identifier (also used to group cross-validation folds)",
    "surgery_date": "used for the temporal train/test split", "surgery_year": "derived from SURGERY_DATE, diagnostics only",
    "is_elective_proxy": "scope filter (placeholder elective rule, excludes ASA Moribund / Brain Dead)",
}

PI, PH = "patient_information", "patient_history"
CHAPTERS = ["neoplasms", "endocrine", "blood", "mental", "nervous", "circulatory", "respiratory",
            "digestive", "genitourinary", "musculoskeletal"]
COMORB = {
    "hypertension": "ICD-9 401-405 or 'hypertension'/'HTN' in name (not pulmonary, portal, ...)",
    "diabetes": "ICD-9 250 or 'diabet' (not pre-diabetes, insipidus, gestational)",
    "cad": "ICD-9 410-414 or coronary artery disease / CAD / myocardial infarction / angina",
    "heart_failure": "ICD-9 428 or heart failure / CHF / cardiomyopathy",
    "arrhythmia": "ICD-9 427 or atrial fibrillation / arrhythmia / flutter",
    "chronic_lung": "ICD-9 490-496 or COPD / emphysema / asthma",
    "ckd": "ICD-9 585 or chronic kidney disease / ESRD / dialysis",
    "liver": "ICD-9 570-573 or cirrhosis / hepatitis / liver disease",
    "cancer": "ICD-9 140-208 or cancer / carcinoma / malignant / lymphoma / leukemia / melanoma / metastasis",
    "sleep_apnea": "ICD-9 327.23 or 780.57, or sleep apnea / OSA",
    "obesity": "ICD-9 278.0 or 'obes'",
    "cerebrovascular": "ICD-9 433-438 or stroke / CVA / TIA / cerebrovascular",
    "dementia": "ICD-9 290 or 331.0, or dementia / Alzheimer",
    "mood_anxiety": "ICD-9 296.2-296.3, 300.0, 311 or depression / anxiety",
    "hypothyroid": "ICD-9 244 or hypothyroid",
    "anemia": "ICD-9 280-285 or anemia",
}
HIST_NOTE = "history has no dates (timing unknown), repeated per surgery; acute / post-surgical diagnoses excluded"

# feature -> (group, source, derivation, availability before surgery, note)
CAT = {
    "age_years": ("Demographics", f"{PI}.BIRTH_DATE", "column holds age in years (top-coded at 90); outside 0-120 -> NULL", "Yes", ""),
    "sex": ("Demographics", f"{PI}.SEX", "Male / Female; 'Unknown' -> NULL", "Yes", ""),
    "height_cm": ("Demographics", f"{PI}.HEIGHT", "text feet+inches -> cm; unparseable or outside 120-230 cm -> NULL", "Assumed yes", "measured / self-reported at pre-op?"),
    "weight_kg": ("Demographics", f"{PI}.WEIGHT", "ounces -> kg (x 0.0283495); outside 20-350 kg -> NULL", "Assumed yes", "UNIT ASSUMPTION: confirm ounces in the MOVER documentation"),
    "bmi": ("Demographics", f"{PI}.HEIGHT, WEIGHT", "weight_kg / (height_cm/100)^2; outside 10-80 -> NULL", "Assumed yes", "missing whenever height or weight is missing"),
    "procedure_nm": ("Procedure", f"{PI}.PRIMARY_PROCEDURE_NM", "upper-case, trimmed; rare names pooled in the model (min. frequency)", "To verify", "planned or performed procedure? WP1: ICU risk depends on surgery type"),
    "surgery_month": ("Calendar", f"{PI}.SURGERY_DATE", "month of the surgery date", "Yes", ""),
    "surgery_dow": ("Calendar", f"{PI}.SURGERY_DATE", "ISO day of week (1 = Monday)", "Yes", ""),
    "height_missing": ("Missing flag", "derived", "1 if height_cm is NULL", "Yes", "missingness may not hold in the live EHR"),
    "weight_missing": ("Missing flag", "derived", "1 if weight_kg is NULL", "Yes", "missingness may not hold in the live EHR"),
    "asa_missing": ("Missing flag", "derived", "1 if ASA class is NULL", "Yes", ""),
    "anes_missing": ("Missing flag", "derived", "1 if anaesthesia type is NULL", "Yes", "strongly related to the outcome in MOVER"),
    "preop_days_missing": ("Missing flag", "derived", "1 if preop_days is NULL", "Yes", ""),
    "asa_class": ("ASA / anaesthesia", f"{PI}.ASA_RATING", "label -> 1 Healthy ... 6 Brain Dead", "To verify", "usually assigned in the pre-anaesthesia evaluation; export gives no timestamp"),
    "anes_type": ("ASA / anaesthesia", f"{PI}.PRIMARY_ANES_TYPE_NM", "trimmed; placeholder 'Choice Per Patient on Day of Surgery' -> NULL", "To verify", "planned or actual anaesthesia type?"),
    "patient_class_group": ("Patient class", f"{PI}.PATIENT_CLASS_GROUP", "Inpatient / Outpatient", "To verify", "strongest single predictor; may be assigned after / because of the ICU admission"),
    "preop_days": ("Patient class", f"{PI}.HOSP_ADMSN_TIME, SURGERY_DATE", "surgery date minus admission date (days); NULL if admission is after surgery", "Assumed yes", "admission precedes surgery by definition; check emergency cases"),
    "has_history": ("History", f"{PH}.mrn", "1 if the patient has at least one history row", "To verify", HIST_NOTE),
    "n_dx_chronic": ("History", f"{PH}.diagnosis_code, dx_name", "distinct diagnoses (code, or name if uncoded), acute / post-surgical excluded", "To verify", HIST_NOTE),
    "n_dx_coded": ("History", f"{PH}.diagnosis_code", "distinct ICD-9 codes, acute / post-surgical excluded", "To verify", HIST_NOTE),
    "n_dx_uncoded": ("History", f"{PH}.dx_name", "distinct names without a code, acute / post-surgical excluded", "To verify", HIST_NOTE),
    "n_comorb": ("History", f"{PH}.diagnosis_code, dx_name", "sum of the 16 comorb_* flags", "To verify", HIST_NOTE),
    "n_dx_acute_postop": ("Leakage probe", f"{PH}.diagnosis_code, dx_name", "distinct acute / post-surgical diagnoses (shock, ARDS, S/P, post-op, complication ...)", "No (probe only)", "measures the leakage risk; never used as a candidate feature"),
}
for ch in CHAPTERS:
    CAT[f"n_dx_{ch}"] = ("History", f"{PH}.diagnosis_code", f"distinct ICD-9 codes in the '{ch}' chapter, acute / post-surgical excluded", "To verify", HIST_NOTE)
for k, rule in COMORB.items():
    CAT[f"comorb_{k}"] = ("History", f"{PH}.diagnosis_code, dx_name", f"1 if {rule}; chronic rows only", "To verify", HIST_NOTE)

def load_mart() -> pd.DataFrame:
    url = URL.create(
        "postgresql+psycopg",
        username=os.getenv("PGUSER"), password=os.getenv("PGPASSWORD"),
        host=os.getenv("PGHOST", "localhost"), port=int(os.getenv("PGPORT", "5432")),
        database=os.getenv("PGDATABASE"),
    )
    return pd.read_sql("SELECT * FROM mart.model_dataset", create_engine(url))


def sets_of(group: str) -> str:
    return ", ".join(name for name, groups in FEATURE_SETS.items() if group in groups)


df = load_mart()

rows = [{
    "feature": "icu (TARGET)", "group": "Target", "source": f"{PI}.ICU_ADMIN_FLAG",
    "derivation": "'Yes' -> 1, 'No' -> 0 (case-insensitive); anything else -> excluded from the mart",
    "type": "binary", "missing_pct": round(100 * df["icu"].isna().mean(), 2),
    "n_distinct": int(df["icu"].nunique()), "available_before_surgery": "No: this is the outcome",
    "feature_sets": "", "note": f"positive rate {df['icu'].mean():.1%} in mart.model_dataset",
}]
for f, (grp, src, how, avail, note) in CAT.items():
    if f not in df.columns:
        continue
    s = df[f]
    rows.append({
        "feature": f, "group": grp, "source": src, "derivation": how,
        "type": ("binary" if f.endswith("_missing") or f.startswith("comorb_") or f == "has_history"
                 else "count" if f.startswith("n_") and f != "n_dx_acute_postop"
                 else "count" if f == "n_dx_acute_postop"
                 else "categorical" if s.dtype == object or str(s.dtype).startswith(("str", "string"))
                 else "numeric"),
        "missing_pct": round(100 * s.isna().mean(), 2), "n_distinct": int(s.nunique()),
        "available_before_surgery": avail, "feature_sets": sets_of(grp), "note": note,
    })
for c, why in NOT_FEATURES.items():
    if c in df.columns:
        rows.append({"feature": c, "group": "Not a feature", "source": "mart.model_dataset", "derivation": why,
                     "type": "identifier / filter", "missing_pct": round(100 * df[c].isna().mean(), 2),
                     "n_distinct": int(df[c].nunique()), "available_before_surgery": "n/a",
                     "feature_sets": "", "note": ""})
undocumented = [c for c in df.columns if c not in CAT and c not in NOT_FEATURES and c != "icu"]
absent = [f for f in CAT if f not in df.columns]
if undocumented:
    print("WARNING: columns in mart.model_dataset that are not in this catalog (add them to CAT):", undocumented)
if absent:
    print("NOTE: catalog entries without a column in mart.model_dataset (skipped):", absent)

cat_df = pd.DataFrame(rows)
out = ROOT / "results"
out.mkdir(exist_ok=True)
cat_df.to_csv(out / "feature_catalog.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200, "display.max_colwidth", 60, "display.max_rows", 200)
print(cat_df[["feature", "group", "type", "missing_pct", "available_before_surgery", "feature_sets"]].to_string(index=False))
n_feat = int((~cat_df["group"].isin(["Target", "Not a feature", "Leakage probe"])).sum())
print(f"\n{n_feat} features + 1 leakage probe + target + {int((cat_df['group'] == 'Not a feature').sum())} "
      f"identifier/filter columns -> {out / 'feature_catalog.csv'}")
