"""Shared by train_model.py and dashboard.py: database connection, example day and model input."""
import os, pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

MODEL_FILE = Path(__file__).with_name("icu_model.json")
FEATURES = ["surgery_year", "height_missing", "weight_missing", "asa_class", "preop_days", "has_history", "n_dx_uncoded",
            "n_dx_blood", "n_dx_circulatory", "n_dx_respiratory", "n_dx_musculoskeletal", "comorb_arrhythmia",
            "comorb_anemia", "sex_Female", "anes_type_General", "anes_type_Moderate Sedation - by non-anesthesia staff only",
            "anes_type_Monitored Anesthesia Care (MAC)", "anes_type_None", "patient_class_group_Inpatient",
            "patient_class_group_Outpatient"]          # + proc_rate, computed in each fold = 21

def load_mart(url=None):
    if not url:
        load_dotenv(Path("Preprocessing") / ".env")
        url = URL.create("postgresql+psycopg", os.environ["PGUSER"], os.environ["PGPASSWORD"], os.environ.get("PGHOST", "localhost"),
                         int(os.environ.get("PGPORT", 5432)), os.environ["PGDATABASE"])
    df = pd.read_sql("SELECT * FROM mart.model_dataset", create_engine(url)).sort_values("surgery_date").reset_index(drop=True)
    df["procedure_nm"] = df.procedure_nm.fillna("missing").astype(str)
    return df

def example_day(df):
    """The first date in MOVER with exactly 44 surgeries (the usual number per day)."""
    counts = df.surgery_date.value_counts()
    return (df.surgery_date == counts[counts == 44].index.min()).values

def model_input(df, rate, overall):
    """The 21 features of the final model. rate = ICU rate of each procedure in the training data."""
    X = pd.concat([df, pd.get_dummies(df[["sex", "anes_type", "patient_class_group"]].fillna("missing"))], axis=1)
    X = X.reindex(columns=FEATURES, fill_value=0).astype(float)
    X["proc_rate_bin"] = (df.procedure_nm.map(rate).fillna(overall) * 10).floordiv(1).clip(0, 9)
    return X
