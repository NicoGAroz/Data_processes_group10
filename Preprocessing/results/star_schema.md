```mermaid
erDiagram
  DIM_DIAGNOSIS ||--o{ BRIDGE_PATIENT_DIAGNOSIS : "diagnosis_key"
  DIM_PATIENT ||--o{ BRIDGE_PATIENT_DIAGNOSIS : "patient_key"
  FACT_SURGERY ||--o{ FACT_PREDICTION : "surgery_key"
  DIM_ANESTHESIA ||--o{ FACT_SURGERY : "anesthesia_key"
  DIM_ASA ||--o{ FACT_SURGERY : "asa_key"
  DIM_DATE ||--o{ FACT_SURGERY : "date_key"
  DIM_PATIENT_HISTORY ||--o{ FACT_SURGERY : "history_key"
  DIM_PATIENT_CLASS ||--o{ FACT_SURGERY : "patient_class_key"
  DIM_PATIENT ||--o{ FACT_SURGERY : "patient_key"
  DIM_PROCEDURE ||--o{ FACT_SURGERY : "procedure_key"
  FACT_SURGERY ||--o| FACT_SURGERY_POSTOP : "surgery_key"
  BRIDGE_PATIENT_DIAGNOSIS {
    int patient_key PK, FK
    int diagnosis_key PK, FK
  }
  DIM_ANESTHESIA {
    int anesthesia_key PK
    text anes_type UK
    boolean is_unknown
  }
  DIM_ASA {
    smallint asa_key PK
    smallint asa_class UK
    text asa_label
    smallint is_elective_proxy
    boolean is_unknown
  }
  DIM_DATE {
    int date_key PK
    date full_date UK
    smallint year
    smallint quarter
    smallint month
    text month_name
    smallint day_of_month
    smallint iso_week
  }
  DIM_DIAGNOSIS {
    int diagnosis_key PK
    text dx_code
    text dx_name
    text dx_code_key
    text icd9_chapter
    boolean is_acute_or_postop
  }
  DIM_PATIENT {
    int patient_key PK
    text mrn UK
    text sex
  }
  DIM_PATIENT_CLASS {
    int patient_class_key PK
    text patient_class_group
    text patient_class_name
    boolean is_unknown
  }
  DIM_PATIENT_HISTORY {
    int history_key PK
    text mrn UK
    smallint has_history
    int n_dx_chronic
    int n_dx_coded
    int n_dx_uncoded
    int n_dx_acute_postop
    int n_dx_neoplasms
  }
  DIM_PROCEDURE {
    int procedure_key PK
    text procedure_name UK
    int n_surgeries
    boolean is_common
    text procedure_group
    boolean is_unknown
  }
  FACT_PREDICTION {
    bigint prediction_key PK
    bigint surgery_key FK
    text model_version
    timestamptz scored_at
    real p_icu
    real threshold
    smallint predicted_icu
  }
  FACT_SURGERY {
    bigint surgery_key PK
    text log_id UK
    int date_key FK
    int patient_key FK
    int history_key FK
    int procedure_key FK
    smallint asa_key FK
    int anesthesia_key FK
    int patient_class_key FK
    smallint age_years
    numeric height_cm
    numeric weight_kg
    numeric bmi
    int preop_days
    smallint icu_admission
  }
  FACT_SURGERY_POSTOP {
    bigint surgery_key PK, FK
    timestamp hosp_admsn_time
    timestamp hosp_disch_time
    numeric los_days
    numeric disch_disp_c
    text disch_disp
    timestamp in_or_dttm
  }
```
