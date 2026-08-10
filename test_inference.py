"""
TEST INFERENCE — SCORE THE 4 RAW TEST FILES WITH THE TRAINED XGBOOST PIPELINE
==============================================================================

What this does:
  1. Loads the 4 raw test files (same shape as Train-*.csv / Train_Beneficiarydata /
     Train_Inpatientdata / Train_Outpatientdata, but the Test_ versions).
  2. Rebuilds the EXACT same provider-level feature table that data_clean.py built
     for training (same clean_claims logic, same aggregation, same imputation).
  3. Feeds that feature table into xgb_pipeline_validation_stage.joblib
     (preprocessor + classifier), since the pipeline's ColumnTransformer expects
     the same column names/dtypes it saw during training.
  4. Saves predictions + probabilities.
  5. If ground-truth labels are available (either inside Test-*.csv as
     PotentialFraud, or in a separate Test-*_labeled.csv), also computes
     Accuracy / Precision / Recall / F1 / ROC-AUC + confusion matrix so you can
     check whether the model is actually predicting correctly.

Only change BASE_DIR / filenames below to match your machine.
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# -----------------------------------------------------------------
# 0. PATHS — EDIT THESE TO MATCH YOUR PROJECT
# -----------------------------------------------------------------

BASE_DIR = r"C:\Users\user\OneDrive\Desktop\CTS_PROJ_XGBOOST"
TEST_DIR = os.path.join(BASE_DIR, "test_model")
RESULT_DIR = os.path.join(BASE_DIR, "result_model")
MODEL_PATH = os.path.join(BASE_DIR, "xgb_pipeline_validation_stage.joblib")

TEST_PROVIDER_PATH = os.path.join(TEST_DIR, "Test-1542969243754.csv")
TEST_BENEFICIARY_PATH = os.path.join(TEST_DIR, "Test_Beneficiarydata-1542969243754.csv")
TEST_INPATIENT_PATH = os.path.join(TEST_DIR, "Test_Inpatientdata-1542969243754.csv")
TEST_OUTPATIENT_PATH = os.path.join(TEST_DIR, "Test_Outpatientdata-1542969243754.csv")

# Optional: only used if PotentialFraud isn't already inside TEST_PROVIDER_PATH
LABELED_PROVIDER_PATH = os.path.join(TEST_DIR, "Test-1542969243754_labeled.csv")


# -----------------------------------------------------------------
# 1. CLAIMS CLEANING — mirrors data_clean.py's clean_claims() exactly
# -----------------------------------------------------------------

def clean_claims(df: pd.DataFrame, is_inpatient: bool) -> pd.DataFrame:
    df = df.copy()

    df["ClaimStartDt"] = pd.to_datetime(df["ClaimStartDt"], errors="coerce")
    df["ClaimEndDt"] = pd.to_datetime(df["ClaimEndDt"], errors="coerce")
    df["ClaimDuration"] = (df["ClaimEndDt"] - df["ClaimStartDt"]).dt.days

    if is_inpatient:
        df["AdmissionDt"] = pd.to_datetime(df["AdmissionDt"], errors="coerce")
        df["DischargeDt"] = pd.to_datetime(df["DischargeDt"], errors="coerce")
        df["HospitalStayDuration"] = (df["DischargeDt"] - df["AdmissionDt"]).dt.days
        df = df.drop(columns=["AdmissionDt", "DischargeDt"], errors="ignore")
    else:
        df["HospitalStayDuration"] = 0

    df = df.drop(columns=["ClaimStartDt", "ClaimEndDt"], errors="ignore")

    diag_cols = [c for c in df.columns if c.startswith("ClmDiagnosisCode_")]
    proc_cols = [c for c in df.columns if c.startswith("ClmProcedureCode_")]

    df["NumDiagnosisCodes"] = df[diag_cols].notnull().sum(axis=1) if diag_cols else 0
    df["NumProcedureCodes"] = df[proc_cols].notnull().sum(axis=1) if proc_cols else 0

    cols_to_drop = diag_cols + proc_cols + ["ClmAdmitDiagnosisCode"]
    if is_inpatient:
        cols_to_drop += ["DiagnosisGroupCode"]
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors="ignore")

    phys_cols = ["AttendingPhysician", "OperatingPhysician", "OtherPhysician"]
    present_phys_cols = [c for c in phys_cols if c in df.columns]
    if present_phys_cols:
        df["NumPhysicians"] = df[present_phys_cols].notnull().sum(axis=1)
        df = df.drop(columns=present_phys_cols, errors="ignore")
    else:
        df["NumPhysicians"] = 0

    if "DeductibleAmtPaid" in df.columns:
        med = df["DeductibleAmtPaid"].median()
        df["DeductibleAmtPaid"] = df["DeductibleAmtPaid"].fillna(0 if pd.isna(med) else med)

    df = df.drop(columns=["ClaimID"], errors="ignore")
    df["ClaimType"] = "Inpatient" if is_inpatient else "Outpatient"
    return df


# -----------------------------------------------------------------
# 2. PROVIDER-LEVEL FEATURE TABLE — mirrors data_clean.py steps 2-9
# -----------------------------------------------------------------

def build_provider_features(
    provider_df: pd.DataFrame,
    beneficiary_df: pd.DataFrame,
    inpatient_df: pd.DataFrame,
    outpatient_df: pd.DataFrame,
) -> pd.DataFrame:
    beneficiary = beneficiary_df.copy()
    inpatient = inpatient_df.copy()
    outpatient = outpatient_df.copy()

    beneficiary["DOB"] = pd.to_datetime(beneficiary["DOB"], errors="coerce")
    beneficiary["DOD"] = pd.to_datetime(beneficiary["DOD"], errors="coerce")

    all_dates = pd.concat(
        [
            pd.to_datetime(inpatient["ClaimEndDt"], errors="coerce"),
            pd.to_datetime(outpatient["ClaimEndDt"], errors="coerce"),
        ],
        ignore_index=True,
    )
    reference_date = all_dates.max()
    if pd.isna(reference_date):
        reference_date = pd.Timestamp("2009-12-31")

    beneficiary["Age"] = ((reference_date - beneficiary["DOB"]).dt.days / 365.25).round(1)
    beneficiary["IsDead"] = beneficiary["DOD"].notnull().astype(int)
    beneficiary["RenalDiseaseIndicator"] = (
        beneficiary["RenalDiseaseIndicator"].map({"0": 0, "Y": 1}).fillna(0).astype(int)
    )

    beneficiary = beneficiary.drop(columns=["DOB", "DOD"], errors="ignore")

    chronic_cols = [c for c in beneficiary.columns if c.startswith("ChronicCond_")]
    for c in chronic_cols:
        beneficiary[c] = beneficiary[c].map({1: 1, 2: 0})

    inpatient_clean = clean_claims(inpatient, is_inpatient=True)
    outpatient_clean = clean_claims(outpatient, is_inpatient=False)

    common_cols = list(set(inpatient_clean.columns) & set(outpatient_clean.columns))
    all_claims = pd.concat(
        [inpatient_clean[common_cols], outpatient_clean[common_cols]],
        ignore_index=True,
    ).drop_duplicates()

    claims_with_bene = all_claims.merge(beneficiary, on="BeneID", how="left")

    agg_dict = {
        "ClaimDuration": ["mean", "max"],
        "HospitalStayDuration": ["mean", "max"],
        "InscClaimAmtReimbursed": ["sum", "mean", "max"],
        "DeductibleAmtPaid": ["sum", "mean"],
        "NumDiagnosisCodes": ["mean", "max"],
        "NumProcedureCodes": ["mean", "max"],
        "NumPhysicians": "mean",
        "Age": "mean",
        "IsDead": "sum",
        "RenalDiseaseIndicator": "sum",
        "ChronicCond_Alzheimer": "sum",
        "ChronicCond_Heartfailure": "sum",
        "ChronicCond_KidneyDisease": "sum",
        "ChronicCond_Cancer": "sum",
        "ChronicCond_ObstrPulmonary": "sum",
        "ChronicCond_Depression": "sum",
        "ChronicCond_Diabetes": "sum",
        "ChronicCond_IschemicHeart": "sum",
        "ChronicCond_Osteoporasis": "sum",
        "ChronicCond_rheumatoidarthritis": "sum",
        "ChronicCond_stroke": "sum",
        "BeneID": "nunique",
    }

    provider_agg = claims_with_bene.groupby("Provider").agg(agg_dict)
    provider_agg.columns = ["_".join(col).strip("_") for col in provider_agg.columns]
    provider_agg = provider_agg.rename(columns={"BeneID_nunique": "NumUniquePatients"})

    claim_counts = claims_with_bene.groupby("Provider").size().rename("TotalClaims")
    ip_counts = (
        claims_with_bene[claims_with_bene["ClaimType"] == "Inpatient"]
        .groupby("Provider")
        .size()
        .rename("NumInpatientClaims")
    )
    op_counts = (
        claims_with_bene[claims_with_bene["ClaimType"] == "Outpatient"]
        .groupby("Provider")
        .size()
        .rename("NumOutpatientClaims")
    )

    provider_agg = provider_agg.join([claim_counts, ip_counts, op_counts])
    provider_agg[["NumInpatientClaims", "NumOutpatientClaims"]] = provider_agg[
        ["NumInpatientClaims", "NumOutpatientClaims"]
    ].fillna(0)
    provider_agg["InpatientRatio"] = provider_agg["NumInpatientClaims"] / provider_agg["TotalClaims"]

    provider_agg = provider_agg.reset_index()

    # Drop PotentialFraud if present in provider_df so it doesn't leak into X
    provider_features_only = provider_df.drop(columns=["PotentialFraud"], errors="ignore")
    final_test_df = provider_features_only.merge(provider_agg, on="Provider", how="left")

    numeric_cols = final_test_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = final_test_df.select_dtypes(include=["object"]).columns.tolist()
    categorical_cols = [c for c in categorical_cols if c != "Provider"]

    for c in numeric_cols:
        if final_test_df[c].isnull().any():
            final_test_df[c] = final_test_df[c].fillna(final_test_df[c].median())

    for c in categorical_cols:
        if final_test_df[c].isnull().any():
            mode_val = final_test_df[c].mode()
            final_test_df[c] = final_test_df[c].fillna(mode_val.iloc[0] if len(mode_val) else "Unknown")

    final_test_df = final_test_df.drop_duplicates(subset=["Provider"]).reset_index(drop=True)
    return final_test_df


# -----------------------------------------------------------------
# 3. ALIGN COLUMNS TO WHAT THE PIPELINE'S PREPROCESSOR EXPECTS
# -----------------------------------------------------------------
# xgb_train.py's ColumnTransformer stores numeric/categorical feature lists
# as feature_names_in_ on the fitted preprocessor. We reindex the test set
# to exactly that column set/order so passthrough + OneHotEncoder line up.

def align_features_for_pipeline(test_features: pd.DataFrame, pipeline) -> pd.DataFrame:
    expected_cols = list(pipeline.named_steps["preprocessor"].feature_names_in_)
    X_test = test_features.copy()

    missing_cols = [c for c in expected_cols if c not in X_test.columns]
    if missing_cols:
        print("WARNING - columns missing from test features, filling with 0:", missing_cols)
    for col in missing_cols:
        X_test[col] = 0

    extra_cols = [c for c in X_test.columns if c not in expected_cols]
    if extra_cols:
        print("NOTE - dropping extra columns not seen during training:", extra_cols)
        X_test = X_test.drop(columns=extra_cols)

    X_test = X_test[expected_cols]
    return X_test


# -----------------------------------------------------------------
# 4. LOAD GROUND-TRUTH LABELS, IF ANY EXIST
# -----------------------------------------------------------------

def maybe_load_actual_labels(base_provider_df: pd.DataFrame) -> pd.DataFrame:
    # Priority 1: labels already present in the provider file.
    if "PotentialFraud" in base_provider_df.columns:
        labeled = base_provider_df[["Provider", "PotentialFraud"]].copy()
        labeled["ActualPotentialFraud"] = labeled["PotentialFraud"].map({"Yes": 1, "No": 0})
        return labeled[["Provider", "ActualPotentialFraud"]]

    # Priority 2: separate labeled provider file in test_model folder.
    if os.path.exists(LABELED_PROVIDER_PATH):
        labeled_df = pd.read_csv(LABELED_PROVIDER_PATH)
        required = {"Provider", "PotentialFraud"}
        if required.issubset(set(labeled_df.columns)):
            labeled = labeled_df[["Provider", "PotentialFraud"]].copy()
            labeled["ActualPotentialFraud"] = labeled["PotentialFraud"].map({"Yes": 1, "No": 0})
            return labeled[["Provider", "ActualPotentialFraud"]]

    return pd.DataFrame(columns=["Provider", "ActualPotentialFraud"])


def evaluate_if_labels_available(result_df: pd.DataFrame, provider_df: pd.DataFrame) -> None:
    labels_df = maybe_load_actual_labels(provider_df)
    if labels_df.empty:
        print("\nNo ground-truth labels found. Skipping evaluation metrics.")
        print("To enable evaluation, either:")
        print("  - include a PotentialFraud column in Test-1542969243754.csv, or")
        print("  - create test_model/Test-1542969243754_labeled.csv with columns Provider,PotentialFraud")
        return

    eval_df = result_df.merge(labels_df, on="Provider", how="left")
    eval_df = eval_df.dropna(subset=["ActualPotentialFraud"]).copy()
    if eval_df.empty:
        print("\nLabels file found, but no matching Provider IDs for evaluation.")
        return

    eval_df["ActualPotentialFraud"] = eval_df["ActualPotentialFraud"].astype(int)
    eval_df["PredictedFraud01"] = eval_df["PredictedPotentialFraud"].map({"Yes": 1, "No": 0})

    y_true = eval_df["ActualPotentialFraud"]
    y_pred = eval_df["PredictedFraud01"]
    y_proba = eval_df["FraudProbability"]

    metrics_rows = [
        {"metric": "accuracy", "value": accuracy_score(y_true, y_pred)},
        {"metric": "precision", "value": precision_score(y_true, y_pred, zero_division=0)},
        {"metric": "recall", "value": recall_score(y_true, y_pred, zero_division=0)},
        {"metric": "f1", "value": f1_score(y_true, y_pred, zero_division=0)},
        {"metric": "labeled_provider_count", "value": len(eval_df)},
    ]

    if y_true.nunique() > 1:
        metrics_rows.append({"metric": "roc_auc", "value": roc_auc_score(y_true, y_proba)})
    else:
        metrics_rows.append({"metric": "roc_auc", "value": np.nan})

    metrics_out = os.path.join(RESULT_DIR, "test_evaluation_metrics.csv")
    pd.DataFrame(metrics_rows).to_csv(metrics_out, index=False)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_out = os.path.join(RESULT_DIR, "test_confusion_matrix.csv")
    pd.DataFrame(
        {
            "ActualClass": ["No", "Yes"],
            "PredictedNo": [cm[0, 0], cm[1, 0]],
            "PredictedYes": [cm[0, 1], cm[1, 1]],
        }
    ).to_csv(cm_out, index=False)

    eval_details_out = os.path.join(RESULT_DIR, "test_predictions_with_actual.csv")
    eval_df.to_csv(eval_details_out, index=False)

    print("\n" + "=" * 60)
    print("TEST SET EVALUATION")
    print("=" * 60)
    for row in metrics_rows:
        print(f"  {row['metric']:<22}: {row['value']}")
    print("\nConfusion matrix:")
    print("                 Predicted No   Predicted Yes")
    print(f"  Actual No       {cm[0][0]:>8d}       {cm[0][1]:>8d}")
    print(f"  Actual Yes      {cm[1][0]:>8d}       {cm[1][1]:>8d}")

    print("\nSaved evaluation metrics:", metrics_out)
    print("Saved confusion matrix:", cm_out)
    print("Saved prediction vs actual details:", eval_details_out)


# -----------------------------------------------------------------
# 5. MAIN
# -----------------------------------------------------------------

def main() -> None:
    os.makedirs(RESULT_DIR, exist_ok=True)

    provider_df = pd.read_csv(TEST_PROVIDER_PATH)
    beneficiary_df = pd.read_csv(TEST_BENEFICIARY_PATH)
    inpatient_df = pd.read_csv(TEST_INPATIENT_PATH)
    outpatient_df = pd.read_csv(TEST_OUTPATIENT_PATH)

    print("Raw test shapes:")
    print("  Provider    :", provider_df.shape)
    print("  Beneficiary :", beneficiary_df.shape)
    print("  Inpatient   :", inpatient_df.shape)
    print("  Outpatient  :", outpatient_df.shape)

    pipeline = joblib.load(MODEL_PATH)

    feature_table = build_provider_features(provider_df, beneficiary_df, inpatient_df, outpatient_df)
    print("\nBuilt provider-level test feature table:", feature_table.shape)

    X_test = feature_table.drop(columns=["Provider"], errors="ignore")
    X_test = align_features_for_pipeline(X_test, pipeline)

    pred_label = pipeline.predict(X_test)
    pred_proba = pipeline.predict_proba(X_test)[:, 1]

    label_map = {1: "Yes", 0: "No"}
    result_df = feature_table[["Provider"]].copy()
    result_df["PredictedPotentialFraud"] = pd.Series(pred_label).map(label_map)
    result_df["FraudProbability"] = pred_proba
    result_df = result_df.sort_values("FraudProbability", ascending=False).reset_index(drop=True)

    feature_out = os.path.join(RESULT_DIR, "test_feature_table.csv")
    prediction_out = os.path.join(RESULT_DIR, "test_predictions.csv")
    top_risk_out = os.path.join(RESULT_DIR, "test_top_risk_providers.csv")

    feature_table.to_csv(feature_out, index=False)
    result_df.to_csv(prediction_out, index=False)
    result_df.head(100).to_csv(top_risk_out, index=False)

    print("\nPrediction distribution:")
    print(result_df["PredictedPotentialFraud"].value_counts())

    evaluate_if_labels_available(result_df=result_df, provider_df=provider_df)

    print("\nSaved feature table:", feature_out)
    print("Saved predictions:", prediction_out)
    print("Saved top risk providers:", top_risk_out)
    print("Scored providers:", len(result_df))


if __name__ == "__main__":
    main()