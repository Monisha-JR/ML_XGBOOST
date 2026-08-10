import pandas as pd
import numpy as np

pd.set_option('display.max_columns', 50)
pd.set_option('display.width', 160)

# -----------------------------------------------------------------
# 1. LOAD THE RAW FILES
# -----------------------------------------------------------------
train_target = pd.read_csv(r"C:\Users\user\OneDrive\Desktop\Claims-Fraud-Detection-XGBoost\data\Train-1542865627584.csv")                 # Provider, PotentialFraud
beneficiary  = pd.read_csv(r"C:\Users\user\OneDrive\Desktop\Claims-Fraud-Detection-XGBoost\data\Train_Beneficiarydata-1542865627584.csv") # 1 row per patient
inpatient    = pd.read_csv(r"C:\Users\user\OneDrive\Desktop\Claims-Fraud-Detection-XGBoost\data\Train_Inpatientdata-1542865627584.csv")   # 1 row per hospital claim
outpatient   = pd.read_csv(r"C:\Users\user\OneDrive\Desktop\Claims-Fraud-Detection-XGBoost\data\Train_Outpatientdata-1542865627584.csv")  # 1 row per clinic claim

print("Raw shapes:")
print("  Train (target)  :", train_target.shape)
print("  Beneficiary     :", beneficiary.shape)
print("  Inpatient       :", inpatient.shape)
print("  Outpatient      :", outpatient.shape)

# -----------------------------------------------------------------
# 2. CLEAN THE BENEFICIARY (PATIENT) TABLE
# -----------------------------------------------------------------
# DOB -> Age. We compute age as of the latest claim date seen anywhere in
# the data (a common reference point), since we don't have a fixed "today".
beneficiary['DOB'] = pd.to_datetime(beneficiary['DOB'])
beneficiary['DOD'] = pd.to_datetime(beneficiary['DOD'])

# Reference date = the latest date seen across claims (defined after we load claims dates below)
all_dates = pd.concat([
    pd.to_datetime(inpatient['ClaimEndDt']),
    pd.to_datetime(outpatient['ClaimEndDt'])
])
reference_date = all_dates.max()

beneficiary['Age'] = ((reference_date - beneficiary['DOB']).dt.days / 365.25).round(1)

# DOD is 99% missing -> that's expected (most patients are alive).
# Turn it into a simple flag instead of trying to impute a fake death date.
beneficiary['IsDead'] = beneficiary['DOD'].notnull().astype(int)

# RenalDiseaseIndicator comes in as text '0' / 'Y' -> convert to clean 0/1
beneficiary['RenalDiseaseIndicator'] = beneficiary['RenalDiseaseIndicator'].map({'0': 0, 'Y': 1}).fillna(0).astype(int)

# Drop the raw date columns now that we've extracted Age / IsDead from them
beneficiary = beneficiary.drop(columns=['DOB', 'DOD'])

# ChronicCond_* columns come as 1 (Yes) / 2 (No) -> convert to clean 0/1 flags
chronic_cols = [c for c in beneficiary.columns if c.startswith('ChronicCond_')]
for c in chronic_cols:
    beneficiary[c] = beneficiary[c].map({1: 1, 2: 0})

print("\nBeneficiary cleaned. Missing values left:")
print(beneficiary.isnull().sum()[beneficiary.isnull().sum() > 0])

# -----------------------------------------------------------------
# 3. CLEAN THE CLAIMS TABLES (Inpatient & Outpatient)
# -----------------------------------------------------------------
def clean_claims(df, is_inpatient):
    df = df.copy()

    # --- Dates -> duration features ---
    df['ClaimStartDt'] = pd.to_datetime(df['ClaimStartDt'])
    df['ClaimEndDt']   = pd.to_datetime(df['ClaimEndDt'])
    df['ClaimDuration'] = (df['ClaimEndDt'] - df['ClaimStartDt']).dt.days

    if is_inpatient:
        df['AdmissionDt'] = pd.to_datetime(df['AdmissionDt'])
        df['DischargeDt'] = pd.to_datetime(df['DischargeDt'])
        df['HospitalStayDuration'] = (df['DischargeDt'] - df['AdmissionDt']).dt.days
        df = df.drop(columns=['AdmissionDt', 'DischargeDt'])
    else:
        # Outpatient claims have no hospital stay
        df['HospitalStayDuration'] = 0

    df = df.drop(columns=['ClaimStartDt', 'ClaimEndDt'])

    # --- Diagnosis / procedure code columns: mostly empty, high-cardinality codes.
    # Instead of one-hot encoding hundreds of rare codes, convert presence -> COUNTS.
    diag_cols = [c for c in df.columns if c.startswith('ClmDiagnosisCode_')]
    proc_cols = [c for c in df.columns if c.startswith('ClmProcedureCode_')]
    df['NumDiagnosisCodes'] = df[diag_cols].notnull().sum(axis=1)
    df['NumProcedureCodes'] = df[proc_cols].notnull().sum(axis=1)
    cols_to_drop = diag_cols + proc_cols + ['ClmAdmitDiagnosisCode']
    if is_inpatient:
        cols_to_drop += ['DiagnosisGroupCode']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

    # --- Physician columns: mostly IDs with many missing values.
    # Convert to "how many physicians were involved in this claim" (0-3).
    phys_cols = ['AttendingPhysician', 'OperatingPhysician', 'OtherPhysician']
    df['NumPhysicians'] = df[phys_cols].notnull().sum(axis=1)
    df = df.drop(columns=phys_cols)

    # --- DeductibleAmtPaid: a few missing -> fill with median (claims-level median) ---
    df['DeductibleAmtPaid'] = df['DeductibleAmtPaid'].fillna(df['DeductibleAmtPaid'].median())

    # --- Drop ClaimID: unique identifier, no predictive value on its own ---
    df = df.drop(columns=['ClaimID'])

    df['ClaimType'] = 'Inpatient' if is_inpatient else 'Outpatient'
    return df

inpatient_clean  = clean_claims(inpatient,  is_inpatient=True)
outpatient_clean = clean_claims(outpatient, is_inpatient=False)

print("\nInpatient cleaned shape :", inpatient_clean.shape)
print("Outpatient cleaned shape:", outpatient_clean.shape)

# -----------------------------------------------------------------
# 4. COMBINE INPATIENT + OUTPATIENT INTO ONE CLAIMS TABLE
# -----------------------------------------------------------------
common_cols = list(set(inpatient_clean.columns) & set(outpatient_clean.columns))
all_claims = pd.concat(
    [inpatient_clean[common_cols], outpatient_clean[common_cols]],
    ignore_index=True
)
print("\nCombined claims shape:", all_claims.shape)
print("Duplicate claim rows:", all_claims.duplicated().sum())
all_claims = all_claims.drop_duplicates()

# -----------------------------------------------------------------
# 5. ATTACH BENEFICIARY (PATIENT) INFO TO EACH CLAIM
# -----------------------------------------------------------------
claims_with_bene = all_claims.merge(beneficiary, on='BeneID', how='left')
print("Claims + Beneficiary merged shape:", claims_with_bene.shape)
print("Missing values after merge:")
print(claims_with_bene.isnull().sum()[claims_with_bene.isnull().sum() > 0])

# -----------------------------------------------------------------
# 6. AGGREGATE CLAIMS -> ONE ROW PER PROVIDER
# -----------------------------------------------------------------
agg_dict = {
    'ClaimDuration': ['mean', 'max'],
    'HospitalStayDuration': ['mean', 'max'],
    'InscClaimAmtReimbursed': ['sum', 'mean', 'max'],
    'DeductibleAmtPaid': ['sum', 'mean'],
    'NumDiagnosisCodes': ['mean', 'max'],
    'NumProcedureCodes': ['mean', 'max'],
    'NumPhysicians': 'mean',
    'Age': 'mean',
    'IsDead': 'sum',
    'RenalDiseaseIndicator': 'sum',
    'ChronicCond_Alzheimer': 'sum',
    'ChronicCond_Heartfailure': 'sum',
    'ChronicCond_KidneyDisease': 'sum',
    'ChronicCond_Cancer': 'sum',
    'ChronicCond_ObstrPulmonary': 'sum',
    'ChronicCond_Depression': 'sum',
    'ChronicCond_Diabetes': 'sum',
    'ChronicCond_IschemicHeart': 'sum',
    'ChronicCond_Osteoporasis': 'sum',
    'ChronicCond_rheumatoidarthritis': 'sum',
    'ChronicCond_stroke': 'sum',
    'BeneID': 'nunique',       # number of unique patients seen
}

provider_agg = claims_with_bene.groupby('Provider').agg(agg_dict)
provider_agg.columns = ['_'.join(col).strip('_') for col in provider_agg.columns]
provider_agg = provider_agg.rename(columns={'BeneID_nunique': 'NumUniquePatients'})

# Claim counts and inpatient/outpatient mix per provider
claim_counts = claims_with_bene.groupby('Provider').size().rename('TotalClaims')
ip_counts = claims_with_bene[claims_with_bene['ClaimType'] == 'Inpatient'].groupby('Provider').size().rename('NumInpatientClaims')
op_counts = claims_with_bene[claims_with_bene['ClaimType'] == 'Outpatient'].groupby('Provider').size().rename('NumOutpatientClaims')

provider_agg = provider_agg.join([claim_counts, ip_counts, op_counts])
provider_agg[['NumInpatientClaims', 'NumOutpatientClaims']] = provider_agg[['NumInpatientClaims', 'NumOutpatientClaims']].fillna(0)
provider_agg['InpatientRatio'] = provider_agg['NumInpatientClaims'] / provider_agg['TotalClaims']

provider_agg = provider_agg.reset_index()

print("\nProvider-level aggregated shape:", provider_agg.shape)

# -----------------------------------------------------------------
# 7. ATTACH THE TARGET (PotentialFraud) FROM Train.csv
# -----------------------------------------------------------------
final_df = train_target.merge(provider_agg, on='Provider', how='left')
print("\nFinal provider-level dataset shape:", final_df.shape)
print("Providers in Train.csv with NO claims found (all-NaN rows):", final_df['TotalClaims'].isnull().sum())

# -----------------------------------------------------------------
# 8. FINAL MISSING VALUE PASS (numeric -> median, categorical -> mode/Unknown)
# -----------------------------------------------------------------
print("\nMissing values before final imputation:")
miss = final_df.isnull().sum()
print(miss[miss > 0])

numeric_cols = final_df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = final_df.select_dtypes(include=['object']).columns.tolist()
categorical_cols = [c for c in categorical_cols if c not in ['Provider', 'PotentialFraud']]

for c in numeric_cols:
    if final_df[c].isnull().any():
        final_df[c] = final_df[c].fillna(final_df[c].median())

for c in categorical_cols:
    if final_df[c].isnull().any():
        mode_val = final_df[c].mode()
        final_df[c] = final_df[c].fillna(mode_val.iloc[0] if len(mode_val) else 'Unknown')

print("\nMissing values after final imputation:", final_df.isnull().sum().sum())

# -----------------------------------------------------------------
# 9. REMOVE DUPLICATE PROVIDER ROWS (should be none, but check)
# -----------------------------------------------------------------
dupes = final_df.duplicated(subset=['Provider']).sum()
print("Duplicate Provider rows:", dupes)
final_df = final_df.drop_duplicates(subset=['Provider'])

# -----------------------------------------------------------------
# 10. SAVE THE CLEANED, PROVIDER-LEVEL DATASET
# -----------------------------------------------------------------
final_df.to_csv("C:\\Users\\user\\OneDrive\\Desktop\\CTS_PROJ_XGBOOST\\clean_provider_data.csv", index=False)
print("\nSaved cleaned dataset -> clean_provider_data.csv")
print("Final shape:", final_df.shape)
print("Columns:", list(final_df.columns))
print("\nSample rows:")
print(final_df.head(5))

print("\nTarget distribution in cleaned dataset:")
print(final_df['PotentialFraud'].value_counts())
print(final_df['PotentialFraud'].value_counts(normalize=True).round(3))