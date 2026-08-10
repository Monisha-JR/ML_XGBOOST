"""
STEP 2 — TRAIN / VALIDATION SPLIT (STRATIFIED) + IMBALANCE CHECK
===================================================================
Goal of this script (Part 2, as requested):
  - Load the cleaned provider-level dataset from Step 1
  - Split it into 80% train / 20% validation
  - Use STRATIFIED splitting so PotentialFraud's Yes/No ratio is preserved
    in both the train set and the validation set (not artificially forced
    to 50/50 -- that would throw away real data)
  - Prove the split worked by comparing fraud percentages side by side
  - Report the overall class imbalance (to be handled later via
    class_weight="balanced" during model training, not by resampling)
"""

import pandas as pd
from sklearn.model_selection import train_test_split

pd.set_option('display.width', 160)

# -----------------------------------------------------------------
# 1. LOAD THE CLEANED DATASET FROM STEP 1
# -----------------------------------------------------------------
df = pd.read_csv(r"C:\Users\user\OneDrive\Desktop\CTS_PROJ_XGBOOST\clean_provider_data.csv")
print("Loaded clean_provider_data.csv -> shape:", df.shape)

# -----------------------------------------------------------------
# 2. CHECK OVERALL CLASS IMBALANCE (before splitting)
# -----------------------------------------------------------------
print("\n" + "="*55)
print("OVERALL CLASS DISTRIBUTION (before split)")
print("="*55)
overall_counts = df['PotentialFraud'].value_counts()
overall_pct = df['PotentialFraud'].value_counts(normalize=True) * 100
for cls in overall_counts.index:
    print(f"  {cls:5s}: {overall_counts[cls]:5d} providers  ({overall_pct[cls]:.2f}%)")

imbalance_ratio = overall_counts.max() / overall_counts.min()
print(f"\n  Imbalance ratio (majority:minority) = {imbalance_ratio:.1f} : 1")
if imbalance_ratio > 3:
    print("  -> Dataset IS imbalanced. We'll handle this with class_weight='balanced'")
    print("     when training the Random Forest (not by resampling here).")
else:
    print("  -> Dataset is roughly balanced.")

# -----------------------------------------------------------------
# 3. SEPARATE FEATURES (X) AND TARGET (y)
# -----------------------------------------------------------------
# NOTE: 'Provider' is an identifier, not a predictive feature, so it is
# kept aside (not used as a model input) but we still track it for reference.
X = df.drop(columns=['PotentialFraud'])
y = df['PotentialFraud']

# -----------------------------------------------------------------
# 4. STRATIFIED 80/20 SPLIT
# -----------------------------------------------------------------
# stratify=y tells sklearn: "whatever the Yes/No ratio is overall,
# preserve that SAME ratio inside both the train set and the validation set."
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,     # fixed seed -> reproducible split every time we re-run this
    stratify=y
)

print("\n" + "="*55)
print("SPLIT RESULT")
print("="*55)
print(f"  Train set      : {X_train.shape[0]} providers")
print(f"  Validation set : {X_val.shape[0]} providers")

# -----------------------------------------------------------------
# 5. VERIFY: DOES EACH SPLIT CONTAIN BOTH CLASSES, WITH SIMILAR RATIOS?
# -----------------------------------------------------------------
def class_breakdown(y_subset, name):
    counts = y_subset.value_counts()
    pct = y_subset.value_counts(normalize=True) * 100
    print(f"\n  {name}:")
    for cls in counts.index:
        print(f"    {cls:5s}: {counts[cls]:5d}  ({pct[cls]:.2f}%)")
    return pct

print("\n" + "="*55)
print("CLASS DISTRIBUTION -- TRAIN vs VALIDATION")
print("="*55)
train_pct = class_breakdown(y_train, "TRAIN")
val_pct   = class_breakdown(y_val, "VALIDATION")

# -----------------------------------------------------------------
# 6. COMPARE THE TWO RATIOS DIRECTLY -- THIS IS THE "NO BIG DIFFERENCE" CHECK
# -----------------------------------------------------------------
print("\n" + "="*55)
print("DOES THE FRAUD RATIO MATCH BETWEEN TRAIN AND VALIDATION?")
print("="*55)
for cls in overall_counts.index:
    diff = abs(train_pct[cls] - val_pct[cls])
    print(f"  {cls:5s} -> Train: {train_pct[cls]:.2f}%   Validation: {val_pct[cls]:.2f}%   "
          f"Difference: {diff:.2f} percentage points")

max_diff = max(abs(train_pct[cls] - val_pct[cls]) for cls in overall_counts.index)
print(f"\n  Max difference across classes: {max_diff:.2f} percentage points")
if max_diff < 1.0:
    print("  -> PASS: Stratified split worked correctly. Train and validation")
    print("           have essentially the same fraud/not-fraud proportions.")
else:
    print("  -> WARNING: Unexpectedly large gap between train and validation ratios.")

# -----------------------------------------------------------------
# 7. SAVE THE SPLIT DATASETS FOR THE NEXT STEP (MODEL TRAINING)
# -----------------------------------------------------------------
# train_split/ and validation_split/ are FOLDERS, each containing two files:
#   fraud_records.csv      -> only PotentialFraud == 'Yes' rows
#   not_fraud_records.csv  -> only PotentialFraud == 'No'  rows
import os

BASE_DIR = r"C:\Users\user\OneDrive\Desktop\CTS_PROJ_XGBOOST"   # <-- change this if your project folder moves

train_df = X_train.copy()
train_df['PotentialFraud'] = y_train
val_df = X_val.copy()
val_df['PotentialFraud'] = y_val

train_dir = os.path.join(BASE_DIR, 'train_split')
val_dir   = os.path.join(BASE_DIR, 'validation_split')
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

train_fraud     = train_df[train_df['PotentialFraud'] == 'Yes']
train_not_fraud = train_df[train_df['PotentialFraud'] == 'No']
val_fraud       = val_df[val_df['PotentialFraud'] == 'Yes']
val_not_fraud   = val_df[val_df['PotentialFraud'] == 'No']

train_fraud.to_csv(os.path.join(train_dir, 'fraud_records.csv'), index=False)
train_not_fraud.to_csv(os.path.join(train_dir, 'not_fraud_records.csv'), index=False)
val_fraud.to_csv(os.path.join(val_dir, 'fraud_records.csv'), index=False)
val_not_fraud.to_csv(os.path.join(val_dir, 'not_fraud_records.csv'), index=False)

print("\nSaved:")
print("  train_split/fraud_records.csv          ->", train_fraud.shape)
print("  train_split/not_fraud_records.csv      ->", train_not_fraud.shape)
print("  validation_split/fraud_records.csv     ->", val_fraud.shape)
print("  validation_split/not_fraud_records.csv ->", val_not_fraud.shape)