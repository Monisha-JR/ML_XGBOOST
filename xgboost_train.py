"""
STEP 3 — TRAIN XGBOOST + EVALUATE
=================================

Goal:
  - Load train and validation data from Step 2
  - Combine fraud and non-fraud records
  - Separate features and target
  - Encode PotentialFraud: Yes -> 1, No -> 0
  - Build preprocessing pipeline
  - Calculate scale_pos_weight for class imbalance
  - Train XGBoost using gradient boosting
  - Evaluate using Accuracy, Precision, Recall, F1, ROC-AUC
  - Display confusion matrix and classification report
  - Show feature importance
  - Save the trained XGBoost pipeline
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

pd.set_option('display.width', 160)


# -----------------------------------------------------------------
# 1. LOAD TRAIN AND VALIDATION DATA
# -----------------------------------------------------------------

train_df = pd.concat([
    pd.read_csv('train_split/fraud_records.csv'),
    pd.read_csv('train_split/not_fraud_records.csv')
], ignore_index=True)

val_df = pd.concat([
    pd.read_csv('validation_split/fraud_records.csv'),
    pd.read_csv('validation_split/not_fraud_records.csv')
], ignore_index=True)


# Shuffle the rows

train_df = train_df.sample(
    frac=1.0,
    random_state=42
).reset_index(drop=True)

val_df = val_df.sample(
    frac=1.0,
    random_state=42
).reset_index(drop=True)


print("Train split shape     :", train_df.shape)
print("Validation split shape:", val_df.shape)


# -----------------------------------------------------------------
# 2. SEPARATE FEATURES (X) AND TARGET (y)
# -----------------------------------------------------------------

TARGET_COL = 'PotentialFraud'
ID_COL = 'Provider'


X_train = train_df.drop(
    columns=[TARGET_COL, ID_COL]
)

y_train_raw = train_df[TARGET_COL]


X_val = val_df.drop(
    columns=[TARGET_COL, ID_COL]
)

y_val_raw = val_df[TARGET_COL]


# -----------------------------------------------------------------
# 3. ENCODE TARGET
# -----------------------------------------------------------------

# Yes = Fraud = 1
# No  = Not Fraud = 0

y_train = y_train_raw.map({
    'Yes': 1,
    'No': 0
})

y_val = y_val_raw.map({
    'Yes': 1,
    'No': 0
})


print("\nTarget encoding:")
print("  Yes (Fraud)     -> 1")
print("  No  (Not Fraud) -> 0")


# -----------------------------------------------------------------
# 4. CHECK CLASS DISTRIBUTION
# -----------------------------------------------------------------

print("\n" + "=" * 60)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 60)

train_counts = y_train.value_counts()

num_not_fraud = train_counts.get(0, 0)
num_fraud = train_counts.get(1, 0)

print(f"  Not Fraud : {num_not_fraud}")
print(f"  Fraud     : {num_fraud}")


fraud_percentage = (
    num_fraud / len(y_train)
) * 100

not_fraud_percentage = (
    num_not_fraud / len(y_train)
) * 100


print(f"\n  Not Fraud percentage : {not_fraud_percentage:.2f}%")
print(f"  Fraud percentage     : {fraud_percentage:.2f}%")


# -----------------------------------------------------------------
# 5. CALCULATE CLASS IMBALANCE WEIGHT
# -----------------------------------------------------------------

# XGBoost uses scale_pos_weight instead of
# Random Forest's class_weight='balanced'.

scale_pos_weight = num_not_fraud / num_fraud


print("\n" + "=" * 60)
print("CLASS IMBALANCE")
print("=" * 60)

print(
    f"  scale_pos_weight = "
    f"{scale_pos_weight:.2f}"
)

print(
    "\n  Meaning:"
    "\n  XGBoost will give more importance to the"
    "\n  minority Fraud class during training."
)


# -----------------------------------------------------------------
# 6. IDENTIFY NUMERIC AND CATEGORICAL FEATURES
# -----------------------------------------------------------------

numeric_features = X_train.select_dtypes(
    include=[np.number]
).columns.tolist()

categorical_features = [
    c for c in X_train.columns
    if c not in numeric_features
]


print("\n" + "=" * 60)
print("FEATURE TYPES")
print("=" * 60)

print(
    "Numeric features    :",
    len(numeric_features)
)

print(
    "Categorical features:",
    len(categorical_features)
)

if categorical_features:
    print(
        "Categorical columns:",
        categorical_features
    )


# -----------------------------------------------------------------
# 7. BUILD PREPROCESSING PIPELINE
# -----------------------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[

        (
            'num',
            'passthrough',
            numeric_features
        ),

        (
            'cat',
            OneHotEncoder(
                handle_unknown='ignore'
            ),
            categorical_features
        )
    ]
)


# -----------------------------------------------------------------
# 8. BUILD XGBOOST MODEL
# -----------------------------------------------------------------

xgb_model = XGBClassifier(

    # Number of boosting rounds / trees
    n_estimators=300,

    # How strongly each new tree contributes
    learning_rate=0.05,

    # Maximum depth of each tree
    max_depth=6,

    # Minimum child weight
    min_child_weight=1,

    # Randomly sample rows for each boosting round
    subsample=0.8,

    # Randomly sample features for each tree
    colsample_bytree=0.8,

    # Minimum loss reduction required for a split
    gamma=0,

    # L1 regularization
    reg_alpha=0,

    # L2 regularization
    reg_lambda=1,

    # Handle class imbalance
    scale_pos_weight=scale_pos_weight,

    # Binary classification
    objective='binary:logistic',

    # Evaluation metric
    eval_metric='logloss',

    # Reproducibility
    random_state=42,

    # Use all CPU cores
    n_jobs=-1,

    # Histogram-based tree construction
    tree_method='hist'
)


# -----------------------------------------------------------------
# 9. BUILD COMPLETE PIPELINE
# -----------------------------------------------------------------

pipeline = Pipeline(
    steps=[

        (
            'preprocessor',
            preprocessor
        ),

        (
            'classifier',
            xgb_model
        )
    ]
)


# -----------------------------------------------------------------
# 10. TRAIN XGBOOST
# -----------------------------------------------------------------

print("\n" + "=" * 60)
print("TRAINING XGBOOST")
print("=" * 60)

pipeline.fit(
    X_train,
    y_train
)

print(
    "\nXGBoost trained successfully on",
    X_train.shape[0],
    "providers."
)


# -----------------------------------------------------------------
# 11. PREDICT ON VALIDATION DATA
# -----------------------------------------------------------------

y_val_pred = pipeline.predict(X_val)

# Probability of Fraud
y_val_proba = pipeline.predict_proba(X_val)[:, 1]


# -----------------------------------------------------------------
# 12. CALCULATE EVALUATION METRICS
# -----------------------------------------------------------------

accuracy = accuracy_score(
    y_val,
    y_val_pred
)

precision = precision_score(
    y_val,
    y_val_pred,
    zero_division=0
)

recall = recall_score(
    y_val,
    y_val_pred,
    zero_division=0
)

f1 = f1_score(
    y_val,
    y_val_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_val,
    y_val_proba
)

cm = confusion_matrix(
    y_val,
    y_val_pred
)

# -----------------------------------------------------------------
# 13. PERFORMANCE METRICS GRAPH
# -----------------------------------------------------------------

metrics = {
    'Accuracy': accuracy,
    'Precision': precision,
    'Recall': recall,
    'F1-Score': f1,
    'ROC-AUC': roc_auc
}

plt.figure(figsize=(9, 6))

bars = plt.bar(
    metrics.keys(),
    metrics.values()
)

plt.title('XGBoost Model Performance')
plt.xlabel('Evaluation Metrics')
plt.ylabel('Score')
plt.ylim(0, 1)

# Display value on top of each bar
for bar, value in zip(bars, metrics.values()):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.02,
        f'{value:.2%}',
        ha='center',
        fontweight='bold'
    )

plt.grid(
    axis='y',
    linestyle='--',
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    'xgboost_performance.png',
    dpi=300
)

# NOTE: plt.show() was replaced with plt.close().
# plt.show() opens a blocking window and pauses the script until you close
# it manually - that's why training looked like it "wasn't stopping."
# The chart is still saved to xgboost_performance.png either way.
plt.close()

# -----------------------------------------------------------------
# 13. DISPLAY RESULTS
# -----------------------------------------------------------------

print("\n" + "=" * 60)
print("XGBOOST VALIDATION METRICS")
print("=" * 60)

print(f"  Accuracy : {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall   : {recall:.4f}")
print(f"  F1-score : {f1:.4f}")
print(f"  ROC-AUC  : {roc_auc:.4f}")


# -----------------------------------------------------------------
# 14. CONFUSION MATRIX
# -----------------------------------------------------------------

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(
    "                 Predicted No   Predicted Yes"
)

print(
    f"  Actual No       "
    f"{cm[0][0]:>8d}       "
    f"{cm[0][1]:>8d}"
)

print(
    f"  Actual Yes      "
    f"{cm[1][0]:>8d}       "
    f"{cm[1][1]:>8d}"
)


# -----------------------------------------------------------------
# 15. CLASSIFICATION REPORT
# -----------------------------------------------------------------

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_val,
        y_val_pred,
        target_names=[
            'No (not fraud)',
            'Yes (fraud)'
        ],
        zero_division=0
    )
)


# -----------------------------------------------------------------
# 16. ACCURACY BASELINE
# -----------------------------------------------------------------

baseline_accuracy = (
    y_val == 0
).mean()


print("=" * 60)
print("WHY ACCURACY ALONE IS NOT ENOUGH")
print("=" * 60)

print(
    f"  Predicting 'No' for everyone would give "
    f"{baseline_accuracy:.2%} accuracy."
)

print(
    "\n  But such a model would catch ZERO fraud cases."
)

print(
    "\n  Therefore, for fraud detection we focus more on:"
)

print(
    "    Recall    -> How many actual fraud cases were caught?"
)

print(
    "    Precision -> How many predicted fraud cases were actually fraud?"
)

print(
    "    F1-score  -> Balance between Precision and Recall"
)

print(
    "    ROC-AUC   -> Overall ability to separate fraud from non-fraud"
)


# -----------------------------------------------------------------
# 17. FEATURE IMPORTANCE
# -----------------------------------------------------------------

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)


ohe_feature_names = []

if categorical_features:

    ohe = (
        pipeline
        .named_steps['preprocessor']
        .named_transformers_['cat']
    )

    ohe_feature_names = list(
        ohe.get_feature_names_out(
            categorical_features
        )
    )


all_feature_names = (
    numeric_features +
    ohe_feature_names
)


importances = (
    pipeline
    .named_steps['classifier']
    .feature_importances_
)


feat_imp_df = pd.DataFrame({

    'feature': all_feature_names,

    'importance': importances

}).sort_values(
    'importance',
    ascending=False
)


print(
    feat_imp_df.head(15).to_string(
        index=False
    )
)


# -----------------------------------------------------------------
# 18. SAVE FEATURE IMPORTANCES
# -----------------------------------------------------------------

feat_imp_df.to_csv(
    'xgb_feature_importances.csv',
    index=False
)


# -----------------------------------------------------------------
# 19. SAVE TRAINED MODEL
# -----------------------------------------------------------------

joblib.dump(
    pipeline,
    'xgb_pipeline_validation_stage.joblib'
)


print("\n" + "=" * 60)
print("FILES SAVED")
print("=" * 60)

print(
    "  xgb_feature_importances.csv"
)

print(
    "  xgb_pipeline_validation_stage.joblib"
)

print("\nXGBoost training completed successfully!")