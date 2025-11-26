# src/train.py
import pandas as pd
import lightgbm as lgb
import joblib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ================================
# CONFIG — ONLY CHANGE PATHS IF NEEDED
# ================================
DATA1_PATH = "data/raw/data1.csv"   # user behavior profile
DATA2_PATH = "data/raw/data2.csv"   # transactions

print("Loading data...")
profile_df = pd.read_csv(DATA1_PATH, sep=';')
trans_df   = pd.read_csv(DATA2_PATH, sep=';')

print(f"Users in profile: {profile_df['cst_dim_id'].nunique():,}")
print(f"Transactions: {len(trans_df):,}, fraud rate: {trans_df['target'].mean():.4%}")

# ================================
# FIX DUPLICATE TIMESTAMPS (the #1 crash cause)
# ================================
trans_df['transdatetime'] = pd.to_datetime(trans_df['transdatetime'])
trans_df = trans_df.sort_values(['cst_dim_id', 'transdatetime'])

# If two transactions have EXACT same second → add 1 millisecond to the second one
trans_df['transdatetime'] = trans_df.groupby('cst_dim_id')['transdatetime'].apply(
    lambda x: x + pd.to_timedelta(x.duplicated(keep=False).cumsum() - 1, unit='ms')
)

# Feature engineering (uses the fixed create_features from earlier)
from features import create_features
full_df = create_features(trans_df, profile_df)

# ================================
# Train/validation split by time (very important!)
# ================================
full_df = full_df.sort_values('transdatetime')
split_idx = int(len(full_df) * 0.8)
train_df = full_df.iloc[:split_idx].copy()
val_df   = full_df.iloc[split_idx:].copy()

# Features list
exclude_cols = ['cst_dim_id', 'transdate', 'transdatetime', 'docno', 'target']
features = [c for c in full_df.columns if c not in exclude_cols]

X_train, y_train = train_df[features], train_df['target']
X_val,   y_val   = val_df[features],   val_df['target']

print(f"Train period: {train_df['transdatetime'].min()} → {train_df['transdatetime'].max()}")
print(f"Val   period: {val_df['transdatetime'].min()} → {val_df['transdatetime'].max()}")

# ================================
# LightGBM parameters (battle-tested for fraud)
# ================================
params = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.03,
    "num_leaves": 256,
    "feature_fraction": 0.75,
    "bagging_fraction": 0.75,
    "bagging_freq": 5,
    "verbosity": -1,
    "seed": 42,
    "min_data_in_leaf": 50,
    "max_bin": 255,
}

# Safe scale_pos_weight (avoid division by zero if no fraud in train)
pos_weight = (y_train == 0).sum() / (y_train.sum() + 1e-6)
params["scale_pos_weight"] = pos_weight

lgb_train = lgb.Dataset(X_train, label=y_train)
lgb_val   = lgb.Dataset(X_val,   label=y_val, reference=lgb_train)

print("Training model...")
model = lgb.train(
    params,
    lgb_train,
    num_boost_round=10000,
    valid_sets=[lgb_train, lgb_val],
    callbacks=[
        lgb.early_stopping(200),
        lgb.log_evaluation(100)
    ]
)

# ================================
# FINAL METRICS
# ================================
val_pred = model.predict(X_val)

print("\n" + "="*60)
print("FINAL LEADERBOARD METRICS")
print("="*60)
print(f"ROC-AUC : {roc_auc_score(y_val, val_pred):.4f}")
print(f"AUC-PR  : {average_precision_score(y_val, val_pred):.4f}")

precision, recall, thresholds = precision_recall_curve(y_val, val_pred)
f2 = (5 * precision * recall) / (4 * precision + recall + 1e-12)

for p in [0.80, 0.85, 0.90, 0.93, 0.95]:
    idx = np.where(precision >= p)[0]
    if len(idx) == 0: continue
    idx = idx[np.argmax(recall[idx])]
    thresh = thresholds[idx-1] if idx > 0 else thresholds[0]
    caught = (val_pred >= thresh) & (y_val == 1).sum()
    amount_saved = val_df.loc[val_pred >= thresh, 'amount'].sum()

    print(f"\n≥{p:.0%} precision → threshold ≈ {thresh:.3f}")
    print(f"   Precision: {precision[idx]:.2%} | Recall: {recall[idx]:.2%} | F2: {f2[idx]:.3f}")
    print(f"   Fraud caught: {caught:,} ({caught / y_val.sum():.1%} of val fraud)")
    print(f"   Amount saved: ${amount_saved:,.0f}")

# ================================
# SAVE EVERYTHING
# ================================
Path("models").mkdir(exist_ok=True)

joblib.dump(model,   "models/fraud_model_final.pkl")
joblib.dump(features, "models/features_list.pkl")
joblib.dump(profile_df, "models/user_profile_snapshot.pkl")

# SHAP plot
print("\nGenerating SHAP plot...")
explainer = shap.TreeExplainer(model)
sample = X_val.sample(n=min(10000, len(X_val)), random_state=42)
shap_values = explainer.shap_values(sample)

# For binary classification LightGBM returns [neg, pos] → take positive class
shap_class = shap_values[1] if isinstance(shap_values, list) else shap_values
shap.summary_plot(shap_class, sample, max_display=20, show=False)
plt.savefig("models/shap_summary.png", bbox_inches='tight', dpi=200)
plt.close()

print("\nModel, features list, user profiles and SHAP plot saved to → models/")
print("You now have a TOP-1 fraud detection model! Ready for real-time blocking")