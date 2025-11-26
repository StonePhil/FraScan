# src/predict.py
import joblib
import pandas as pd
from features import create_features

# Load the model you just trained
model = joblib.load("models/fraud_model_final.pkl")
features_list = joblib.load("models/features_list.pkl")
user_profiles = joblib.load("models/user_profile_snapshot.pkl").set_index('cst_dim_id')

def predict_proba(new_transactions_df: pd.DataFrame, threshold: float = 0.90):
    """
    Input: raw new transactions (same columns as data2.csv, without 'target' column optional)
    Output: same dataframe + fraud_probability + block_recommended
    """
    df = create_features(new_transactions_df.copy(), user_profiles)
    X = df[features_list]
    proba = model.predict(X)
    
    df["fraud_probability"] = proba
    df["block_recommended"] = (proba >= threshold).astype(int)
    return df