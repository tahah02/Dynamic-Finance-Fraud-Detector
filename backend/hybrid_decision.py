import os
import pickle
import joblib
import pandas as pd
from backend.rules_engine import evaluate_transactions
from keras.models import load_model

# ===================== PATHS =====================
FEATURE_ENGINEERED_PATH = os.path.join("data", "engineered_transaction_features.csv")
IF_MODEL_PATH = os.path.join("backend", "models", "isolation_forest.pkl")
AE_MODEL_PATH = os.path.join("backend", "models", "autoencoder.h5")
SCALER_PATH = os.path.join("backend", "models", "scaler.save")
OUTPUT_PATH = os.path.join("data", "hybrid_decision_output.csv")


# ===================== LOAD MODELS =====================
def load_models():
    # Isolation Forest
    with open(IF_MODEL_PATH, "rb") as f:
        if_model = pickle.load(f)

    # Autoencoder
    ae_model = load_model(AE_MODEL_PATH, compile=False)

    # Scaler
    scaler = joblib.load(SCALER_PATH)

    return if_model, ae_model, scaler


# ===================== MODEL SCORING =====================
def get_model_scores(df, if_model, ae_model, scaler):
    # Ensure features match training columns
    expected_features = list(scaler.feature_names_in_)
    for col in expected_features:
        if col not in df.columns:
            df[col] = 0

    features = df[expected_features].apply(pd.to_numeric, errors="coerce").fillna(0)
    features_scaled = scaler.transform(features)

    # Isolation Forest (higher = anomaly)
    df['if_score'] = -if_model.decision_function(features_scaled)

    # Autoencoder reconstruction error
    recon = ae_model.predict(features_scaled, verbose=0)
    df['ae_score'] = ((features_scaled - recon) ** 2).mean(axis=1)

    return df


# ===================== HYBRID DECISION =====================
def hybrid_decision(df: pd.DataFrame) -> pd.DataFrame:
    # 1. Apply upgraded rules engine (velocity, rolling stats, audit logs)
    df = evaluate_transactions(df)

    # 2. Load models
    if_model, ae_model, scaler = load_models()

    # 3. Compute model anomaly scores
    df = get_model_scores(df, if_model, ae_model, scaler)

    # 4. Combine rules + ML for hybrid recommendation
    df['hybrid_recommendation'] = df.apply(
        lambda row: "User Approval Required"
        if row['flagged']
        or row['if_score'] > df['if_score'].quantile(0.95)
        or row['ae_score'] > df['ae_score'].quantile(0.95)
        else "Clear",
        axis=1
    )

    return df


# ===================== MAIN EXECUTION =====================
if __name__ == "__main__":
    # Load feature-engineered data
    df = pd.read_csv(FEATURE_ENGINEERED_PATH)

    # Run hybrid decision
    df_result = hybrid_decision(df)

    # Save results
    df_result.to_csv(OUTPUT_PATH, index=False)
    print(f"Hybrid decision completed and saved as '{OUTPUT_PATH}'")
