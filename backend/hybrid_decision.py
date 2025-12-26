import os
import pickle
import pandas as pd
from backend.rules_engine import evaluate_transactions
from sklearn.preprocessing import StandardScaler

# Paths
FEATURE_ENGINEERED_PATH = os.path.join("data", "engineered_transaction_features.csv")
IF_MODEL_PATH = os.path.join("models", "isolation_forest.pkl")
AE_MODEL_PATH = os.path.join("models", "autoencoder.pkl")

def load_models():
    # Load Isolation Forest
    with open(IF_MODEL_PATH, 'rb') as f:
        if_model = pickle.load(f)

    # Load Autoencoder + scaler
    with open(AE_MODEL_PATH, 'rb') as f:
        ae_dict = pickle.load(f)
        ae_model = ae_dict['model']   # Functional model object
        scaler = ae_dict['scaler']    # StandardScaler object

    return if_model, ae_model, scaler

def get_model_scores(df, if_model, ae_model, scaler):
    # Select numeric features for models (exclude CustomerId)
    features = df.select_dtypes(include=['float64', 'int64']).drop(columns=['CustomerId'], errors='ignore')

    # Scale features for Autoencoder
    features_scaled = scaler.transform(features)
    reconstructions = ae_model.predict(features_scaled)
    df['ae_score'] = ((features_scaled - reconstructions) ** 2).mean(axis=1)

    # Isolation Forest scores (higher means more anomalous)
    df['if_score'] = -if_model.decision_function(features)

    # Autoencoder reconstruction error
    reconstructions = ae_model.predict(features_scaled)
    df['ae_score'] = ((features_scaled - reconstructions) ** 2).mean(axis=1)

    return df

def hybrid_decision(df):
    # 1. Apply rules engine
    df = evaluate_transactions(df)

    # 2. Load models
    if_model, ae_model, scaler = load_models()

    # 3. Compute model anomaly scores
    df = get_model_scores(df, if_model, ae_model, scaler)

    # 4. Combine rules + ML for recommendation
    df['hybrid_recommendation'] = df.apply(
        lambda row: "User Approval Required"
        if row['flagged']
        or row['if_score'] > df['if_score'].quantile(0.95)
        or row['ae_score'] > df['ae_score'].quantile(0.95)
        else "Clear",
        axis=1
    )

    return df

if __name__ == "__main__":
    # Load feature-engineered data
    df = pd.read_csv(FEATURE_ENGINEERED_PATH)

    # Run hybrid decision
    df_result = hybrid_decision(df)

    # Save results
    output_path = os.path.join("data", "hybrid_decision_output.csv")
    df_result.to_csv(output_path, index=False)
    print(f"Hybrid decision completed and saved as '{output_path}'")
