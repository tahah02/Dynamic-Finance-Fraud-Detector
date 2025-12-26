import os
import pandas as pd
import pickle
import joblib
from keras.models import load_model
from backend.rules_engine import evaluate_transactions

# ===================== PATHS =====================
FEATURE_PATH = os.path.join("data", "engineered_transaction_features.csv")
IF_MODEL_PATH = os.path.join("backend", "models", "isolation_forest.pkl")
AE_MODEL_PATH = os.path.join("backend", "models", "autoencoder.h5")
SCALER_PATH = os.path.join("backend", "models", "scaler.save")
TRANSACTION_HISTORY_PATH = os.path.join("data", "transactionhistory.csv")


# ===================== LOAD MODELS =====================
def load_models():
    with open(IF_MODEL_PATH, "rb") as f:
        if_model = pickle.load(f)

    ae_model = load_model(AE_MODEL_PATH, compile=False)
    scaler = joblib.load(SCALER_PATH)

    return if_model, ae_model, scaler


# ===================== CORE PIPELINE =====================
def process_transaction(new_txn_df: pd.DataFrame) -> pd.DataFrame:
    # Load historical engineered data
    df = pd.read_csv(FEATURE_PATH)

    # Append new transaction
    df = pd.concat([df, new_txn_df], ignore_index=True)

    # Apply rule engine
    df = evaluate_transactions(df)

    # Load models
    if_model, ae_model, scaler = load_models()

    # =====================================================
    # 🔒 CRITICAL FIX — STRICT FEATURE ALIGNMENT
    # =====================================================
    expected_features = list(scaler.feature_names_in_)

    # Ensure every expected column exists
    for col in expected_features:
        if col not in df.columns:
            df[col] = 0

    # ✅ ONLY numeric tensors go to models
    features = df[expected_features]
    features = features.apply(pd.to_numeric, errors="coerce").fillna(0)

    # =====================================================
    # MODEL SCORING
    # =====================================================
    features_scaled = scaler.transform(features)

    # Isolation Forest (higher = more anomalous)
    df["if_score"] = -if_model.decision_function(features_scaled)

    # Autoencoder reconstruction error
    recon = ae_model.predict(features_scaled, verbose=0)
    df["ae_score"] = ((features_scaled - recon) ** 2).mean(axis=1)

    # Hybrid decision
    df["hybrid_flag"] = (
        (df["flagged"] == True) |
        (df["if_score"] > df["if_score"].quantile(0.95)) |
        (df["ae_score"] > df["ae_score"].quantile(0.95))
    )

    # Extract only the new transaction
    result = df.iloc[[-1]].copy()

    # Persist transaction history
    if os.path.exists(TRANSACTION_HISTORY_PATH):
        history = pd.read_csv(TRANSACTION_HISTORY_PATH)
        history = pd.concat([history, result], ignore_index=True)
    else:
        history = result.copy()

    history.to_csv(TRANSACTION_HISTORY_PATH, index=False)

    return result


# ===================== TEST RUN =====================
if __name__ == "__main__":
    new_txn = pd.DataFrame([{
        "CreateDate": "2025-12-26 12:30:00",
        "CustomerId": 12345,
        "TransferType": "S",
        "FromAccountCurrency": "AED",
        "FromAccountNo": "AE123",
        "SwiftCode": "XYZ123",
        "ReceipentAccount": "AE987",
        "ReceipentName": "John Doe",
        "Amount": 5000,
        "Currency": "AED",
        "PurposeCode": "001",
        "Charges": 10,
        "Status": "Completed",
        "FlagAmount": 0,
        "FlagCurrency": 0,
        "AmountInAed": 5000,
        "BankStatus": "Active",
        "BankName": "XYZ Bank",
        "PurposeDetails": "",
        "ChargesAmount": 10,
        "BenId": "BEN001",
        "AccountType": "Current",
        "BankCountry": "UAE",
        "ChannelId": "CH01"
    }])

    output = process_transaction(new_txn)
    print(output[["CustomerId", "if_score", "ae_score", "hybrid_flag"]])
