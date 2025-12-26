import pandas as pd
import pickle
import os
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from backend.utils import get_feature_engineered_path

DATA_PATH = get_feature_engineered_path()
MODEL_PATH = os.path.join("models", "isolation_forest.pkl")
SCALER_PATH = os.path.join("models", "if_scaler.pkl")

def train_isolation_forest(n_estimators=100, contamination=0.01, random_state=42):
    os.makedirs("models", exist_ok=True)
    
    # Load dataset
    df = pd.read_csv(DATA_PATH)
    features = df.select_dtypes(include=['float64', 'int64']).drop(columns=['CustomerId'], errors='ignore')
    
    # Scale features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Fit Isolation Forest
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state
    )
    model.fit(features_scaled)
    
    # Save model and scaler
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"Isolation Forest trained and saved at {MODEL_PATH}")
    return model, scaler

if __name__ == "__main__":
    train_isolation_forest()
