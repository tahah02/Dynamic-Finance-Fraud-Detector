from keras.models import Model
from keras.layers import Input, Dense
from keras.optimizers import Adam
from sklearn.preprocessing import StandardScaler
import pandas as pd
import os
import joblib

from backend.utils import get_feature_engineered_path

DATA_PATH = get_feature_engineered_path()
MODEL_DIR = os.path.join("backend", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

SCALER_PATH = os.path.join(MODEL_DIR, "scaler.save")
AE_MODEL_PATH = os.path.join(MODEL_DIR, "autoencoder.h5")  # Use .h5

# Load features
df = pd.read_csv(DATA_PATH)
features = df.select_dtypes(include=['float64', 'int64']).drop(columns=['CustomerId'], errors='ignore')

# Handle NaN values (fill with 0)
features = features.fillna(0)

# Scale features
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Save scaler
joblib.dump(scaler, SCALER_PATH)

# Autoencoder
input_dim = features_scaled.shape[1]
input_layer = Input(shape=(input_dim,))
encoded = Dense(20, activation='relu')(input_layer)
decoded = Dense(input_dim, activation='linear')(encoded)

autoencoder = Model(input_layer, decoded)
autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
autoencoder.fit(features_scaled, features_scaled, epochs=100, batch_size=64, shuffle=True, verbose=1)

# Save model in .h5
autoencoder.save(AE_MODEL_PATH)
print("Autoencoder trained and saved as:", AE_MODEL_PATH)
