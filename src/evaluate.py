import os
import joblib
import numpy as np
from sklearn.metrics import mean_squared_error
from preprocess import load_and_prepare_data
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")

print("Loading data...")
X_train, X_test, y_train, y_test = load_and_prepare_data()

print("\nEvaluating ML models...")

models = ["linear", "random_forest", "xgboost"]

for name in models:
    model = joblib.load(os.path.join(MODELS_DIR, f"{name}.pkl"))
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print(f"{name} RMSE: {rmse:.2f}")

print("\nEvaluating LSTM...")

try:
    lstm_model = load_model(
        os.path.join(MODELS_DIR, "lstm_model.h5"),
        compile=False
    )

    X_test_lstm = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    preds_lstm = lstm_model.predict(X_test_lstm)
    rmse_lstm = np.sqrt(mean_squared_error(y_test, preds_lstm))

    print(f"LSTM RMSE: {rmse_lstm:.2f}")

except Exception as e:
    print("LSTM evaluation failed:", e)