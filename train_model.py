import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

def train():
    print("Loading data...")
    df = pd.read_csv("processed_features.csv")
    
    # Feature Selection
    features = [
        "ret_1m", "vol_1m",
        "ret_3m", "vol_3m",
        "ret_6m", "vol_6m",
        "nifty_return",
        "avg_aum"
    ]
    target = "target_return_3m"
    
    # Drop rows where target or features are missing
    df = df.dropna(subset=features + [target])
    
    X = df[features]
    y = df[target]
    
    # Train/Test Split (Time-based split is better for financial data, but random for now)
    # Using simple random split for demonstration
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training XGBoost Regressor on {len(X_train)} samples...")
    model = xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        objective='reg:squarederror',
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Evaluation
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    print(f"Model Performance:")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print(f"R^2:  {r2:.4f}")
    
    # Feature Importance
    importance = model.feature_importances_
    for i, f in enumerate(features):
        print(f"{f}: {importance[i]:.4f}")
        
    # Save Model
    with open("xgb_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Model saved to xgb_model.pkl")

if __name__ == "__main__":
    train()
