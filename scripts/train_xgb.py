import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import joblib
import numpy as np

# 1. Load data
df = pd.read_csv("notebooks/data/processed/processed_features_ahmedabad_vadodara_2023_24.csv")

# 2. Encode categorical columns
for col in ['district', 'crop']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# 3. Define features & target
X = df.drop(columns=['yield_t_ha', 'source'])
y = df['yield_t_ha']

# 4. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 5. Train XGBoost model
model = XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluate
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.3f}")
print(f"MAE: {mae:.3f}")
print(f"R²: {r2:.3f}")

# 7. Save model
joblib.dump(model, "models/xgb_yield_model.pkl")
print("✅ Model saved to models/xgb_yield_model.pkl")
