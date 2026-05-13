import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

# 1. Load
X = pd.read_csv('X_features.csv')
y = pd.read_csv('y_target.csv').values.ravel()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Train Gradient Boosting (Focuses on errors)
print("Training Gradient Boosting Model...")
model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# 3. Save
joblib.dump(model, 'housing_model.pkl')
joblib.dump(X.columns.tolist(), 'model_columns.pkl')

# 4. Evaluate
y_pred = model.predict(X_test)
print(f"📊 FINAL ATTEMPT R2 Score: {r2_score(y_test, y_pred):.4f}")
print(f"📍 FINAL ATTEMPT MAE: {mean_absolute_error(y_test, y_pred):.2f} Lakhs")