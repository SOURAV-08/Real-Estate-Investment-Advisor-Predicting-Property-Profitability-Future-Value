import pandas as pd
from sklearn.preprocessing import RobustScaler
import joblib
import numpy as np

# 1. Load
df = pd.read_csv('india_housing_prices.csv')

# 2. CLEAN OUTLIERS (The "Magic" Step)
# Remove anything where price is 0 or unrealistically high (above 99th percentile)
q_low = df["Price_in_Lakhs"].quantile(0.01)
q_hi  = df["Price_in_Lakhs"].quantile(0.95)
df = df[(df["Price_in_Lakhs"] < q_hi) & (df["Price_in_Lakhs"] > q_low)]

# 3. Separate
y = df['Price_in_Lakhs']
X_raw = df.drop(['Price_in_Lakhs', 'Price_per_SqFt', 'ID', 'Locality'], axis=1)

# 4. Feature Engineering
X_raw['Amenity_Count'] = X_raw['Amenities'].apply(lambda x: len(str(x).split(',')))
X_raw = X_raw.drop(['Amenities'], axis=1)

# 5. Encoding
categorical_cols = X_raw.select_dtypes(include=['object']).columns.tolist()
X_encoded = pd.get_dummies(X_raw, columns=categorical_cols, drop_first=True)

# 6. Robust Scaling (Better for messy data)
scaler = RobustScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_encoded), columns=X_encoded.columns)

# 7. Save
X_scaled.to_csv('X_features.csv', index=False)
y.to_csv('y_target.csv', index=False)
joblib.dump(scaler, 'scaler.pkl')

print(f"Nuclear Reset Complete. Rows remaining: {len(df)}")