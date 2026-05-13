import joblib
import pandas as pd

# Load the data files created by the training script
model = joblib.load('housing_model.pkl')
model_columns = joblib.load('model_columns.pkl')
scaler = joblib.load('scaler.pkl')

print("Files loaded! Ready to predict.")


# --- ADD THIS TO THE BOTTOM OF predict.py ---

# Define a house (3 BHK in Mumbai, 2500 SqFt, Villa)
test_house = {
    'BHK': 3,
    'Size_in_SqFt': 2500,
    'Age_of_Property': 5,
    'Nearby_Schools': 8,
    'Nearby_Hospitals': 4,
    'Amenity_Count': 5,
    'Property_Type_Villa': 1,
    'City_Mumbai': 1,
    'State_Maharashtra': 1,
    'Furnished_Status_Furnished': 1
}

# Convert this house into the format the model understands
input_df = pd.DataFrame([test_house])

# Match the columns exactly with what the model learned
for col in model_columns:
    if col not in input_df.columns:
        input_df[col] = 0
input_df = input_df[model_columns]

# Scale and Predict
input_df[['BHK', 'Size_in_SqFt', 'Age_of_Property', 'Nearby_Schools', 'Nearby_Hospitals', 'Amenity_Count']] = scaler.transform(input_df[['BHK', 'Size_in_SqFt', 'Age_of_Property', 'Nearby_Schools', 'Nearby_Hospitals', 'Amenity_Count']])

price_guess = model.predict(input_df)

print(f"\n--- 🏠 HOUSE VALUE ESTIMATE ---")
print(f"The model estimates this property is worth: {price_guess[0]:.2f} Lakhs")