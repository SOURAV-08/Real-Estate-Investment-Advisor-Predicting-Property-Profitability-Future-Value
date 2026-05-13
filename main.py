import pandas as pd

# Load your dataset
try:
    df = pd.read_csv("india_housing_prices.csv")
    print("Sucessfully loaded. ")
    print(df.head())
except FileNotFoundError:
    print("make sure the csv file in the same file is in the same folder as the script!")

print("Duplicate values")
df.duplicated().sum()