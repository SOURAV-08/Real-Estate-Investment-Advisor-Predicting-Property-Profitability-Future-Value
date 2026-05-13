import pandas as pd

# 1st load the data set
df = pd.read_csv("india_housing_prices.csv")

# check the data set 
print("Information about the data set")
df.info()

# 3 Check and renove duplicate values
print(f"Duplicates Value: {df.duplicated().sum()}")
df = df.drop_duplicates()


# Drop Unique indentifires that don't help prediction
df = df.drop(['ID','Locality'], axis=1)

# 4. Create your "Good Investment" label (Example: Price/SqFt is low for the area)
# Let's say if Price_per_SqFt is below average, it's a 'Good Investment' (1)
avg_price_sqft = df['Price_per_SqFt'].mean()
df['Good_Investment'] = (df['Price_per_SqFt'] < avg_price_sqft).astype(int)

print("Preprocessing Step 1 & 2 Complete.")