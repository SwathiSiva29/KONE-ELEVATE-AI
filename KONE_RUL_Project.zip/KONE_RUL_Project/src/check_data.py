import pandas as pd

# Load our dataset
data = pd.read_csv("data/elevator_data.csv")

# Show basic information
print("Dataset shape:")
print(data.shape)

print("\nColumn names:")
print(data.columns)

print("\nFirst 5 rows:")
print(data.head())

print("\nBasic statistics:")
print(data.describe())