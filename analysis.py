import pandas as pd

# Load dataset
df = pd.read_csv("data/sales.csv")

# Show first rows
print(df.head())

# Show dataset info
print(df.info())

# Show missing values
print(df.isnull().sum())

# Basic statistics
print(df.describe())

# Total sales
print("Total Revenue:", df["Sales"].sum())

# Best selling product lines
print(df["Product line"].value_counts())

# Average customer rating
print("Average Rating:", df["Rating"].mean())

# Most used payment method
print(df["Payment"].value_counts())