import pandas as pd

# Load dataset (semicolon separated)
df = pd.read_csv(
    "D:\Electricity_Consumption_Prediction\dataset\electricity.csv",   # Change filename if yours is different
    sep=";",
    low_memory=False
)

# Show first 5 rows
print("First 5 Rows:")
print(df.head())

# Show column names
print("\nColumns:")
print(df.columns)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Replace '?' with NaN
df.replace("?", pd.NA, inplace=True)

# Remove missing values
df.dropna(inplace=True)

# Combine Date and Time
df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S"
)

# Convert Global_active_power to numeric
df["Global_active_power"] = pd.to_numeric(
    df["Global_active_power"],
    errors="coerce"
)

# Remove missing values again
df.dropna(inplace=True)

# Keep only required columns
df = df[["Datetime", "Global_active_power"]]

# Save cleaned dataset
df.to_csv("dataset/cleaned_electricity.csv", index=False)

print("\nCleaning Completed Successfully!")
print(df.head())

print("\nDataset Shape:", df.shape)