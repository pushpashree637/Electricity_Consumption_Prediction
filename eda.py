import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_electricity.csv")

# Convert Datetime column to datetime format
df["Datetime"] = pd.to_datetime(df["Datetime"])

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Display basic statistics
print("\nSummary Statistics:")
print(df.describe())

# Plot electricity consumption over time
plt.figure(figsize=(12, 5))
plt.plot(df["Datetime"], df["Global_active_power"])

plt.title("Electricity Consumption Over Time")
plt.xlabel("Date")
plt.ylabel("Global Active Power (kW)")

plt.tight_layout()

# Save graph
plt.savefig("graphs/electricity_consumption.png")

# Show graph
plt.show()