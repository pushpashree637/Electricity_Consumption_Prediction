import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA


# Load cleaned dataset
df = pd.read_csv(
    "dataset/cleaned_electricity.csv"
)


# Convert datetime
df["Datetime"] = pd.to_datetime(df["Datetime"])


# Set datetime as index
df.set_index(
    "Datetime",
    inplace=True
)


# Take electricity consumption column
data = df["Global_active_power"]


# Reduce data size for faster training
data = data.resample("D").mean()


print("Daily Data:")
print(data.head())


# Split train and test

train_size = int(len(data) * 0.8)

train = data[:train_size]

test = data[train_size:]


# Build ARIMA model

model = ARIMA(
    train,
    order=(2,1,2)
)


# Train model

model_fit = model.fit()


print(model_fit.summary())


# Forecast

forecast = model_fit.forecast(
    steps=len(test)
)


# Plot result

plt.figure(figsize=(12,5))

plt.plot(
    train.index,
    train,
    label="Training Data"
)

plt.plot(
    test.index,
    test,
    label="Actual"
)

plt.plot(
    test.index,
    forecast,
    label="Predicted"
)


plt.title(
    "Electricity Consumption Prediction using ARIMA"
)

plt.xlabel("Date")

plt.ylabel(
    "Global Active Power"
)


plt.legend()


plt.savefig(
    "graphs/arima_prediction.png"
)


plt.show()


# Save prediction

result = pd.DataFrame(
    {
        "Actual": test,
        "Predicted": forecast
    }
)


result.to_csv(
    "dataset/prediction_result.csv"
)


print(
    "\nARIMA Prediction Completed Successfully!"
)
