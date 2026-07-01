import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


# Load prediction results

df = pd.read_csv(
    "dataset/prediction_result.csv"
)


print("Before Cleaning:")
print(df.isnull().sum())


# Remove missing values

df = df.dropna()


print("\nAfter Cleaning:")
print(df.isnull().sum())


# Actual values

actual = df["Actual"]


# Predicted values

predicted = df["Predicted"]


# MAE

mae = mean_absolute_error(
    actual,
    predicted
)


# RMSE

rmse = np.sqrt(
    mean_squared_error(
        actual,
        predicted
    )
)


# MAPE

mape = np.mean(
    np.abs(
        (actual - predicted)
        / actual
    )
) * 100


print("\nModel Evaluation Results")
print("------------------------")


print("MAE:", mae)

print("RMSE:", rmse)

print("MAPE:", mape, "%")


# Save evaluation

result = pd.DataFrame(
    {
        "Metric":
        [
            "MAE",
            "RMSE",
            "MAPE"
        ],

        "Value":
        [
            mae,
            rmse,
            mape
        ]
    }
)


result.to_csv(
    "dataset/model_evaluation.csv",
    index=False
)


print("\nEvaluation Saved Successfully!")