import pandas as pd
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error


# Load dataset
df = pd.read_csv(
    "dataset/cleaned_electricity.csv"
)


# Convert datetime
df["Datetime"] = pd.to_datetime(
    df["Datetime"]
)


# Set index
df.set_index(
    "Datetime",
    inplace=True
)


# Daily consumption
data = (
    df["Global_active_power"]
    .resample("D")
    .mean()
)


# Remove missing values
data = data.dropna()


# TimeSeriesSplit
tscv = TimeSeriesSplit(
    n_splits=5
)


scores = []


fold = 1


for train_index, test_index in tscv.split(data):

    print(f"\nRunning Fold {fold}")

    train = data.iloc[train_index]

    test = data.iloc[test_index]


    try:

        # Build ARIMA
        model = ARIMA(
            train,
            order=(2,1,2)
        )


        model_fit = model.fit()


        prediction = model_fit.forecast(
            steps=len(test)
        )


        # Create comparison dataframe
        compare = pd.DataFrame(
            {
                "Actual": test.values,
                "Predicted": prediction.values
            }
        )


        # Remove invalid values
        compare = compare.replace(
            [np.inf, -np.inf],
            np.nan
        )


        compare.dropna(
            inplace=True
        )


        # Check data exists
        if len(compare) > 0:

            rmse = np.sqrt(
                mean_squared_error(
                    compare["Actual"],
                    compare["Predicted"]
                )
            )


            scores.append(rmse)

            print(
                "RMSE:",
                rmse
            )

        else:

            print(
                "Skipped - No valid prediction"
            )


    except Exception as e:

        print(
            "Fold failed:",
            e
        )


    fold += 1



print("\nFinal RMSE Scores:")

print(scores)


if len(scores) > 0:

    print(
        "\nAverage RMSE:",
        np.mean(scores)
    )


    result = pd.DataFrame(
        {
            "Fold":
            range(1,len(scores)+1),

            "RMSE":
            scores
        }
    )


    result.to_csv(
        "dataset/cross_validation_result.csv",
        index=False
    )


print(
    "\nCross Validation Completed!"
)