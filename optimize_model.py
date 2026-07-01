import pandas as pd
import warnings

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error


warnings.filterwarnings("ignore")


# Load data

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


# Daily average

data = df["Global_active_power"].resample("D").mean()


# Split data

train_size = int(len(data)*0.8)

train = data[:train_size]

test = data[train_size:]


# ARIMA parameter range

p_values = [0,1,2,3]
d_values = [0,1]
q_values = [0,1,2,3]


best_score = float("inf")

best_order = None


# Grid Search

for p in p_values:
    for d in d_values:
        for q in q_values:

            try:

                model = ARIMA(
                    train,
                    order=(p,d,q)
                )

                model_fit = model.fit()


                prediction = model_fit.forecast(
                    steps=len(test)
                )


                error = mean_squared_error(
                    test,
                    prediction
                )


                if error < best_score:

                    best_score = error
                    best_order = (p,d,q)


                print(
                    f"ARIMA{p,d,q} Error: {error}"
                )


            except:

                continue



print("\nBest ARIMA Model:")
print(best_order)

print(
    "Best Error:",
    best_score
)