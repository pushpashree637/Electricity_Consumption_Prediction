import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    classification_report
)

import matplotlib.pyplot as plt


# Load prediction results

df = pd.read_csv(
    "dataset/prediction_result.csv"
)


# Remove missing values

df.dropna(inplace=True)


# Calculate average consumption

average = df["Actual"].mean()


print("Average Consumption:")
print(average)


# Convert actual values into classes

df["Actual_Class"] = (
    df["Actual"] > average
).astype(int)


# Convert predicted values into classes

df["Predicted_Class"] = (
    df["Predicted"] > average
).astype(int)



# Confusion Matrix

cm = confusion_matrix(
    df["Actual_Class"],
    df["Predicted_Class"]
)


print("\nConfusion Matrix:")
print(cm)



# Accuracy

accuracy = accuracy_score(
    df["Actual_Class"],
    df["Predicted_Class"]
)


print("\nAccuracy:")
print(accuracy)



# Classification report

print("\nClassification Report:")
print(
    classification_report(
        df["Actual_Class"],
        df["Predicted_Class"]
    )
)



# Plot confusion matrix

plt.figure(figsize=(5,4))


plt.imshow(cm)


plt.title(
    "Confusion Matrix"
)


plt.xlabel(
    "Predicted"
)


plt.ylabel(
    "Actual"
)


plt.colorbar()


plt.savefig(
    "graphs/confusion_matrix.png"
)


plt.show()



print(
    "\nConfusion Matrix Saved Successfully!"
)