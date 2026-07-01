from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table
)

from reportlab.lib.styles import getSampleStyleSheet

import pandas as pd


# PDF location

pdf_path = "reports/Electricity_Consumption_Report.pdf"


# Create PDF

doc = SimpleDocTemplate(
    pdf_path
)


styles = getSampleStyleSheet()


content = []


# Title

content.append(
    Paragraph(
        "Electricity Consumption Prediction System",
        styles["Title"]
    )
)


content.append(
    Spacer(1,20)
)


# Introduction

content.append(
    Paragraph(
        """
        This project predicts electricity consumption
        using ARIMA time series forecasting.
        """,
        styles["BodyText"]
    )
)


content.append(
    Spacer(1,20)
)



# Add Evaluation Results

content.append(
    Paragraph(
        "Model Evaluation Results",
        styles["Heading2"]
    )
)


evaluation = pd.read_csv(
    "dataset/model_evaluation.csv"
)


table_data = [
    ["Metric","Value"]
]


for i,row in evaluation.iterrows():

    table_data.append(
        [
            row["Metric"],
            round(row["Value"],4)
        ]
    )


table = Table(
    table_data
)


content.append(table)


content.append(
    Spacer(1,20)
)



# Cross validation

content.append(
    Paragraph(
        "Cross Validation Results",
        styles["Heading2"]
    )
)


cv = pd.read_csv(
    "dataset/cross_validation_result.csv"
)


cv_text = str(cv)


content.append(
    Paragraph(
        cv_text,
        styles["BodyText"]
    )
)


content.append(
    Spacer(1,20)
)



# Add graphs

content.append(
    Paragraph(
        "Prediction Graph",
        styles["Heading2"]
    )
)


content.append(
    Image(
        "graphs/arima_prediction.png",
        width=400,
        height=200
    )
)



content.append(
    Spacer(1,20)
)



content.append(
    Paragraph(
        "Confusion Matrix",
        styles["Heading2"]
    )
)


content.append(
    Image(
        "graphs/confusion_matrix.png",
        width=250,
        height=200
    )
)



# Build PDF

doc.build(content)


print(
    "PDF Report Created Successfully!"
)

print(
    pdf_path
)