import os


print("="*50)
print("Electricity Consumption Prediction System")
print("="*50)



print("\n1. Data Preprocessing Started...")
os.system(
    "python preprocess.py"
)


print("\n2. Exploratory Data Analysis Started...")
os.system(
    "python eda.py"
)



print("\n3. ARIMA Prediction Started...")
os.system(
    "python arima_model.py"
)



print("\n4. Model Optimization Started...")
os.system(
    "python optimize_model.py"
)



print("\n5. Model Evaluation Started...")
os.system(
    "python evaluation.py"
)



print("\n6. Classification & Confusion Matrix Started...")
os.system(
    "python classification.py"
)



print("\n7. Cross Validation Started...")
os.system(
    "python cross_validation.py"
)



print("\n8. PDF Report Generation Started...")
os.system(
    "python report.py"
)



print("\n" + "="*50)
print("PROJECT COMPLETED SUCCESSFULLY")
print("="*50)