# Defines which features we’ll use and their types
FEATURES = {
    # numeric
    "tenure": "numeric",
    "MonthlyCharges": "numeric",
    "TotalCharges": "numeric",
    # categorical
    "gender": "categorical",
    "SeniorCitizen": "categorical",      # 0 or 1
    "Partner": "categorical",            # Yes/No
    "Dependents": "categorical",         # Yes/No
    "PhoneService": "categorical",
    "MultipleLines": "categorical",
    "InternetService": "categorical",    # DSL/Fiber optic/No
    "OnlineSecurity": "categorical",
    "OnlineBackup": "categorical",
    "DeviceProtection": "categorical",
    "TechSupport": "categorical",
    "StreamingTV": "categorical",
    "StreamingMovies": "categorical",
    "Contract": "categorical",           # Month-to-month/One year/Two year
    "PaperlessBilling": "categorical",
    "PaymentMethod": "categorical"       # e.g., Electronic check, Mailed check...
}

TARGET = "Churn"  # values: Yes/No
