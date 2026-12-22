
import pandas as pd
import joblib

# Load saved model
model = joblib.load("outputs/churn_prediction_model.pkl")

# Load dataset to get training feature columns
df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

X = df.drop(["customerID", "Churn"], axis=1)
X = pd.get_dummies(X, drop_first=True)

# Get customer details
new_customer = {}

for column in X.columns:
    if column == "tenure":
        new_customer[column] = int(
            input("Enter Tenure (months): ")
        )
    elif column == "MonthlyCharges":
        new_customer[column] = float(
            input("Enter Monthly Charges: ")
        )
    elif column == "TotalCharges":
        new_customer[column] = float(
            input("Enter Total Charges: ")
        )
    else:
        new_customer[column] = X[column].mode()[0]

# Convert input into DataFrame
new_customer_df = pd.DataFrame(
    [new_customer]
)

# Predict churn
prediction = model.predict(new_customer_df)

if prediction[0] == 1:
    print("\nCustomer Churn Prediction: YES")
else:
    print("\nCustomer Churn Prediction: NO")
