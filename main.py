import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv(r"C:\Users\preethish\OneDrive\Desktop\AI_Customer_Churn_Prediction\Data\WA_Fn-UseC_-Telco-Customer-Churn.csv.csv")
print("Dataset Loaded Successfully!")

print("\nFirst 5 Customer Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())


total_customers = len(df)

print("Duplicate Records:")
print(df.duplicated().sum())

print("Missing Values:")
print(df.isnull().sum())

print("Blank TotalCharges:")
print((df["TotalCharges"].astype(str).str.strip() == "").sum())

print("Data Types:")
print(df.dtypes)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

print(df["TotalCharges"].isnull().sum())

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

print("Final Missing Values:")
print(df.isnull().sum())

print("Final Dataset Shape:", df.shape)


print("\nTotal Customers:", len(df))

print("\nChurn Count:")
print(df["Churn"].value_counts())

print("\nChurn Percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

print("\nAverage Tenure:")
print(df.groupby("Churn")["tenure"].mean())

print("\nAverage Monthly Charges:")
print(df.groupby("Churn")["MonthlyCharges"].mean())

print("\nContract Analysis:")
print(pd.crosstab(df["Contract"], df["Churn"]))



import matplotlib.pyplot as plt

# 1. Churn Bar Graph
churn_counts = df["Churn"].value_counts()

plt.figure(figsize=(7, 5))
plt.bar(churn_counts.index, churn_counts.values)
plt.title("Customer Churn Analysis")
plt.xlabel("Customer Churn")
plt.ylabel("Number of Customers")
plt.savefig("outputs/churn_bar_graph.png")
plt.show()


# 2. Gender Bar Graph
gender_churn = pd.crosstab(df["gender"], df["Churn"])

gender_churn.plot(kind="bar", figsize=(7, 5))
plt.title("Gender vs Customer Churn")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.savefig("outputs/gender_bar_graph.png")
plt.show()


# 3. Contract Bar Graph
contract_churn = pd.crosstab(df["Contract"], df["Churn"])

contract_churn.plot(kind="bar", figsize=(8, 5))
plt.title("Contract Type vs Customer Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.savefig("outputs/contract_bar_graph.png")
plt.show()


# 4. Customer Churn Pie Chart
plt.figure(figsize=(7, 7))
plt.pie(
    churn_counts.values,
    labels=churn_counts.index,
    autopct="%1.2f%%",
    startangle=90
)
plt.title("Customer Churn Percentage")
plt.savefig("outputs/churn_pie_chart.png")
plt.show()

# STEP 12 - MACHINE LEARNING MODEL PREPARATION

# Separate input features and target
X = df.drop(["customerID", "Churn"], axis=1)

y = df["Churn"]

print("Input Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())
# Convert categorical columns into numerical columns
X = pd.get_dummies(X, drop_first=True)

print("\nEncoded Features:")
print(X.head())

print("\nTotal Features:", X.shape[1])
# Convert Churn Yes/No into 1/0
y = y.map({"No": 0, "Yes": 1})

print("\nTarget Values:")
print(y.head())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
# STEP 13 - RANDOM FOREST MODEL TRAINING

from sklearn.ensemble import RandomForestClassifier

# Create Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# Train the Model
model.fit(X_train, y_train)

print("Random Forest Model Trained Successfully!")
# STEP 14 - MODEL PREDICTION

y_pred = model.predict(X_test)

print("Customer Churn Prediction Completed!")

print("\nActual Values:")
print(y_test.head(10).values)

print("\nPredicted Values:")
print(y_pred[:10])

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# STEP 14.3 - MODEL EVALUATION

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nPrecision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# STEP 14 - CONFUSION MATRIX

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

display.plot(cmap="Blues")

plt.title("Customer Churn Confusion Matrix")
plt.savefig("outputs/confusion_matrix.png")
plt.show()

# STEP 15 - IMPROVED RANDOM FOREST MODEL

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Improved Model Results:")
print(classification_report(y_test, y_pred))

# STEP 16 - SAVE FINAL MODEL

import joblib

joblib.dump(model, "outputs/churn_prediction_model.pkl")

print("Final Model Saved Successfully!")




