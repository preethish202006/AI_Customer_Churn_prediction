
# AI-Powered Customer Churn Prediction

## Project Overview
This project predicts whether a customer is likely to leave a telecom service using Machine Learning.

## Objectives
- Analyze customer behavior.
- Identify customers who may churn.
- Build a Machine Learning prediction model.
- Evaluate model performance.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Random Forest Algorithm

## Dataset
IBM Telco Customer Churn Dataset.

Dataset contains 7,043 customer records and 21 columns.

## Project Workflow
1. Data Collection
2. Data Loading
3. Data Cleaning
4. Exploratory Data Analysis
5. Data Visualization
6. Feature Encoding
7. Train-Test Split
8. Random Forest Model Training
9. Model Evaluation
10. Customer Churn Prediction

## Model Performance
- Accuracy: 76%
- Churn Precision: 53%
- Churn Recall: 78%
- Churn F1 Score: 63%

## Project Structure
```text
AI_Customer_Churn_Prediction/
│
├── data/
├── outputs/
├── main.py
├── predict_customer.py
├── README.md
└── requirements.txt
```

## How to Run

Install required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

Run the main project:

```bash
python main.py
```

Run customer prediction:

```bash
python predict_customer.py
```

## Conclusion
This project demonstrates how Machine Learning can analyze customer behavior and predict customer churn using the Random Forest algorithm.
