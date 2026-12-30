Customer Churn Prediction Using Machine Learning
Project Overview

This project analyses customer data and predicts whether a customer is likely to leave a telecommunications company.

It uses Python, machine learning and an interactive Streamlit dashboard to understand customer behaviour and identify potential churn.

Objectives
Analyse customer churn patterns.
Identify factors associated with customer churn.
Perform data cleaning and exploratory data analysis.
Train and compare multiple machine learning models.
Predict customer churn using Random Forest.
Build an interactive analytics and prediction dashboard.
Technologies Used
Python
Pandas and NumPy
Matplotlib and Seaborn
Scikit-learn
XGBoost
Plotly
Streamlit
Joblib
Git and GitHub
Project Workflow
Dataset understanding
Data cleaning and preprocessing
Exploratory Data Analysis
Feature engineering
Machine learning model development
Model evaluation
Feature importance analysis
Interactive dashboard development
Machine Learning Models

The following models were trained and compared:

Logistic Regression
Decision Tree
Random Forest
XGBoost

Random Forest was selected based on its F1-score.

Model Performance
Metric	Result
Accuracy	76.58%
Precision	54.25%
Recall	75.13%
F1-score	63.00%
ROC-AUC	84.97%
Dashboard Features
Customer overview and statistics
Customer churn distribution
Contract analysis
Payment method analysis
Customer behaviour visualizations
Individual customer churn prediction
Project Structure
text
customer-churn-prediction/
├── app/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── best_model.joblib
├── notebooks/
├── reports/
│   └── figures/
├── requirements.txt
└── README.md

How to Run
Clone the repository.
Create and activate a Python virtual environment.
Install dependencies using pip install -r requirements.txt.
Run the application:
bash
streamlit run app/app.py

Limitations
The model is trained on a single telecom customer dataset.
Predictions are estimates and are not guaranteed outcomes.
Model performance may change on new customer populations.
Conclusion

This project demonstrates an end-to-end customer churn analysis and prediction workflow, combining data analysis, machine learning and interactive dashboard development.
