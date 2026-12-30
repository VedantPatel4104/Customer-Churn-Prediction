# Customer Churn Prediction Using Machine Learning

## Project Overview
This project analyzes customer data to predict whether a customer is likely to leave a telecommunications company. Built using **Python**, **machine learning**, and an interactive **Streamlit** dashboard, it provides actionable insights into customer behavior and helps identify potential churn risks early.

---

## Objectives
* **Analyze** customer churn patterns and trends.
* **Identify** key factors associated with customer attrition.
* **Perform** thorough data cleaning and exploratory data analysis (EDA).
* **Train & Compare** multiple machine learning classification models.
* **Predict** customer churn using the best-performing Random Forest model.
* **Build** an interactive analytics and real-time prediction dashboard.

---

## Technologies Used
* **Programming Language:** Python
* **Data Manipulation & Analysis:** Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn, Plotly
* **Machine Learning:** Scikit-learn, XGBoost
* **Model Serialization:** Joblib
* **Web Dashboard:** Streamlit
* **Version Control:** Git & GitHub

---

## Project Workflow
1. **Dataset Understanding:** Exploring features, target variables, and data types.
2. **Data Cleaning & Preprocessing:** Handling missing values, encoding categorical variables, and scaling features.
3. **Exploratory Data Analysis (EDA):** Visualizing distributions and uncovering correlations with churn.
4. **Feature Engineering:** Creating and selecting relevant features to improve model performance.
5. **Model Development:** Training multiple classification algorithms.
6. **Model Evaluation:** Comparing models using key classification metrics.
7. **Feature Importance Analysis:** Identifying the primary drivers of customer churn.
8. **Dashboard Deployment:** Building an interactive Streamlit application for visual analytics and live predictions.

---

## Machine Learning Models & Performance
The following classification models were trained and evaluated:
* Logistic Regression
* Decision Tree
* **Random Forest** *(Selected as the final model based on its F1-score)*
* XGBoost

### Random Forest Performance Metrics

| Metric | Score |
| :--- | :--- |
| **Accuracy** | 76.58% |
| **Precision** | 54.25% |
| **Recall** | 75.13% |
| **F1-Score** | 63.00% |
| **ROC-AUC** | 84.97% |

---

## Dashboard Features
* **Customer Overview:** High-level KPIs and summary statistics.
* **Churn Distribution:** Visual breakdown of retained vs. churned customers.
* **Contract & Payment Analysis:** Insights into how contract types and payment methods impact churn.
* **Customer Behavior Visualizations:** Interactive charts exploring tenure, monthly charges, and service usage.
* **Individual Churn Prediction:** Real-time prediction tool allowing users to input customer details and assess churn probability.

---

## Project Structure
```text
customer-churn-prediction/
├── app/
│   └── app.py                 # Streamlit dashboard application
├── data/
│   ├── raw/                   # Original immutable dataset
│   └── processed/             # Cleaned and preprocessed datasets
├── models/
│   └── best_model.joblib      # Saved Random Forest model
├── notebooks/                 # Jupyter notebooks for EDA and experimentation
├── reports/
│   └── figures/               # Generated plots and visualizations
├── requirements.txt           # Project dependencies
└── README.md                  # Project documentation
```

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd customer-churn-prediction
   ```

2. **Create and activate a virtual environment:**
   * **Windows:**
     ```bash
     python -m venv venv
     venv\Scripts\activate
     ```
   * **macOS/Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit application:**
   ```bash
   streamlit run app/app.py
   ```

---

## Limitations
* The model is trained on a single telecommunications customer dataset, which may limit generalizability across different regions or industries.
* Predictions represent statistical probabilities rather than guaranteed outcomes.
* Model performance may degrade over time if customer behavior shifts, requiring periodic retraining on new data.

---

## Conclusion
This project demonstrates an end-to-end machine learning workflow—from raw data exploration and model benchmarking to deploying an interactive business intelligence and prediction tool using Streamlit.
