
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path

# -----------------------------
# 1. Application configuration
# -----------------------------

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_customer_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"


# -----------------------------
# 2. Load dataset and model
# -----------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


df = load_data()
model = load_model()


# -----------------------------
# 3. Dashboard heading
# -----------------------------

st.title("📊 Customer Churn Analytics Dashboard")

st.markdown(
    "Customer behaviour analysis and machine learning-based "
    "customer churn prediction."
)

st.divider()


# -----------------------------
# 4. Sidebar navigation
# -----------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Customer Analysis",
        "Churn Prediction"
    ]
)


# -----------------------------
# 5. Dashboard Overview
# -----------------------------

if page == "Dashboard Overview":

    total_customers = len(df)

    churned_customers = (
        df["Churn Label"] == "Yes"
    ).sum()

    retained_customers = (
        df["Churn Label"] == "No"
    ).sum()

    churn_rate = (
        churned_customers / total_customers
    ) * 100

    st.subheader("Business Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

    col3.metric(
        "Retained Customers",
        f"{retained_customers:,}"
    )

    col4.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    st.divider()

    # Churn distribution

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Customer Churn Distribution")

        churn_counts = df["Churn Label"].value_counts().reset_index()
        churn_counts.columns = ["Churn Status", "Customers"]

        fig = px.pie(
            churn_counts,
            names="Churn Status",
            values="Customers",
            hole=0.45,
            color_discrete_sequence=["#16A085", "#E74C3C"]
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("Churn by Contract")

        contract_data = (
            df.groupby(["Contract", "Churn Label"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            contract_data,
            x="Contract",
            y="Customers",
            color="Churn Label",
            barmode="group",
            color_discrete_sequence=["#16A085", "#E74C3C"]
        )

        st.plotly_chart(fig, use_container_width=True)

    # Tenure distribution

    st.subheader("Customer Tenure Distribution")

    fig = px.histogram(
        df,
        x="Tenure Months",
        color="Churn Label",
        nbins=30,
        barmode="overlay",
        opacity=0.75
    )

    st.plotly_chart(fig, use_container_width=True)

    # Monthly charges

    st.subheader("Monthly Charges by Churn Status")

    fig = px.box(
        df,
        x="Churn Label",
        y="Monthly Charges",
        color="Churn Label"
    )

    st.plotly_chart(fig, use_container_width=True)


# -----------------------------
# 6. Customer Analysis
# -----------------------------

elif page == "Customer Analysis":

    st.header("Customer Behaviour Analysis")

    # Contract analysis

    st.subheader("Churn Rate by Contract")

    contract_rate = (
        df.groupby("Contract")["Churn Label"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    fig = px.bar(
        contract_rate,
        x="Contract",
        y="Churn Rate",
        color="Churn Rate",
        color_continuous_scale="Reds"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Payment method analysis

    st.subheader("Churn Rate by Payment Method")

    payment_rate = (
        df.groupby("Payment Method")["Churn Label"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    fig = px.bar(
        payment_rate,
        x="Payment Method",
        y="Churn Rate",
        color="Churn Rate",
        color_continuous_scale="Blues"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Internet service analysis

    st.subheader("Churn Rate by Internet Service")

    internet_rate = (
        df.groupby("Internet Service")["Churn Label"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn Rate")
    )

    fig = px.bar(
        internet_rate,
        x="Internet Service",
        y="Churn Rate",
        color="Churn Rate",
        color_continuous_scale="Viridis"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Gender analysis

    st.subheader("Customer Churn by Gender")

    gender_data = (
        df.groupby(["Gender", "Churn Label"])
        .size()
        .reset_index(name="Customers")
    )

    fig = px.bar(
        gender_data,
        x="Gender",
        y="Customers",
        color="Churn Label",
        barmode="group"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Data table

    st.subheader("Customer Dataset")

    st.dataframe(
        df.head(100),
        use_container_width=True
    )


# -----------------------------
# 7. Churn Prediction
# -----------------------------

elif page == "Churn Prediction":

    st.header("Predict Customer Churn")

    st.write(
        "Enter customer details to estimate the probability "
        "of customer churn."
    )

    # Features must match the training dataset.

    columns_to_drop = [
        "Churn Label",
        "Country",
        "State",
        "City",
        "Zip Code",
        "Lat Long",
        "Latitude",
        "Longitude"
    ]

    feature_columns = [
        col for col in df.columns
        if col not in columns_to_drop
    ]

    numerical_features = [
        col for col in feature_columns
        if pd.api.types.is_numeric_dtype(df[col])
    ]

    categorical_features = [
        col for col in feature_columns
        if col not in numerical_features
    ]

    st.subheader("Customer Information")

    customer_input = {}

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        for i, feature in enumerate(feature_columns):

            container = col1 if i % 2 == 0 else col2

            with container:

                if feature in numerical_features:

                    minimum = float(df[feature].min())
                    maximum = float(df[feature].max())
                    default = float(df[feature].median())

                    customer_input[feature] = st.number_input(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=default
                    )

                else:

                    options = sorted(
                        df[feature].dropna().unique().tolist()
                    )

                    customer_input[feature] = st.selectbox(
                        feature,
                        options
                    )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [customer_input],
            columns=feature_columns
        )

        prediction = model.predict(input_df)[0]

        probability = model.predict_proba(input_df)[0][1]

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        if prediction == 1:

            st.error(
                "High churn risk: The model predicts that "
                "this customer is likely to churn."
            )

        else:

            st.success(
                "Lower churn risk: The model predicts that "
                "this customer is likely to stay."
            )

        st.caption(
            "This is a model estimate, not a guaranteed customer outcome."
        )

        st.info(
            "Prediction generated using the trained Random Forest model."
        )


# -----------------------------
# 8. Footer
# -----------------------------

st.divider()

st.caption(
    "Customer Churn Prediction Project | Python | "
    "Pandas | Scikit-learn | Streamlit | Plotly"
)
