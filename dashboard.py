import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

# ==============================
# PAGE CONFIG
# ==============================

st.set_page_config(
    page_title="Business Insights Dashboard",
    layout="wide"
)

# ==============================
# PAGE TITLE
# ==============================

st.title("Business Insights Dashboard")

st.markdown("""
This dashboard analyzes "supermarket" sales data to provide:

- Revenue insights
- Customer behavior analysis
- Sales forecasting
- Business performance trends
""")

# ==============================
# LOAD DATA
# ==============================

df = pd.read_csv("data/sales.csv")

# Convert date column
df["Date"] = pd.to_datetime(df["Date"])

# ==============================
# SIDEBAR
# ==============================

st.sidebar.title("PredictIQ Analytics")

st.sidebar.markdown("""
A business intelligence dashboard  
for sales trends, customer insights,  
and future forecasting.
""")

st.sidebar.header("Filter Data")

# ==============================
# SIDEBAR FILTERS
# ==============================

# City Filter
city = st.sidebar.multiselect(
    "Select City",
    options=df["City"].unique(),
    default=df["City"].unique()
)

df = df[df["City"].isin(city)]

# Product Line Filter
product_line = st.sidebar.multiselect(
    "Select Product Line",
    options=df["Product line"].unique(),
    default=df["Product line"].unique()
)

df = df[df["Product line"].isin(product_line)]

# Payment Method Filter
payment = st.sidebar.multiselect(
    "Select Payment Method",
    options=df["Payment"].unique(),
    default=df["Payment"].unique()
)

df = df[df["Payment"].isin(payment)]

# ==============================
# KPI SECTION
# ==============================

total_revenue = df["Sales"].sum()
average_rating = df["Rating"].mean()
total_transactions = len(df)
average_sales = df["Sales"].mean()

st.header("Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Revenue",
    f"R{total_revenue:,.2f}"
)

col2.metric(
    "Average Rating",
    f"{average_rating:.2f}"
)

col3.metric(
    "Transactions",
    total_transactions
)

col4.metric(
    "Average Sale",
    f"R{average_sales:.2f}"
)

st.divider()

# ==============================
# PRODUCT SALES
# ==============================

st.header("Sales by Product Line")

sales_by_product = df.groupby("Product line")["Sales"].sum()

fig1, ax1 = plt.subplots(figsize=(10, 6))

sales_by_product.sort_values().plot(
    kind="barh",
    ax=ax1
)

ax1.set_title("Total Sales by Product Line")
ax1.set_xlabel("Sales")
ax1.set_ylabel("Product Line")

st.pyplot(fig1)

st.divider()

# ==============================
# PAYMENT METHODS
# ==============================

st.header("Payment Methods")

payment_counts = df["Payment"].value_counts()

fig2, ax2 = plt.subplots(figsize=(8, 5))

payment_counts.plot(
    kind="bar",
    ax=ax2
)

ax2.set_title("Most Popular Payment Methods")
ax2.set_xlabel("Payment Method")
ax2.set_ylabel("Transactions")

st.pyplot(fig2)

st.divider()

# ==============================
# SALES TREND OVER TIME
# ==============================

st.header("Sales Trend Over Time")

sales_over_time = df.groupby("Date")["Sales"].sum()

fig3, ax3 = plt.subplots(figsize=(12, 6))

sales_over_time.plot(ax=ax3)

ax3.set_title("Sales Trend Over Time")
ax3.set_xlabel("Date")
ax3.set_ylabel("Sales")

st.pyplot(fig3)

st.divider()

# ==============================
# CUSTOMER RATINGS
# ==============================

st.header("Customer Ratings Distribution")

fig4, ax4 = plt.subplots(figsize=(8, 5))

ax4.hist(df["Rating"], bins=10)

ax4.set_title("Customer Rating Distribution")
ax4.set_xlabel("Rating")
ax4.set_ylabel("Frequency")

st.pyplot(fig4)

st.divider()

# ==============================
# DATA PREVIEW
# ==============================

st.header("Dataset Preview")

st.dataframe(df.head(20))

st.divider()

# ==============================
# SALES PREDICTION SECTION
# ==============================

st.header("Sales Prediction")

# Group sales by date
prediction_data = df.groupby("Date")["Sales"].sum().reset_index()

# Create numerical day column
prediction_data["Day"] = np.arange(len(prediction_data))

# Features and target
X = prediction_data[["Day"]]
y = prediction_data["Sales"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict next 30 days
future_days = np.arange(
    len(prediction_data),
    len(prediction_data) + 30
).reshape(-1, 1)

future_predictions = model.predict(future_days)

# Create future dates
future_dates = pd.date_range(
    start=prediction_data["Date"].max(),
    periods=30,
    freq="D"
)

# Prediction DataFrame
future_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Sales": future_predictions
})

# Plot predictions
fig5, ax5 = plt.subplots(figsize=(12, 6))

# Actual sales
ax5.plot(
    prediction_data["Date"],
    prediction_data["Sales"],
    label="Actual Sales"
)

# Predicted sales
ax5.plot(
    future_df["Date"],
    future_df["Predicted Sales"],
    linestyle="dashed",
    label="Predicted Sales"
)

ax5.set_title("Sales Forecast")
ax5.set_xlabel("Date")
ax5.set_ylabel("Sales")

ax5.legend()

st.pyplot(fig5)

# Prediction table
st.subheader("Predicted Future Sales")

st.dataframe(future_df.head(10))

st.divider()

# ==============================
# BUSINESS RECOMMENDATIONS
# ==============================

st.header("Business Recommendations")

top_product = sales_by_product.idxmax()

st.success(
    f"Top-performing product line: {top_product}"
)

st.info(
    "E-wallet and cash payments dominate customer transactions. "
    "Consider optimizing digital payment experiences."
)

st.warning(
    "Monitor lower-performing product categories and evaluate "
    "marketing or pricing strategies."
)

# ==============================
# FOOTER
# ==============================

st.markdown("---")

st.caption(
    "Built by Craig | Business Intelligence Project"
)