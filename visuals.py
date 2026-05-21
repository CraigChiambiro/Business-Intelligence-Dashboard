import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/sales.csv")

# ==============================
# GRAPH 1 — Product Line Sales
# ==============================

sales_by_product = df.groupby("Product line")["Sales"].sum()

plt.figure(figsize=(10,6))
sales_by_product.sort_values().plot(kind="barh")

plt.title("Total Sales by Product Line")
plt.xlabel("Sales")
plt.ylabel("Product Line")

# Save graph
plt.savefig("product_sales.png")

# Show graph
plt.show()


# ==============================
# GRAPH 2 — Payment Methods
# ==============================

payment_counts = df["Payment"].value_counts()

plt.figure(figsize=(8,5))
payment_counts.plot(kind="bar")

plt.title("Most Popular Payment Methods")
plt.xlabel("Payment Method")
plt.ylabel("Number of Transactions")

# Save graph
plt.savefig("payment_methods.png")

# Show graph
plt.show()


# ==============================
# GRAPH 3 — Sales Over Time
# ==============================

# Convert date column
df["Date"] = pd.to_datetime(df["Date"])

# Group sales by date
sales_over_time = df.groupby("Date")["Sales"].sum()

plt.figure(figsize=(12,6))
sales_over_time.plot()

plt.title("Sales Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Total Sales")

# Save graph
plt.savefig("sales_trend.png")

# Show graph
plt.show()


# ==============================
# GRAPH 4 — Customer Ratings
# ==============================

plt.figure(figsize=(8,5))

plt.hist(df["Rating"], bins=10)

plt.title("Customer Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Frequency")

# Save graph
plt.savefig("ratings_distribution.png")

# Show graph
plt.show()