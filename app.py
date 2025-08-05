import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

st.title("📈 Store Sales Trend Monitoring")

# Load dataset
df = pd.read_csv("store_sales_trend.csv")
df["date"] = pd.to_datetime(df["date"])

# Sidebar - Store filter
store = st.sidebar.selectbox("Select Store Location", df["store_location"].unique())

# Filter by store
store_data = df[df["store_location"] == store].sort_values("date")

# Line chart
st.subheader(f"📊 Sales Trend for {store}")
st.line_chart(store_data.set_index("date")["sales"])

# Linear Regression for Trend
store_data["day_number"] = (store_data["date"] - store_data["date"].min()).dt.days
X = store_data[["day_number"]]
y = store_data["sales"]

model = LinearRegression()
model.fit(X, y)
trend = model.predict(X)

# Display Trend Plot
fig, ax = plt.subplots()
ax.plot(store_data["date"], y, label="Actual Sales")
ax.plot(store_data["date"], trend, color="red", linestyle="--", label="Trend Line")
ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.set_title(f"Trend Line for {store}")
ax.legend()
st.pyplot(fig)

# Trend interpretation
slope = model.coef_[0]
if slope > 0:
    st.success(f"✅ Positive Growth Detected (Slope: {slope:.2f})")
else:
    st.warning(f"⚠️ No Growth or Negative Trend (Slope: {slope:.2f})")