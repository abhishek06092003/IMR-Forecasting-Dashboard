import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error, mean_absolute_error

st.set_page_config(page_title="IMR Forecast Dashboard")

st.title("Infant Mortality Rate Forecasting in India")
st.write("ARIMA vs ARIMAX Comparison")

# ---------------------
# Load Dataset
# ---------------------

df = pd.read_csv(
    "WPP2024_Demographic_Indicators_Medium.csv",
    low_memory=False
)

# India + Medium Variant

india_df = df[
    (df["Location"] == "India") &
    (df["Variant"] == "Medium")
]

india_df = india_df[
    ["Time", "IMR", "TFR", "LEx", "Births"]
].dropna()

india_df = india_df.sort_values("Time")

# ---------------------
# Dataset Preview
# ---------------------

st.subheader("Dataset Preview")
st.dataframe(india_df.head())

# ---------------------
# Historical IMR Graph
# ---------------------

st.subheader("Historical IMR Trend")

st.line_chart(
    india_df.set_index("Time")["IMR"]
)

# ---------------------
# Prepare Data
# ---------------------

y = india_df["IMR"]
X = india_df[["TFR", "LEx", "Births"]]

train_y = y.loc[india_df["Time"] <= 2013]
test_y = y.loc[india_df["Time"] >= 2014]

train_X = X.loc[india_df["Time"] <= 2013]
test_X = X.loc[india_df["Time"] >= 2014]

# ---------------------
# Model Select
# ---------------------

model_name = st.selectbox(
    "Select Model",
    ["ARIMA", "ARIMAX"]
)

# ---------------------
# Train Model
# ---------------------

if model_name == "ARIMA":

    model = sm.tsa.ARIMA(
        train_y,
        order=(1,1,1)
    ).fit()

    pred = model.forecast(
        steps=len(test_y)
    )

else:

    model = sm.tsa.ARIMA(
        train_y,
        exog=train_X,
        order=(1,1,1)
    ).fit()

    pred = model.forecast(
        steps=len(test_y),
        exog=test_X
    )

# ---------------------
# Metrics
# ---------------------

rmse = np.sqrt(
    mean_squared_error(test_y, pred)
)

mae = mean_absolute_error(
    test_y,
    pred
)

mape = np.mean(
    np.abs((test_y - pred) / test_y)
) * 100

st.subheader("Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric("RMSE", round(rmse, 2))
c2.metric("MAE", round(mae, 2))
c3.metric("MAPE", round(mape, 2))

# ---------------------
# Actual vs Predicted
# ---------------------

st.subheader("Actual vs Predicted")

fig, ax = plt.subplots(figsize=(10,5))

ax.plot(
    test_y.index,
    test_y.values,
    label="Actual",
    color="black"
)

ax.plot(
    test_y.index,
    pred,
    label=model_name,
    color="blue"
)

ax.set_xlabel("Year")
ax.set_ylabel("IMR")

ax.legend()
ax.grid()

st.pyplot(fig)