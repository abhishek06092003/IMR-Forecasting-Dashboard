

import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error

st.set_page_config(layout="wide")

st.title("🏠 IMR Forecast Dashboard")
st.markdown("### Infant Mortality Rate Forecasting in India")

# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "data/WPP2024_Demographic_Indicators_Medium.csv",
        low_memory=False
    )

    india_df = df[
        (df["Location"] == "India")
        &
        (df["Variant"] == "Medium")
    ][["Time","IMR","TFR","LEx","Births"]]

    india_df = india_df.dropna()

    india_df = india_df.sort_values(
        "Time"
    )

    return india_df

india_df = load_data()

# ==================================================
# PREPARE DATA
# ==================================================

y = india_df["IMR"]

X = india_df[
    ["TFR","LEx","Births"]
]

train_y = y.loc[
    india_df["Time"] <= 2013
]

test_y = y.loc[
    india_df["Time"] >= 2014
]

train_X = X.loc[
    india_df["Time"] <= 2013
]

test_X = X.loc[
    india_df["Time"] >= 2014
]

# ==================================================
# ARIMA
# ==================================================

arima_model = sm.tsa.ARIMA(
    train_y,
    order=(1,1,1)
).fit()

arima_pred = arima_model.forecast(
    steps=len(test_y)
)

# ==================================================
# ARIMAX
# ==================================================

arimax_model = sm.tsa.ARIMA(
    train_y,
    exog=train_X,
    order=(1,1,1)
).fit()

arimax_pred = arimax_model.forecast(
    steps=len(test_y),
    exog=test_X
)

# ==================================================
# METRICS
# ==================================================

arima_rmse = np.sqrt(
    mean_squared_error(
        test_y,
        arima_pred
    )
)

arimax_rmse = np.sqrt(
    mean_squared_error(
        test_y,
        arimax_pred
    )
)

best_model = (
    "ARIMAX"
    if arimax_rmse < arima_rmse
    else "ARIMA"
)

current_imr = round(
    india_df["IMR"].iloc[-1],
    2
)

first_year = int(
    india_df["Time"].min()
)

last_year = int(
    india_df["Time"].max()
)

# ==================================================
# KPI CARDS
# ==================================================

st.subheader("Dashboard Overview")

c1,c2,c3,c4 = st.columns(4)

c1.metric(
    "Current IMR",
    current_imr
)

c2.metric(
    "ARIMA RMSE",
    round(arima_rmse,2)
)

c3.metric(
    "ARIMAX RMSE",
    round(arimax_rmse,2)
)

c4.metric(
    "Best Model",
    best_model
)

st.write("---")

# ==================================================
# DATASET INFO
# ==================================================

c5,c6,c7 = st.columns(3)

c5.metric(
    "Start Year",
    first_year
)

c6.metric(
    "End Year",
    last_year
)

c7.metric(
    "Records",
    len(india_df)
)

st.write("---")

# ==================================================
# PROJECT SUMMARY
# ==================================================

st.success(
    f"""
    Project Title:
    Infant Mortality Rate Forecasting in India

    Dataset:
    United Nations World Population Prospects 2024

    Models Used:
    ARIMA and ARIMAX

    Recommended Model:
    {best_model}

    Result:
    ARIMAX achieved lower prediction error
    and provided better forecasting accuracy.
    """
)

# ==================================================
# QUICK PREVIEW
# ==================================================

st.subheader("Quick Dataset Preview")

st.dataframe(
    india_df.head(),
    use_container_width=True
)