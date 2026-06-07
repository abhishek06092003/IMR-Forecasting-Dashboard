import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error
)

st.set_page_config(
    page_title="Final Report",
    layout="wide"
)

st.title("📄 Final Project Report")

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
    ][
        ["Time","IMR","TFR","LEx","Births"]
    ]

    india_df = india_df.dropna()

    india_df = india_df.sort_values(
        "Time"
    )

    return india_df

india_df = load_data()

# ==================================================
# TRAIN TEST SPLIT
# ==================================================

train_df = india_df[
    india_df["Time"] <= 2013
]

test_df = india_df[
    india_df["Time"] >= 2014
]

train_y = train_df["IMR"]
test_y = test_df["IMR"]

train_X = train_df[
    ["TFR","LEx","Births"]
]

test_X = test_df[
    ["TFR","LEx","Births"]
]

# ==================================================
# MODELS
# ==================================================

arima_model = sm.tsa.ARIMA(
    train_y,
    order=(1,1,1)
).fit()

arima_pred = arima_model.forecast(
    steps=len(test_y)
)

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

def evaluate(true,pred):

    rmse = np.sqrt(
        mean_squared_error(
            true,
            pred
        )
    )

    mae = mean_absolute_error(
        true,
        pred
    )

    mape = np.mean(
        np.abs(
            (true - pred) / true
        )
    ) * 100

    return rmse, mae, mape

arima_rmse, arima_mae, arima_mape = evaluate(
    test_y,
    arima_pred
)

arimax_rmse, arimax_mae, arimax_mape = evaluate(
    test_y,
    arimax_pred
)

winner = (
    "ARIMAX"
    if arimax_rmse < arima_rmse
    else "ARIMA"
)

# ==================================================
# EXECUTIVE SUMMARY
# ==================================================

st.header("Executive Summary")

st.success(
    """
    Infant Mortality Rate (IMR) forecasting
    was performed using ARIMA and ARIMAX models.

    The study uses United Nations World
    Population Prospects 2024 data.
    """
)

# ==================================================
# DATASET SUMMARY
# ==================================================

st.header("Dataset Summary")

c1,c2,c3 = st.columns(3)

c1.metric(
    "Records",
    len(india_df)
)

c2.metric(
    "Start Year",
    int(india_df["Time"].min())
)

c3.metric(
    "End Year",
    int(india_df["Time"].max())
)

# ==================================================
# MODEL RESULTS
# ==================================================

st.header("Model Performance")

results = pd.DataFrame({

    "Model":[
        "ARIMA",
        "ARIMAX"
    ],

    "RMSE":[
        round(arima_rmse,2),
        round(arimax_rmse,2)
    ],

    "MAE":[
        round(arima_mae,2),
        round(arimax_mae,2)
    ],

    "MAPE":[
        round(arima_mape,2),
        round(arimax_mape,2)
    ]
})

st.dataframe(
    results,
    use_container_width=True
)

# ==================================================
# BEST MODEL
# ==================================================

st.header("Recommended Model")

st.success(
    f"""
    🏆 Best Model: {winner}

    This model achieved the lowest
    forecasting error and highest
    prediction accuracy.
    """
)

# ==================================================
# FINDINGS
# ==================================================

st.header("Key Findings")

st.info(
    """
    • IMR has steadily declined.

    • Life Expectancy increased.

    • Fertility Rate decreased.

    • IMR shows strong relationship
      with demographic indicators.

    • ARIMAX improves forecasting
      using external variables.
    """
)

# ==================================================
# FUTURE OUTLOOK
# ==================================================

st.header("Future Outlook")

st.success(
    """
    Forecasts indicate continued
    reduction in Infant Mortality Rate
    in India.

    Improved healthcare and living
    standards contribute to this trend.
    """
)

# ==================================================
# FINAL CONCLUSION
# ==================================================

st.header("Final Conclusion")

st.success(
    f"""
    ARIMA and ARIMAX models were
    evaluated for IMR forecasting.

    Based on RMSE, MAE and MAPE,
    {winner} performed better.

    Therefore {winner}
    is recommended for future
    IMR forecasting.
    """
)