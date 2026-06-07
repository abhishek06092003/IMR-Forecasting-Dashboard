import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error
)

st.set_page_config(
    page_title="Model Comparison",
    layout="wide"
)

st.title("⚔️ ARIMA vs ARIMAX Model Comparison")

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
# ARIMA MODEL
# ==================================================

arima_model = sm.tsa.ARIMA(
    train_y,
    order=(1,1,1)
).fit()

arima_pred = arima_model.forecast(
    steps=len(test_y)
)

# ==================================================
# ARIMAX MODEL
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
# METRICS FUNCTION
# ==================================================

def evaluate(true, pred):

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

# ==================================================
# CALCULATE METRICS
# ==================================================

arima_rmse, arima_mae, arima_mape = evaluate(
    test_y,
    arima_pred
)

arimax_rmse, arimax_mae, arimax_mape = evaluate(
    test_y,
    arimax_pred
)

# ==================================================
# WINNER
# ==================================================

winner = (
    "ARIMAX"
    if arimax_rmse < arima_rmse
    else "ARIMA"
)

# ==================================================
# KPI CARDS
# ==================================================

st.subheader("Performance Summary")

c1,c2,c3,c4 = st.columns(4)

c1.metric(
    "ARIMA RMSE",
    round(arima_rmse,2)
)

c2.metric(
    "ARIMAX RMSE",
    round(arimax_rmse,2)
)

c3.metric(
    "ARIMA MAE",
    round(arima_mae,2)
)

c4.metric(
    "ARIMAX MAE",
    round(arimax_mae,2)
)

st.write("---")

# ==================================================
# COMPARISON TABLE
# ==================================================

st.subheader(
    "Model Performance Table"
)

comparison_df = pd.DataFrame({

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
    comparison_df,
    use_container_width=True
)

# ==================================================
# RMSE COMPARISON
# ==================================================

st.subheader(
    "RMSE Comparison"
)

fig, ax = plt.subplots(
    figsize=(8,4)
)

ax.bar(
    comparison_df["Model"],
    comparison_df["RMSE"]
)

ax.set_ylabel("RMSE")

ax.set_title(
    "Model Error Comparison"
)

st.pyplot(fig)

# ==================================================
# ACTUAL VS PREDICTED
# ==================================================

st.subheader(
    "Actual vs Predicted"
)

years = india_df.loc[
    india_df["Time"] >= 2014,
    "Time"
]

fig, ax = plt.subplots(
    figsize=(12,6)
)

ax.plot(
    years,
    test_y.values,
    label="Actual",
    linewidth=2
)

ax.plot(
    years,
    arima_pred,
    label="ARIMA",
    linestyle="--"
)

ax.plot(
    years,
    arimax_pred,
    label="ARIMAX",
    linestyle="--"
)

ax.set_xlabel("Year")

ax.set_ylabel("IMR")

ax.legend()

ax.grid(True)

st.pyplot(fig)

# ==================================================
# WINNER SECTION
# ==================================================

st.subheader(
    "Recommended Model"
)

if winner == "ARIMAX":

    st.success(
        f"""
        🏆 Best Model: {winner}

        ARIMAX achieved lower forecasting
        error than ARIMA.

        External variables such as
        TFR, Life Expectancy and Births
        improved prediction accuracy.
        """
    )

else:

    st.success(
        f"""
        🏆 Best Model: {winner}

        ARIMA achieved lower forecasting
        error than ARIMAX.
        """
    )

# ==================================================
# FINAL CONCLUSION
# ==================================================

st.info(
    """
    Conclusion:

    ARIMA uses only historical IMR values.

    ARIMAX uses historical IMR values
    along with external demographic
    variables.

    Therefore ARIMAX generally provides
    more realistic forecasts and better
    predictive performance.
    """
)