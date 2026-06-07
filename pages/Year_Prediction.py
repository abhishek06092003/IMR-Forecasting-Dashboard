import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Year Prediction",
    layout="wide"
)

st.title("🎯 Year Wise IMR Prediction")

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

years = india_df.loc[
    india_df["Time"] >= 2014,
    "Time"
].tolist()

# ==================================================
# TRAIN MODELS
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
# USER INPUT
# ==================================================

st.subheader("Select Year")

selected_year = st.selectbox(
    "Choose Year",
    years
)

# ==================================================
# FIND INDEX
# ==================================================

idx = years.index(
    selected_year
)

actual = float(
    test_y.iloc[idx]
)

arima_value = float(
    arima_pred.iloc[idx]
)

arimax_value = float(
    arimax_pred.iloc[idx]
)

# ==================================================
# KPI CARDS
# ==================================================

st.subheader(
    f"Prediction Results : {selected_year}"
)

c1,c2,c3 = st.columns(3)

c1.metric(
    "Actual IMR",
    round(actual,2)
)

c2.metric(
    "ARIMA Prediction",
    round(arima_value,2)
)

c3.metric(
    "ARIMAX Prediction",
    round(arimax_value,2)
)

st.write("---")

# ==================================================
# ERROR ANALYSIS
# ==================================================

arima_error = abs(
    actual - arima_value
)

arimax_error = abs(
    actual - arimax_value
)

c4,c5 = st.columns(2)

c4.metric(
    "ARIMA Error",
    round(arima_error,2)
)

c5.metric(
    "ARIMAX Error",
    round(arimax_error,2)
)

# ==================================================
# BEST MODEL
# ==================================================

if arimax_error < arima_error:

    winner = "ARIMAX"

else:

    winner = "ARIMA"

st.success(
    f"🏆 Best Model for {selected_year}: {winner}"
)

# ==================================================
# COMPARISON TABLE
# ==================================================

st.subheader(
    "Comparison Table"
)

comparison_df = pd.DataFrame({

    "Model":[
        "Actual",
        "ARIMA",
        "ARIMAX"
    ],

    "IMR":[
        actual,
        arima_value,
        arimax_value
    ]
})

st.dataframe(
    comparison_df,
    use_container_width=True
)

# ==================================================
# BAR CHART
# ==================================================

st.subheader(
    "Prediction Comparison"
)

fig, ax = plt.subplots(
    figsize=(8,4)
)

ax.bar(
    comparison_df["Model"],
    comparison_df["IMR"]
)

ax.set_ylabel(
    "IMR"
)

ax.set_title(
    f"Actual vs Predicted ({selected_year})"
)

st.pyplot(fig)

# ==================================================
# DETAILED ANALYSIS
# ==================================================

st.subheader(
    "Detailed Analysis"
)

st.info(
    f"""
    Year Selected:
    {selected_year}

    Actual IMR:
    {round(actual,2)}

    ARIMA Prediction:
    {round(arima_value,2)}

    ARIMAX Prediction:
    {round(arimax_value,2)}

    ARIMA Error:
    {round(arima_error,2)}

    ARIMAX Error:
    {round(arimax_error,2)}

    Recommended Model:
    {winner}
    """
)

# ==================================================
# CONCLUSION
# ==================================================

if winner == "ARIMAX":

    st.success(
        """
        Conclusion:

        ARIMAX produced predictions
        closer to the actual IMR value.

        The inclusion of external
        demographic variables improved
        forecasting accuracy.
        """
    )

else:

    st.success(
        """
        Conclusion:

        ARIMA produced predictions
        closer to the actual IMR value.

        Historical IMR data alone was
        sufficient for this year.
        """
    )