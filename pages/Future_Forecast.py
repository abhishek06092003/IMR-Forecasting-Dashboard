import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm

st.set_page_config(
    page_title="Future Forecast",
    layout="wide"
)

st.title("🔮 Future IMR Forecast")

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

train_X = train_df[
    ["TFR","LEx","Births"]
]

test_X = test_df[
    ["TFR","LEx","Births"]
]

# ==================================================
# DEBUG
# ==================================================

st.write("Train Records:", len(train_df))
st.write("Future Records:", len(test_df))

# ==================================================
# TRAIN MODELS
# ==================================================

arima_model = sm.tsa.ARIMA(
    train_y,
    order=(1,1,1)
).fit()

arimax_model = sm.tsa.ARIMA(
    train_y,
    exog=train_X,
    order=(1,1,1)
).fit()

# ==================================================
# FUTURE YEARS
# ==================================================

future_df = india_df[
    india_df["Time"].between(
        2024,
        2033
    )
]

future_years = future_df["Time"].tolist()

future_X = future_df[
    ["TFR","LEx","Births"]
]

# ==================================================
# FORECAST
# ==================================================

arima_forecast = arima_model.forecast(
    steps=len(future_df)
)

arimax_forecast = arimax_model.forecast(
    steps=len(future_df),
    exog=future_X
)

# ==================================================
# TABLE
# ==================================================

forecast_df = pd.DataFrame({

    "Year": future_years,

    "ARIMA Forecast":
        np.round(
            arima_forecast,
            2
        ),

    "ARIMAX Forecast":
        np.round(
            arimax_forecast,
            2
        )
})

st.subheader(
    "Forecast Table"
)

st.dataframe(
    forecast_df,
    use_container_width=True
)

# ==================================================
# GRAPH
# ==================================================

fig, ax = plt.subplots(
    figsize=(12,6)
)

ax.plot(
    forecast_df["Year"],
    forecast_df["ARIMA Forecast"],
    marker="o",
    label="ARIMA"
)

ax.plot(
    forecast_df["Year"],
    forecast_df["ARIMAX Forecast"],
    marker="o",
    label="ARIMAX"
)

ax.set_xlabel("Year")
ax.set_ylabel("IMR")

ax.legend()

ax.grid(True)

st.pyplot(fig)

# ==================================================
# DOWNLOAD
# ==================================================

csv = forecast_df.to_csv(
    index=False
)

st.download_button(
    "📥 Download Forecast CSV",
    csv,
    "future_forecast.csv",
    "text/csv"
)