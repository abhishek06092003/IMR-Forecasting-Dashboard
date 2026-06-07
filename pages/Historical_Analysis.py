import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Historical Analysis",
    layout="wide"
)

st.title("📈 Historical Analysis of India")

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
# DATA OVERVIEW
# ==================================================

st.subheader("Historical Data Overview")

c1,c2,c3,c4 = st.columns(4)

c1.metric(
    "Min IMR",
    round(india_df["IMR"].min(),2)
)

c2.metric(
    "Max IMR",
    round(india_df["IMR"].max(),2)
)

c3.metric(
    "Max Life Expectancy",
    round(india_df["LEx"].max(),2)
)

c4.metric(
    "Max TFR",
    round(india_df["TFR"].max(),2)
)

st.write("---")

# ==================================================
# IMR TREND
# ==================================================

st.subheader("Infant Mortality Rate Trend")

fig, ax = plt.subplots(
    figsize=(12,5)
)

ax.plot(
    india_df["Time"],
    india_df["IMR"],
    linewidth=2
)

ax.set_title(
    "Historical IMR Trend"
)

ax.set_xlabel("Year")
ax.set_ylabel("IMR")

ax.grid(True)

st.pyplot(fig)

# ==================================================
# TFR TREND
# ==================================================

st.subheader("Total Fertility Rate Trend")

fig, ax = plt.subplots(
    figsize=(12,5)
)

ax.plot(
    india_df["Time"],
    india_df["TFR"],
    linewidth=2
)

ax.set_title(
    "Historical TFR Trend"
)

ax.set_xlabel("Year")
ax.set_ylabel("TFR")

ax.grid(True)

st.pyplot(fig)

# ==================================================
# LIFE EXPECTANCY
# ==================================================

st.subheader("Life Expectancy Trend")

fig, ax = plt.subplots(
    figsize=(12,5)
)

ax.plot(
    india_df["Time"],
    india_df["LEx"],
    linewidth=2
)

ax.set_title(
    "Life Expectancy Trend"
)

ax.set_xlabel("Year")
ax.set_ylabel("Life Expectancy")

ax.grid(True)

st.pyplot(fig)

# ==================================================
# BIRTH TREND
# ==================================================

st.subheader("Birth Trend")

fig, ax = plt.subplots(
    figsize=(12,5)
)

ax.plot(
    india_df["Time"],
    india_df["Births"],
    linewidth=2
)

ax.set_title(
    "Birth Trend"
)

ax.set_xlabel("Year")
ax.set_ylabel("Births")

ax.grid(True)

st.pyplot(fig)

# ==================================================
# MULTI VARIABLE COMPARISON
# ==================================================

st.subheader("Combined Trend Comparison")

plot_df = india_df.copy()

plot_df["IMR"] = (
    plot_df["IMR"] /
    plot_df["IMR"].max()
)

plot_df["TFR"] = (
    plot_df["TFR"] /
    plot_df["TFR"].max()
)

plot_df["LEx"] = (
    plot_df["LEx"] /
    plot_df["LEx"].max()
)

fig, ax = plt.subplots(
    figsize=(12,6)
)

ax.plot(
    plot_df["Time"],
    plot_df["IMR"],
    label="IMR"
)

ax.plot(
    plot_df["Time"],
    plot_df["TFR"],
    label="TFR"
)

ax.plot(
    plot_df["Time"],
    plot_df["LEx"],
    label="Life Expectancy"
)

ax.set_title(
    "Normalized Trend Comparison"
)

ax.set_xlabel("Year")

ax.legend()

ax.grid(True)

st.pyplot(fig)

# ==================================================
# KEY OBSERVATIONS
# ==================================================

st.subheader("Key Historical Findings")

st.success(
    """
    1. Infant Mortality Rate has declined
       significantly over time.

    2. Life Expectancy has steadily increased.

    3. Total Fertility Rate has reduced.

    4. Health outcomes in India have
       improved substantially since 1950.

    5. The inverse relationship between
       IMR and Life Expectancy is clearly visible.
    """
)