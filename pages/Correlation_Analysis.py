import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Correlation Analysis",
    layout="wide"
)

st.title("🔥 Correlation Analysis")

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

    return india_df

india_df = load_data()

# ==================================================
# CORRELATION MATRIX
# ==================================================

corr_matrix = india_df[
    ["IMR","TFR","LEx","Births"]
].corr()

# ==================================================
# HEATMAP
# ==================================================

st.subheader("Correlation Heatmap")

fig, ax = plt.subplots(
    figsize=(8,6)
)

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=1,
    ax=ax
)

ax.set_title(
    "Correlation Matrix"
)

st.pyplot(fig)

# ==================================================
# MATRIX TABLE
# ==================================================

st.subheader("Correlation Values")

st.dataframe(
    corr_matrix,
    use_container_width=True
)

# ==================================================
# STRONGEST PREDICTOR
# ==================================================

corr_with_imr = corr_matrix["IMR"].drop("IMR")

strongest_variable = (
    corr_with_imr.abs().idxmax()
)

strongest_value = (
    corr_with_imr[strongest_variable]
)

c1, c2 = st.columns(2)

c1.metric(
    "Strongest Predictor",
    strongest_variable
)

c2.metric(
    "Correlation",
    round(strongest_value,2)
)

# ==================================================
# BAR CHART
# ==================================================

st.subheader(
    "Relationship with IMR"
)

corr_df = pd.DataFrame({
    "Variable": corr_with_imr.index,
    "Correlation": corr_with_imr.values
})

fig, ax = plt.subplots(
    figsize=(8,4)
)

ax.bar(
    corr_df["Variable"],
    corr_df["Correlation"]
)

ax.set_title(
    "Correlation with IMR"
)

ax.set_ylabel(
    "Correlation"
)

ax.grid(True)

st.pyplot(fig)

# ==================================================
# INTERPRETATION
# ==================================================

st.subheader("Interpretation")

if strongest_value < 0:

    relation = "Negative"

else:

    relation = "Positive"

st.info(
    f"""
    Strongest Relationship:

    {strongest_variable}

    Correlation Value:

    {round(strongest_value,2)}

    Relationship Type:

    {relation}
    """
)

# ==================================================
# FINDINGS
# ==================================================

st.subheader(
    "Key Findings"
)

st.success(
    """
    1. Life Expectancy generally has a
       strong negative relationship with IMR.

    2. Total Fertility Rate generally
       shows a positive relationship with IMR.

    3. Births contribute additional
       explanatory information.

    4. These variables are suitable
       exogenous predictors for ARIMAX.

    5. Correlation analysis supports
       the use of ARIMAX over ARIMA.
    """
)