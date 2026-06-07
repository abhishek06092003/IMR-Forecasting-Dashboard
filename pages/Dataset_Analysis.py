import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Dataset Analysis",
    layout="wide"
)

st.title("📂 Dataset Analysis")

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
    ]

    return india_df

india_df = load_data()

# ==================================================
# DATASET OVERVIEW
# ==================================================

st.subheader("Dataset Overview")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Rows",
    india_df.shape[0]
)

c2.metric(
    "Columns",
    india_df.shape[1]
)

c3.metric(
    "Missing Values",
    int(india_df.isnull().sum().sum())
)

st.write("---")

# ==================================================
# DATA PREVIEW
# ==================================================

st.subheader("Dataset Preview")

st.dataframe(
    india_df.head(10),
    use_container_width=True
)

# ==================================================
# SELECTED FEATURES
# ==================================================

st.subheader("Selected Variables")

selected_df = india_df[
    [
        "Time",
        "IMR",
        "TFR",
        "LEx",
        "Births"
    ]
]

st.dataframe(
    selected_df.head(20),
    use_container_width=True
)

# ==================================================
# DATA TYPES
# ==================================================

st.subheader("Column Data Types")

dtype_df = pd.DataFrame({
    "Column": india_df.columns,
    "Data Type": india_df.dtypes.astype(str)
})

st.dataframe(
    dtype_df,
    use_container_width=True
)

# ==================================================
# MISSING VALUES
# ==================================================

st.subheader("Missing Values")

missing_df = pd.DataFrame({
    "Column": india_df.columns,
    "Missing Values": india_df.isnull().sum().values
})

st.dataframe(
    missing_df,
    use_container_width=True
)

# ==================================================
# STATISTICAL SUMMARY
# ==================================================

st.subheader("Statistical Summary")

st.dataframe(
    selected_df.describe(),
    use_container_width=True
)

# ==================================================
# YEAR RANGE
# ==================================================

st.subheader("Year Information")

min_year = int(
    selected_df["Time"].min()
)

max_year = int(
    selected_df["Time"].max()
)

c4, c5 = st.columns(2)

c4.metric(
    "Start Year",
    min_year
)

c5.metric(
    "End Year",
    max_year
)

# ==================================================
# FEATURE DESCRIPTIONS
# ==================================================

st.subheader("Variable Description")

feature_info = pd.DataFrame({
    "Feature": [
        "IMR",
        "TFR",
        "LEx",
        "Births"
    ],
    "Description": [
        "Infant Mortality Rate",
        "Total Fertility Rate",
        "Life Expectancy",
        "Total Births"
    ]
})

st.table(feature_info)

# ==================================================
# CONCLUSION
# ==================================================

st.success(
    """
    Dataset successfully filtered for India
    using the Medium Variant scenario.

    Variables selected for forecasting:

    • IMR (Target Variable)

    • TFR

    • Life Expectancy (LEx)

    • Births

    These variables are used for
    ARIMA and ARIMAX forecasting.
    """
)