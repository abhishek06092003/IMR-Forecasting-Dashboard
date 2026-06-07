import streamlit as st

st.set_page_config(
    page_title="IMR Forecast Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Infant Mortality Rate Forecasting in India")


st.markdown("---")

st.markdown("""
## Welcome

This dashboard analyzes and forecasts **Infant Mortality Rate (IMR) in India**
using:

- ARIMA Model
- ARIMAX Model

The project is based on the **United Nations World Population Prospects 2024 Dataset**.

Use the sidebar to navigate through different sections of the project.
""")

st.markdown("---")

st.subheader("📌 Dashboard Sections")

st.markdown("""
### 🏠 Dashboard
Project overview and model summary.

### 📂 Dataset Analysis
Explore dataset structure, statistics and missing values.

### 📈 Historical Analysis
Analyze IMR, TFR, Life Expectancy and Birth trends.

### 🔥 Correlation Analysis
Study relationships between variables.

### ⚔️ Model Comparison
Compare ARIMA and ARIMAX performance.

### 🎯 Year Prediction
Check actual vs predicted IMR values for selected years.

### 🔮 Future Forecast
View future IMR forecasts.

### 📄 Final Report
Project conclusions and recommendations.
""")

st.markdown("---")

st.success(
    """
    Recommended Model: ARIMAX

    Because it incorporates external demographic variables
    such as Fertility Rate, Life Expectancy and Births,
    resulting in better forecasting accuracy.
    """
)

st.info(
    """
    Developed using:
    Python • Streamlit • Pandas • Statsmodels • Matplotlib
    """
)