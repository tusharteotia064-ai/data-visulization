import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
from scipy import stats

# Page Configuration
st.set_page_config(page_title="Task 2: Interactive EDA App", layout="wide", page_icon="📊")

st.title("📊 Task 2: Exploratory Data Analysis (EDA) Dashboard")
st.markdown("An interactive framework to ask questions, explore structures, map trends, test hypotheses, and catch data flaws.")

# File Uploader
uploaded_file = st.file_uploader("Upload your dataset (CSV format)", type=["csv"])

if uploaded_file is not None:
    # Load Data
    df = pd.read_csv(uploaded_file)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=[object, 'category']).columns.tolist()

    # ==========================================
    # 1. Ask Meaningful Questions Before Analysis
    # ==========================================
    st.header("1. Pre-Analysis Framing & Questions")
    with st.expander("💡 Click to document or review core analytical questions", expanded=True):
        st.markdown("""
        Before looking at the charts, it is vital to define what we want to solve:
        * **Target Context:** What is our primary target metric, and what drives its variance?
        * **Completeness:** Are missing values systemic or completely at random?
        * **Anomalies:** Do we expect operational extreme spikes (e.g., fraud, sales peaks)?
        """)
        user_notes = st.text_area("Document your specific dataset questions or hypotheses here:", 
                                  value="Example: Does column X have a strong linear correlation with column Y?")

    # ==========================================
    # 2. Explore Data Structure
    # ==========================================
    st.header("2. Data Structure Exploration")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Duplicate Rows", df.duplicated().sum())

    tab1, tab2 = st.tabs(["📋 Data Preview & Types", "📈 Statistical Summary"])
    
    with tab1:
        st.subheader("Data Types & Sample Rows")
        dtype_df = pd.DataFrame({"Data Type": df.dtypes.astype(str), "Non-Null Count": df.notnull().sum()})
        st.dataframe(dtype_df.T)
        st.dataframe(df.head(10))

    with tab2:
        st.subheader("Descriptive Statistics")
        st.dataframe(df.describe(include='all'))

    # ==========================================
    # 3. Identify Trends, Patterns & Anomalies
    # ==========================================
    st.header("3. Trends, Patterns & Anomalies")
    
    pattern_type = st.radio("Select Analysis Focus:", ["Univariate Distributions", "Bivariate Relationships", "Outlier & Anomaly Detection"], horizontal=True)

    if pattern_type == "Univariate Distributions" and numeric_cols:
        selected_col = st.selectbox("Select Numeric Column to View Distribution:", numeric_cols)
        fig = px.histogram(df, x=selected_col, marginal="box", title=f"Distribution of {selected_col}", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    elif pattern_type == "Bivariate Relationships" and len(numeric_cols) >= 2:
        col_x = st.selectbox("Select X Axis (Numeric):", numeric_cols, index=0)
        col_y = st.selectbox("Select Y Axis (Numeric):", numeric_cols, index=min(1, len(numeric_cols)-1))
        
        color_col = None
        if categorical_cols:
            if st.checkbox("Color-code by a Categorical Column?"):
                color_col = st.selectbox("Select Category:", categorical_cols)

        fig = px.scatter(df, x=col_x, y=col_y, color=color_col, title=f"{col_y} vs {col_x}", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    elif pattern_type == "Outlier & Anomaly Detection" and numeric_cols:
        selected_box = st.selectbox("Select Column to Screen for Outliers:", numeric_cols)
        fig = px.box(df, y=selected_box, points="all", title=f"Box Plot Analysis for {selected_box}", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    # ==========================================
    # 4. Test Hypotheses & Validate Assumptions
    # ==========================================
    st.header("4. Statistical Hypothesis Testing")
    
    test_choice = st.selectbox("Choose Statistical Test:", ["Correlation Heatmap", "Normality Test (Shapiro-Wilk)"])

    if test_choice == "Correlation Heatmap" and len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr()
        fig = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', title="Pearson Correlation Matrix")
        st.plotly_chart(fig, use_container_width=True)

    elif test_choice == "Normality Test (Shapiro-Wilk)" and numeric_cols:
        norm_col = st.selectbox("Select Column to Test for Normality:", numeric_cols)
        # Sample if dataset is too large for Shapiro-Wilk (Max 5000 points recommended)
        test_data = df[norm_col].dropna()
        if len(test_data) > 5000:
            test_data = test_data.sample(5000, random_state=42)
        
        stat, p_val = stats.shapiro(test_data)
        
        st.metric("Shapiro-Wilk Statistic", f"{stat:.4f}")
        st.metric("p-value", f"{p_val:.4e}")
        
        if p_val < 0.05:
            st.error("❌ Reject Null Hypothesis: The data is **NOT** normally distributed.")
        else:
            st.success("✅ Fail to Reject Null Hypothesis: The data appears to follow a **NORMAL** distribution.")

    # ==========================================
    # 5. Detect Potential Data Issues
    # ==========================================
    st.header("5. Data Quality & Issue Detection")
    
    # Missing Values Analysis
    missing_series = df.isnull().sum()
    missing_pct = (missing_series / len(df)) * 100
    missing_df = pd.DataFrame({"Missing Count": missing_series, "Percentage (%)": missing_pct}).sort_values(by="Missing Count", ascending=False)
    
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("Missing Value Log")
        st.dataframe(missing_df[missing_df["Missing Count"] > 0])
        
    with col_right:
        st.subheader("High Cardinality Tracker (Categorical Fields)")
        cardinality = [{ "Column": col, "Unique Values": df[col].nunique() } for col in categorical_cols]
        if cardinality:
            st.dataframe(pd.DataFrame(cardinality).sort_values(by="Unique Values", ascending=False))
        else:
            st.info("No categorical columns identified.")

else:
    st.info("👋 Welcome! Please upload a CSV dataset file using the sidebar or browser area to begin your interactive EDA.")
