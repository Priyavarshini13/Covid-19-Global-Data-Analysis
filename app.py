import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# ---------------------------
# PAGE SETTINGS
# ---------------------------
st.set_page_config(
    page_title="COVID Data Science Dashboard",
    layout="wide"
)

st.title("COVID-19 Data Science Visualizations")

# ---------------------------
# LOAD DATA
# ---------------------------
df = pd.read_csv("covid_preprocessed.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head(100))

# ---------------------------
# BASIC INFO
# ---------------------------
st.subheader("Dataset Shape")

col1, col2 = st.columns(2)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

# ---------------------------
# NULL VALUES
# ---------------------------
st.subheader("Missing Values")

missing = df.isnull().sum()

fig1 = px.bar(
    x=missing.index,
    y=missing.values,
    labels={"x":"Columns","y":"Missing Values"},
    title="Missing Values per Column"
)

st.plotly_chart(fig1, use_container_width=True)

# ---------------------------
# CORRELATION HEATMAP
# ---------------------------
st.subheader("Correlation Heatmap")

numeric_df = df.select_dtypes(include=['number'])

corr_matrix = numeric_df.corr()

fig2, ax = plt.subplots(figsize=(14,8))

sns.heatmap(
    corr_matrix,
    cmap="coolwarm",
    annot=False,
    linewidths=0.3,
    ax=ax
)

ax.set_xticklabels(
    ax.get_xticklabels(),
    rotation=90,
    fontsize=8
)

ax.set_yticklabels(
    ax.get_yticklabels(),
    rotation=0,
    fontsize=8
)

st.pyplot(fig2)

# ---------------------------
# HISTOGRAMS
# ---------------------------
st.subheader("Feature Distribution")

selected_column = st.selectbox(
    "Choose Numeric Column",
    numeric_df.columns
)

fig3 = px.histogram(
    df,
    x=selected_column,
    title=f"Distribution of {selected_column}"
)

st.plotly_chart(fig3, use_container_width=True)

# ---------------------------
# SCATTER PLOT
# ---------------------------
st.subheader("Scatter Plot")

x_axis = st.selectbox(
    "Select X-axis",
    numeric_df.columns,
    key="x"
)

y_axis = st.selectbox(
    "Select Y-axis",
    numeric_df.columns,
    key="y"
)

fig4 = px.scatter(
    df,
    x=x_axis,
    y=y_axis,
    title=f"{x_axis} vs {y_axis}"
)

st.plotly_chart(fig4, use_container_width=True)

# ---------------------------
# END
# ---------------------------
st.success("Dashboard Loaded Successfully")

#cd "D:\VS Projects\DS_Project"
##.\ds_env\Scripts\activate
#streamlit run app.py