import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Healthcare Cost Prediction | Sohail Ahmed",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Custom CSS & Typography
# ---------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

[data-testid="stAppViewContainer"] {
    background-color: #F8FAFC;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%);
    padding: 2rem 2.25rem;
    border-radius: 16px;
    color: #FFFFFF;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.18);
}

.hero-badge {
    display: inline-block;
    background: rgba(56, 189, 248, 0.16);
    color: #7DD3FC;
    border: 1px solid rgba(125, 211, 252, 0.35);
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 0.75rem;
}

.hero-title {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    margin: 0 0 0.4rem 0;
    color: #FFFFFF;
    line-height: 1.2;
}

.hero-subtitle {
    font-size: 0.98rem;
    color: #CBD5E1;
    margin: 0;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}

.kpi-label {
    font-size: 0.76rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.35rem;
}

.kpi-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
}

.kpi-sub {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 0.25rem;
}

.sidebar-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
    font-size: 0.86rem;
    color: #334155;
}

.app-footer {
    text-align: center;
    color: #64748B;
    font-size: 0.85rem;
    padding: 1.5rem 0 0.5rem 0;
    border-top: 1px solid #E2E8F0;
    margin-top: 2.5rem;
}
</style>
""",
    unsafe_allow_html=True,
)


def render_kpi(label: str, value: str, sub: str = "") -> None:
    sub_html = f"<div class='kpi-sub'>{sub}</div>" if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="Inter, sans-serif", color="#0F172A", size=12),
        title_font=dict(size=15, color="#0F172A"),
        margin=dict(l=20, r=20, t=50, b=30),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
    )
    return fig


# ---------------------------------------------------------
# Data Loading & Caching
# ---------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    possible_paths = [
        os.path.join(os.path.dirname(__file__), "data", "medical_insurance_data.csv"),
        os.path.join(os.path.dirname(__file__), "medical_insurance_data.csv"),
        os.path.join(os.path.dirname(__file__), "dataset", "insurance.csv"),
    ]
    for path in possible_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["smoker_numeric"] = (
                df["smoker"].astype(str).str.lower() == "yes"
            ).astype(int)
            return df

    rng = np.random.default_rng(42)
    n = 1000
    smoker = rng.choice(["yes", "no"], n, p=[0.20, 0.80])
    return pd.DataFrame(
        {
            "age": rng.integers(18, 65, n),
            "sex": rng.choice(["female", "male"], n),
            "bmi": rng.uniform(16.0, 48.0, n),
            "children": rng.choice([0, 1, 2, 3, 4, 5], n, p=[0.4, 0.25, 0.18, 0.11, 0.04, 0.02]),
            "smoker": smoker,
            "smoker_numeric": (smoker == "yes").astype(int),
            "region": rng.choice(["southwest", "southeast", "northwest", "northeast"], n),
            "charges": rng.uniform(1500, 45000, n),
        }
    )


df_raw = load_data()


# ---------------------------------------------------------
# Model Training (Cached)
# ---------------------------------------------------------
@st.cache_resource
def train_insurance_models(df: pd.DataFrame):
    m_df = df.copy()
    m_df["is_smoker"] = (m_df["smoker"].astype(str).str.lower() == "yes").astype(int)
    m_df["is_male"] = (m_df["sex"].astype(str).str.lower() == "male").astype(int)

    region_dummies = pd.get_dummies(m_df["region"], prefix="region", drop_first=True)
    X = pd.concat(
        [m_df[["age", "bmi", "children", "is_smoker", "is_male"]], region_dummies],
        axis=1,
    )
    y = m_df["charges"]
    feature_columns = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    }

    results = []
    trained_models = {}
    for name, m in models.items():
        m.fit(X_train, y_train)
        y_pred = m.predict(X_test)
        results.append(
            {
                "Model": name,
                "R2 Score": r2_score(y_test, y_pred),
                "MAE ($)": mean_absolute_error(y_test, y_pred),
                "RMSE ($)": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            }
        )
        trained_models[name] = m

    cluster_features = m_df[["age", "bmi", "charges"]]
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    m_df["Risk_Cluster"] = kmeans.fit_predict(cluster_features)

    cluster_order = m_df.groupby("Risk_Cluster")["charges"].mean().sort_values().index
    cluster_names = {
        cluster_order[0]: "Tier 1: Low Actuarial Risk",
        cluster_order[1]: "Tier 2: Moderate Risk",
        cluster_order[2]: "Tier 3: High Actuarial Risk",
    }
    m_df["Risk_Tier"] = m_df["Risk_Cluster"].map(cluster_names)

    return (
        trained_models["Gradient Boosting"],
        feature_columns,
        pd.DataFrame(results).sort_values("R2 Score", ascending=False),
        m_df,
    )


best_model, feature_columns, benchmark_df, clustered_df = train_insurance_models(df_raw)

# ---------------------------------------------------------
# Sidebar Filters
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### Actuarial Analytics")
    st.markdown(
        """
        <div class="sidebar-card">
            <strong>Portfolio Project</strong><br>
            Engineered by <strong>Sohail Ahmed</strong><br>
            <a href="https://sohail.devsil.com" target="_blank" style="color:#2563EB;text-decoration:none;">sohail.devsil.com</a>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### Cohort Filters")

    selected_smoker = st.multiselect("Smoking Status", ["yes", "no"], default=["yes", "no"])
    all_regions = sorted(df_raw["region"].dropna().unique().tolist())
    selected_regions = st.multiselect("Region", all_regions, default=all_regions)
    selected_sex = st.multiselect("Sex", ["female", "male"], default=["female", "male"])

    age_min, age_max = int(df_raw["age"].min()), int(df_raw["age"].max())
    age_range = st.slider("Age Range", age_min, age_max, (age_min, age_max))

    bmi_min, bmi_max = float(df_raw["bmi"].min()), float(df_raw["bmi"].max())
    bmi_range = st.slider("BMI Range", bmi_min, bmi_max, (bmi_min, bmi_max))

filtered_df = df_raw[
    (df_raw["smoker"].isin(selected_smoker))
    & (df_raw["region"].isin(selected_regions))
    & (df_raw["sex"].isin(selected_sex))
    & (df_raw["age"].between(age_range[0], age_range[1]))
    & (df_raw["bmi"].between(bmi_range[0], bmi_range[1]))
]

if filtered_df.empty:
    st.warning("No records match the filter criteria. Showing all patient records.")
    filtered_df = df_raw.copy()

# ---------------------------------------------------------
# Hero Header & KPIs
# ---------------------------------------------------------
st.markdown(
    """
<div class="hero-banner">
    <div class="hero-badge">Actuarial ML &bull; Healthcare Expenditure</div>
    <h1 class="hero-title">Healthcare Cost Prediction &amp; Patient Risk Segmentation</h1>
    <p class="hero-subtitle">
        Actuarial healthcare expenditure analytics, K-Means patient risk stratification, and Gradient Boosting premium prediction.
    </p>
</div>
""",
    unsafe_allow_html=True,
)

total_pts = len(filtered_df)
mean_charge = float(filtered_df["charges"].mean())
non_smoker_mean = df_raw[df_raw["smoker"] == "no"]["charges"].mean()
smoker_mean = df_raw[df_raw["smoker"] == "yes"]["charges"].mean()
smoker_mult = (smoker_mean / non_smoker_mean) if non_smoker_mean > 0 else 1.0
med_age = float(filtered_df["age"].median())

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi("Analyzed Cohort", f"{total_pts:,}", "Filtered patient profiles")
with k2:
    render_kpi("Mean Annual Premium", f"${mean_charge:,.2f}", "Average billed charges")
with k3:
    render_kpi("Smoker Cost Multiple", f"{smoker_mult:.1f}x", "Smoking actuarial surcharge")
with k4:
    render_kpi("Median Age", f"{med_age:.0f} yrs", f"Best Model R²: {benchmark_df.iloc[0]['R2 Score']:.3f}")

st.write("")

# ---------------------------------------------------------
# Tabs Structure
# ---------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Expenditure Overview",
        "Risk Clustering (K-Means)",
        "Premium Estimator",
        "Model Benchmarks",
        "Data & Methodology",
    ]
)

with tab1:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        fig_scatter = px.scatter(
            filtered_df,
            x="bmi",
            y="charges",
            color="smoker",
            size="age",
            title="BMI vs Annual Medical Charges ($) by Smoking Status",
            color_discrete_map={"yes": "#EF4444", "no": "#10B981"},
            labels={"bmi": "Body Mass Index (BMI)", "charges": "Annual Charges ($)"},
        )
        st.plotly_chart(style_fig(fig_scatter, 400), use_container_width=True)

    with c2:
        try:
            import statsmodels.api  # noqa: F401
            _trend = "ols"
        except ImportError:
            _trend = None
        fig_age = px.scatter(
            filtered_df,
            x="age",
            y="charges",
            color="smoker",
            trendline=_trend,
            title="Age Progression vs Annual Charges ($)",
            color_discrete_map={"yes": "#EF4444", "no": "#10B981"},
            labels={"age": "Age (Years)", "charges": "Annual Charges ($)"},
        )
        st.plotly_chart(style_fig(fig_age, 400), use_container_width=True)

    c3, c4 = st.columns(2, gap="large")
    with c3:
        region_avg = filtered_df.groupby("region")["charges"].mean().reset_index()
        fig_reg = px.bar(
            region_avg,
            x="region",
            y="charges",
            color="region",
            text_auto=",.0f",
            title="Average Healthcare Premium by Region ($)",
            color_discrete_sequence=["#2563EB", "#0EA5E9", "#10B981", "#F59E0B"],
        )
        fig_reg.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_reg, 360), use_container_width=True)

    with c4:
        child_avg = filtered_df.groupby("children")["charges"].mean().reset_index()
        fig_child = px.line(
            child_avg,
            x="children",
            y="charges",
            markers=True,
            title="Mean Annual Charges by Number of Dependents ($)",
        )
        fig_child.update_traces(line_color="#2563EB", line_width=3)
        st.plotly_chart(style_fig(fig_child, 360), use_container_width=True)

with tab2:
    st.markdown(
        "Patients are segmented into 3 actuarial risk tiers using K-Means clustering on Age, BMI, and Annual Charges."
    )
    fig_clusters = px.scatter(
        clustered_df,
        x="bmi",
        y="charges",
        color="Risk_Tier",
        size="age",
        title="Patient Risk Tiers: BMI vs Healthcare Charges (Bubble Size = Age)",
        color_discrete_map={
            "Tier 1: Low Actuarial Risk": "#10B981",
            "Tier 2: Moderate Risk": "#F59E0B",
            "Tier 3: High Actuarial Risk": "#EF4444",
        },
    )
    st.plotly_chart(style_fig(fig_clusters, 440), use_container_width=True)

    tier_summary = (
        clustered_df.groupby("Risk_Tier")
        .agg(
            Patient_Count=("age", "count"),
            Avg_Age=("age", "mean"),
            Avg_BMI=("bmi", "mean"),
            Smoker_Rate=("smoker_numeric", "mean"),
            Avg_Charges=("charges", "mean"),
        )
        .reset_index()
    )
    tier_summary["Smoker_Rate_%"] = tier_summary["Smoker_Rate"] * 100
    st.dataframe(
        tier_summary[
            ["Risk_Tier", "Patient_Count", "Avg_Age", "Avg_BMI", "Smoker_Rate_%", "Avg_Charges"]
        ].style.format(
            {
                "Avg_Age": "{:.1f}",
                "Avg_BMI": "{:.1f}",
                "Smoker_Rate_%": "{:.1f}%",
                "Avg_Charges": "${:,.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

with tab3:
    st.markdown(
        "Simulate annual medical insurance expenditure using the trained Gradient Boosting Regressor."
    )
    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        in_age = st.slider("Patient Age", 18, 70, 35)
        in_sex = st.selectbox("Biological Sex", ["male", "female"])
    with col_in2:
        in_bmi = st.slider("Body Mass Index (BMI)", 15.0, 50.0, 27.5, step=0.1)
        in_children = st.selectbox("Covered Dependents", [0, 1, 2, 3, 4, 5], index=1)
    with col_in3:
        in_smoker = st.selectbox("Smoking Status", ["no", "yes"])
        in_region = st.selectbox("Geographic Region", all_regions)

    if st.button("Forecast Annual Healthcare Premium", type="primary"):
        row = {
            "age": in_age,
            "bmi": in_bmi,
            "children": in_children,
            "is_smoker": 1 if in_smoker == "yes" else 0,
            "is_male": 1 if in_sex == "male" else 0,
            f"region_{in_region}": 1,
        }
        X_input = pd.DataFrame([row]).reindex(columns=feature_columns, fill_value=0)
        pred_charge = max(0.0, float(best_model.predict(X_input)[0]))

        X_nonsmoker = X_input.copy()
        X_nonsmoker["is_smoker"] = 0
        non_smoker_charge = max(0.0, float(best_model.predict(X_nonsmoker)[0]))
        smoking_penalty = max(0.0, pred_charge - non_smoker_charge)

        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated Annual Premium", f"${pred_charge:,.2f}")
        m2.metric("Estimated Monthly Cost", f"${pred_charge / 12:,.2f}")
        m3.metric("Smoking Surcharge Impact", f"${smoking_penalty:,.2f}/yr")

with tab4:
    fig_bench = px.bar(
        benchmark_df,
        x="Model",
        y="R2 Score",
        color="R2 Score",
        color_continuous_scale="Blues",
        title="Regression Model Comparison (Holdout R² Score)",
        text_auto=".3f",
    )
    st.plotly_chart(style_fig(fig_bench, 380), use_container_width=True)

    st.dataframe(
        benchmark_df.style.format(
            {"R2 Score": "{:.3f}", "MAE ($)": "${:,.2f}", "RMSE ($)": "${:,.2f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

with tab5:
    st.markdown(
        """
        ### Methodology & Actuarial Context
        - **Objective:** Forecast medical insurance charges and segment patient risk tiers for actuarial planning.
        - **Key Finding:** Smoking combined with elevated BMI (`> 30`) produces a non-linear surge in annual healthcare charges.
        - **Models Benchmarked:** Linear Regression, Ridge, Random Forest, and Gradient Boosting Regressor.
        """
    )
    st.download_button(
        "Download Filtered Insurance Cohort (CSV)",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_medical_insurance.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.markdown(
    """
<div class="app-footer">
    <strong>Healthcare Cost Prediction &amp; Patient Risk Segmentation</strong> &bull; Engineered by <strong>Sohail Ahmed</strong> &bull;
    <a href="https://sohail.devsil.com" target="_blank" style="color:#2563EB;text-decoration:none;">sohail.devsil.com</a>
</div>
""",
    unsafe_allow_html=True,
)
