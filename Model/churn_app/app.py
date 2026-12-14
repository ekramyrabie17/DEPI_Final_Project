import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Churn Intelligence", page_icon="📉", layout="wide")

DATA = "data/telecom_churn_clean.csv"
PREDS = "data/predictions_all_models.csv"
RESULTS = "data/results_all_models.csv"
MODEL_FILES = {
    "Logistic Regression": ("models/logistic_regression.pkl", "lr_churn_prob"),
    "KNN": ("models/knn.pkl", "knn_churn_prob"),
    "Decision Tree": ("models/decision_tree.pkl", "dt_churn_prob"),
    "SVM": ("models/svm.pkl", "svm_churn_prob"),
}
DROP_COLS = ["customer_id", "signup_date", "churn", "is_churned",
             "annual_revenue_at_risk", "tenure_bucket", "is_new_customer"]
ADDONS = ["online_security", "online_backup", "device_protection",
          "tech_support", "streaming_tv", "streaming_movies"]
TENURE_ORDER = ["0-1 Year", "1-2 Years", "2-3 Years", "3-4 Years", "4+ Years"]


@st.cache_data
def load_data():
    df = pd.read_csv(DATA)
    df["signup_date"] = pd.to_datetime(df["signup_date"])
    df["signup_year"] = df["signup_date"].dt.year
    return df


@st.cache_data
def load_preds():
    return pd.read_csv(PREDS)


@st.cache_data
def load_results():
    return pd.read_csv(RESULTS)


@st.cache_resource
def load_model(name):
    return joblib.load(MODEL_FILES[name][0])


def churn_rate_by(df, col, order=None):
    g = (df.groupby(col)["is_churned"].agg(["mean", "count"]).reset_index()
           .rename(columns={"mean": "churn_rate", "count": "customers"}))
    if order:
        g[col] = pd.Categorical(g[col], order, ordered=True)
        g = g.sort_values(col)
    return g


def bar_churn(df, col, title, order=None):
    g = churn_rate_by(df, col, order)
    fig = px.bar(g, x=col, y="churn_rate", text=g["churn_rate"].map("{:.1%}".format),
                 hover_data=["customers"], title=title)
    fig.update_yaxes(tickformat=".0%", title="Churn rate")
    fig.update_layout(xaxis_title=None, margin=dict(t=50, b=10))
    return fig


df = load_data()

st.sidebar.title("📉 Churn Intelligence")
page = st.sidebar.radio("Page", ["Overview", "Model Comparison",
                                 "High-Risk Customers", "Predict a Customer"])
st.sidebar.caption("Telecom churn · 7,043 customers")

# ------------------------------------------------------------------ Overview
if page == "Overview":
    st.title("Customer Churn Overview")

    with st.sidebar:
        st.markdown("### Filters")
        contracts = st.multiselect("Contract", sorted(df.contract_type.unique()),
                                   default=sorted(df.contract_type.unique()))
        internet = st.multiselect("Internet service", sorted(df.internet_service.unique()),
                                  default=sorted(df.internet_service.unique()))
    f = df[df.contract_type.isin(contracts) & df.internet_service.isin(internet)]
    if f.empty:
        st.warning("No customers match the selected filters.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(f):,}")
    c2.metric("Churn rate", f"{f.is_churned.mean():.1%}")
    c3.metric("Annual revenue at risk", f"${f.annual_revenue_at_risk.sum():,.0f}")
    c4.metric("Avg monthly charges", f"${f.monthly_charges.mean():,.2f}")

    a, b = st.columns(2)
    a.plotly_chart(bar_churn(f, "contract_type", "Churn by contract type"), width="stretch")
    b.plotly_chart(bar_churn(f, "internet_service", "Churn by internet service"), width="stretch")

    a, b = st.columns(2)
    a.plotly_chart(bar_churn(f, "tenure_bucket", "Churn by tenure", TENURE_ORDER), width="stretch")
    b.plotly_chart(bar_churn(f, "payment_method", "Churn by payment method"), width="stretch")

    seg = st.selectbox("Churn by segment", ["gender", "senior_citizen", "partner", "dependents",
                                            "paperless_billing", "has_support_ticket",
                                            "tech_support", "online_security"])
    st.plotly_chart(bar_churn(f, seg, f"Churn by {seg}"), width="stretch")

    st.subheader("Churn trend by signup year (cohorts)")
    t = churn_rate_by(f, "signup_year")
    fig = go.Figure(go.Scatter(x=t.signup_year, y=t.churn_rate, mode="lines+markers",
                               customdata=t.customers,
                               hovertemplate="%{x}: %{y:.1%} (%{customdata} customers)<extra></extra>"))
    fig.update_yaxes(tickformat=".0%", title="Churn rate")
    fig.update_xaxes(title="Signup year", dtick=1)
    st.plotly_chart(fig, width="stretch")
    st.caption("Older cohorts have had more time to churn, so compare cohorts with care.")

# ---------------------------------------------------------- Model comparison
elif page == "Model Comparison":
    st.title("Model Comparison")
    res = load_results().sort_values("F1", ascending=False).reset_index(drop=True)
    st.dataframe(res.style.format({c: "{:.4f}" for c in res.columns if c != "Model"})
                 .highlight_max(subset=[c for c in res.columns if c != "Model"], color="#cfe8cf"),
                 width="stretch", hide_index=True)

    long = res.melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group",
                 title="Test-set metrics")
    fig.update_yaxes(range=[0, 1])
    st.plotly_chart(fig, width="stretch")

    best = res.iloc[0]
    st.info(f"Highest F1: **{best.Model}** (F1 {best.F1:.3f}, Recall {best.Recall:.3f}, "
            f"ROC-AUC {best['ROC-AUC']:.3f}). Differences between the top models are small, "
            "so interpretability and recall (catching churners) can reasonably drive the final choice.")

# ----------------------------------------------------------- High-risk list
elif page == "High-Risk Customers":
    st.title("High-Risk Customers")
    preds = load_preds()
    model_name = st.selectbox("Model", list(MODEL_FILES))
    prob_col = MODEL_FILES[model_name][1]

    thr = st.slider("Churn-probability threshold", 0.1, 0.95, 0.7, 0.05)
    merged = preds.merge(df[["customer_id", "monthly_charges", "annual_revenue_at_risk"]],
                         on="customer_id", suffixes=("", "_df"))
    risky = merged[merged[prob_col] >= thr].sort_values(prob_col, ascending=False)

    c1, c2, c3 = st.columns(3)
    c1.metric("Customers flagged", f"{len(risky):,}")
    c2.metric("Share of test set", f"{len(risky) / len(merged):.1%}")
    c3.metric("Actually churned (precision)",
              f"{risky['actual'].mean():.1%}" if len(risky) else "–")

    show = ["customer_id", prob_col, "actual", "contract_type", "internet_service",
            "tenure_months", "monthly_charges", "avg_satisfaction_score", "total_tickets"]
    table = risky[show].rename(columns={prob_col: "churn_probability", "actual": "actually_churned"})
    st.dataframe(table.style.format({"churn_probability": "{:.1%}", "monthly_charges": "${:.2f}"}),
                 width="stretch", hide_index=True)
    st.download_button("Download list (CSV)", table.to_csv(index=False).encode(),
                       "high_risk_customers.csv", "text/csv")
    st.caption("Scores are for the held-out 20% test set, so they are not inflated by training data.")

# ------------------------------------------------------------- Predict one
else:
    st.title("Predict a Customer")
    model_name = st.selectbox("Model", list(MODEL_FILES), index=0)
    model = load_model(model_name)

    def opts(col):
        return sorted(df[col].unique())

    with st.form("customer"):
        st.subheader("Profile")
        a, b, c, d = st.columns(4)
        gender = a.selectbox("Gender", opts("gender"))
        senior = b.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = c.selectbox("Partner", opts("partner"))
        dependents = d.selectbox("Dependents", opts("dependents"))

        st.subheader("Account")
        a, b, c = st.columns(3)
        tenure = a.slider("Tenure (months)", 0, 72, 12)
        contract = b.selectbox("Contract", opts("contract_type"))
        payment = c.selectbox("Payment method", opts("payment_method"))
        a, b, c = st.columns(3)
        monthly = a.number_input("Monthly charges ($)", 15.0, 130.0, 70.0, 0.5)
        paperless = b.selectbox("Paperless billing", opts("paperless_billing"))
        total_default = round(monthly * tenure, 2)
        total = c.number_input("Total charges ($, 0 = auto)", 0.0, 10000.0, 0.0, 1.0)

        st.subheader("Services")
        a, b, c = st.columns(3)
        phone = a.selectbox("Phone service", opts("phone_service"))
        lines = b.selectbox("Multiple lines", opts("multiple_lines"))
        internet = c.selectbox("Internet service", opts("internet_service"))
        cols = st.columns(3)
        addon_vals = {}
        for i, col in enumerate(ADDONS):
            addon_vals[col] = cols[i % 3].selectbox(col.replace("_", " ").title(), opts(col))

        st.subheader("Usage & support")
        a, b, c, d = st.columns(4)
        tickets = a.number_input("Support tickets", 0, 10, 1)
        sat = b.slider("Avg satisfaction (0 = none)", 0.0, 5.0, 3.0, 0.5)
        data_gb = c.number_input("Avg monthly data (GB)", 0.0, 200.0, 75.0, 1.0)
        calls = d.number_input("Avg monthly call minutes", 0.0, 1500.0, 620.0, 10.0)
        go_btn = st.form_submit_button("Predict churn risk", type="primary")

    if go_btn:
        row = {
            "gender": gender, "senior_citizen": senior, "partner": partner, "dependents": dependents,
            "tenure_months": tenure, "contract_type": contract, "paperless_billing": paperless,
            "payment_method": payment, "monthly_charges": monthly,
            "total_charges": total if total > 0 else total_default,
            "phone_service": phone, "multiple_lines": lines, "internet_service": internet,
            **addon_vals,
            "total_tickets": tickets,
            "has_support_ticket": "Yes" if tickets > 0 else "No",
            "avg_satisfaction_score": sat,
            "avg_monthly_data_gb": data_gb, "avg_monthly_call_minutes": calls,
            "total_addons_subscribed": sum(v == "Yes" for v in addon_vals.values()),
            "no_satisfaction_score": int(sat == 0),
        }
        X_new = pd.DataFrame([row])[df.drop(columns=DROP_COLS + ["signup_year"]).columns]
        prob = float(model.predict_proba(X_new)[0, 1])

        level = "High" if prob >= 0.7 else "Medium" if prob >= 0.4 else "Low"
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number={"suffix": "%"},
            title={"text": f"Churn probability ({model_name})"},
            gauge={"axis": {"range": [0, 100]},
                   "steps": [{"range": [0, 40], "color": "#d4edda"},
                             {"range": [40, 70], "color": "#fff3cd"},
                             {"range": [70, 100], "color": "#f8d7da"}]}))
        fig.update_layout(height=300, margin=dict(t=60, b=10))
        st.plotly_chart(fig, width="stretch")
        st.subheader(f"Risk level: {level}")
        st.caption("Probabilities come from class-weighted models, so they run higher than the "
                   "real 26.5% base churn rate. Use them to rank customers rather than as exact odds.")
