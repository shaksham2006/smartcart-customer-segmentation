import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="SmartCart Customer Segmentation", page_icon="🛒", layout="wide")

# ------------------------------------------------------------------ data
@st.cache_resource
def load():
    return joblib.load("models/artifacts.joblib")


A = load()
df = A["customers"]
persona = A["persona"]
name_of = {k: v["name"] for k, v in persona.items()}

ICONS = {"Premium Partnered Spenders": "💎", "Affluent Solo Shoppers": "🎯",
         "Budget Households with Kids": "👨‍👩‍👧", "Budget Solo Browsers": "🔎"}
order = sorted(df["persona"].unique())
COLOR = {"Premium Partnered Spenders": "#4F46E5", "Affluent Solo Shoppers": "#F59E0B",
         "Budget Households with Kids": "#10B981", "Budget Solo Browsers": "#06B6D4"}

# ------------------------------------------------------------------ style
st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #4F46E5 0%, #7C3AED 55%, #EC4899 100%);
       padding: 26px 32px; border-radius: 18px; color: white; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 2rem; color: white;}
.hero p {margin: 6px 0 0 0; opacity: .92; font-size: .98rem;}
.kpi {background: #F4F6FB; border-radius: 14px; padding: 16px 18px; border: 1px solid #E5E9F2;}
.kpi .l {font-size: .78rem; color: #6B7280; text-transform: uppercase; letter-spacing: .05em;}
.kpi .v {font-size: 1.7rem; font-weight: 700; color: #1F2937; margin-top: 2px;}
.seg {border-radius: 14px; padding: 16px 18px; background: white; border: 1px solid #E5E9F2;
      border-top: 5px solid var(--c); min-height: 215px; box-shadow: 0 1px 3px rgba(0,0,0,.05);}
.seg .t {font-weight: 700; font-size: 1.02rem; color: #1F2937;}
.seg .n {font-size: 1.5rem; font-weight: 800; color: var(--c); margin: 6px 0 2px 0;}
.seg .s {font-size: .82rem; color: #6B7280; margin-bottom: 8px;}
.seg .a {font-size: .86rem; color: #374151; line-height: 1.4;}
.result {border-radius: 16px; padding: 22px 26px; color: white; background: var(--c); margin: 6px 0 14px 0;}
.result .l {font-size: .8rem; opacity: .9; text-transform: uppercase; letter-spacing: .06em;}
.result .t {font-size: 1.7rem; font-weight: 800; margin: 2px 0 8px 0;}
.result .a {font-size: 1rem; opacity: .96;}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {border-radius: 10px 10px 0 0; padding: 8px 18px; font-weight: 600;}
</style>
""", unsafe_allow_html=True)


def kpi(col, label, value):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div></div>',
                 unsafe_allow_html=True)


def style_fig(fig, h=480):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=30, b=10),
                      legend_title_text="", font=dict(size=13))
    return fig


# ------------------------------------------------------------------ header
st.markdown(f"""
<div class="hero">
  <h1>🛒 SmartCart Customer Segmentation</h1>
  <p>{len(df):,} customers grouped into 4 behaviour-based segments &nbsp;·&nbsp;
  StandardScaler → PCA (3) → Agglomerative clustering (Ward, k=4)</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📊 Overview", "🧩 Segment profiles", "🔮 Segment checker"])

# ------------------------------------------------------------------ overview
with tab1:
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Customers", f"{len(df):,}")
    kpi(k2, "Avg. spending", f"{df['Total_Spending'].mean():,.0f}")
    kpi(k3, "Median income", f"{df['Income'].median():,.0f}")
    kpi(k4, "Silhouette score", f"{A['silhouette']:.2f}")

    st.write("")
    cols = st.columns(4)
    for col, name in zip(cols, order):
        seg = df[df["persona"] == name]
        k = int(seg["cluster"].iloc[0])
        col.markdown(
            f'<div class="seg" style="--c:{COLOR[name]}">'
            f'<div class="t">{ICONS.get(name, "")} {name}</div>'
            f'<div class="n">{len(seg):,}</div>'
            f'<div class="s">{len(seg) / len(df):.0%} of customers · avg spend {seg["Total_Spending"].mean():,.0f}</div>'
            f'<div class="a">{persona[k]["action"]}</div></div>', unsafe_allow_html=True)

    st.write("")
    view = st.radio("Cluster map", ["2D (PC1 vs PC2)", "3D (PC1–PC3)"], horizontal=True)
    if view.startswith("2D"):
        fig = px.scatter(df, x="PC1", y="PC2", color="persona", opacity=0.75,
                         color_discrete_map=COLOR, category_orders={"persona": order})
    else:
        fig = px.scatter_3d(df, x="PC1", y="PC2", z="PC3", color="persona", opacity=0.75,
                            color_discrete_map=COLOR, category_orders={"persona": order})
    fig.update_traces(marker=dict(size=4 if view.startswith("2D") else 3))
    st.plotly_chart(style_fig(fig, 540), width="stretch")
    st.caption(f"The 3 PCA components keep {A['explained_variance']:.0%} of the variance, "
               "so some overlap between segments is expected in this view.")

# ------------------------------------------------------------------ profiles
with tab2:
    metrics = ["Income", "Total_Spending", "Total_Children", "NumWebVisitsMonth",
               "NumCatalogPurchases", "NumStorePurchases", "NumDealsPurchases", "Response"]
    labels = {"Income": "Income", "Total_Spending": "Spending", "Total_Children": "Children",
              "NumWebVisitsMonth": "Web visits", "NumCatalogPurchases": "Catalog buys",
              "NumStorePurchases": "Store buys", "NumDealsPurchases": "Deal buys",
              "Response": "Campaign response"}
    means = df.groupby("persona")[metrics].mean().reindex(order)

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Segment fingerprint")
        chosen = st.multiselect("Segments to compare", order, default=order)
        rel = means / means.max()
        fig = go.Figure()
        for n in chosen:
            r = rel.loc[n].tolist()
            fig.add_trace(go.Scatterpolar(r=r + r[:1], theta=[labels[m] for m in metrics] + [labels[metrics[0]]],
                                          name=n, fill="toself", opacity=0.45,
                                          line=dict(color=COLOR[n], width=2)))
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1.05], showticklabels=False)),
                          legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"))
        fig = style_fig(fig, 500)
        fig.update_layout(margin=dict(l=70, r=70, t=30, b=40))
        st.plotly_chart(fig, width="stretch")
        st.caption("Each axis is scaled so the highest segment = 1. Shapes show how segments differ, not exact values.")
    with right:
        st.subheader("Compare one metric")
        metric = st.selectbox("Metric", metrics, format_func=lambda m: labels[m], index=1)
        bar = means[metric].reset_index()
        fig = px.bar(bar, x="persona", y=metric, color="persona", color_discrete_map=COLOR, text_auto=".2f")
        fig.update_layout(showlegend=False, xaxis_title=None, yaxis_title=labels[metric])
        st.plotly_chart(style_fig(fig, 480), width="stretch")

    st.subheader("Full segment table")
    full_cols = ["Income", "Total_Spending", "Total_Children", "Age", "Customer_Tenure_Days", "Recency",
                 "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases",
                 "NumWebVisitsMonth", "Response"]
    table = df.groupby("persona")[full_cols].mean().reindex(order)
    table.insert(0, "Customers", df["persona"].value_counts().reindex(order))
    table = table.rename(columns={"Response": "Campaign response rate"})
    st.dataframe(table.round(2).T, width="stretch")
    st.caption("Campaign response was NOT used to build the clusters. It is shown only to check "
               "which segments respond best.")

# ------------------------------------------------------------------ checker
with tab3:
    st.subheader("Which segment does this customer belong to?")
    with st.form("checker"):
        st.markdown("**Customer profile**")
        a, b, c = st.columns(3)
        income = a.number_input("Yearly income", 0, 600_000, 50_000, step=1000)
        age = a.number_input("Age", 18, 89, 45)
        edu = b.selectbox("Education", ["Undergraduate", "Graduate", "Postgraduate"], index=1)
        living = b.selectbox("Living with", ["Partner", "Alone"])
        children = c.number_input("Children at home", 0, 5, 1)
        tenure = c.number_input("Customer tenure (days)", 0, 800, 350)

        st.markdown("**Shopping behaviour**")
        d1, d2, d3 = st.columns(3)
        spending = d1.number_input("Total spending", 0, 3000, 500, step=10)
        recency = d2.number_input("Days since last purchase", 0, 100, 50)
        visits = d3.number_input("Website visits per month", 0, 20, 5)
        e1, e2, e3, e4 = st.columns(4)
        deals = e1.number_input("Deal purchases", 0, 20, 2)
        web = e2.number_input("Web purchases", 0, 30, 4)
        cat = e3.number_input("Catalog purchases", 0, 30, 2)
        store = e4.number_input("Store purchases", 0, 20, 5)
        complain = st.checkbox("Has complained in the last 2 years")
        go_btn = st.form_submit_button("Find segment", type="primary", width="stretch")

    if go_btn:
        row = pd.DataFrame([{
            "Income": income, "Recency": recency, "NumDealsPurchases": deals,
            "NumWebPurchases": web, "NumCatalogPurchases": cat, "NumStorePurchases": store,
            "NumWebVisitsMonth": visits, "Complain": int(complain), "Age": age,
            "Customer_Tenure_Days": tenure, "Total_Spending": spending,
            "Total_Children": children, "Education": edu, "Living_With": living}])
        enc = pd.DataFrame(A["ohe"].transform(row[["Education", "Living_With"]]).toarray(),
                           columns=A["ohe"].get_feature_names_out(["Education", "Living_With"]))
        X = pd.concat([row[A["num_cols"]].reset_index(drop=True), enc], axis=1)[A["feature_columns"]]
        z = A["pca"].transform(A["scaler"].transform(X))
        dist = np.linalg.norm(A["centroids"] - z, axis=1)
        k = int(dist.argmin())
        name = name_of[k]

        st.markdown(
            f'<div class="result" style="--c:{COLOR[name]}"><div class="l">Predicted segment</div>'
            f'<div class="t">{ICONS.get(name, "")} {name}</div>'
            f'<div class="a">{persona[k]["action"]}</div></div>', unsafe_allow_html=True)

        left, right = st.columns([1, 1])
        with left:
            seg = df[df["cluster"] == k]
            cmp = pd.DataFrame({
                "This customer": [income, spending, children, visits, web + cat + store],
                "Segment average": [seg["Income"].mean(), seg["Total_Spending"].mean(),
                                    seg["Total_Children"].mean(), seg["NumWebVisitsMonth"].mean(),
                                    (seg["NumWebPurchases"] + seg["NumCatalogPurchases"]
                                     + seg["NumStorePurchases"]).mean()],
            }, index=["Income", "Total spending", "Children", "Web visits / month", "Total purchases"])
            st.markdown("**Customer vs. segment average**")
            st.dataframe(cmp.round(1), width="stretch")
        with right:
            dd = pd.DataFrame({"Segment": [name_of[i] for i in range(4)], "Distance": dist})
            dd["Closest"] = np.where(dd["Segment"] == name, "Assigned", "Other")
            fig = px.bar(dd.sort_values("Distance", ascending=False), x="Distance", y="Segment",
                         orientation="h", color="Closest",
                         color_discrete_map={"Assigned": COLOR[name], "Other": "#CBD5E1"})
            fig.update_layout(showlegend=False, yaxis_title=None)
            st.markdown("**Distance to each segment centre**")
            st.plotly_chart(style_fig(fig, 250), width="stretch")
        st.caption("Smaller distance = closer. If two bars are similar in length, this customer "
                   "sits on the border between segments.")
