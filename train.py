"""Rebuilds the notebook pipeline and saves everything the Streamlit app needs.
Run once:  python train.py
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CAT_COLS = ["Education", "Living_With"]
SPEND_COLS = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts",
              "MntSweetProducts", "MntGoldProds"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Same cleaning + feature engineering as the notebook."""
    df = df.copy()
    df["Income"] = df["Income"].fillna(df["Income"].median())
    df["Age"] = 2026 - df["Year_Birth"]
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
    df["Customer_Tenure_Days"] = (df["Dt_Customer"].max() - df["Dt_Customer"]).dt.days
    df["Total_Spending"] = df[SPEND_COLS].sum(axis=1)
    df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
    df["Education"] = df["Education"].replace({
        "Basic": "Undergraduate", "2n Cycle": "Undergraduate",
        "Graduation": "Graduate", "Master": "Postgraduate", "PhD": "Postgraduate"})
    df["Living_With"] = df["Marital_Status"].replace({
        "Married": "Partner", "Together": "Partner", "Single": "Alone",
        "Divorced": "Alone", "Widow": "Alone", "Absurd": "Alone", "YOLO": "Alone"})
    df = df.drop(columns=["ID", "Year_Birth", "Marital_Status", "Kidhome",
                          "Teenhome", "Dt_Customer"] + SPEND_COLS)
    df = df[(df["Age"] < 90) & (df["Income"] < 600_000)]
    return df


PERSONAS = {
    ("High", "Partner"): ("Premium Partnered Spenders",
        "High income, big catalog and store buyers. Offer loyalty tiers and premium bundles."),
    ("High", "Alone"): ("Affluent Solo Shoppers",
        "High income, highest campaign response. Prioritise targeted campaigns and new-product launches."),
    ("Low", "Partner"): ("Budget Households with Kids",
        "Lower income, more children, deal-driven. Use family bundles and discount offers."),
    ("Low", "Alone"): ("Budget Solo Browsers",
        "Lower income, many web visits but low spend. Use web coupons to convert visits into purchases."),
}


def main():
    raw = pd.read_csv("data/smartcart_customers.csv")
    d = clean(raw)

    # Response is NOT a clustering feature: it is an outcome, and a new customer won't have it.
    response = d["Response"]
    d = d.drop(columns=["Response"])

    ohe = OneHotEncoder()
    enc = pd.DataFrame(ohe.fit_transform(d[CAT_COLS]).toarray(),
                       columns=ohe.get_feature_names_out(CAT_COLS), index=d.index)
    X = pd.concat([d.drop(columns=CAT_COLS), enc], axis=1)
    num_cols = list(d.drop(columns=CAT_COLS).columns)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)

    labels = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(X_pca)
    centroids = np.vstack([X_pca[labels == k].mean(axis=0) for k in range(4)])

    out = d.copy()
    out["Response"] = response
    out["cluster"] = labels
    out[["PC1", "PC2", "PC3"]] = X_pca

    # Name each cluster from its own profile (not hardcoded by label number)
    prof = out.groupby("cluster")[["Total_Spending"]].mean()
    alone = X.assign(cluster=labels).groupby("cluster")["Living_With_Alone"].mean()
    high = prof["Total_Spending"] > prof["Total_Spending"].median()
    persona = {}
    for k in range(4):
        key = ("High" if high[k] else "Low", "Alone" if alone[k] > 0.5 else "Partner")
        persona[k] = {"name": PERSONAS[key][0], "action": PERSONAS[key][1]}
    out["persona"] = out["cluster"].map(lambda k: persona[k]["name"])

    joblib.dump({
        "ohe": ohe, "scaler": scaler, "pca": pca, "centroids": centroids,
        "feature_columns": list(X.columns), "num_cols": num_cols,
        "persona": persona, "customers": out,
        "explained_variance": float(pca.explained_variance_ratio_.sum()),
        "silhouette": float(silhouette_score(X_pca, labels)),
    }, "models/artifacts.joblib")
    print("Saved models/artifacts.joblib")
    print(out.groupby("persona").size())
    print("silhouette:", round(silhouette_score(X_pca, labels), 3))


if __name__ == "__main__":
    main()
