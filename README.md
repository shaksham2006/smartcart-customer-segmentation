# 🛒 SmartCart Customer Segmentation

An end-to-end **unsupervised machine learning** project that groups 2,240 e-commerce customers into four behaviour-based segments, and an interactive **Streamlit app** to explore the segments and assign new customers to them.

**Live app:** [_add your Streamlit link here_ ](https://smartcart-segmentation-vk18.streamlit.app/) 
**Notebook:** [`smartcart.ipynb`](smartcart.ipynb)  

![Overview](docs/overview.png)

---

## 1. Problem

SmartCart is an e-commerce platform whose marketing treats every customer the same. That leads to inefficient campaigns, missed chances to retain high-value customers and late detection of customers who are drifting away.

**Goal:** use clustering to discover groups of customers with similar purchasing behaviour, engagement and household profile, so that marketing can be targeted per group.

## 2. Dataset

`smartcart_customers.csv`: 2,240 customers, 22 columns.

| Group | Columns |
|---|---|
| Demographics | `ID`, `Year_Birth`, `Education`, `Marital_Status`, `Income`, `Kidhome`, `Teenhome`, `Dt_Customer` |
| Amount spent | `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, `MntGoldProds` |
| Purchase frequency | `NumDealsPurchases`, `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases`, `NumWebVisitsMonth` |
| Feedback | `Recency`, `Complain`, `Response` |

## 3. What was done

### Data cleaning
- Found **24 missing values**, all in `Income`, and filled them with the **median** (robust to very high incomes).
- Removed **4 outliers** (`Age ≥ 90` or `Income ≥ 600,000`), leaving **2,236 customers**.

### Feature engineering
| New feature | How it is built |
|---|---|
| `Age` | `2026 − Year_Birth` |
| `Customer_Tenure_Days` | days between the customer's join date and the latest join date in the data |
| `Total_Spending` | sum of the six `Mnt*` product columns |
| `Total_Children` | `Kidhome + Teenhome` |
| `Education` (grouped) | Basic / 2n Cycle → Undergraduate; Graduation → Graduate; Master / PhD → Postgraduate |
| `Living_With` (grouped) | Married / Together → Partner; Single / Divorced / Widow / Absurd / YOLO → Alone |

The ID, raw birth year, raw marital status, children counts, join date and the six individual spending columns were then dropped, because they are now represented by the engineered features.

### Preprocessing
1. **One-hot encoding** of `Education` and `Living_With`.
2. **StandardScaler**, so large-scale features such as income do not dominate distance calculations.
3. **PCA to 3 components** (about 47% of the variance), used for clustering and for visualisation.

### Choosing the number of clusters
- **Elbow method** (WCSS, with `KneeLocator`) and **silhouette score** were computed for k = 2 to 10.
- **K-Means** and **Agglomerative clustering (Ward)** were both run with **k = 4**.
- The final model is **Agglomerative (Ward), k = 4**. Four segments give groups that are distinct and easy to turn into marketing actions.

### Design decision: `Response` is not a clustering feature
`Response` (whether a customer accepted a campaign) is an *outcome*, and a new customer would not have it. In the final pipeline it is left out of the clustering and used afterwards to check which segments respond best. The same four segments appear with or without it, and the silhouette score is **0.39**.

## 4. Results: the four segments

| Segment | Customers | Avg. income | Avg. spending | Children | Campaign response |
|---|---|---|---|---|---|
| 💎 **Premium Partnered Spenders** | 541 | ~72,000 | ~1,209 | 0.47 | 14% |
| 🎯 **Affluent Solo Shoppers** | 389 | ~68,800 | ~1,124 | 0.54 | **31%** |
| 👨‍👩‍👧 **Budget Households with Kids** | 901 | ~39,800 | ~230 | 1.27 | 9% |
| 🔎 **Budget Solo Browsers** | 405 | ~36,000 | ~139 | 1.27 | 14% |

**Key findings**
- Customers split into **high spenders and low spenders**, and each of those splits again by **living with a partner or alone**.
- High spenders have higher income, fewer children, more catalog and store purchases, and fewer website visits.
- Low spenders visit the website the most (about 6.5 visits a month) but buy little, so they are a conversion opportunity.
- **Affluent Solo Shoppers respond to campaigns about twice as often as any other segment**, making them the best target for campaigns and launches.

**Suggested actions** (recommendations based on each profile, not proven by the data)

| Segment | Action |
|---|---|
| Premium Partnered Spenders | Loyalty tiers and premium bundles |
| Affluent Solo Shoppers | Targeted campaigns and new-product launches |
| Budget Households with Kids | Family bundles and discount offers |
| Budget Solo Browsers | Web coupons to turn visits into purchases |

## 5. The Streamlit app

| Tab | What it does |
|---|---|
| **Overview** | KPI cards, four segment cards, and a 2D/3D cluster map |
| **Segment profiles** | Radar chart comparing segments, a metric-by-metric bar chart, and the full profile table |
| **Segment checker** | Enter one customer's details and get their segment, the recommended action, a comparison with the segment average, and the distance to each segment centre |

![Segment profiles](docs/profiles.png)
![Segment checker](docs/checker.png)

**How new customers are assigned:** Agglomerative clustering has no `predict` method, so a new customer is passed through the saved encoder, scaler and PCA and assigned to the **nearest segment centre** in PCA space. This matches the original cluster labels for about **95%** of the training customers, so customers near a border can land in the neighbouring segment.

## 6. Project structure

```
smartcart-customer-segmentation/
├── app.py                    # Streamlit app
├── train.py                  # rebuilds the pipeline and saves models/artifacts.joblib
├── smartcart.ipynb           # full analysis notebook
├── requirements.txt
├── .streamlit/config.toml    # app theme
├── data/
│   └── smartcart_customers.csv
├── models/
│   └── artifacts.joblib      # encoder, scaler, PCA, segment centres, segment names, customer data
└── docs/                     # screenshots used in this README
```

## 7. Run it locally

```bash
pip install -r requirements.txt
python train.py          # rebuilds the model files for your machine
streamlit run app.py
```

## 8. Limitations and next steps
- The 3 PCA components keep only about 47% of the variance, so segments overlap somewhat in the 2D/3D map.
- The silhouette score is moderate (0.39), and some larger values of k score slightly higher; k = 4 was chosen for interpretability.
- The living-with-partner split strongly shapes the segments, so the groups partly reflect household type as well as spending.
- The dataset is a single snapshot, so segment changes over time are not tracked.
- Possible extensions: compare with Gaussian Mixture Models or DBSCAN, add per-segment revenue estimates, and let users upload a CSV to segment many customers at once.

## 9. Tech stack
Python · pandas · NumPy · scikit-learn · Plotly · Streamlit · Jupyter
