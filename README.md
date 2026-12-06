# SmartCart Customer Segmentation

Streamlit app for the SmartCart clustering project (2,240 customers).
Pipeline: cleaning + feature engineering -> one-hot encoding -> StandardScaler -> PCA (3) -> Agglomerative (Ward, k=4).

## Run
```
pip install -r requirements.txt
python train.py        # rebuilds models/artifacts.joblib from data/
streamlit run app.py
```
New customers in the checker are assigned to the nearest segment centre in PCA space.
Campaign response is not a clustering feature; it is used only to compare segments.
