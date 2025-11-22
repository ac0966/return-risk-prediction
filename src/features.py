
from __future__ import annotations
import pandas as pd
from .utils import add_time_features, customer_rfm, sku_stats

NUM_FEATURES = [
    'UnitPrice','Quantity','LineValue',
    'Hour','DayOfWeek','Month','IsWeekend',
    'RFM_RecencyDays','RFM_Frequency','RFM_Monetary',
    'SKU_MeanUnitPrice','SKU_ReturnRate','SKU_PurchaseCount'
]
CAT_FEATURES = ['Country', 'StockCode']

def build_feature_matrix(labeled: pd.DataFrame):
    df = labeled.copy()
    df = add_time_features(df)

    cutoff = df['InvoiceDate'].max()
    rfm = customer_rfm(df.drop(columns=['Returned']), asof=cutoff)
    skus = sku_stats(labeled)

    df = df.merge(rfm, on='CustomerID', how='left').merge(skus, on='StockCode', how='left')
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df['Returned'].values
    return X, y
