
from __future__ import annotations
import pandas as pd
import numpy as np

def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the Online Retail II dataset by normalizing column names and removing
    rows that do not make sense for modeling.
    """
    import re
    df = df.copy()

    # Normalize column names (lowercase + strip + remove all kinds of spaces)
    def normalize(col):
        # remove any unicode whitespace (\s covers normal and non-breaking)
        c = re.sub(r"\s+", "", str(col)).lower()
        return c

    df.columns = [normalize(c) for c in df.columns]

    # Map known variants to standard names
    rename_map = {
        'invoice': 'InvoiceNo',
        'invoiceno': 'InvoiceNo',
        'invoicedate': 'InvoiceDate',
        'price': 'UnitPrice',
        'unitprice': 'UnitPrice',
        'customerid': 'CustomerID',
        'customer': 'CustomerID',
        'stockcode': 'StockCode',
        'description': 'Description',
        'quantity': 'Quantity',
        'country': 'Country',
    }
    df = df.rename(columns=rename_map)

    # Sanity check: show final columns once for confirmation
    print("Normalized columns:", df.columns.tolist())

    # Continue with cleaning
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["Description"] = df["Description"].astype(str).str.strip()

    if not pd.api.types.is_datetime64_any_dtype(df["InvoiceDate"]):
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    df = df[df["Quantity"] != 0]
    df = df[df["UnitPrice"] >= 0]
    df = df.dropna(subset=["CustomerID"])
    df["CustomerID"] = df["CustomerID"].astype(int)
    df = df.drop_duplicates()

    return df

def add_total_value(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out['LineValue'] = out['Quantity'] * out['UnitPrice']
    return out

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out['Hour'] = out['InvoiceDate'].dt.hour
    out['DayOfWeek'] = out['InvoiceDate'].dt.dayofweek
    out['Month'] = out['InvoiceDate'].dt.month
    out['IsWeekend'] = out['DayOfWeek'].isin([5, 6]).astype(int)
    return out

def customer_rfm(df: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    g = df.groupby('CustomerID')
    recency = (asof - g['InvoiceDate'].max()).dt.days.rename('RFM_RecencyDays')
    frequency = g['InvoiceNo'].nunique().rename('RFM_Frequency')
    monetary = g['LineValue'].sum().rename('RFM_Monetary')
    return pd.concat([recency, frequency, monetary], axis=1).reset_index()

def sku_stats(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby('StockCode')
    stats = pd.DataFrame({
        'SKU_MeanUnitPrice': g['UnitPrice'].mean(),
        'SKU_ReturnRate': g['Returned'].mean(),
        'SKU_PurchaseCount': g['Returned'].size()
    }).reset_index()
    return stats

def cost_curve(y_true, proba, cost_return=5.0, cost_intervention=0.3):
    thresholds = np.linspace(0, 1, 101)
    rows = []
    for t in thresholds:
        preds = (proba >= t).astype(int)
        p_prevent = 0.15
        prevented = (y_true * preds).sum() * p_prevent
        savings = prevented * cost_return
        intervention_cost = preds.sum() * cost_intervention
        net = savings - intervention_cost
        rows.append({
            'threshold': t,
            'n_intervene': int(preds.sum()),
            'savings': savings,
            'intervention_cost': intervention_cost,
            'net_benefit': net
        })
    import pandas as pd
    return pd.DataFrame(rows)
