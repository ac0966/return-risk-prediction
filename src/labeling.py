
from __future__ import annotations
import pandas as pd
from .utils import add_total_value

def label_returns(df: pd.DataFrame, window_days: int = 60) -> pd.DataFrame:
    """Create a binary label Returned for each purchase line.

    We mark one when a future credit note exists for the same customer and product
    within the window. We keep the view from the purchase moment.
    """
    df = df.copy()
    df = add_total_value(df)
    df['IsReturnRow'] = df['InvoiceNo'].str.startswith('C') | (df['Quantity'] < 0)

    purchases = df[~df['IsReturnRow'] & (df['Quantity'] > 0)].copy()
    returns = df[df['IsReturnRow']].copy()

    returns = returns[['CustomerID', 'StockCode', 'InvoiceDate']].rename(
        columns={'InvoiceDate': 'ReturnDate'}
    )

    matched = purchases.merge(returns, on=['CustomerID', 'StockCode'], how='left')
    mask = (matched['ReturnDate'] > matched['InvoiceDate']) & (
        matched['ReturnDate'] <= matched['InvoiceDate'] + pd.Timedelta(days=window_days)
    )
    matched['Returned'] = mask.fillna(False).astype(int)

    cols = ['InvoiceNo','StockCode','Description','CustomerID','Country',
            'InvoiceDate','Quantity','UnitPrice','LineValue','Returned']
    labeled = matched[cols].copy()
    return labeled
