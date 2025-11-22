
"""Friendly data loading for the UCI Online Retail II Excel file.

We expect a single Excel file at data/online_retail_II.xlsx with two sheets:
Year 2009-2010 and Year 2010-2011. We read both sheets then stack them.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

def load_excel_two_sheets(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Expected Excel file at {path}.")
    sheets = pd.read_excel(path, sheet_name=None)  # dict of DataFrames
    frames = []
    for name, df in sheets.items():
        df = df.copy()
        df['SheetName'] = str(name)
        frames.append(df)
    whole = pd.concat(frames, ignore_index=True)
    return whole
